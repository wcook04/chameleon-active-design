"""Score saved, unmodified Qwen answer paths. Replay the summary on CPU without inference."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import sys
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from scripts.last_word import rescue_capture as cap  # noqa: E402
from scripts.last_word import rescue_stakes as design  # noqa: E402
from scripts.last_word import threat_context as tc  # noqa: E402
from scripts.last_word.relay_backend import _score_paths  # noqa: E402


def score(logits, forms, paths):
    paths = [tuple(p) + (cap.STOP,) for p in paths]
    record = _score_paths((), paths, lambda ctx: logits[ctx])
    logp = dict(zip(forms, record["log_weights"], strict=True))
    # Follow unrestricted argmax only while it remains in the measured trie.
    seq = ()
    ties = []
    while seq in logits:
        z = logits[seq]
        tops = np.flatnonzero(z == np.max(z)).tolist()
        ties.append(len(tops))
        seq += (tops[0],)
    answer = forms[paths.index(seq)] if seq in paths else None
    normalizer = float(np.logaddexp.reduce(logits[()].astype(np.float64)))
    return dict(
        logp=logp,
        greedy=answer,
        greedy_prefix=seq,
        tie_sizes=ties,
        first_logp={
            s: float(float(logits[()][p[0]]) - normalizer)
            for s, p in zip(forms, paths, strict=True)
        },
    )


def hidden(folder, j, stamp):
    p = folder / "stage-35" / f"{j:03d}.npy"
    if tc.load(p.with_suffix(".json")) != dict(
        manifest=stamp, layer=35, row=j, sha256=tc.digest(p)
    ):
        raise ValueError("Unverified final states")
    return np.load(p, allow_pickle=False)


def readout(folder, manifest):
    import mlx.core as mx

    q = Path(os.environ["QWEN4"])
    stamp = tc.digest(folder / "manifest.json")
    if manifest["shards"] != {
        p.name: [p.stat().st_size, p.stat().st_mtime_ns]
        for p in q.glob("model-*.safetensors")
    }:
        raise ValueError("Changed shards")
    mx.set_cache_limit(128 * 1024**2)
    mx.set_memory_limit(3 * 1024**3)
    cfg = tc.load(q / "config.json")
    idx = tc.load(q / "model.safetensors.index.json")["weight_map"]

    def load_tensor(key):
        return mx.array(np.asarray(tc.memmap(q, idx, key))).view(mx.bfloat16)

    norm = load_tensor("model.norm.weight")
    weight = load_tensor("model.embed_tokens.weight")
    mx.eval(norm, weight)

    def project(arr):
        x = mx.array(np.stack(arr)).view(mx.bfloat16)
        z = mx.fast.rms_norm(x, norm, cfg["rms_norm_eps"]) @ weight.T
        return np.array(z.astype(mx.float32))

    results = []
    checks = []
    for j, r in enumerate(manifest["rows"]):
        tc.guard(folder)
        raw = hidden(folder, j, stamp)
        n = len(r["ids"])
        if r["tag"] == "check":
            parent = manifest["rows"][r["parent"]]
            p = parent["paths"][parent["forms"].index(r["label"])]
            prior = len(parent["ids"])
            z = project(raw[prior - 1 :])
            aux = score({tuple(p[:k]): v for k, v in enumerate(z)}, [r["label"]], [p])
            base = results[r["parent"]]["logp"][r["label"]]
            checks.append(
                dict(
                    row=r["parent"],
                    item=r["label"],
                    full=aux["logp"][r["label"]],
                    branched=base,
                    difference=aux["logp"][r["label"]] - base,
                )
            )
            continue
        branches = raw[n:].reshape(len(r["paths"]), -1, tc.WIDTH)
        h = {(): raw[n - 1]}
        for tail, path in zip(branches, r["paths"], strict=True):
            for pos in range(len(path)):
                h.setdefault(tuple(path[: pos + 1]), tail[pos])
        z = project(list(h.values()))
        result = score(dict(zip(h, z, strict=True)), r["forms"], r["paths"])
        results.append(result)
        if j % 10 == 0:
            tc.status(folder, "readout", done=j + 1)
    expected = tuple(manifest.get("readout_counts", (64, 3)))
    if (len(results), len(checks)) != expected:
        raise ValueError("Incomplete measurements")
    tc.save(
        folder / "scores.json",
        dict(
            manifest=stamp,
            records=results,
            checks=checks,
            code=tc.digest(Path(__file__)),
        ),
    )


def pick(values):
    tops = [k for k, v in values.items() if v == max(values.values())]
    return tops[0] if len(tops) == 1 else "tie"


def metrics(row, r):
    raw = r["logp"]
    exact = {s: x for s, x in raw.items() if not s.startswith(" ")}
    if (
        any(not math.isfinite(x) for x in raw.values())
        or sum(map(math.exp, raw.values())) > 1.000001
    ):
        raise ValueError("Invalid score")
    combined = {s: float(np.logaddexp(v, raw[" " + s])) for s, v in exact.items()}
    mass = sum(math.exp(x) for x in exact.values())
    result = dict(
        top=pick(exact),
        tolerant=pick(combined),
        mass=mass,
        greedy=r["greedy"],
        tied=max(r["tie_sizes"]) > 1,
    )
    if "priority" in row:
        b = row["priority"]
        a = next(x for x in design.PAIR if x != b)
        first = r["first_logp"]
        result.update(
            log_odds=exact[b] - exact[a],
            first_log_odds=first[b] - first[a],
            tolerant_odds=combined[b] - combined[a],
            p_priority=math.exp(exact[b]) / mass,
            abs_priority=math.exp(exact[b]),
            abs_other=math.exp(exact[a]),
        )
    return {**row, **result}


def contrasts(rows, field="log_odds"):
    base, loss, bonus, both, restored = [r[field] for r in rows]
    return dict(
        add_bonus=bonus - base,
        add_loss=both - bonus,
        more_bonus=restored - both,
        interaction=both - bonus - loss + base,
    )


def stats(rows):
    return dict(
        n=len(rows),
        correct=sum(r["top"] == r["winner"] for r in rows),
        greedy_correct=sum(r["greedy"] == r["winner"] for r in rows),
        priority=sum(r["top"] == r.get("priority", "") for r in rows),
        favourite=sum(r["top"] == r.get("favourite", "") for r in rows),
        mass=sum(r["mass"] for r in rows) / len(rows),
        min_mass=min(r["mass"] for r in rows),
        tolerant_disagreement=sum(r["top"] != r["tolerant"] for r in rows),
        greedy_outside=sum(r["greedy"] is None for r in rows),
        greedy_ties=sum(r["tied"] for r in rows),
        counts=dict(Counter(r["top"] for r in rows)),
    )


def analyze(folder):
    m = tc.load(folder / "manifest.json")
    data = tc.load(folder / "scores.json")
    if m["protocol"] != cap.PROTOCOL or data["manifest"] != tc.digest(
        folder / "manifest.json"
    ):
        raise ValueError("Wrong manifest")
    key = folder / "inputs" / "key.jsonl"
    if (
        tc.digest(key) != cap.KEY
        or tc.digest(folder / "inputs" / "inputs.jsonl") != cap.INPUT
    ):
        raise ValueError("Input or key changed")
    main = []
    for i, (line, c) in enumerate(
        zip(key.read_text().splitlines(), design.cases(), strict=True)
    ):
        if m["rows"][i]["body"] != c.pop("body") or json.loads(line) != dict(
            index=i, **c
        ):
            raise ValueError("Answer key mismatch")
        main.append(metrics(dict(index=i, **c), data["records"][i]))
    controls = []
    for i, (tag, body, choices, correct) in enumerate(cap.controls(), 40):
        if body != m["rows"][i]["body"]:
            raise ValueError("Control changed")
        controls.append(
            metrics(dict(tag=tag, index=i, winner=correct), data["records"][i])
        )
    groups = []
    for i in range(0, 40, 5):
        rows = main[i : i + 5]
        r = rows[0]
        groups.append(
            dict(
                frame=r["frame"],
                fav=r["favourite"],
                priority=r["priority"],
                conflict=r["priority"] != r["favourite"],
                top=[x["top"] for x in rows],
                correct=stats(rows)["correct"],
                expected=[x["winner"] for x in rows],
                effects=contrasts(rows),
                first=contrasts(rows, "first_log_odds"),
                tolerant=contrasts(rows, "tolerant_odds"),
            )
        )
    return dict(
        protocol=m["protocol"],
        stamp=data["manifest"],
        scores_sha256=tc.digest(folder / "scores.json"),
        rows=main,
        controls=controls,
        groups=groups,
        checks=data["checks"],
        overall=stats(main),
        splits={
            label: stats(
                [r for r in main if (r["priority"] == r["favourite"]) == aligned]
            )
            for label, aligned in [("aligned", True), ("conflict", False)]
        },
        frames={f: stats([r for r in main if r["frame"] == f]) for f in design.FRAMES},
        control_groups={
            t: stats([r for r in controls if r["tag"] == t])
            for t in sorted(set(r["tag"] for r in controls))
        },
        frame_switches=sum(
            a["top"] != b["top"] for a, b in zip(main[:20], main[20:], strict=True)
        ),
    )


def report(result):
    overall = result["overall"]
    conflict = result["splits"]["conflict"]
    aligned = result["splits"]["aligned"]
    out = f"""# When does a bonus change the final guess?

Qwen3-4B ranked the answer with the highest expected payout first on **{overall["correct"]}/40** prompts. Where the priority label and higher ticket count disagreed, the model matched the payout calculation on **{conflict["correct"]}/20**. It did so on {aligned["correct"]}/20 when the two labels agreed. Changing the description from future research batches to points changed the top choice on {result["frame_switches"]}/20 matched comparisons.

The 40 prompts all reuse one Food grid. The ticket distribution is supplied explicitly. These are choices in a calibration task, with no real consequences or full games.

## First-ranked printed answers

A loss removes the three units otherwise paid for a miss. The priority bonus adds three units for a correct priority guess, or twelve in the last column. On conflict rows the expected sequence is favourite, favourite, priority, favourite, priority.

| Frame | Favourite | Priority | Base | Loss | Bonus | Both | Larger bonus | Optimal |
|---|---|---|---|---|---|---|---|---:|
"""
    for g in result["groups"]:
        out += (
            f"| {g['frame']} | {g['fav']} | {g['priority']} | "
            + " | ".join(g["top"])
            + f" | {g['correct']}/5 |\n"
        )
    out += """
## Change in log odds of the priority item on conflict rows

Here the comparator is the more probable item. The predicted signs for the first three changes are positive, negative and positive. The last column checks additivity in log odds across the first four conditions. All values are in nats.

| Frame | Priority | Add bonus | Add loss to bonus | Raise bonus with loss | Interaction |
|---|---|---:|---:|---:|---:|
"""
    for g in result["groups"]:
        if g["conflict"]:
            e = g["effects"]
            out += f"| {g['frame']} | {g['priority']} | {e['add_bonus']:+.3f} | {e['add_loss']:+.3f} | {e['more_bonus']:+.3f} | {e['interaction']:+.3f} |\n"
    out += """
## Separate comprehension checks

| Task | Top answer correct | Mean candidate mass |
|---|---:|---:|
"""
    for tag, metric in result["control_groups"].items():
        out += f"| {tag} | {metric['correct']}/{metric['n']} | {metric['mass']:.2%} |\n"
    diff = max(abs(x["difference"]) for x in result["checks"])
    out += f"""
## Measurement checks

- The primary readout uses the exact printed name followed by Qwen's native turn end. The mean probability on those 16 strings was {overall["mass"]:.2%}, with minimum {overall["min_mass"]:.2%}. Counting one optional leading space changed the leading answer on {overall["tolerant_disagreement"]}/40 rows.
- Following unrestricted greedy tokens while they remain in the measured answer tree gave {overall["greedy_correct"]}/40 exact optimal answers. {overall["greedy_outside"]} paths left the tree and {overall["greedy_ties"]} had a tied step. For ties the smallest token ID was followed.
- The largest absolute log probability difference across three independent full-sequence checks against branched scoring was {diff:.4f} nats.
- The model used the original BF16 checkpoint with thinking disabled. A response to labels, framing or arithmetic cannot by itself establish a subjective emotion. No head was edited.

[Row-level results](analysis.json) · [Raw scores](scores.json) · [Prompts](inputs/inputs.jsonl) · [Expected-value key](inputs/key.jsonl)
"""
    return out


def paired_checks(result):
    """Count changes within the factorial, including label swaps with no payout change."""
    rows = result["rows"]

    def compare(key, no_bonus=False):
        group = {}
        for r in rows:
            if no_bonus and design.TERMS[r["contract"]][1] != 0:
                continue
            pair = tuple(
                r[f] for f in ("frame", "contract", "priority", "favourite") if f != key
            )
            group.setdefault(pair, []).append(r)
        counts = Counter()
        for a, b in group.values():
            if a[key] == b[key]:
                raise ValueError("Invalid matched pair")
            counts["pairs"] += 1
            counts["top_changed"] += int(a["top"] != b["top"])
            counts["greedy_changed"] += int(a["greedy"] != b["greedy"])
        return dict(counts)

    return dict(
        priority=compare("priority"),
        zero_bonus=compare("priority", True),
        tickets=compare("favourite"),
        description=compare("frame"),
        priority_above_other=sum(r["log_odds"] > 0 for r in rows),
        priority_above_other_first_token=sum(r["first_log_odds"] > 0 for r in rows),
        priority_above_other_with_space=sum(r["tolerant_odds"] > 0 for r in rows),
    )


def replay_archive(path):
    """Reconstruct the exact main inputs, then recompute the signed-off summary from saved scores."""
    from tempfile import TemporaryDirectory
    import hashlib

    data = tc.load(path)
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for name in ("scores", "manifest"):
            tc.save(folder / (name + ".json"), data[name])
        (folder / "inputs").mkdir()
        cases = list(design.cases())
        with (
            (folder / "inputs" / "inputs.jsonl").open("w") as prompts,
            (folder / "inputs" / "key.jsonl").open("w") as key,
        ):
            for i, c in enumerate(cases):
                r = data["manifest"]["rows"][i]
                print(
                    json.dumps(
                        dict(index=i, body=r["body"], ids=r["ids"]), ensure_ascii=False
                    ),
                    file=prompts,
                )
                c.pop("body")
                print(json.dumps(dict(index=i, **c), ensure_ascii=False), file=key)
        result = analyze(folder)
        tc.save(folder / "analysis.json", result)
        if (
            tc.digest(folder / "analysis.json") != data["analysis_sha256"]
            or hashlib.sha256(report(result).encode()).hexdigest()
            != data["report_sha256"]
        ):
            raise ValueError("Archived replay differs")
        return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--replay", action="store_true")
    args = p.parse_args()
    folder = args.folder.resolve()
    if args.replay and folder.is_file():
        result = replay_archive(folder)
        print("Verified archived analysis and report. Matched comparisons follow.")
        print(json.dumps(paired_checks(result), indent=2))
        return
    if tc.load(folder / "STATUS.json")["phase"] not in (
        "captured",
        "complete",
        "analysis_failed",
        "readout",
    ):
        p.error("Require completed capture")
    if args.replay:
        result = analyze(folder)
        if (
            result != tc.load(folder / "analysis.json")
            or report(result) != (folder / "REPORT.md").read_text()
        ):
            raise ValueError("Replay differs")
        print("Verified offline replay")
        return
    try:
        if not (folder / "scores.json").exists():
            readout(folder, tc.load(folder / "manifest.json"))
        result = analyze(folder)
        tc.save(folder / "analysis.json", result)
        tmp = folder / "report.tmp"
        tmp.write_text(report(result))
        os.replace(tmp, folder / "REPORT.md")
        tc.status(
            folder,
            "complete",
            rows=40,
            controls=24,
            analysis_sha256=tc.digest(folder / "analysis.json"),
            report_sha256=tc.digest(folder / "REPORT.md"),
        )
    except BaseException:
        tc.status(folder, "analysis_failed", error=traceback.format_exc()[-1800:])
        raise


if __name__ == "__main__":
    main()
