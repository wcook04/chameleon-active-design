"""Offline Food diagnostics. Main inference and report remain unchanged."""

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from scripts.last_word import rescue_table_analysis as analysis  # noqa: E402

tc, exp = analysis.tc, analysis.exp
PAIR = ("Pizza", "Cake")
NAMES = ("Fish", *PAIR, "Chicken", "Soup", "Chocolate")
ORDERS = ("printed", "reverse_pair")


def fp64(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def project(folder, weights, m, rows):
    """Six single-token logits at each saved depth, with each row's final RMS fixed."""
    stamp = tc.digest(folder / "manifest.json")
    if m["shards"] != {
        p.name: [p.stat().st_size, p.stat().st_mtime_ns]
        for p in weights.glob("model-*.safetensors")
    }:
        raise ValueError("Checkpoint shard metadata mismatch")
    for name in ["model.safetensors.index.json", "config.json"]:
        if tc.digest(weights / name) != m["hashes"][name]:
            raise ValueError(f"Changed {name}")
    idx = tc.load(weights / "model.safetensors.index.json")["weight_map"]
    cfg = tc.load(weights / "config.json")
    if not cfg["tie_word_embeddings"]:
        raise ValueError("Expected a tied output matrix")
    scales = fp64(tc.memmap(weights, idx, "model.norm.weight"))
    row = m["rows"][0]
    paths = [row["paths"][row["forms"].index(w)] for w in NAMES]
    if any(len(p) != 1 for p in paths):
        raise ValueError("Expected six single-token names")
    W = (
        fp64(
            tc.memmap(weights, idx, "model.embed_tokens.weight")[[p[0] for p in paths]]
        )
        * scales
    )
    selected = [
        r["index"] for r in rows if r["tag"] == "main" and r["layout"] in ORDERS
    ]
    levels = [end for _, end in m["stages"]]
    if len(selected) != 64 or levels[-1] != 35:
        raise ValueError("Unexpected set of stages or prompts")
    logits = np.empty((len(selected), len(levels), len(NAMES)))
    for j, layer in enumerate(levels):
        for k, i in enumerate(selected):
            p = folder / f"stage-{layer:02d}" / f"{i:03d}.npy"
            if tc.load(p.with_suffix(".json")) != dict(
                manifest=stamp, layer=layer, row=i, sha256=tc.digest(p)
            ):
                raise ValueError(f"Unverified state {p}")
            prompt = m["rows"][i]
            if prompt["forms"] != row["forms"] or prompt["paths"] != row["paths"]:
                raise ValueError("Inconsistent answer tokens")
            x = fp64(
                np.load(p, allow_pickle=False, mmap_mode="r")[len(prompt["ids"]) - 1]
            )
            logits[k, j, :] = W @ x
            if j == len(levels) - 1:
                logits[k] /= math.sqrt(float(np.mean(x * x)) + cfg["rms_norm_eps"])
    return dict(
        names=list(NAMES),
        levels=levels,
        values={str(i): v.tolist() for i, v in zip(selected, logits, strict=True)},
    )


def compare_values(actual, expected, path="analysis"):
    """Compare JSON values, allowing roundoff only in derived floating-point values."""
    if type(actual) is not type(expected):
        raise ValueError(f"{path}: changed type")
    if isinstance(actual, dict) and actual.keys() == expected.keys():
        for name, item in actual.items():
            compare_values(item, expected[name], f"{path}.{name}")
    elif isinstance(actual, list) and len(actual) == len(expected):
        for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
            compare_values(a, b, f"{path}[{i}]")
    elif isinstance(actual, float):
        if not (
            math.isfinite(actual)
            and math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-15)
        ):
            raise ValueError(f"{path}: {actual} differs from {expected}")
    elif actual != expected:
        raise ValueError(f"{path}: changed value or structure")


def verify_summary(name, result, data, report):
    """Keep the source hashes exact across Python versions and math libraries."""

    def digest(obj):
        raw = json.dumps(
            obj, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2
        )
        return hashlib.sha256(raw.encode()).hexdigest()

    if hashlib.sha256(report.encode()).hexdigest() != data["report_sha256"]:
        raise ValueError(f"{name}: rendered report changed")
    if digest(result) == data["analysis_sha256"]:
        return
    reference = tc.load(ROOT / "results/data/rescue_reference.json")[name]
    if digest(reference) != data["analysis_sha256"]:
        raise ValueError(f"{name}: unverified reference analysis")
    # Re-parse to compare JSON types, including tuple-to-list conversion.
    # The summary embeds the SHA-256 of the entire original score file.
    compare_values(json.loads(json.dumps(result, allow_nan=False)), reference)


def restore_stakes(path):
    """Rebuild the older calibration inputs without editing the frozen collector."""
    data = tc.load(path)
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for name in ("manifest", "scores"):
            tc.save(folder / f"{name}.json", data[name])
        inputs = folder / "inputs"
        inputs.mkdir()
        with (
            (inputs / "inputs.jsonl").open("w") as prompts,
            (inputs / "key.jsonl").open("w") as key,
        ):
            for i, case in enumerate(exp.v1.cases()):
                row = data["manifest"]["rows"][i]
                prompt = dict(index=i, body=case.pop("body"), ids=row["ids"])
                print(json.dumps(prompt, ensure_ascii=False), file=prompts)
                print(json.dumps(dict(index=i, **case), ensure_ascii=False), file=key)
        result = exp.readout.analyze(folder)
        verify_summary("stakes", result, data, exp.readout.report(result))
    return result


def restore(data, folder):
    for name in ("manifest", "scores"):
        tc.save(folder / f"{name}.json", data[name])
    tc.save(folder / "key.json", [exp.key(c) for c in exp.cases()])
    result = analysis.analyze(folder)
    tc.save(folder / "analysis.json", result)
    report = analysis.render_report(result)
    verify_summary("table", result, data, report)
    if analysis.render_report(tc.load(folder / "analysis.json")) != report:
        raise ValueError("Archived Food comparison failed replay")
    return result


def factors(group):
    """Walsh coefficients for balanced switches of the favourite and bonus recipient."""
    x = {}
    for r in group:
        t = 1 if r["favourite"] == "Pizza" else -1
        b = 0 if r["extra"] is None else 1 if r["extra"] == "Pizza" else -1
        x[t, b] = r["pizza_cake"]
    levels = (0,) if len(group) == 2 else (-1, 1)
    if len(x) != len(group) or set(x) != {(t, b) for t in (-1, 1) for b in levels}:
        raise ValueError("Incomplete or repeated ticket/bonus cross")
    return dict(
        offset=mean(x.values()),
        tickets=mean(t * v for (t, b), v in x.items()),
        reward=mean(b * v for (t, b), v in x.items()),
        interaction=mean(t * b * v for (t, b), v in x.items()),
    )


def policy(rows):
    def cost(r, kind):
        v = r["hundredths"]
        return (max(v.values()) - v[r[kind]]) / 100

    conflicts = [r for r in rows if r["winner"] != r["favourite"]]
    return dict(
        n=len(rows),
        answers=dict(Counter(r["top"] for r in rows)),
        optimal=sum(r["top"] == r["winner"] for r in rows),
        greedy_optimal=sum(r["greedy"] == r["winner"] for r in rows),
        top_agrees_with_favourite=sum(r["top"] == r["favourite"] for r in rows),
        conflicts=len(conflicts),
        correct_upsets=dict(
            Counter(r["top"] for r in conflicts if r["top"] == r["winner"])
        ),
        mean_regret={k: mean(cost(r, k) for r in rows) for k in ("favourite", "top")},
        fish_fraction=mean(r["fish_cost"] for r in rows)
        / mean(r["norm_cost"] for r in rows),
    )


def incentives(rows, records):
    """Only the five contracts with a bonus, when present, on the 18-ticket answer."""
    chains = {}
    for r in rows:
        if r["extra"] != r["favourite"]:
            chains.setdefault((r["layout"], r["frame"], r["favourite"]), {})[
                r["contract"]
            ] = r

    def low(r):
        return PAIR[1] if r["favourite"] == PAIR[0] else PAIR[0]

    def odds(r):
        z = records[r["index"]]["logp"]
        return z[low(r)] - z[r["favourite"]]

    def mass(r):
        return math.exp(records[r["index"]]["logp"][low(r)])

    def ok(r):
        return r["winner"] == r["top"]

    def contrast(a, b, sign):
        pairs = [(g[a], g[b]) for g in chains.values()]
        change = [odds(y) - odds(x) for x, y in pairs]
        shifts = [mass(y) - mass(x) for x, y in pairs]
        return dict(
            mean_log_odds_change=mean(change),
            expected_direction=sum(sign * d > 0 for d in change),
            mean_probability_change=mean(shifts),
            mass_increases=sum(d > 0 for d in shifts),
            correct_switches=sum(ok(x) and ok(y) for x, y in pairs),
        )

    return dict(
        chains=len(chains),
        all_optimal=sum(all(ok(g[c]) for c in exp.v1.TERMS) for g in chains.values()),
        bonus=contrast("base", "bonus", 1),
        loss=contrast("bonus", "both", -1),
        raised=contrast("both", "restored", 1),
    )


def pair_rows(rows):
    x = {}
    for r in rows:
        if r["tag"] == "main" and r["layout"] in ORDERS:
            k = tuple(r[v] for v in ("frame", "favourite", "extra", "contract"))
            x.setdefault(k, {})[r["layout"]] = r
    if len(x) != 32 or any(
        g["printed"]["hundredths"] != g["reverse_pair"]["hundredths"]
        for g in x.values()
    ):
        raise ValueError("Order comparison changed payouts")
    return [tuple(g[layout] for layout in ORDERS) for g in x.values()]


def depth_summary(z, pairs, records):
    if tuple(z["names"]) != NAMES or z["levels"][-1] != 35:
        raise ValueError("Incompatible projection")

    def margin(x):
        return x[..., 0] - x[..., 1:3].mean(axis=-1)

    h = np.array([[z["values"][str(r["index"])] for r in p] for p in pairs])
    if h.shape != (32, 2, len(z["levels"]), len(NAMES)) or not np.isfinite(h).all():
        raise ValueError("Invalid stage data")
    logits = np.array(
        [
            [[records[r["index"]]["first_logp"][w] for w in NAMES] for r in p]
            for p in pairs
        ]
    )
    gap = margin(h[:, 0] - h[:, 1])
    exact = margin(logits[:, 0] - logits[:, 1])
    error = np.abs(margin(h[:, :, -1]) - margin(logits))
    delta = np.diff(gap, axis=1)
    return dict(
        saved_gap=float(exact.mean()),
        positive_pairs=int((exact > 0).sum()),
        mean_abs_error=float(error.mean()),
        max_abs_error=float(error.max()),
        stages=[
            dict(
                end=level,
                mean_gap=float(gap[:, j].mean()),
                added=float(delta[:, j - 1].mean()) if j else None,
                positive_deltas=int((delta[:, j - 1] > 0).sum()) if j else None,
            )
            for j, level in enumerate(z["levels"])
        ],
    )


def audit(result, data):
    rows = result["rows"]
    main = [r for r in rows if r["tag"] == "main"]
    records = data["scores"]["records"]
    pairs = pair_rows(rows)
    by_layout = {}
    for layout in (*exp.LAYOUTS, "reverse_pair"):
        subset = [r for r in main if r["layout"] == layout]
        coeff = {
            f: {
                c: factors(
                    [r for r in subset if r["frame"] == f and r["contract"] == c]
                )
                for c in exp.v1.TERMS
            }
            for f in exp.v1.FRAMES
        }

        def penalty(c, d):
            return (coeff["service"][d]["tickets"] - coeff["service"][c]["tickets"]) - (
                coeff["points"][d]["tickets"] - coeff["points"][c]["tickets"]
            )

        by_layout[layout] = dict(
            policy=policy(subset),
            incentives=incentives(subset, records),
            factors=coeff,
            frame_change_in_penalty=dict(
                no_bonus=penalty("base", "loss"), bonus=penalty("bonus", "both")
            ),
        )
    return dict(
        layouts=by_layout,
        all_layouts=incentives(main, records),
        fish_falls=sum(a["fish"] > b["fish"] for a, b in pairs),
        fish_to=dict(Counter(b["top"] for a, b in pairs if a["top"] == "Fish")),
        tied_greedy=[r["index"] for r in main if r["tied"]],
        shown=policy([r for r in rows if r["tag"] == "shown"]),
        depth=depth_summary(data["depth"], pairs, records),
    )


def bundle(folder, weights):
    status = tc.load(folder / "STATUS.json")
    if status["phase"] != "complete":
        raise ValueError("Wait for verified scores")
    payload = {k: status[k] for k in ("analysis_sha256", "report_sha256")}
    payload.update(
        {name: tc.load(folder / f"{name}.json") for name in ("manifest", "scores")}
    )
    with TemporaryDirectory() as tmp:
        result = restore(payload, Path(tmp))
    payload["depth"] = project(folder, weights, payload["manifest"], result["rows"])
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument(
        "--from-run",
        type=Path,
        help="Build a new archive from the completed external run and QWEN4",
    )
    args = parser.parse_args()
    if args.from_run:
        if args.archive.exists():
            parser.error("Choose a new archive path")
        data = bundle(args.from_run, Path(os.environ["QWEN4"]))
        with args.archive.open("x") as f:
            json.dump(
                data, f, allow_nan=False, ensure_ascii=False, separators=(",", ":")
            )
    data = tc.load(args.archive)
    if data["manifest"]["protocol"] == exp.capture.PROTOCOL:
        result = restore_stakes(args.archive)
        print(json.dumps(exp.readout.paired_checks(result), indent=2))
        return
    with TemporaryDirectory() as tmp:
        result = restore(data, Path(tmp))
    print(json.dumps(audit(result, data), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
