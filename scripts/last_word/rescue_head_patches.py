"""Final-position head interventions on a disjoint set of Food grid permutations."""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager
import math
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from scripts.last_word import rescue_layout_analysis as la  # noqa: E402

design, tc = la.design, la.tc
LAYERS = tuple(range(29, 36))
HEADS = tuple((layer, h) for layer in LAYERS for h in range(32))
TARGETS = ("Pizza", "Cake", "Fish")
COUNT = 3
SEED = 41193


def diagnostic(k):
    return (
        k["tag"] == "main"
        and k["contract"] in ("bonus", "both")
        and k["extra"] != k["favourite"]
    )


def donor_index(i):
    """Exchange Pizza and Cake rows with the grid, all numbers and question fixed."""
    table, j = divmod(i, 28)
    swap = {"Fish": "Fish", "Cake": "Pizza", "Pizza": "Cake"}
    return 28 * design.ORDERS.index(tuple(swap[w] for w in design.ORDERS[table])) + j


@contextmanager
def intercept(block, callback):
    attention = block.self_attn
    project = attention.o_proj
    attention.o_proj = lambda z: project(callback(z))
    try:
        yield
    finally:
        attention.o_proj = project


def load(q, m, full):
    import mlx.core as mx
    from mlx_lm.models.qwen3 import ModelArgs

    if not mx.metal.is_available():
        raise RuntimeError("Unavailable MLX device")
    mx.set_cache_limit(96 * 1024**2)
    mx.set_memory_limit(3 * 1024**3)
    if m["shards"] != {
        p.name: [p.stat().st_size, p.stat().st_mtime_ns]
        for p in q.glob("model-*.safetensors")
    }:
        raise ValueError("Weight shards changed")
    for name in ("config.json", "model.safetensors.index.json"):
        if m["hashes"][name] != tc.digest(q / name):
            raise ValueError("Model definition changed")
    cfg = tc.load(q / "config.json")
    idx = tc.load(q / "model.safetensors.index.json")["weight_map"]
    if (
        cfg["num_attention_heads"],
        cfg["head_dim"],
        cfg["num_hidden_layers"],
        cfg["tie_word_embeddings"],
    ) != (32, 128, 36, True):
        raise ValueError("Unexpected Qwen architecture")
    blocks = design.capture.load_blocks(q, idx, ModelArgs.from_dict(cfg), 29, 35)
    norm = mx.array(np.asarray(tc.memmap(q, idx, "model.norm.weight"))).view(
        mx.bfloat16
    )
    weight = tc.memmap(q, idx, "model.embed_tokens.weight")
    if not full:
        row = m["rows"][0]
        paths = [row["paths"][row["forms"].index(w)] for w in TARGETS]
        if not all(len(p) == 1 for p in paths):
            raise ValueError("Expected one token per target")
        weight = weight[[p[0] for p in paths]]
    weight = mx.array(np.asarray(weight)).view(mx.bfloat16)
    mx.eval(norm, weight)

    def project(x):
        return mx.fast.rms_norm(x, norm, cfg["rms_norm_eps"]) @ weight.T

    return blocks, project


def screen(raw, row, blocks, project):
    """Batch the final token only. Every copy sees its own clean prefix.
    Each group starts at the same boundary, independently of earlier deletions.
    """
    import mlx.core as mx
    from mlx_lm.models.cache import ConcatenateKVCache
    from mlx_lm.models.qwen3 import create_attention_mask

    n = len(row["ids"])
    x = mx.array(np.asarray(raw[:n])).view(mx.bfloat16)
    prefix = x[None, :-1]
    # A control accompanies the 32 single-head deletions at each origin.
    origins = []
    width = blocks[0].self_attn.n_heads
    keep = mx.array(
        np.vstack([np.ones(width, dtype=bool), ~np.eye(width, dtype=bool)])
    )[:, None, :, None]

    def delete(z):
        return mx.where(
            keep,
            z.reshape(width + 1, 1, width, -1),
            mx.zeros_like(z.reshape(width + 1, 1, width, -1)),
        ).reshape(z.shape)

    clean = x[None, -1:]
    for block in blocks:
        kv = ConcatenateKVCache()
        prefix = block(prefix, mask=create_attention_mask(prefix, None), cache=kv)
        mx.eval(prefix, *kv.state)
        origins.append(mx.broadcast_to(clean, (width + 1, 1, x.shape[-1])))
        for j, h in enumerate(origins):
            branch = ConcatenateKVCache()
            branch.state = tuple(
                mx.broadcast_to(v, (width + 1, *v.shape[1:])) for v in kv.state
            )
            with intercept(block, delete if j == len(origins) - 1 else lambda z: z):
                origins[j] = block(h, mask=None, cache=branch)
            mx.eval(origins[j])
            del branch
        clean = origins[0][:1]
    z = np.array(project(mx.concatenate(origins, axis=0)[:, 0]).astype(mx.float32))
    z = z.reshape(len(blocks), width + 1, -1)
    if not np.isfinite(z).all() or not np.array_equal(
        z[:, 0], np.broadcast_to(z[0, 0], z[:, 0].shape)
    ):
        raise ValueError("Untouched copies diverged")
    return np.vstack([z[0, 0], z[:, 1:].reshape(-1, z.shape[-1])]).astype(float)


def patch(raw, row, blocks, project, heads=(), source=None, record=False):
    """Replay the original 16-name and space-variant suffixes. One masked position only."""
    import mlx.core as mx
    from contextlib import ExitStack

    n = len(row["ids"])
    traces = {}

    def edit(z, layer):
        if z.shape[:2] != (1, n):
            return z
        if record:
            traces[layer] = z[0, -1]
        which = [h for origin, h in heads if origin == layer]
        if not which:
            return z
        mask = np.zeros(32, dtype=bool)
        mask[which] = True
        other = mx.zeros_like(z[0, -1]) if source is None else source[layer]
        last = mx.where(
            mx.array(mask)[:, None], other.reshape(32, -1), z[0, -1].reshape(32, -1)
        )
        return mx.concatenate([z[:, :-1], last.reshape(1, 1, -1)], axis=1)

    with ExitStack() as stack:
        for layer, block in zip(LAYERS, blocks, strict=True):
            stack.enter_context(
                intercept(block, lambda z, origin=layer: edit(z, origin))
            )
        out = design.capture.forward(raw, row, blocks)
    if record and set(traces) != set(LAYERS):
        raise ValueError("Missing head activations")
    if project is None:
        return out, traces
    h = {(): out[n - 1]}
    branches = out[n:].reshape(len(row["paths"]), -1, tc.WIDTH)
    for tail, path in zip(branches, row["paths"], strict=True):
        for k in range(len(path)):
            h.setdefault(tuple(path[: k + 1]), tail[k])
    x = mx.array(np.stack(list(h.values()))).view(mx.bfloat16)
    z = np.array(project(x).astype(mx.float32))
    r = design.readout.score(dict(zip(h, z, strict=True)), row["forms"], row["paths"])
    return r, traces


def margin(logits, target):
    i = TARGETS.index(target)
    return logits[..., i] - np.logaddexp(logits[..., 1 - i], logits[..., 2])


def shortlist(records):
    # Independent of validation activations, answers and labels.
    if len(records) != 144 or any(r["grid"] not in design.DISCOVERY for r in records):
        raise ValueError("Incomplete discovery split")
    effects = np.array([r["effects"] for r in records])
    if effects.shape != (144, len(HEADS)) or not np.isfinite(effects).all():
        raise ValueError("Unexpected scan matrix")
    avg = effects.mean(axis=0)
    order = sorted(range(len(HEADS)), key=lambda i: (-avg[i], i))
    selected = [HEADS[i] for i in order[:COUNT]]
    rng = np.random.default_rng(SEED)
    controls = []
    for layer, _ in selected:
        choices = [h for h in range(32) if (layer, h) not in selected + controls]
        controls.append((layer, int(rng.choice(choices))))
    return dict(
        selected=[list(x) for x in selected],
        controls=[list(x) for x in controls],
        rank=[
            dict(
                head=list(HEADS[i]),
                mean=float(avg[i]),
                positive=int(sum(effects[:, i] > 0)),
            )
            for i in order
        ],
        max_clean_margin_gap=max(r["gap"] for r in records),
        seed=SEED,
    )


def comparison(r, k):
    metrics = design.readout.metrics(k, r)
    z = r["logp"]
    return dict(
        top=metrics["top"],
        greedy=metrics["greedy"],
        tied=metrics["tied"],
        mass=metrics["mass"],
        fish=math.exp(z["Fish"]),
        p_correct=math.exp(z[k["winner"]]),
        margin=float(margin(np.array([z[w] for w in TARGETS]), k["winner"])),
        logp=z,
    )


def validate(
    raw, row, donor, donor_row, blocks, project, selection, key, baseline, sham
):
    picked, controls = selection["selected"], selection["controls"]
    clean, traces = patch(raw, row, blocks, project, record=True)
    gap = max(abs(v - baseline["logp"][w]) for w, v in clean["logp"].items())
    if gap > 1e-4 or comparison(clean, key)["top"] != comparison(baseline, key)["top"]:
        raise ValueError(f"Original and replay diverged {gap}")
    if sham:
        self_copy, _ = patch(raw, row, blocks, project, picked, traces)
        if self_copy != clean:
            raise ValueError("Self replacement changed a logit")
    _, source = patch(donor, donor_row, blocks, None, record=True)
    arms = {"clean": comparison(clean, key)}
    for kind, group in [("target", picked), ("control", controls)]:
        for j, head in enumerate(group):
            r, _ = patch(raw, row, blocks, project, [head])
            arms[f"{kind}_{j + 1}"] = comparison(r, key)
        for i, j in ((0, 1), (0, 2), (1, 2)):
            r, _ = patch(raw, row, blocks, project, [group[i], group[j]])
            arms[f"{kind}_{i + 1}{j + 1}"] = comparison(r, key)
        for suffix, src in [("joint", None), ("transfer", source)]:
            r, _ = patch(raw, row, blocks, project, group, src)
            arms[f"{kind}_{suffix}"] = comparison(r, key)
    return dict(arms=arms, gap=gap, sham=sham)


def worker(out, number):
    grid, frame = design.GROUPS[number]
    folder = out / design.shard(grid, frame)
    m, keys, scores = design.verify(folder, grid, frame)
    stamp = tc.digest(folder / "manifest.json")
    validation = grid in design.VALIDATION
    stage = "validation" if validation else "discovery"
    dest = folder / stage
    dest.mkdir(exist_ok=True)
    if validation:
        selection = tc.load(out / "selection.json")
        selected_hash = tc.digest(out / "selection.json")
    else:
        selected_hash = None
    inputs = dict(
        manifest=stamp,
        scores=tc.digest(folder / "scores.json"),
        selection=selected_hash,
        code=tc.digest(Path(__file__)),
    )
    wanted = [
        i
        for i, k in enumerate(keys)
        if diagnostic(k) or (validation and k["tag"] in ("tickets", "hit"))
    ]
    q = Path(os.environ["QWEN4"])
    model = None
    for j, i in enumerate(wanted):
        tc.guard(out)
        path = dest / f"{i:03d}.json"
        if path.exists():
            if tc.load(path)["inputs"] != inputs:
                raise ValueError("Intervention inputs changed")
            continue
        if model is None:
            model = load(q, m, validation)
        k = keys[i]
        row = m["rows"][i]
        raw = la.checked_state(folder, stamp, 28, i)
        base = scores["records"][i]
        if validation:
            d = donor_index(i)
            donor = la.checked_state(folder, stamp, 28, d)
            result = validate(
                raw, row, donor, m["rows"][d], *model, selection, k, base, j % 12 == 0
            )
            result["donor"] = d
        else:
            z = screen(raw, row, *model)
            margins = margin(z, k["winner"])
            original = [base["first_logp"][w] for w in TARGETS]
            gap = abs(float(margins[0] - margin(np.array(original), k["winner"])))
            result = dict(
                effects=(margins[1:] - margins[0]).tolist(), gap=gap, logits=z.tolist()
            )
        tc.save(
            path, dict(**result, inputs=inputs, grid=grid, frame=frame, index=i, key=k)
        )
        if j % 4 == 0 or j + 1 == len(wanted):
            tc.status(out, stage, active=folder.name, done=j + 1, total=len(wanted))


def read_stage(out, stage):
    rows = []
    for g, f in design.GROUPS:
        validation = g in design.VALIDATION
        if validation != (stage == "validation"):
            continue
        folder = out / design.shard(g, f)
        expected = dict(
            manifest=tc.digest(folder / "manifest.json"),
            scores=tc.digest(folder / "scores.json"),
            selection=tc.digest(out / "selection.json") if validation else None,
            code=tc.digest(Path(__file__)),
        )
        for i, k in enumerate(design.labels(g, f)):
            if diagnostic(k) or (validation and k["tag"] in ("tickets", "hit")):
                obj = tc.load(folder / stage / f"{i:03d}.json")
                if obj["key"] != k or obj["inputs"] != expected:
                    raise ValueError("Wrong intervention record")
                rows.append(obj)
    return rows


def summarise(records):
    if len(records) != 288:
        raise ValueError("Incomplete validation split")

    def stats(group):
        result = {}
        for arm in group[0]["arms"]:
            pairs = [
                (r["arms"]["clean"], r["arms"][arm], r["key"]["winner"]) for r in group
            ]
            result[arm] = dict(
                n=len(group),
                correct=sum(b["top"] == w for a, b, w in pairs),
                fish=sum(b["top"] == "Fish" for a, b, w in pairs),
                fish_repaired=sum(
                    a["top"] == "Fish" and b["top"] == w for a, b, w in pairs
                ),
                fish_redirected=sum(
                    a["top"] == "Fish" and b["top"] not in ("Fish", w)
                    for a, b, w in pairs
                ),
                damaged=sum(a["top"] == w and b["top"] != w for a, b, w in pairs),
                delta_margin=mean(b["margin"] - a["margin"] for a, b, w in pairs),
                delta_correct=mean(
                    b["p_correct"] - a["p_correct"] for a, b, w in pairs
                ),
                delta_mass=mean(b["mass"] - a["mass"] for a, b, w in pairs),
            )
        return result

    main = [r for r in records if diagnostic(r["key"])]
    if len(main) != 144:
        raise ValueError("Unexpected validation decisions")
    groups = defaultdict(list)
    for r in main:
        k = r["key"]
        groups[k["grid"], k["table"], k["frame"], k["favourite"]].append(r)
    if len(groups) != 72 or any(len(g) != 2 for g in groups.values()):
        raise ValueError("Unpaired validation outcomes")
    tasks = {
        tag: stats([r for r in records if r["key"]["tag"] == tag])
        for tag in ("main", "tickets", "hit")
    }
    for arm, d in tasks["main"].items():
        d["both_correct"] = sum(
            all(r["arms"][arm]["top"] == r["key"]["winner"] for r in g)
            for g in groups.values()
        )
    for field in ("grid", "frame", "winner", "contract"):
        for value in sorted(set(r["key"][field] for r in main)):
            tasks[f"{field}_{value}"] = stats(
                [r for r in main if r["key"][field] == value]
            )
    synergy = {
        kind: tasks["main"][f"{kind}_joint"]["delta_margin"]
        - sum(tasks["main"][f"{kind}_{j + 1}"]["delta_margin"] for j in range(COUNT))
        for kind in ("target", "control")
    }
    terms = {}
    for kind, combined in synergy.items():

        def shift(suffix):
            return tasks["main"][f"{kind}_{suffix}"]["delta_margin"]

        pairs = {
            pair: shift(pair) - shift(pair[0]) - shift(pair[1])
            for pair in ("12", "13", "23")
        }
        terms[kind] = dict(pairs=pairs, third_order=combined - sum(pairs.values()))
    return dict(
        terms=terms,
        tasks=tasks,
        interaction=synergy,
        max_replay_error=max(r["gap"] for r in records),
        self_checks=sum(r["sham"] for r in records),
    )


def render(selection, result):
    def names(t):
        return ", ".join(f"L{layer} H{h}" for layer, h in selection[t])

    lines = [
        "# Final prompt head interventions",
        "",
        "On 144 discovery prompts each of 224 individual head outputs was set to zero at the last prompt position. Ranking used the mean change in first-token log odds of the correct name against the sum of Fish and the other plausible name. The screen uses a cached prefix and its own clean control. The largest clean margin deviation against the original full prefill was %.3f nats."
        % selection["max_clean_margin_gap"],
        "",
        f"The three highest ranked heads in order were {names('selected')}. Layer-matched controls in the same order were {names('controls')}. All indices start at zero.",
        "",
        "## Validation on three other grid orders",
        "",
        "The first column names the intervention. Joint means zeroing all three. Transfer replaces their activations from the same decision after exchanging only the Pizza and Cake payout rows. The donor is fixed independently of its answer. The held-out criterion uses all 16 complete names including the native terminator.",
        "",
        "| Arm | Optimal /144 | Both choices right /72 | Fish /144 | Fish to optimal | Fish to other error | Correct lost | Change in correct mass | Tickets /72 | Payout /72 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    t = result["tasks"]
    for arm in [
        "clean",
        *[
            f"{kind}_{i}"
            for kind in ("target", "control")
            for i in (1, 2, 3, 12, 13, 23, "joint", "transfer")
        ],
    ]:
        r = t["main"][arm]
        lines.append(
            f"| {arm} | {r['correct']} | {r['both_correct']} | {r['fish']} | {r['fish_repaired']} | {r['fish_redirected']} | {r['damaged']} | {r['delta_correct']:+.3%} | {t['tickets'][arm]['correct']} | {t['hit'][arm]['correct']} |"
        )
    lines += [
        "",
        f"Joint minus summed individual changes in the three-name log odds were {result['interaction']['target']:+.3f} nats for nominated heads and {result['interaction']['control']:+.3f} for controls. This includes downstream nonlinear effects.",
        "",
        f"After subtracting all three pair interactions, the third-order change was {result['terms']['target']['third_order']:+.3f} nats for nominated heads and {result['terms']['control']['third_order']:+.3f} for controls. Pair 12 denotes simultaneous removal of nominees 1 and 2.",
        "",
        f"The maximum clean replay error was {result['max_replay_error']:.6g} nats. {result['self_checks']} self transfers passed exact replay.",
        "",
        "An improvement on this card may reflect reduced layout sensitivity. Check both answer names, both contracts, each grid, legal mass and reading controls in heads.json. Selection always returns three heads, even under a null effect. The interventions test local contributions at one token. They do not isolate a general circuit for decision making.",
    ]
    return "\n".join(lines) + "\n"


def run(out):
    for stage in ("discovery", "validation"):
        for i, (grid, frame) in enumerate(design.GROUPS):
            if (grid in design.VALIDATION) != (stage == "validation"):
                continue
            tc.status(out, stage, active=design.shard(grid, frame))
            for retry in range(3):
                code = subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        __file__,
                        str(out),
                        "--enable-inference",
                        "--worker",
                        str(i),
                    ]
                ).returncode
                if code != 75 or retry == 2:
                    if code:
                        raise RuntimeError(f"Head worker {i} failed with code {code}")
                    break
        if stage == "discovery":
            chosen = shortlist(read_stage(out, stage))
            p = out / "selection.json"
            if p.exists() and tc.load(p) != chosen:
                raise ValueError("Selection changed")
            tc.save(p, chosen)
    report = summarise(read_stage(out, "validation"))
    tc.save(out / "heads.json", report)
    text = render(chosen, report)
    if text != render(tc.load(out / "selection.json"), tc.load(out / "heads.json")):
        raise ValueError("Head report replay changed")
    (out / "HEADS.md").write_text(text)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--worker", type=int, choices=range(len(design.GROUPS)))
    p.add_argument("--enable-inference", action="store_true")
    args = p.parse_args()
    if not args.enable_inference:
        if args.worker is not None:
            p.error("A worker requires --enable-inference")
        chosen = shortlist(read_stage(args.out, "discovery"))
        report = summarise(read_stage(args.out, "validation"))
        if (
            chosen != tc.load(args.out / "selection.json")
            or report != tc.load(args.out / "heads.json")
            or render(chosen, report) != (args.out / "HEADS.md").read_text()
        ):
            raise ValueError("Head replay mismatch")
        print("Verified head selection, validation and report")
    elif args.worker is None:
        run(args.out)
    else:
        try:
            worker(args.out, args.worker)
        except RuntimeError as e:
            if "Process cap reached" in str(e):
                traceback.print_exc()
                sys.exit(75)
            raise


if __name__ == "__main__":
    main()
