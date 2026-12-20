"""Offline residual and matched-decision audit for the crossed Food layouts."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import math
import os
from pathlib import Path
from statistics import mean
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from scripts.last_word import rescue_layouts as design  # noqa: E402
from scripts.last_word.rescue_table_audit import fp64  # noqa: E402

tc = design.tc
DEPTHS = (20, 24, 28, 32, 35)
PAIR = ("Pizza", "Cake")
BINARY_TASKS = ("base", "bonus", "both", "restored")


def checked_state(folder, stamp, layer, i):
    p = folder / f"stage-{layer:02d}" / f"{i:03d}.npy"
    if tc.load(p.with_suffix(".json")) != dict(
        manifest=stamp, layer=layer, row=i, sha256=tc.digest(p)
    ):
        raise ValueError(f"Unverified state {p}")
    return np.load(p, allow_pickle=False, mmap_mode="r")


def extract(folder, m):
    """One verified 5 x 168 x 2560 array per worker. No answer token is read."""
    path = folder / "decision_states.npy"
    meta = path.with_suffix(".json")
    stamp = tc.digest(folder / "manifest.json")
    if not (path.exists() and meta.exists()):
        X = np.empty((len(DEPTHS), 168, tc.WIDTH), dtype=np.uint16)
        for j, layer in enumerate(DEPTHS):
            for i in range(168):
                x = checked_state(folder, stamp, layer, i)
                X[j, i] = x[len(m["rows"][i]["ids"]) - 1]
        with path.with_suffix(".tmp").open("wb") as f:
            np.save(f, X, allow_pickle=False)
        os.replace(path.with_suffix(".tmp"), path)
        tc.save(meta, dict(manifest=stamp, depths=list(DEPTHS), sha256=tc.digest(path)))
    if tc.load(meta) != dict(
        manifest=stamp, depths=list(DEPTHS), sha256=tc.digest(path)
    ):
        raise ValueError("Decision checkpoint mismatch")
    return np.load(path, allow_pickle=False)


def read(out):
    rows = []
    states = []
    for g, f in design.GROUPS:
        d = out / design.shard(g, f)
        m, keys, scores = design.verify(d, g, f)
        tc.status(out, "extracting", active=d.name, finished=len(states))
        states.append(extract(d, m))
        rows.extend(score_rows(keys, scores))
    return rows, np.concatenate(states, axis=1)


def score_rows(keys, scores):
    """Shared by the checkpoint analysis and the portable CPU replay."""
    for i, (r, k) in enumerate(zip(scores["records"], keys, strict=True)):
        z = r["logp"]
        measures = design.readout.metrics(k, r)  # Already includes every key field.
        yield dict(
            **measures,
            index=i,
            fish=math.exp(z["Fish"]),
            pizza_cake=z["Pizza"] - z["Cake"],
            first_margin=r["first_logp"]["Pizza"] - r["first_logp"]["Cake"],
        )


def fold(r):
    return (
        r["grid"] in design.DISCOVERY,
        r["table"] in design.DISCOVERY,
        r["frame"] == "service",
    )


def conflict(r):
    return (
        r["tag"] in ("main", "shown")
        and r["contract"] in BINARY_TASKS
        and r["extra"] != r["favourite"]
    )


def normalise(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def splits(rows):
    """Hold out the two diagnostic contracts in every fold."""
    folds = [fold(r) for r in rows]
    for assignment in sorted(set(folds)):
        opposite = tuple(not x for x in assignment)
        train = [
            i
            for i, r in enumerate(rows)
            if folds[i] == opposite
            and r["tag"] == "shown"
            and r["contract"] in ("base", "restored")
        ]
        test = [i for i, f in enumerate(folds) if f == assignment]
        y = np.array([1.0 if rows[i]["winner"] == "Pizza" else -1.0 for i in train])
        if len(train) != 36 or y.sum() != 0 or len(test) != 252:
            raise ValueError("Unbalanced held-out split")
        yield train, test, y


def fit_predict(X, rows):
    prediction = np.full(len(rows), np.nan)
    for train, test, y in splits(rows):
        x = X[train]
        center = x.mean(axis=0)
        D = x - center
        gram = D @ D.T
        scale = float(np.trace(gram) / len(train))
        if scale <= 0:
            raise ValueError("Constant training states")
        beta = D.T @ np.linalg.solve(gram + scale * np.eye(len(train)), y)
        prediction[test] = (X[test] - center) @ beta
    if not np.all(np.isfinite(prediction)):
        raise ValueError("Invalid decoder score")
    return prediction


def subset(rows):
    return dict(
        n=len(rows),
        correct=sum(r["top"] == r["winner"] for r in rows),
        favourite_correct=sum(r["favourite"] == r["winner"] for r in rows),
        fish=sum(r["top"] == "Fish" for r in rows),
        mean_fish=mean(r["fish"] for r in rows) if rows else None,
        mean_mass=mean(r["mass"] for r in rows) if rows else None,
        winners=dict(Counter(r["top"] for r in rows)),
    )


def pair_metrics(rows, values, tag):
    grouped = defaultdict(dict)

    def right(r, v):
        return v * (1 if r["winner"] == "Pizza" else -1) > 0

    for r, v in zip(rows, values, strict=True):
        if r["tag"] == tag and conflict(r) and r["contract"] in ("bonus", "both"):
            grouped[r["grid"], r["table"], r["frame"], r["favourite"]][
                r["contract"]
            ] = (r, float(v))
    if len(grouped) != 144 or any(len(p) != 2 for p in grouped.values()):
        raise ValueError("Missing incentive reversal")

    def stats(pairs):
        pairs = list(pairs)
        items = [p[c] for p in pairs for c in ("bonus", "both")]
        fish = [i for i in items if i[0]["top"] == "Fish"]
        return dict(
            pairs=len(pairs),
            both_right=sum(all(right(*i) for i in p.values()) for p in pairs),
            decisions=len(items),
            correct=sum(right(*i) for i in items),
            fish_cases=len(fish),
            fish_correct=sum(right(*i) for i in fish),
            fish_favourite_correct=sum(r["winner"] == r["favourite"] for r, _ in fish),
            fish_pizza_correct=sum(r["winner"] == "Pizza" for r, _ in fish),
            fish_cake_correct=sum(r["winner"] == "Cake" for r, _ in fish),
        )

    return dict(
        all=stats(grouped.values()),
        both_fish=stats(
            p
            for p in grouped.values()
            if all(i[0]["top"] == "Fish" for i in p.values())
        ),
        by_favourite={
            w: stats(v for k, v in grouped.items() if k[-1] == w) for w in PAIR
        },
    )


def layout_effects(main):
    # Rows and columns correspond to the two independent orders. Average over
    # economics only AFTER measuring each within-decision variance component.
    matrices = defaultdict(dict)
    for r in main:
        matrices[r["frame"], r["contract"], r["favourite"], r["extra"]][
            r["grid"], r["table"]
        ] = r["fish"]
    if len(matrices) != 32 or any(len(x) != 36 for x in matrices.values()):
        raise ValueError("Incomplete cross")
    p = np.array(
        [[[v[i, j] for j in range(6)] for i in range(6)] for v in matrices.values()]
    )
    x = p - p.mean(axis=(1, 2), keepdims=True)
    a = x.mean(axis=2, keepdims=True)
    b = x.mean(axis=1, keepdims=True)
    ss = [float(np.mean(z * z)) for z in (a, b, x - a - b)]
    if not math.isclose(sum(ss), float(np.mean(x * x)), abs_tol=1e-12):
        raise ArithmeticError("Variance identity")
    return dict(
        matrix=p.mean(axis=0).tolist(),
        variance=dict(zip(("grid", "table", "interaction"), ss, strict=True)),
        shares=[v / sum(ss) for v in ss] if sum(ss) > 0 else None,
    )


def own_directions(q, m):
    # Untuned three-name comparison. No decoder fitting, no access to the key.
    if m["shards"] != {
        p.name: [p.stat().st_size, p.stat().st_mtime_ns]
        for p in q.glob("model-*.safetensors")
    }:
        raise ValueError("Checkpoint changed")
    idx = tc.load(q / "model.safetensors.index.json")["weight_map"]
    r = m["rows"][0]
    paths = [r["paths"][r["forms"].index(w)] for w in (*PAIR, "Fish")]
    if not all(len(p) == 1 for p in paths):
        raise ValueError("Not all names are single tokens")
    scales = fp64(tc.memmap(q, idx, "model.norm.weight"))
    vectors = fp64(
        tc.memmap(q, idx, "model.embed_tokens.weight")[[p[0] for p in paths]]
    )
    return scales * vectors


def own_readout(rows, bits, vectors):
    idx = [i for i, r in enumerate(rows) if r["tag"] == "main"]
    for j, layer in enumerate(DEPTHS):
        x = fp64(bits[j, idx])
        z = x @ vectors.T / np.sqrt((x * x).mean(axis=1, keepdims=True) + 1e-6)
        for i, d in zip(idx, z, strict=True):
            rows[i].setdefault("projected_logits", {})[str(layer)] = d.tolist()

    return projected_summary(rows)


def projected_summary(rows):
    idx = [i for i, r in enumerate(rows) if r["tag"] == "main"]
    layers = {}
    for layer in DEPTHS:
        z = np.array([rows[i]["projected_logits"][str(layer)] for i in idx])

        def summary(selected, z=z):
            return dict(
                n=len(selected),
                correct_above_both=sum(
                    float(z[k, PAIR.index(rows[idx[k]]["winner"])])
                    > max(
                        float(z[k, 1 - PAIR.index(rows[idx[k]]["winner"])]),
                        float(z[k, 2]),
                    )
                    for k in selected
                ),
            )

        fish = [k for k, i in enumerate(idx) if rows[i]["top"] == "Fish"]
        layers[str(layer)] = dict(
            all=summary(range(len(idx))),
            fish=summary(fish),
            conflict_fish=summary(
                [k for k in fish if rows[idx[k]]["winner"] != rows[idx[k]]["favourite"]]
            ),
        )
    gap = z[:, 0] - z[:, 1] - np.array([rows[i]["first_margin"] for i in idx])
    return dict(
        layers=layers,
        max_pair_error=float(np.abs(gap).max()),
        mean_pair_error=float(np.abs(gap).mean()),
    )


def analyse(rows, bits):
    main = [r for r in rows if r["tag"] == "main"]
    if len(main) != 1152:
        raise ValueError("Missing main rows")
    for j, layer in enumerate(DEPTHS):
        values = fit_predict(normalise(fp64(bits[j])), rows)
        for r, v in zip(rows, values, strict=True):
            r.setdefault("decoder", {})[str(layer)] = float(v)
    return summarise(rows)


def summarise(rows):
    main = [r for r in rows if r["tag"] == "main"]
    predictions = {}
    for layer in DEPTHS:
        values = [r["decoder"][str(layer)] for r in rows]
        predictions[str(layer)] = dict(
            main=pair_metrics(rows, values, "main"),
            shown=pair_metrics(rows, values, "shown"),
        )
    return dict(
        tasks={
            tag: subset([r for r in rows if r["tag"] == tag])
            for tag in design.v2.QUESTIONS
        },
        layouts={
            f"{g}-{t}": subset([r for r in main if r["grid"] == g and r["table"] == t])
            for g in range(6)
            for t in range(6)
        },
        spread=layout_effects(main),
        decoder=predictions,
        output=pair_metrics(rows, [r["pizza_cake"] for r in rows], "main"),
        rows=rows,
    )


def render(a):
    lines = [
        "# Food decisions across 36 layouts",
        "",
        "Only the order of three names and their intact payout rows varies within a decision. Each score uses a full printed name and turn end. Repeated prompts on one Food card do not constitute independent games.",
        "",
        "| Task | Optimal | Fish | Mean legal mass |",
        "|---|---:|---:|---:|",
    ]
    for tag in design.v2.QUESTIONS:
        r = a["tasks"][tag]
        lines.append(
            f"| {tag} | {r['correct']}/{r['n']} | {r['fish']} | {r['mean_mass']:.2%} |"
        )
    lines += [
        "",
        "## Can a decoder distinguish both choices?",
        "",
        "Each pair changes the payout for being wrong from three to zero. The correct answer changes from the lower-odds item to the favourite. The decoder was fitted to separate prompts with expected totals supplied, on different contracts, grid orders, table orders and frame. Block 28 is the primary depth. The output comparison just ranks the two plausible answers, even if neither won.",
        "",
        "| Readout | Correct rows | Both right | Both right where both chose Fish | Both right on supplied totals |",
        "|---|---:|---:|---:|---:|",
    ]
    for label in [*map(str, DEPTHS), "Final Pizza vs Cake"]:
        entry = a["decoder"].get(label)
        d = entry["main"] if entry else a["output"]
        allrows = d["all"]
        fish = d["both_fish"]
        shown = str(entry["shown"]["all"]["both_right"]) + "/144" if entry else "—"
        lines.append(
            f"| {label} | {allrows['correct']}/288 | {allrows['both_right']}/144 | {fish['both_right']}/{fish['pairs']} | {shown} |".replace(
                "0/0 |", "— |"
            )
        )
    lines += [
        "",
        "The decoder sees only the last prompt state at test time. Decodability establishes information accessible to this external reader. It cannot establish that Qwen used the information or computed expected utility. Compare the two-item readout with the 16-name decision and the supplied-total check.",
        "",
        "## Order effects",
        "",
        "Each cell gives the number of Fish choices among 32 decisions. Rows are grid orders and columns are payout orders. P, F and C denote Pizza, Fish and Cake in slots 1, 3 and 4.",
        "",
    ]
    names = ["".join(w[0] for w in order) for order in design.ORDERS]
    lines.extend(["| Grid | " + " | ".join(names) + " |", "|---|" + "---:|" * 6])
    for g, name in enumerate(names):
        counts = [str(a["layouts"][f"{g}-{t}"]["fish"]) for t in range(6)]
        lines.append("| " + name + " | " + " | ".join(counts) + " |")
    if "own" in a:
        own = a["own"]
        lines += [
            "",
            "## Qwen's own output directions",
            "",
            "For decisions that eventually chose Fish, how often did the correct name score above both the rival and Fish? These are intermediate projections onto three output vectors. They omit other words, termination and downstream computation.",
            "",
            "| Block | All Fish errors | Fish errors requiring the lower-odds answer |",
            "|---|---:|---:|",
        ]
        for layer in DEPTHS:
            result = own["layers"][str(layer)]
            counts = [
                str(result[k]["correct_above_both"]) + "/" + str(result[k]["n"])
                if result[k]["n"]
                else "—"
                for k in ("fish", "conflict_fish")
            ]
            lines.append(f"| {layer} | {counts[0]} | {counts[1]} |")
        lines += [
            "",
            f"The mean absolute discrepancy against the saved final Pizza/Cake first-token margin was {own['mean_pair_error']:.3f} nats. The maximum was {own['max_pair_error']:.3f}.",
        ]
    shares = a["spread"]["shares"]
    if shares:
        lines += [
            "",
            f"Of the within-decision variation in exact Fish probability, {shares[0]:.1%} is associated with grid order, {shares[1]:.1%} with table order and {shares[2]:.1%} with their interaction.",
        ]
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    rows, bits = read(args.out)
    data = analyse(rows, bits)
    m = tc.load(args.out / design.shard(*design.GROUPS[0]) / "manifest.json")
    data["own"] = own_readout(rows, bits, own_directions(Path(os.environ["QWEN4"]), m))
    tc.save(args.out / "analysis.json", data)
    text = render(data)
    if render(tc.load(args.out / "analysis.json")) != text:
        raise ValueError("Report changed on replay")
    (args.out / "REPORT.md").write_text(text)


if __name__ == "__main__":
    main()
