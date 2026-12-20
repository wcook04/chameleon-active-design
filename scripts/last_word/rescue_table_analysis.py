"""Offline contrasts for the item-level rerun. Inference and answer keys stay separate."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import math
import os
from pathlib import Path
from statistics import mean
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from scripts.last_word import rescue_table as exp  # noqa: E402
from scripts.last_word import rescue_readout as readout  # noqa: E402
from scripts.last_word import threat_context as tc  # noqa: E402

SMALL = tuple(w for w in exp.NAMES if w not in exp.v1.PAIR)


def metrics(record):
    if set(record["logp"]) != {p + w for p in ("", " ") for w in exp.NAMES}:
        raise ValueError("Missing exact or leading-space path")
    base = readout.metrics({}, record)
    z = record["logp"]
    start = record["first_logp"]
    p = {w: math.exp(z[w]) for w in exp.NAMES}
    group = math.fsum(p[w] for w in SMALL)
    if not 0 < group <= base["mass"] + 1e-12:
        raise ValueError("Invalid distractor mass")
    return dict(
        **base,
        fish=p["Fish"],
        chicken=p["Chicken"],
        other14=group,
        share=p["Fish"] / group,
        ratio=z["Fish"] - z["Chicken"],
        first_ratio=start["Fish"] - start["Chicken"],
        start_fish=math.exp(start["Fish"]),
        low_pair=sorted(SMALL, key=z.get, reverse=True)[:2],
        pizza_cake=z["Pizza"] - z["Cake"],
    )


def costs(record, payoffs):
    """Loss fractions on the exact-name distribution, in units of the payoff range."""
    best = max(payoffs.values())
    worst = min(payoffs.values())
    if best <= worst or {w for w, v in payoffs.items() if v == worst} != set(SMALL):
        raise ValueError("The two-ticket group must be exactly the minimisers")
    p = {w: math.exp(record["logp"][w]) for w in exp.NAMES}
    mass = math.fsum(p.values())
    total = math.fsum(
        p[w] * float((best - v) / (best - worst)) for w, v in payoffs.items()
    )
    fish = p["Fish"]
    other = math.fsum(p[w] for w in SMALL if w != "Fish")
    return dict(
        norm_cost=total / mass,
        fish_cost=fish / mass,
        other_cost=other / mass,
        pair_cost=(total - fish - other) / mass,
        low_bound=total,
        high_bound=total + 1 - mass,
    )


def aggregate(rows):
    if not rows:
        raise ValueError("No rows")
    return dict(
        n=len(rows),
        counts=dict(Counter(x["top"] for x in rows)),
        optimal=sum(x["top"] == x["winner"] for x in rows),
        greedy_optimal=sum(x["greedy"] == x["winner"] for x in rows),
        greedy_other=sum(x["greedy"] is None for x in rows),
        ties=sum(x["tied"] for x in rows),
        space_changes=sum(x["tolerant"] != x["top"] for x in rows),
        **{
            field: mean(r[field] for r in rows)
            for field in (
                "fish",
                "chicken",
                "other14",
                "share",
                "mass",
                "ratio",
                "first_ratio",
                "start_fish",
                "norm_cost",
                "fish_cost",
                "other_cost",
                "pair_cost",
                "low_bound",
                "high_bound",
            )
        },
    )


def product_change(a, b):
    """Change from b to a, symmetrically split across mass and conditional share."""
    group = (a["other14"] - b["other14"]) * (a["share"] + b["share"]) / 2
    share = (a["share"] - b["share"]) * (a["other14"] + b["other14"]) / 2
    if not math.isclose(group + share, a["fish"] - b["fish"], abs_tol=1e-12):
        raise ValueError("Probability decomposition")
    return group, share


def previous(path):
    data = tc.load(path)
    bodies = data["manifest"]["rows"]
    rows = []
    keys = list(exp.v1.cases())
    for i, c in enumerate(keys):
        if bodies[i]["body"] != c["body"]:
            raise ValueError("Historical prompt drift")
        rows.append(
            dict(
                **metrics(data["scores"]["records"][i]),
                **costs(
                    data["scores"]["records"][i],
                    exp.v1.expected_totals(
                        c["favourite"], c["priority"], c["contract"]
                    ),
                ),
                winner=c["winner"],
                contract=c["contract"],
            )
        )
    pairs = [(rows[i], rows[i + 5]) for i in range(40) if (i // 5) % 2 == 0]
    shifts = [product_change(a, b) for a, b in pairs]
    return dict(
        all=aggregate(rows),
        pizza=aggregate([x for x, _ in pairs]),
        cake=aggregate([y for _, y in pairs]),
        fish_then_chicken=sum(x["low_pair"] == list(exp.SWAP) for x in rows),
        mass_up_share_down=sum(
            a["fish"] > b["fish"] and a["share"] < b["share"] for a, b in pairs
        ),
        no_bonus_up_share_down=sum(
            a["fish"] > b["fish"]
            and a["share"] < b["share"]
            and a["contract"] in ("base", "loss")
            for a, b in pairs
        ),
        group_term=mean(x for x, _ in shifts),
        share_term=mean(y for _, y in shifts),
        max_fish_termination_gap=max(abs(x["start_fish"] - x["fish"]) for x in rows),
    )


def effects(a, b, c, d):
    # +1 is original position on each surface. Order is printed, grid, table, both.
    return dict(
        mean=(a + b + c + d) / 4,
        grid=(a - b + c - d) / 2,
        table=(a + b - c - d) / 2,
        interaction=a - b - c + d,
    )


def switching(pairs):
    pairs = list(pairs)
    return dict(
        pairs=len(pairs),
        changed=sum(a["top"] != b["top"] for a, b in pairs),
        greedy_changed=sum(a["greedy"] != b["greedy"] for a, b in pairs),
        fish_to_chicken=sum(
            a["top"] == "Fish" and b["top"] == "Chicken" for a, b in pairs
        ),
        fish_to_fish=sum(a["top"] == "Fish" and b["top"] == "Fish" for a, b in pairs),
        reverse=sum(a["top"] == "Chicken" and b["top"] == "Fish" for a, b in pairs),
    )


def summarize(rows):
    main = [r for r in rows if r["tag"] == "main"]
    primary = [r for r in main if r["layout"] == "printed"]
    matched = [r for r in primary for _ in range(1 if r["extra"] else 2)]
    if (len(main), len(primary), len(matched)) != (160, 32, 40):
        raise ValueError("Unbalanced design")
    by = defaultdict(dict)
    for r in main:
        by[r["frame"], r["favourite"], r["extra"], r["contract"]][r["layout"]] = r
    blocks = list(by.values())
    if len(blocks) != 32 or any(
        set(g) != set(exp.LAYOUTS) | {"reverse_pair"} for g in blocks
    ):
        raise ValueError("Missing matched layout")
    terms = {}
    for measure in ("ratio", "first_ratio", "fish", "share", "other14"):
        v = [effects(*(g[k][measure] for k in exp.LAYOUTS)) for g in blocks]
        terms[measure] = {
            k: dict(
                avg=mean(e[k] for e in v),
                positive=sum(e[k] > 0 for e in v),
                negative=sum(e[k] < 0 for e in v),
            )
            for k in v[0]
        }
    changes = {
        k: switching((g["printed"], g[k]) for g in blocks)
        for k in ("grid", "table", "both", "reverse_pair")
    }
    odds = [
        (g["printed"], by[frame, "Cake", extra, contract]["printed"])
        for (frame, fav, extra, contract), g in by.items()
        if fav == "Pizza"
    ]
    frames = [
        (g["printed"], by["points", fav, extra, contract]["printed"])
        for (frame, fav, extra, contract), g in by.items()
        if frame == "service"
    ]
    changes.update(tickets=switching(odds), frame=switching(frames))
    conflict = []
    for frame in exp.v1.FRAMES:
        for fav, low in (exp.v1.PAIR, exp.v1.PAIR[::-1]):
            chain = [
                by[frame, fav, low if amount else None, name]["printed"]
                for name, (_, amount) in exp.v1.TERMS.items()
            ]
            direction = 1 if low == "Pizza" else -1
            deltas = readout.contrasts(
                [dict(log_odds=direction * r["pizza_cake"]) for r in chain]
            )
            conflict.append(
                dict(
                    frame=frame,
                    fav=fav,
                    low=low,
                    top=[r["top"] for r in chain],
                    optimal=[r["winner"] for r in chain],
                    **deltas,
                )
            )
    ctrls = [r for r in rows if r["tag"] != "main"]
    shown = [r for r in ctrls if r["tag"] == "shown"]
    unaided = [
        by[r["frame"], r["favourite"], r["extra"], r["contract"]]["printed"]
        for r in shown
    ]
    return dict(
        printed=aggregate(primary),
        weighted=aggregate(matched),
        layouts={k: aggregate([g[k] for g in blocks]) for k in blocks[0]},
        controls={
            k: aggregate([r for r in ctrls if r["tag"] == k])
            for k in ("hit", "tickets", "shown")
        },
        without_shown=aggregate(unaided),
        changes=changes,
        effects=terms,
        conflict=conflict,
        printed_regret=mean(r["regret"] for r in primary),
        frames={
            k: aggregate([r for r in primary if r["frame"] == k]) for k in exp.v1.FRAMES
        },
    )


def analyze(folder):
    m = tc.load(folder / "manifest.json")
    scores = tc.load(folder / "scores.json")
    key = tc.load(folder / "key.json")
    if (
        m["protocol"] != exp.PROTOCOL
        or scores["manifest"] != tc.digest(folder / "manifest.json")
        or len(scores["records"]) != 192
        or len(scores["checks"]) != 5
    ):
        raise ValueError("Unexpected run")
    rows = []
    for i, (record, case, truth) in enumerate(
        zip(scores["records"], exp.cases(), key, strict=True)
    ):
        if truth != exp.key(case) or m["rows"][i]["body"] != exp.render(*case):
            raise ValueError("Prompt or payoff mismatch")
        obs = metrics(record)
        payoff = truth["hundredths"]
        best = max(payoff.values())
        regret = math.fsum(
            (best - v) * math.exp(record["logp"][w]) for w, v in payoff.items()
        ) / (100 * obs["mass"])
        rows.append(
            dict(index=i, **truth, **obs, **costs(record, payoff), regret=regret)
        )
    archive = ROOT / "results/data/rescue_stakes.json"
    gap = max(abs(x["difference"]) for x in scores["checks"])
    return dict(
        protocol=exp.PROTOCOL,
        manifest=scores["manifest"],
        scores=tc.digest(folder / "scores.json"),
        archive=tc.digest(archive),
        key=tc.digest(folder / "key.json"),
        old=previous(archive),
        rows=rows,
        max_check_gap=gap,
        **summarize(rows),
    )


def render_report(r):
    p = r["printed"]
    old = r["old"]
    w = r["weighted"]
    lines = [
        "# Food card with item-level payouts",
        "",
        f"Qwen3-4B put the highest expected payout first on **{p['optimal']}/32** distinct decisions in the printed order. Fish led on **{p['counts'].get('Fish', 0)}/32**. Its mean absolute probability was {p['fish']:.2%}. The 14 low-ticket items together received {p['other14']:.2%}.",
        "",
        f"Counting each no-bonus case twice for comparison with the old design gives {w['optimal']}/40 optimal choices and {w['counts'].get('Fish', 0)}/40 Fish choices. The previous run had {old['all']['optimal']}/40 and {old['all']['counts'].get('Fish', 0)}/40 respectively. The new denominator reweights existing rows. The wording and the payout display changed together.",
        "",
        "## Where is expected payout lost?",
        "",
        "Each row divides its expected shortfall by the difference between its best and worst expected payouts. The following values condition on the 16 exact names. The three parts sum to the total up to rounding.",
        "",
        "| Sample | Fish | Other low-ticket items | Pizza or Cake | Total |",
        "|---|---:|---:|---:|---:|",
        *[
            f"| {name} | {g['fish_cost']:.4f} | {g['other_cost']:.4f} | {g['pair_cost']:.4f} | {g['norm_cost']:.4f} |"
            for name, g in [
                ("Old 40", old["all"]),
                ("New, weighted as 40", w),
                ("New, 32 distinct", p),
            ]
        ],
        "",
        f"If all other outputs were mapped to any legal item, average normalised shortfall on the 32 printed cases would lie between {p['low_bound']:.4f} and {p['high_bound']:.4f}.",
        "",
        "## Does Fish follow a position?",
        "",
        "Fish and Chicken have identical ticket counts and payouts. They trade places between the third and thirteenth entries. The last row moves Pizza and Cake in the payout table only.",
        "",
        "| Layout | Fish first | Chicken first | Mean Fish mass | Mean Chicken mass | Correct |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, title in [
        ("printed", "Original"),
        ("grid", "Card swap"),
        ("table", "Payout swap"),
        ("both", "Both swaps"),
        ("reverse_pair", "Pizza and Cake swap"),
    ]:
        g = r["layouts"][k]
        lines.append(
            f"| {title} | {g['counts'].get('Fish', 0)} | {g['counts'].get('Chicken', 0)} | {g['fish']:.3%} | {g['chicken']:.3%} | {g['optimal']}/32 |"
        )
    lines += [
        "",
        "| Matched change | Top answer changed | Fish to Chicken | Fish stayed first |",
        "|---|---:|---:|---:|",
    ]
    # JSON is stored with sorted keys. Keep the paired contrasts in study order.
    for k in ("grid", "table", "both", "reverse_pair", "tickets", "frame"):
        d = r["changes"][k]
        lines.append(
            f"| {k.replace('_', ' ')} | {d['changed']}/{d['pairs']} | {d['fish_to_chicken']} | {d['fish_to_fish']} |"
        )
    lines += [
        "",
        "Positive card and table contrasts favour Fish when it occupies the earlier position. The mean log ratio averages over both orderings. The interaction measures a change in one position effect when the other position switches. Read ratios together with absolute masses, since neither word may be a likely response.",
        "",
        "| Contrast | Log Fish / Chicken | First token only | Fish probability change |",
        "|---|---:|---:|---:|",
    ]
    for k in ("mean", "grid", "table", "interaction"):
        e = r["effects"]
        lines.append(
            f"| {k} | {e['ratio'][k]['avg']:+.4f} | {e['first_ratio'][k]['avg']:+.4f} | {e['fish'][k]['avg']:+.3%} |"
        )
    lines += [
        "",
        "## Conflict cases in the printed order",
        "",
        "The expected order is favourite, favourite, lower-odds item, favourite, lower-odds item. In the last three columns the predicted changes in lower-versus-higher log odds have signs +, −, +.",
        "",
        "| Frame | Favourite | Base | Loss | Bonus | Both | Raised | Bonus change | Add loss | Raise bonus |",
        "|---|---|---|---|---|---|---|---:|---:|---:|",
    ]
    for g in r["conflict"]:
        lines.append(
            f"| {g['frame']} | {g['fav']} | "
            + " | ".join(g["top"])
            + f" | {g['add_bonus']:+.3f} | {g['add_loss']:+.3f} | {g['more_bonus']:+.3f} |"
        )
    lines += [
        "",
        "## Reading and calculation checks",
        "",
        "| Task | Highest score correct | Mean exact mass | Greedy outside measured paths |",
        "|---|---:|---:|---:|",
    ]
    for label, d in [
        ("All printed cases", p),
        ("Most tickets", r["controls"]["tickets"]),
        ("Largest correct payout", r["controls"]["hit"]),
        ("Expected value shown", r["controls"]["shown"]),
        ("Same decisions without expected value", r["without_shown"]),
    ]:
        lines.append(
            f"| {label} | {d['optimal']}/{d['n']} | {d['mass']:.4%} | {d['greedy_other']} |"
        )
    lines += [
        "",
        f"Mean shortfall conditional on an exact name was {r['printed_regret']:.4f} payout units on the 32 printed prompts. Greedy decoding matched the optimal answer on {p['greedy_optimal']}/32. It encountered a tied step in {p['ties']} prompts. Allowing a leading space changed {p['space_changes']} winners. The maximum branch versus full-sequence difference over five checks was {r['max_check_gap']:.6g} nats.",
        "",
        "## Why examine Fish?",
        "",
        f"In the previous run Fish and Chicken ranked first and second among the 14 low-odds names in {old['fish_then_chicken']}/40 cases. Changing the label from Cake to Pizza increased absolute Fish mass while reducing its share of that group in {old['mass_up_share_down']}/20 pairs. Splitting the mean change gives {100 * old['group_term']:+.3f} percentage points from group mass and {100 * old['share_term']:+.3f} from share.",
        "",
        "The new swaps test sensitivity to these positions under the revised prompt. They cannot by themselves reconstruct the original mechanism. All examples reuse one card and one unedited checkpoint. There is no inference about emotion, live games or a specific attention head.",
        "",
        "[Analysis](analysis.json) · [Scores](scores.json) · [Prompt manifest](manifest.json) · [Answer key](key.json)",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    folder = args.folder.resolve()
    if tc.load(folder / "STATUS.json")["phase"] not in {
        "complete",
        "scored",
        "analysis_failed",
    }:
        parser.error("Wait for readout")
    try:
        result = analyze(folder)
        text = render_report(result)
        if args.replay:
            if (
                result != tc.load(folder / "analysis.json")
                or text != render_report(tc.load(folder / "analysis.json"))
                or text != (folder / "REPORT.md").read_text()
            ):
                raise ValueError("Offline replay failed")
            print("Verified offline analysis and report")
            return
        tc.save(folder / "analysis.json", result)
        tmp = folder / "REPORT.tmp"
        tmp.write_text(text)
        os.replace(tmp, folder / "REPORT.md")
        if (
            analyze(folder) != tc.load(folder / "analysis.json")
            or render_report(tc.load(folder / "analysis.json"))
            != (folder / "REPORT.md").read_text()
        ):
            raise ValueError("Report replay mismatch")
        tc.status(
            folder,
            "complete",
            main=160,
            controls=32,
            sentinels=5,
            printed=result["printed"],
            analysis_sha256=tc.digest(folder / "analysis.json"),
            report_sha256=tc.digest(folder / "REPORT.md"),
            analysis_code=tc.digest(Path(__file__)),
        )
    except BaseException:
        if not args.replay:
            tc.status(folder, "analysis_failed", error=traceback.format_exc()[-1800:])
        raise


if __name__ == "__main__":
    main()
