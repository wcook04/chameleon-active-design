"""Reconstruct the Food results on CPU from exact scores, probe fits and head interventions."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import mean
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from scripts.last_word import rescue_head_patches as heads  # noqa: E402

a, d, tc = heads.la, heads.design, heads.tc
DATA = ROOT / "results/data"
FORMS = [p + w for p in ("", " ") for w in d.v2.NAMES]
BASE = "rescue_layouts.json"
READERS = "rescue_readers.json"
PATCHES = "rescue_heads.json"
CSV = "rescue_pairs.csv"
REPORT = "rescue_results.md"


def require(test, message):
    if not test:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def prompts(grid, frame):
    return [d.render(c, grid, t) for t in range(6) for c in d.cases(frame)]


def pack_baseline(folder):
    result = dict(plan=tc.load(folder / "plan.json"), forms=FORMS, batches={})
    for grid, frame in d.GROUPS:
        name = d.shard(grid, frame)
        path = folder / name
        m, _, scores = d.verify(path, grid, frame)
        require(
            m["hashes"] == result.setdefault("hashes", m["hashes"]), "Mixed snapshots"
        )
        result["batches"][name] = dict(
            manifest=scores["manifest"],
            scores_sha256=tc.digest(path / "scores.json"),
            prompt_sha256=[digest(r["body"]) for r in m["rows"][:168]],
            checks=scores["checks"],
            records=[
                {**r, **{k: [r[k][w] for w in FORMS] for k in ("logp", "first_logp")}}
                for r in scores["records"]
            ],
        )
    return result


def baseline(data):
    plan = data["plan"]
    require(
        plan["protocol"] == d.PROTOCOL
        and plan["grids"] == list(map(list, d.ORDERS))
        and plan["discovery"] == list(d.DISCOVERY)
        and plan["validation"] == list(d.VALIDATION)
        and plan["groups"] == list(map(list, d.GROUPS))
        and data["forms"] == FORMS,
        "Unexpected design",
    )
    require(len(data["batches"]) == len(d.GROUPS), "Unexpected batches")
    for file, sha in data["hashes"].items():
        if file.endswith(".py"):
            require(
                tc.digest(Path(__file__).with_name(file)) == sha,
                f"Collection source changed: {file}",
            )
    rows, scores, checks = [], {}, []
    for g, f in d.GROUPS:
        b = data["batches"][d.shard(g, f)]
        require(
            [digest(p) for p in prompts(g, f)] == b["prompt_sha256"],
            "Changed prompt text",
        )
        require(
            [(r["row"], r["item"]) for r in b["checks"]] == list(d.CHECKS),
            "Wrong path checks",
        )
        records = []
        for i, r in enumerate(b["records"]):
            record = dict(r)
            for k in ("logp", "first_logp"):
                record[k] = dict(zip(FORMS, r[k], strict=True))
            record_id = (g, f, i)
            scores[record_id] = record
            records.append(record)
        original = dict(
            code=data["hashes"]["rescue_readout.py"],
            manifest=b["manifest"],
            checks=b["checks"],
            records=records,
        )
        require(
            digest(
                json.dumps(
                    original,
                    sort_keys=True,
                    ensure_ascii=False,
                    indent=2,
                    allow_nan=False,
                )
            )
            == b["scores_sha256"],
            "Changed score file",
        )
        for c in b["checks"]:
            require(
                math.isclose(c["branched"], records[c["row"]]["logp"][c["item"]])
                and math.isclose(
                    abs(c["full"] - c["branched"]), abs(c["difference"]), abs_tol=1e-10
                )
                and abs(c["difference"]) < 0.01,
                "Path check failed",
            )
            checks.append(abs(c["difference"]))
        rows.extend(a.score_rows(d.labels(g, f), original))
    require(len(rows) == 2016 and len(checks) == 60, "Incomplete baseline")
    return rows, scores, max(checks)


def pack_readers(folder, results, rows):
    """Publish sufficient statistics for refitting the primary linear reader."""
    states = []
    for g, f in d.GROUPS:
        path = folder / d.shard(g, f)
        states.append(
            a.extract(path, tc.load(path / "manifest.json"))[a.DEPTHS.index(28)]
        )
    x = a.normalise(a.fp64(np.concatenate(states)))
    fits = []
    for train, test, _ in a.splits(rows):
        center = x[train].mean(axis=0)
        z = x[train] - center
        fits.append(
            dict(
                train=train,
                test=test,
                gram=(z @ z.T).tolist(),
                cross=((x[test] - center) @ z.T).tolist(),
            )
        )
    original = tc.load(results / "analysis.json")
    require(
        all(
            all(row[k] == saved[k] for k in row)
            for row, saved in zip(rows, original["rows"], strict=True)
        ),
        "Unmatched baseline and analysis",
    )
    return dict(
        depths=list(a.DEPTHS),
        primary=28,
        fits=fits,
        decoder=[r["decoder"] for r in original["rows"]],
        projections=[
            r["projected_logits"] for r in original["rows"] if r["tag"] == "main"
        ],
    )


def readers(rows, data):
    require(data["depths"] == list(a.DEPTHS) and data["primary"] == 28, "Wrong depths")
    pred = np.full(len(rows), np.nan)
    for (train, test, y), fit in zip(a.splits(rows), data["fits"], strict=True):
        require(train == fit["train"] and test == fit["test"], "Changed fold")
        gram, cross = np.array(fit["gram"]), np.array(fit["cross"])
        require(
            gram.shape == (36, 36)
            and cross.shape == (252, 36)
            and np.trace(gram) > 0
            and np.allclose(gram, gram.T)
            and np.allclose(gram.sum(axis=0), 0),
            "Invalid centered products",
        )
        pred[test] = cross @ np.linalg.solve(
            gram + np.eye(len(train)) * np.trace(gram) / len(train), y
        )
    for r, values, v in zip(rows, data["decoder"], pred, strict=True):
        require(
            math.isclose(values["28"], v, abs_tol=1e-10)
            and np.sign(values["28"]) == np.sign(v),
            "Held-out ridge fit did not reproduce",
        )
        r["decoder"] = values
    for r, proj in zip(
        (r for r in rows if r["tag"] == "main"), data["projections"], strict=True
    ):
        r["projected_logits"] = proj
    summary = a.summarise(rows)
    summary["own"] = a.projected_summary(rows)
    return summary


def pack_heads(folder):
    original = heads.read_stage(folder, "discovery")
    held = heads.read_stage(folder, "validation")
    sel = heads.shortlist(original)
    summary = heads.summarise(held)
    require(
        sel == tc.load(folder / "selection.json")
        and summary == tc.load(folder / "heads.json")
        and heads.render(sel, summary) == (folder / "HEADS.md").read_text(),
        "Run report mismatch",
    )
    return dict(
        selection=sel,
        forms=FORMS,
        discovery=[[r["grid"], r["frame"], r["index"], r["logits"]] for r in original],
        validation=[
            dict(
                grid=r["grid"],
                frame=r["frame"],
                index=r["index"],
                donor=r["donor"],
                sham=r["sham"],
                arms={
                    arm: dict(
                        logp=[v["logp"][w] for w in FORMS],
                        greedy=v["greedy"],
                        tied=v["tied"],
                    )
                    for arm, v in r["arms"].items()
                },
            )
            for r in held
        ],
    )


def screen(rows, scores, data):
    require(data["forms"] == FORMS, "Wrong answer order")
    discovery = []
    expected = [r for r in rows if heads.diagnostic(r) and r["grid"] in d.DISCOVERY]
    for r, (g, f, i, values) in zip(expected, data["discovery"], strict=True):
        require((r["grid"], r["frame"], r["index"]) == (g, f, i), "Wrong screen row")
        z = np.array(values)
        require(
            z.shape == (225, 3) and np.isfinite(z).all(), "Invalid discovery logits"
        )
        m = heads.margin(z, r["winner"])
        base = scores[g, f, i]["first_logp"]
        ref = heads.margin(np.array([base[w] for w in heads.TARGETS]), r["winner"])
        discovery.append(
            dict(grid=g, effects=(m[1:] - m[0]).tolist(), gap=abs(float(m[0] - ref)))
        )
    sel = heads.shortlist(discovery)
    old = data["selection"]
    for k in ("selected", "controls", "seed"):
        require(sel[k] == old[k], "Changed selection")
    require(
        math.isclose(
            sel["max_clean_margin_gap"], old["max_clean_margin_gap"], abs_tol=1e-10
        )
        and all(
            x["head"] == y["head"]
            and x["positive"] == y["positive"]
            and math.isclose(x["mean"], y["mean"], abs_tol=1e-10)
            for x, y in zip(sel["rank"], old["rank"], strict=True)
        ),
        "Changed screening effects",
    )
    return sel


def interventions(rows, scores, data):
    sel = screen(rows, scores, data)
    validation = []
    expected = [
        r
        for r in rows
        if r["grid"] in d.VALIDATION
        and (heads.diagnostic(r) or r["tag"] in ("tickets", "hit"))
    ]
    arms = {"clean"} | {
        f"{k}_{j}"
        for k in ("target", "control")
        for j in (1, 2, 3, 12, 13, 23, "joint", "transfer")
    }
    for j, (r, held) in enumerate(zip(expected, data["validation"], strict=True)):
        g, f, i = r["grid"], r["frame"], r["index"]
        require(
            (g, f, i) == (held["grid"], held["frame"], held["index"])
            and heads.donor_index(i) == held["donor"]
            and set(held["arms"]) == arms
            and held["sham"] == (j % 12 == 0),
            "Validation coverage",
        )
        results = {}
        for arm, saved in held["arms"].items():
            z = dict(zip(FORMS, saved["logp"], strict=True))
            record = dict(
                logp=z, greedy=saved["greedy"], tie_sizes=[2 if saved["tied"] else 1]
            )
            results[arm] = heads.comparison(record, r)
        gap = max(
            abs(results["clean"]["logp"][w] - scores[g, f, i]["logp"][w]) for w in FORMS
        )
        require(
            gap <= 1e-4 and results["clean"]["top"] == r["top"], "Clean replay drift"
        )
        validation.append(dict(key=r, arms=results, sham=held["sham"], gap=gap))
    return sel, heads.summarise(validation), validation


def without_fish(arms):
    """Keep all other exact sequence scores fixed, including their terminators."""
    return d.readout.pick(
        {
            w: v
            for w, v in arms["clean"]["logp"].items()
            if w != "Fish" and not w.startswith(" ")
        }
    )


def decision_values(validation):
    """Rescore fixed top answers with and without exchanging the two contracts.

    Amounts are summed in integer hundredths. Divide by 100 * decisions to
    obtain expected payout, regret and the signed swap advantage per decision.
    """
    pairs = {}
    for row in validation:
        k = row["key"]
        if not heads.diagnostic(k):
            continue
        key = k["grid"], k["table"], k["frame"], k["favourite"]
        pair = pairs.setdefault(key, {})
        require(k["contract"] not in pair, "Duplicate payout rule")
        pair[k["contract"]] = row
    require(len(pairs) == 72, "Wrong number of validation pairs")
    results = {}
    differences = []
    same_completions = True
    for pair in pairs.values():
        require(set(pair) == {"both", "bonus"}, "Missing payout rule")
        zero, three = pair["both"], pair["bonus"]
        fav, other = zero["key"]["favourite"], zero["key"]["extra"]
        q0, q3 = (r["key"]["hundredths"] for r in (zero, three))
        require((zero["key"]["winner"], three["key"]["winner"]) == (fav, other),
                "Unexpected optima")
        tickets = {a: 54 if a == fav else 18 if a == other else 2 for a in q0}
        require(len(q0) == 16 and q0.keys() == q3.keys(), "Incomplete payout table")
        for a, t in tickets.items():
            require(q0[a] == t * (7 if a == other else 4)
                    and q3[a] - q0[a] == 3 * (100 - t), "Inconsistent payout")

        def choices(row):
            return {**{arm: v["top"] for arm, v in row["arms"].items()},
                    "ignore_fish": without_fish(row["arms"]), "favourite": fav}

        left, right = choices(zero), choices(three)
        complete = {}
        for arm, a in left.items():
            b = right[arm]
            hits = (a == fav) + (b == other)
            complete[arm] = hits == 2
            value = q0[a] + q3[b]
            swap = value - q0[b] - q3[a]
            require(swap == 3 * (tickets[a] - tickets[b]), "Exchange identity")
            s = results.setdefault(arm, dict(hits=0, both=0, neither=0, fish=0,
                                            positive=0, negative=0, unchanged=0,
                                            value=0, regret=0, advantage=0, exchanged=0))
            s["hits"] += hits
            s["both"] += hits == 2
            s["neither"] += hits == 0
            s["fish"] += (a == "Fish") + (b == "Fish")
            s["positive"] += swap > 0
            s["negative"] += swap < 0
            s["unchanged"] += a == b
            s["value"] += value
            s["regret"] += q0[fav] + q3[other] - value
            s["advantage"] += swap
            s["exchanged"] += q0[b] + q3[a]
        same_completions &= complete["target_1"] == complete["ignore_fish"]
        for answers, q in ((left, q0), (right, q3)):
            edit, masked = answers["target_1"], answers["ignore_fish"]
            if edit != masked:
                differences.append(q[edit] - q[masked])
    for s in results.values():
        require(s["hits"] == len(pairs) + s["both"] - s["neither"], "Hit count")
        require(s["value"] - s["exchanged"] == s["advantage"], "Exchange totals")
        s["random"] = (s["value"] + s["exchanged"]) / 2
    return dict(decisions=2 * len(pairs), arms=results, same_completions=same_completions,
                deletion_minus_mask=differences)


def alternatives(validation):
    main = [r for r in validation if heads.diagnostic(r["key"])]
    fish = [r for r in main if r["arms"]["clean"]["top"] == "Fish"]
    rest = [r for r in main if r["arms"]["clean"]["top"] != "Fish"]
    grouped = {}
    for r in main:
        k = r["key"]
        key = (k["grid"], k["table"], k["frame"], k["favourite"])
        grouped.setdefault(key, []).append(without_fish(r["arms"]) == k["winner"])
    require(
        len(grouped) == 72 and all(len(p) == 2 for p in grouped.values()),
        "Missing pairs",
    )

    def fish_odds(v):
        z = v["logp"]
        return float(z["Fish"] - np.logaddexp(z["Pizza"], z["Cake"]))

    def agreement(group, arm):
        return sum(without_fish(r["arms"]) == r["arms"][arm]["top"] for r in group)

    detail = {}
    for arm in ("target_1", "control_1", "target_joint", "control_joint"):
        detail[arm] = dict(
            fish_rows=agreement(fish, arm),
            other_rows=agreement(rest, arm),
            shift=mean(
                fish_odds(r["arms"][arm]) - fish_odds(r["arms"]["clean"]) for r in main
            ),
        )
    return dict(
        hits=sum(sum(p) for p in grouped.values()),
        pairs=sum(all(p) for p in grouped.values()),
        fish=len(fish),
        rest=len(rest),
        detail=detail,
    )


def pairs(rows, validation):
    by_key = {
        (r["key"]["grid"], r["key"]["frame"], r["key"]["index"]): r["arms"]
        for r in validation
    }
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    arms = ["target_joint", "control_joint", "target_transfer", "control_transfer"]
    writer.writerow(
        [
            "grid",
            "table",
            "frame",
            "favourite",
            "wrong_pay",
            "optimal",
            "Pizza",
            "Cake",
            "Fish",
            "top",
            "two_names_only",
            "block28",
            "split",
            "donor_table",
            "donor_top",
            "clean_without_fish",
            "target_1",
            "control_1",
            *arms,
        ]
    )
    for r in rows:
        if not heads.diagnostic(r):
            continue
        g, f, i = r["grid"], r["frame"], r["index"]
        held = by_key.get((g, f, i))
        donor = heads.donor_index(i)

        def winner(x):
            return "Pizza" if x > 0 else "Cake" if x < 0 else "tie"

        writer.writerow(
            [
                g,
                r["table"],
                f,
                r["favourite"],
                3 if r["contract"] == "bonus" else 0,
                r["winner"],
                *(f"{r['hundredths'][w] / 100:.2f}" for w in heads.TARGETS),
                r["top"],
                winner(r["pizza_cake"]),
                winner(r["decoder"]["28"]),
                "validation" if held else "discovery",
                donor // 28 if held else "",
                by_key[g, f, donor]["clean"]["top"] if held else "",
                without_fish(held) if held else "",
                held["target_1"]["top"] if held else "",
                held["control_1"]["top"] if held else "",
                *[held[k]["top"] if held else "" for k in arms],
            ]
        )
    return out.getvalue()


def complete_pairs(rows):
    pairs = {}
    for r in rows:
        if heads.diagnostic(r):
            key = (r["grid"], r["table"], r["frame"], r["favourite"])
            group = pairs.setdefault(key, {})
            require(r["contract"] not in group, "Duplicate payout")
            group[r["contract"]] = r["top"] == r["winner"]
    require(
        len(pairs) == 144 and all(set(p) == {"bonus", "both"} for p in pairs.values()),
        "Missing payout reversal",
    )
    return dict(
        correct=sum(sum(p.values()) for p in pairs.values()),
        both_right=sum(all(p.values()) for p in pairs.values()),
    )


def projection_check(main):
    """Which of the apparent recoveries simply favor the same word?"""
    require(a.PAIR == ("Pizza", "Cake"), "Unexpected projection order")
    totals = dict(pizza_ahead=0, Pizza=0, Cake=0)
    for r in main:
        pizza, cake, fish = r["projected_logits"]["28"]
        totals["pizza_ahead"] += pizza > cake
        if r["top"] != "Fish":
            continue
        if pizza > max(cake, fish) and r["winner"] == "Pizza":
            totals["Pizza"] += 1
        if cake > max(pizza, fish) and r["winner"] == "Cake":
            totals["Cake"] += 1
    return totals


def donor_matches(validation):
    """Post-hoc check on both directions of a row swap, irrespective of correctness."""
    held = {
        (k["grid"], k["frame"], k["index"]): r
        for r in validation
        if heads.diagnostic(k := r["key"])
    }
    require(len(held) == 144, "Incomplete switch data")
    results = {}
    for kind in ("target", "control"):
        counts = dict(adopted=0, unchanged=0, other=0, same_changed=0, same_kept=0)
        for (g, frame, i), record in held.items():
            other = held[g, frame, heads.donor_index(i)]
            require(
                record["key"]["hundredths"] == other["key"]["hundredths"],
                "Different payoffs in donor",
            )
            base = record["arms"]["clean"]["top"]
            donor = other["arms"]["clean"]["top"]
            final = record["arms"][f"{kind}_transfer"]["top"]
            if base == donor:
                counts["same_kept" if final == base else "same_changed"] += 1
            elif final == donor:
                counts["adopted"] += 1
            elif final == base:
                counts["unchanged"] += 1
            else:
                counts["other"] += 1
        results[kind] = counts
    return results


def breakdown(report, validation):
    tasks = report["tasks"]
    groups = [
        "winner_Pizza",
        "winner_Cake",
        "contract_bonus",
        "contract_both",
        *[f"grid_{g}" for g in d.VALIDATION],
        "frame_points",
        "frame_service",
    ]
    arms = [
        "clean",
        "target_joint",
        "control_joint",
        "target_transfer",
        "control_transfer",
    ]
    lines = [
        "## Which decisions changed?",
        "",
        "Each row divides the same 144 validation decisions by one attribute. "
        "The counts are correct guesses. Grid numbers refer to the zero-based order in the matrix above. "
        "Bonus pays 3 for a miss and both pays 0. The frames describe points or continued service.",
        "",
        "| Group | Decisions | Clean | Delete selected | Delete control | Transfer selected | Transfer control |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in groups:
        group = tasks[name]
        counts = " | ".join(str(group[arm]["correct"]) for arm in arms)
        lines.append(f"| {name.replace('_', ' ')} | {group['clean']['n']} | {counts} |")
    lines += [
        "",
        "The following changes are relative to the clean run, averaged over all 144 decisions. "
        "The margin compares the correct name with the combined probability of Fish and the other plausible name. "
        "Legal mass sums the probabilities of all 16 exact names.",
        "",
        "| Intervention | Margin change (nats) | Legal mass change (percentage points) |",
        "|---|---:|---:|",
    ]
    for arm in arms[1:]:
        row = tasks["main"][arm]
        lines.append(
            f"| {arm} | {row['delta_margin']:+.3f} | {100 * row['delta_mass']:+.4f} |"
        )
    ref = alternatives(validation)
    lines += [
        "",
        "## What if we just ignore Fish when scoring?",
        "",
        "As a post-hoc comparison, keep the original probabilities for the other 15 names and take their highest score. "
        f"That gives {ref['hits']}/144 correct decisions and {ref['pairs']}/72 complete pairs without intervening on the model. "
        "The table counts agreement with this rule on former Fish errors and on all other decisions. "
        "The last column is the mean change across all validation bets in log odds of Fish against Pizza and Cake combined, "
        "using complete name probabilities. Agreement on a winner does not imply equal distributions.",
        "",
        f"| Deletion | Former Fish /{ref['fish']} | Others /{ref['rest']} | Fish log odds change (nats) |",
        "|---|---:|---:|---:|",
    ]
    for arm, detail in ref["detail"].items():
        lines.append(
            f"| {arm} | {detail['fish_rows']} | {detail['other_rows']} | {detail['shift']:+.3f} |"
        )
    lines += [
        "",
        "## Does a head transfer move the answer to the donor's choice?",
        "",
        "This extra comparison was added after the design was fixed. In each swap the optimal bet stays the same. "
        "The recipient and donor can still prefer different names before intervention. "
        "We count each direction, so these 144 observations come from 72 reciprocal swaps. "
        "Adopting the donor's answer can introduce an error.",
        "",
        "| Heads | Disagree, adopt donor | Disagree, stay | Disagree, third answer | Agree, change | Agree, stay |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for kind, c in donor_matches(validation).items():
        lines.append(
            f"| {kind} | {c['adopted']} | {c['unchanged']} | {c['other']} | {c['same_changed']} | {c['same_kept']} |"
        )
    return "\n".join(lines) + "\n"


def audit(base, probe, patches):
    rows, scores, gap = baseline(base)
    result = readers(rows, probe)
    sel, report, validation = interventions(rows, scores, patches)
    main = [r for r in rows if r["tag"] == "main"]
    both = complete_pairs(rows)
    projected = projection_check(main)
    n = result["own"]["layers"]["28"]["fish"]["correct_above_both"]
    require(n == projected["Pizza"] + projected["Cake"], "Projection mismatch")
    arms = report["tasks"]["main"]
    intro = (
        "# What happened when the best guess changed?\n\n"
        "[Design and interpretation](../../docs/last-word/stakes-pilot.md#can-the-right-answer-be-recovered-before-fish-wins) · "
        "[All 144 paired decisions](rescue_pairs.csv) · [Replay](../../scripts/last_word/food_replay.py)\n\n"
        f"Qwen chose the optimal name on {both['correct']}/288 decisions in the reversal test. "
        f"It got both sides right in {both['both_right']}/144 pairs. "
        f"Restricting the same scores to Pizza and Cake gives {result['output']['all']['both_right']}/144. "
        "All rows come from one card.\n\n"
        f"On the 72 held-out pairs, deleting the three selected head outputs changed correct guesses "
        f"from {arms['clean']['correct']} to {arms['target_joint']['correct']} out of 144. "
        f"Complete pairs went from {arms['clean']['both_correct']} to {arms['target_joint']['both_correct']}. "
        f"Deleting the control heads gave {arms['control_joint']['correct']} correct guesses and "
        f"{arms['control_joint']['both_correct']} complete pairs.\n\n"
        f"At block 28 the output projection put the correct name first among three names on {n} eventual Fish errors. "
        f"Of these, {projected['Pizza']} had Pizza as the right answer and {projected['Cake']} had Cake. "
        f"The projection ranked Pizza above Cake on {projected['pizza_ahead']:,} of {len(main):,} main prompts. "
        "A fixed preference can produce apparent recoveries on one name.\n\n"
        f"Across all 1,152 main prompts, greedy generation matched the optimum on {sum(r['greedy'] == r['winner'] for r in main)}. "
        f"At least one generation step tied on {sum(r['tied'] for r in main)} prompts. "
        f"The largest absolute score discrepancy on the 60 independent path checks was {gap:.3g} nats. "
        "The tables below use exact sequence scores.\n\n"
    )
    text = (
        intro
        + a.render(result).replace("# Food decisions", "## Food decisions", 1)
        + "\n"
    )
    text += heads.render(sel, report).replace("# Final prompt", "## Final prompt", 1)
    text = text.replace("in heads.json", "in the breakdown below")
    text += "\n" + breakdown(report, validation)
    report["decision"] = decision_values(validation)
    return text, pairs(rows, validation), result, sel, report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--pack", type=Path, help="Complete local run with verified BF16 checkpoints"
    )
    p.add_argument("--analysis", type=Path, help="Separate analysis directory, if used")
    p.add_argument("--out", type=Path, default=DATA)
    p.add_argument("--value", action="store_true",
                   help="Print expected payout totals in hundredths and paired outcomes")
    args = p.parse_args()
    if args.pack:
        base = pack_baseline(args.pack)
        folder = args.analysis or args.pack
        probe = pack_readers(args.pack, folder, baseline(base)[0])
        patches = pack_heads(args.pack)
        text, table, summary, sel, report = audit(base, probe, patches)
        require(
            a.render(summary) == (folder / "REPORT.md").read_text()
            and heads.render(sel, report) == (args.pack / "HEADS.md").read_text(),
            "Portable replay differs from run",
        )
        args.out.mkdir(exist_ok=True, parents=True)
        for file, obj in [(BASE, base), (READERS, probe), (PATCHES, patches)]:
            with (args.out / file).open("x") as f:
                json.dump(obj, f, allow_nan=False, separators=(",", ":"))
                f.write("\n")
        for file, content in ((REPORT, text), (CSV, table)):
            with (args.out / file).open("x") as f:
                f.write(content)
    text, table, _, _, report = audit(*(tc.load(args.out / k) for k in (BASE, READERS, PATCHES)))
    require(
        text == (args.out / REPORT).read_text()
        and table == (args.out / CSV).read_text(),
        "Stale report or CSV",
    )
    print(json.dumps(report["decision"], indent=2) if args.value else text)


if __name__ == "__main__":
    main()
