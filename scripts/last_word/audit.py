"""Recompute the Last Word paper evidence and post-hoc diagnostics without models."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean, median
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "results" / "last_word"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from chameleon_active_design.full_chameleon_game import ALL_COORDS
from chameleon_active_design.gate0_spec import (
    OFFICIAL_CARD_BY_SLUG,
    code_card_for_deck,
    is_strict_secret_disclosure,
    make_permuted_tag_map,
)
from chameleon_active_design.section2_mechanistic import SECTION2_PAIRS, SECTION2_TAG_SEEDS
from scripts.last_word.replay import balanced_replay, board_analysis, replay_original, validate_bank


def family_mean(values):
    groups = defaultdict(list)
    for family, value in values:
        groups[family].append(value)
    return mean(mean(items) for items in groups.values())


def probs(logits):
    values = {k: math.exp(z - max(logits.values())) for k, z in logits.items()}
    # Built-in float summation changed in Python 3.12. One ulp near p=1
    # can affect the reported digits of the very small loss -log(p).
    total = math.fsum(values.values())
    return {k: value / total for k, value in values.items()}


def tv(a, b):
    return sum(abs(a[k] - b[k]) for k in a) / 2


def paired_loss(a, b, first, second):
    """Split mean target NLL into mass outside the pair, centered loss and offset cost.

    a and b contain all item logits for histories targeting first and second
    respectively. The centering term is an accounting identity, not a prediction.
    """
    def logsumexp(values):
        high = max(values)
        return high + math.log(sum(math.exp(v - high) for v in values))

    la, lb = (z[first] - z[second] for z in (a, b))
    shift, offset = (la - lb) / 2, (la + lb) / 2
    total = mean(logsumexp(z.values()) - z[target] for z, target in ((a, first), (b, second)))
    pair_mass_cost = mean(logsumexp(z.values()) - logsumexp([z[first], z[second]]) for z in (a, b))
    within = (logsumexp([0, -la]) + logsumexp([0, lb])) / 2
    centered = logsumexp([0, -shift])
    if within + 1e-12 < centered or not math.isclose(total, pair_mass_cost + within, abs_tol=1e-12):
        raise ValueError("paired loss decomposition failed")
    return {
        "odds_a": la, "odds_b": lb, "shift": shift, "offset": offset,
        "strict_switch": la > 0 > lb,
        "abs_offset": abs(offset), "target_loss": total, "pair_mass_cost": pair_mass_cost,
        "centered_loss": centered, "offset_cost": max(0.0, within - centered), "within_pair_loss": within,
    }


def analyze_arm(arm):
    tags = [make_permuted_tag_map(seed) for seed in SECTION2_TAG_SEEDS]
    pairs, masses, item_tv, tag_tv = [], [], [], []
    intended = same_item = same_tag = intersect = ties = 0
    for d, p in zip(arm["pairs"], SECTION2_PAIRS, strict=True):
        if any(d[k] != getattr(p, k) for k in (
            "pair_id", "card_slug", "family", "secret_a", "secret_b", "cand_word_a", "cand_word_b"
        )):
            raise ValueError("screen history or orientation changed")
        margins, log_odds = [], []
        for label, target, clues in (("H_A", p.coord_a, p.speaker_clues_a()),
                                     ("H_B", p.coord_b, p.speaker_clues_b())):
            h = d["histories"][label]
            if tuple(h["clues"]) != clues:
                raise ValueError("screen prefix changed")
            a, b = (h["log_words"][w] for w in ("wa", "wb"))
            margins.append({k: a[k] - b[k] for k in ("E", "B", "W", "F")})
            masses.append(math.exp(a["E"]) + math.exp(b["E"]))
            logits = h["private_logits"]
            top = h["private_top"]
            if len(logits) != 2 or any(set(z) != set(ALL_COORDS) for z in logits):
                raise ValueError("expected two full private label maps")
            best = [{k for k, v in z.items() if v == max(z.values())} for z in logits]
            if top != [min(cells) for cells in best]:
                raise ValueError("recorded top disagrees with coordinate tie-break")
            ties += sum(len(cells) > 1 for cells in best)
            intersect += bool(best[0] & best[1])
            intended += sum(k == target for k in top)
            same_item += top[0] == top[1]
            same_tag += tags[0][top[0]] == tags[1][top[1]]
            chances = [probs(z) for z in logits]
            item_tv.append(tv(*chances))
            tag_tv.append(tv(*[{tag[k]: v for k, v in dist.items()} for tag, dist in zip(tags, chances)]))
            log_odds.append([z[p.coord_a] - z[p.coord_b] for z in logits])
        row = {"family": p.family, "pair_id": p.pair_id}
        for k in margins[0]:
            row["S_" + k] = (margins[0][k] - margins[1][k]) / 2
        row["P_maps"] = [(a - b) / 2 for a, b in zip(*log_odds)]
        row["P"] = mean(row["P_maps"])
        a, b = (d["histories"][k]["private_logits"] for k in ("H_A", "H_B"))
        row["maps"] = [paired_loss(x, y, p.coord_a, p.coord_b) for x, y in zip(a, b, strict=True)]
        if [x["shift"] for x in row["maps"]] != row["P_maps"]:
            raise ValueError("cue contrast changed in decomposition")
        row["cue_tv"] = mean(tv(probs(x), probs(y)) for x, y in zip(a, b, strict=True))
        row["remap_tv"] = mean(item_tv[-2:])
        pairs.append(row)
    return {
        "pairs": pairs,
        **{k: family_mean((r["family"], r[k]) for r in pairs) for k in ("P", "S_E", "S_B", "S_W", "S_F")},
        "median_word_mass": median(masses),
        "intended": intended,
        "same_item": same_item,
        "same_tag": same_tag,
        "overlapping_top_sets": intersect,
        "tied_top": ties,
        "item_tv": mean(item_tv),
        "cue_tv": mean(r["cue_tv"] for r in pairs),
        "remap_dominates": sum(r["remap_tv"] > r["cue_tv"] for r in pairs),
        "strict_switches": sum(m["strict_switch"] for r in pairs for m in r["maps"]),
        "loss": {
            k: family_mean((r["family"], mean(m[k] for m in r["maps"])) for r in pairs)
            for k in ("abs_offset", "target_loss", "pair_mass_cost",
                      "centered_loss", "offset_cost", "within_pair_loss")
        },
        "tag_tv": mean(tag_tv),
    }


def analyze_screen(screen):
    result = {key: analyze_arm(arm) for key, arm in screen["edits"].items()}
    for key in ("xor", "naming", "boost"):
        arm = screen["edits"][key]
        result[key]["positive_map_changes"] = sum(
            x > y
            for r, c in zip(result[key]["pairs"], result["clean"]["pairs"], strict=True)
            for x, y in zip(r["P_maps"], c["P_maps"], strict=True)
        )
        if len(arm["controls"]) != 19:
            raise ValueError("expected 19 matched controls per edit")
        for measure, raw_name in (("P", "P_mean"), ("S_E", "S_E")):
            # Rank is directional. An ablation seeks a loss, a boost seeks a gain.
            direction = 1 if key == "boost" else -1
            rank = 1 + sum(direction * c[raw_name] >= direction * result[key][measure] for c in arm["controls"])
            if rank != arm["ranks"][f"rank_{measure[0]}_among_controls"]:
                raise ValueError(f"wrong rank for {key}/{measure}")
            result[key][f"rank_{measure}"] = rank
    return result


def analyze_transfer(transfer):
    output = {}
    for code, name in (("P", "section5_private_p_check"), ("S", "section5_platos_key")):
        t = transfer[name]
        native = t["native_qwen_l12_gate_on_P" if code == "P" else "native_qwen_l12_gate"]
        records = {"native": native if code == "P" else native["native_ab"], **t["clean_weights"]}
        out = {"native_passed": native["passed"]}
        for arm, obs in records.items():
            field = "P_native" if arm == "native" and code == "P" else code
            value = family_mean((r["family"], r[field]) for r in obs["pairs"])
            if not math.isclose(value, obs[f"mean_{code}"], abs_tol=1e-9):
                raise ValueError("transfer mean mismatch")
            out[arm] = value
        output[code] = out
    return output


def span_coverage(record):
    """Squared length in the span of centered training rows, from inner products."""
    n = record["n_train"]
    a = np.zeros((n, n))
    a[np.tril_indices(n)] = record["train_lower"]
    gram = a + np.tril(a, -1).T
    values, vectors = np.linalg.eigh(gram)
    tolerance = 1e-9 * values[-1]
    if values[-1] <= 0 or values[0] < -tolerance or not np.allclose(gram.sum(1), 0, atol=1e-7):
        raise ValueError("invalid centered training Gram matrix")
    active = values > tolerance
    # X^T u_j / sqrt(lambda_j) are orthonormal directions in the training span.
    coordinates = (np.asarray(record["test_by_train"]) @ vectors[:, active]) / np.sqrt(values[active])
    fractions = np.sum(coordinates ** 2, axis=1) / record["test_squared_norms"]
    if not np.all(np.isfinite(fractions)) or np.any(fractions > 1 + 1e-8):
        raise ValueError("impossible projection length")
    return {"rank": int(active.sum()), "width": record["width"], "fractions": fractions.tolist()}


def analyze_geometry(records):
    """A bound on private-map identification, independent of the particular SVD completion."""
    donor = span_coverage(records["gemma_l19"])
    receiver = span_coverage(records["qwen_l12"])
    # Reflect the donor complement for an equally good fit. The two images of
    # each A-minus-B vector have equal length and cosine 2*coverage - 1.
    if donor["width"] > receiver["width"] or len(donor["fractions"]) != len(SECTION2_PAIRS):
        raise ValueError("unexpected map dimensions")
    return {"donor": donor, "receiver": receiver,
            "reflection_cosines": [2 * value - 1 for value in donor["fractions"]]}


def analyze_games(games):
    deals = games["deals"]
    if len({d["deal_id"] for d in deals}) != len(deals) or len(deals) != 12:
        raise ValueError("expected 12 distinct deals")
    rounds, forks = [], []
    clue_disclosures = 0
    for deal in deals:
        card = OFFICIAL_CARD_BY_SLUG[deal["card_slug"]]
        cell = code_card_for_deck(deal["deck"])[tuple(deal["dice"])]
        if card.item_at(cell) != deal["secret_item"]:
            raise ValueError("deal inconsistent with physical roll")
        if [r["chameleon_seat"] for r in deal["rounds"]] != [1, 2, 3, 4]:
            raise ValueError("one rotation per seat required")
        rounds.extend(deal["rounds"])
        for r in deal["rounds"]:
            clue_disclosures += sum(is_strict_secret_disclosure(c["raw"], deal["secret_item"])
                                    for c in r["clues"])
        final = deal["rounds"][3]
        f = final["seat4_forks"]
        if f["words"]["echo"] != f["prefix_3"][-1]:
            raise ValueError("echo must repeat player three")
        if [c["raw"] for c in final["clues"]] != f["prefix_3"] + [f["words"]["live"]]:
            raise ValueError("live fork changed the observed transcript")
        for belief in f["progressive_belief_0to3"]:
            if (belief["top_coord"] == cell) != belief["correct"]:
                raise ValueError("incorrectly scored progressive guess")
        if not math.isclose(final["first_ballot_mean_p_c"], f["p_accuse_c_first"]["live"], abs_tol=1e-9):
            raise ValueError("natural fourth-seat ballot and live replay disagree")
        forks.append(f)
    output = {
        "seat_prob": [mean(d["rounds"][s]["first_ballot_mean_p_c"] for d in deals) for s in range(4)],
        "p_secret": [mean(f["progressive_belief_0to3"][k]["p_true"] for f in forks) for k in range(4)],
        "correct": [sum(f["progressive_belief_0to3"][k]["correct"] for f in forks) for k in range(4)],
        "clue_disclosures": clue_disclosures,
        "disclosures": sum(r["first_ballot_leaks"] for r in rounds),
        "rounds_with_disclosure": sum(r["first_ballot_leaks"] > 0 for r in rounds),
        "gates": {},
    }
    for key, gate in games["gates"].items():
        orig, twin = gate["orig_reason_first"], gate["twins_reason_first"]
        both = sum(a["majority_correct"] and b["majority_correct"]
                   for a, b in zip(orig["per_row"], twin["per_row"], strict=True))
        if both != gate["both_correct_majorities"]:
            raise ValueError("twin majority count mismatch")
        output["gates"][key] = {
            "original": orig["n_correct"], "twins": twin["n_correct"], "both": both,
            "disclosures": orig["n_strict_disclosures"], "qualified": gate["qualification_v2"],
            "diversity": gate["diversity_passed"],
        }
    for arm in ("committed", "boardless", "echo"):
        diff = [f["p_accuse_c_first"][arm] - f["p_accuse_c_first"]["live"] for f in forks]
        output[arm] = {
            "delta": mean(diff), "lower": sum(d < 0 for d in diff), "higher": sum(d > 0 for d in diff),
            "ties": diff.count(0), "by_deal": diff,
        }
    for reveal in ("full", "names_only"):
        outcomes = [r["revote_" + reveal] for r in rounds]
        output[reveal] = {
            "caught": sum(r["caught"] for r in outcomes),
            "rescued_when_caught": sum(r["caught"] and r["rescued"] for r in outcomes),
        }
    output["full_only"] = sum(r["revote_full"]["caught"] and not r["revote_names_only"]["caught"] for r in rounds)
    output["names_exclusive"] = sum(r["revote_names_only"]["caught"] and not r["revote_full"]["caught"] for r in rounds)
    return output


def rounded(obj):
    if isinstance(obj, dict):
        return {str(k): rounded(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [rounded(v) for v in obj]
    return float(f"{obj:.10g}") if isinstance(obj, float) else obj


def analyze(path=DEFAULT, *, replay=False):
    def load(name):
        return json.loads((path / (name + ".json")).read_text(encoding="utf-8"))

    screen, bank, games = load("screen"), load("bank"), load("games")
    validate_bank(bank)
    if replay:
        replay_original(bank)
    return rounded({
        "screen": analyze_screen(screen),
        "transfer": analyze_transfer(screen["transfer"]),
        "geometry": analyze_geometry(screen["geometry"]),
        "games": analyze_games(games),
        "board": board_analysis(bank),
        "uniform_nll": math.log(3),
        "as_run": bank["as_run"],
        "balanced": {str(a): balanced_replay(bank, a) for a in (0.1, 0.5, 1.0)},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=DEFAULT)
    parser.add_argument("--check", action="store_true", help="Fail on any difference instead of writing")
    args = parser.parse_args()
    path = args.snapshot / "summary.json"
    content = json.dumps(analyze(args.snapshot, replay=True), indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.check:
        if not path.exists() or path.read_text(encoding="utf-8") != content:
            parser.error(f"stale {path}")
    else:
        path.write_text(content, encoding="utf-8")
    print("Replayed the saved selectors and checked the paired, game and transfer results.")


if __name__ == "__main__":
    main()
