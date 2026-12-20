"""Audit completed v3 Part A choices on CPU. Print JSON without modifying a run.

This diagnostic is separate from the frozen day protocol. It never imports the
inference workers or consults a live model. All three full arms must be present.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean
import sys
from unicodedata import normalize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from chameleon_active_design.gate0_spec import OFFICIAL_CARD_BY_SLUG
from chameleon_active_design.last_word_design import PAIRS, layouts
from scripts.last_word.audit import family_mean, paired_loss
from scripts.last_word.v3_common import family_of_card, load_verified_record, record_key, sha256_json


ARMS = ("clean", "top_xor_2x", "top_xor_0x")
BRANCHES = ("direct", "map0", "map1", "map2", "map3", "clean_prior")
METRICS = ("shift", "abs_offset", "strict_switch", "target_loss", "pair_mass_cost",
           "centered_loss", "offset_cost", "within_pair_loss", "board_credit")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _exact(text):
    return normalize("NFC", text).strip().casefold()


def _credit(scores, item):
    best = max(scores.values())
    winners = [k for k, v in scores.items() if best - v <= 1e-9]
    return (1 / len(winners)) if item in winners else 0.0


def check_pair(index, payload, clean_prior):
    """Decode every tag from its own layout before comparing the cue histories."""
    pair = PAIRS[index]
    board = OFFICIAL_CARD_BY_SLUG[pair.card]
    keys = set(board.all_items())
    prior = payload["controls"]["no_clue"]["raw_log_p_16"]
    for z in (clean_prior, prior):
        require(set(z) == keys and all(map(math.isfinite, z.values())),
                f"invalid no-clue distribution at pair {index}")
    mapping = layouts(index)
    require(payload["pair_idx"] == index and payload["card"] == pair.card
            and tuple(payload["items"]) == pair.items and tuple(payload["roll"]) == pair.roll,
            f"wrong board, target or roll at pair {index}")
    histories = payload["histories"]
    require(set(histories) == {f"side{s}_{o}" for s in (0, 1) for o in ("early", "late")},
            f"missing or extra histories at pair {index}")
    rows = []
    for order in ("early", "late"):
        scores, exact = [], []
        for side in (0, 1):
            h = histories[f"side{side}_{order}"]
            require(tuple(h["clues"]) == pair.history(side, order == "late")
                    and h["intended_item"] == pair.items[side] and h["intended_cell"] == pair.cells[side],
                    f"changed history at pair {index}/{side}/{order}")
            direct = h["direct"]
            raw = direct["greedy"]
            exact.append(not raw["truncated"] and _exact(raw["raw_text"]) == _exact(pair.items[side]))
            side_scores = [direct["raw_log_p_16"]]
            for k, (m, labels) in enumerate(zip(h["remapped"]["maps"], mapping, strict=True)):
                letter = m["logits_by_letter"]
                require(m["layout_idx"] == k and set(letter) == set(labels.values()) and
                        m["logits_by_cell"] == {c: letter[t] for c, t in labels.items()},
                        f"bad label mapping at pair {index}/{side}/{order}/{k}")
                side_scores.append({board.item_at(c): letter[t] for c, t in labels.items()})
            # Replace the edit's clue-free log scores by clean's, leaving the
            # contextual increment intact. No answer key enters this operation.
            side_scores.append({k: z - (prior[k] - clean_prior[k]) for k, z in side_scores[0].items()})
            for z in side_scores:
                require(set(z) == keys and all(map(math.isfinite, z.values())),
                        f"incomplete or non-finite scores at pair {index}/{side}/{order}")
            scores.append(side_scores)
        for branch, a, b in zip(BRANCHES, *scores, strict=True):
            row = paired_loss(a, b, *pair.items)
            row.update(pair=index, family=family_of_card(pair.card), branch=branch, order=order,
                       board_credit=mean(_credit(z, t) for z, t in zip((a, b), pair.items)))
            if branch == "direct":
                row["strict_text_hits"] = exact
                direct_shift = row["shift"]
            if branch == "clean_prior":
                require(math.isclose(row["shift"], direct_shift, abs_tol=1e-10), "prior changed cue response")
            rows.append(row)
    return rows


def _summarize(rows):
    return {key: family_mean((r["family"], r[key]) for r in rows) for key in METRICS}


def compare(all_rows):
    """Use the same units for each comparison and expose every pair, including ties."""
    results = {}
    for group in (*BRANCHES, "all_maps"):
        by_arm = {arm: [r for r in rows if (r["branch"].startswith("map") if group == "all_maps"
                                         else r["branch"] == group)]
                  for arm, rows in all_rows.items()}
        baseline = by_arm["clean"]
        families = sorted({r["family"] for r in baseline})
        arms = {}
        for arm, rows in by_arm.items():
            changes = []
            for c, r in zip(baseline, rows, strict=True):
                require(all(c[k] == r[k] for k in ("pair", "family", "order", "branch")), "unpaired records")
                changes.append({"pair": c["pair"], "family": c["family"],
                                **{k: r[k] - c[k] for k in METRICS}})
            result = {
                "mean": _summarize(rows),
                "change_vs_clean": _summarize(changes),
                "omit_family": {f: _summarize([x for x in changes if x["family"] != f]) for f in families},
                "pair_shift_changes": [mean(x["shift"] for x in changes if x["pair"] == i)
                                       for i in range(len(PAIRS))],
                "strict_switches": sum(x["strict_switch"] for x in rows),
                "comparisons": len(rows),
            }
            if group == "direct":
                result["exact_text_transitions"] = dict(Counter(
                    f"{int(old)}_to_{int(new)}" for c, r in zip(baseline, rows, strict=True)
                    for old, new in zip(c["strict_text_hits"], r["strict_text_hits"], strict=True)
                ))
            arms[arm] = result
        results[group] = arms
    return results


def audit_day(run_dir):
    info = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    auxiliary = {"manifest_hash", "created_at_utc", "software_versions", "disk_preflight",
                 "budget", "tokenizer_preflight"}
    digest = sha256_json({k: v for k, v in info.items() if k not in auxiliary})
    require(info["schema"] == "last_word_v3" and info["manifest_hash"] == digest, "invalid manifest")
    snapshot = info["qwen_snapshot"]["snapshot_hash"]
    rows = {name: [] for name in ARMS}
    for index, (entry, pair) in enumerate(zip(info["pairs"], PAIRS, strict=True)):
        require(entry["pair_idx"] == index and entry["card"] == pair.card
                and entry["layouts"] == list(layouts(index)) and tuple(entry["items"]) == pair.items
                and tuple(entry["roll"]) == pair.roll, f"design mismatch at pair {index}")
        for name in ARMS:
            path = run_dir / "records" / "part_a" / name / f"pair_{index:02d}.json"
            key = record_key(digest, snapshot, name, "full_pair", index)
            record = load_verified_record(path, key)
            require(record and record["arm"] == name and record["pair_idx"] == index,
                    f"missing or mismatched completed record {path}")
            if name == "clean":
                clean_prior = record["payload"]["controls"]["no_clue"]["raw_log_p_16"]
            rows[name].extend(check_pair(index, record["payload"], clean_prior))
    return {"manifest_hash": digest, "diagnostic": "paired odds and item loss",
            "summary": compare(rows), "pairs": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Completed day-run directory containing manifest.json")
    args = parser.parse_args()
    try:
        result = audit_day(args.run_dir)
    except (OSError, KeyError, ValueError, TypeError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
