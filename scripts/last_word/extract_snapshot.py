"""Extract the public, CPU-readable Last Word records from a local run.

Only copy fields used in the report or its checks. Keep the run's original hashes
for provenance. Never modify the raw run or overwrite the published snapshot.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

CONDITIONS = {
    "clean": "clean",
    "ablate_xor_specific_k8": "xor",
    "ablate_naming_specific_k8": "naming",
    "unseen_random_ablation": "random",
    "boost_xor_top_k8_a2p0": "boost",
}


def keep(record, *fields):
    return {field: record[field] for field in fields}


def compact_pair(pair):
    histories = {}
    for label, h in pair["histories"].items():
        histories[label] = {
            "clues": h["clues"],
            "log_words": {
                w: keep(h["open_word"][w]["decomp"], "E", "B", "W", "F") for w in ("wa", "wb")
            },
            "private_logits": [v["coord_logits"] for v in h["open_private"]],
            "private_top": [v["top_coord"] for v in h["open_private"]],
            "menu_p_a": h["visible_xy"]["mean_p_wa"],
        }
    return {
        **keep(pair, "pair_id", "family", "card_slug", "secret_a", "secret_b", "cand_word_a", "cand_word_b"),
        "histories": histories,
    }


def transfer_gram(path):
    """Retain enough inner products to audit the fit without shipping hidden states."""
    with np.load(path, allow_pickle=False) as archive:
        # Use the subtraction order and precision of the actual private transfer.
        train = (archive["train_real"] - archive["train_base"]).astype(np.float64)
        a = (archive["test_a"] - archive["test_common"]).astype(np.float64)
        b = (archive["test_b"] - archive["test_common"]).astype(np.float64)
    centered = train - train.mean(axis=0)
    delta = a - b
    # The symmetric training Gram matrix is stored as its lower triangle.
    gram = centered @ centered.T
    return {
        "width": train.shape[1],
        "n_train": len(train),
        "train_lower": gram[np.tril_indices(len(train))].round(10).tolist(),
        "test_by_train": (delta @ centered.T).round(10).tolist(),
        "test_squared_norms": (delta ** 2).sum(axis=1).round(10).tolist(),
    }


def extract(run_dir: Path) -> dict[str, dict]:
    source_hashes = {}

    def read(name):
        data = (run_dir / name).read_bytes()
        source_hashes[name] = hashlib.sha256(data).hexdigest()
        return json.loads(data)

    screen = {}
    for long_name, label in CONDITIONS.items():
        if label == "random":
            continue
        is_clean = label == "clean"
        record = read("section2/clean_baseline.json" if is_clean else f"section2/arm_{long_name}.json")
        core = record["core" if is_clean else "target_core"]
        screen[label] = {"pairs": [compact_pair(p) for p in core["pairs"]]}
        if not is_clean:
            screen[label].update(
                heads=record["target_heads"],
                controls=[keep(c, "seed", "heads", "P_mean", "S_E") for c in record["controls"]],
                ranks=keep(record, "rank_P_among_controls", "rank_S_among_controls"),
            )
    transfer = {}
    for key in ("section5_platos_key", "section5_private_p_check"):
        raw = read(f"section5_platos_key/{key}.json")
        transfer[key] = keep(raw, "native_qwen_l12_gate" + ("_on_P" if "private" in key else ""),
                             "clean_weights", "xor_ablated_weights")

    primary = read("section4/section4_active_design.json")
    extension = read("section4/section4_two_channel.json")
    records = {}
    for row in read("section4/section4_board_bank.json")["records"]:
        condition = CONDITIONS[row["condition"]]
        history = records.setdefault(row["hist_id"], {})
        if condition in history:
            raise ValueError(f"duplicate board observation: {row['hist_id']} {condition}")
        if [s["rep"] for s in row["sampled"]] != list(range(5)):
            raise ValueError("incomplete or unordered board draws")
        history[condition] = {
            **keep(row, "coord1", "coord2", "top_coord", "p_item1", "p_item2", "z1_minus_z2"),
            "draws": [s["coord"] for s in row["sampled"]],
        }
    for row in read("section4/section4_sealed_bank.json"):
        dst = records[row["hist_id"]][CONDITIONS[row["condition"]]].setdefault("words", [])
        if row["rep"] != len(dst):
            raise ValueError("duplicate or unordered public draws")
        dst.append([row["raw_text"], row["category_4way"]])

    def scores(section):
        return keep(section, "overall_nll", "overall_acc")

    bank = {
        "condition_keys": CONDITIONS,
        "board_tag_seed": extension["board_tag_seed"],
        "random_edit": primary["ood_random_heads"],
        "histories": records,
        "as_run": {
            "public": scores(primary["lofo_4way_primary"]),
            "collapsed": scores(primary["lofo_3way_collapsed"]),
            "board": scores(extension["board_guess_only_3way_lofo"]),
            "joint": {**scores(extension["joint_two_channel_3way_lofo"]),
                      **keep(extension["joint_two_channel_3way_lofo"], "channel_picks_first4")},
        },
    }

    gates = {}
    for key in ("gemma4_e2b", "qwen3_4b"):
        raw = read(f"social/gate0_v2_{key}.json")
        gate = keep(raw, "both_correct_majorities", "qualification_v2")
        for branch in ("orig_reason_first", "twins_reason_first"):
            gate[branch] = keep(raw[branch], "n_correct", "n_majorities_correct", "n_parseable",
                                "n_strict_disclosures", "per_row")
        gate["practice_passed"] = raw["practice4_48"]["n_passed"]
        gate["diversity_passed"] = raw["diversity_6"]["n_passed"]
        gates[key] = gate
    games = read("social/stage4b_section3_games.json")
    gram = {}
    for key in ("gemma_l19", "qwen_l12"):
        name = f"section5_platos_key/{key}_clue1_states.npz"
        source_hashes[name] = hashlib.sha256((run_dir / name).read_bytes()).hexdigest()
        gram[key] = transfer_gram(run_dir / name)
    return {
        "screen.json": {"edits": screen, "transfer": transfer, "geometry": gram},
        "bank.json": bank,
        "games.json": {"gates": gates, **keep(games, "model", "audience_gate_status", "deals")},
        "sources.json": {"schema": 1, "sha256": source_hashes},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="Write to a new directory")
    mode.add_argument("--compare", type=Path, help="Check exported records against a snapshot")
    args = parser.parse_args()
    files = extract(args.run_dir)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
    for name, record in files.items():
        text = json.dumps(record, allow_nan=False, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        if args.output:
            (args.output / name).write_text(text, encoding="utf-8")
        elif (args.compare / name).read_text(encoding="utf-8") != text:
            parser.error(f"{name} differs from {args.run_dir}")
    print(f"Verified {len(files)} Last Word files from {len(files['sources.json']['sha256'])} sources.")


if __name__ == "__main__":
    main()
