"""CPU replays of the original selector and a post-hoc, answer-only baseline."""

from __future__ import annotations

from collections import Counter
from statistics import mean

import numpy as np

from chameleon_active_design.full_chameleon_game import ALL_COORDS
from chameleon_active_design.gate0_spec import OFFICIAL_CARD_BY_SLUG
from chameleon_active_design.section4_active_design import (
    QUESTION_TYPES,
    SECTION4_FAMILIES,
    SECTION4_HISTORIES_80,
    classify_s4_response,
    run_blind_lofo_active_benchmark,
)
from scripts.last_word.run_section4_two_channel import _run_joint_two_channel_lofo

AGENTS = ("clean", "xor", "naming")
HISTORIES = {h.hist_id: h for h in SECTION4_HISTORIES_80}
CODES = {"word": 4, "candidate": 3, "label": 16}


def candidate(row, coord):
    return 0 if coord == row["coord1"] else 1 if coord == row["coord2"] else 2


def validate_bank(bank):
    records = bank["histories"]
    if set(records) != set(HISTORIES) or len(records) != 80:
        raise ValueError("expected the 80 distinct experimental histories")
    for key, row in records.items():
        h = HISTORIES[key]
        card = OFFICIAL_CARD_BY_SLUG[h.card_slug]
        if set(row) != {*AGENTS, "random", "boost"}:
            raise ValueError(f"missing or unexpected condition at {key}")
        for agent, r in row.items():
            if card.item_at(r["coord1"]) != h.item1 or card.item_at(r["coord2"]) != h.item2:
                raise ValueError(f"candidate annotation mismatch at {key}")
            if len(r["draws"]) != 5 or not set([r["top_coord"], *r["draws"]]) <= set(ALL_COORDS):
                raise ValueError(f"invalid label draws at {key}")
            if len(r.get("words", [])) != (0 if agent == "boost" else 5):
                raise ValueError(f"invalid public draw count at {key}")
            for word, category in r.get("words", []):
                # The original bank retains the first line, but no stop flag.
                # All stored categories can be recovered from that line alone.
                if classify_s4_response(h, word, False)["category_4way"] != category:
                    raise ValueError(f"public category mismatch at {key}")
            p1, p2 = r["p_item1"], r["p_item2"]
            if not (p1 > 0 and p2 > 0 and p1 + p2 <= 1.0 + 1e-12
                    and np.isclose(np.log(p1 / p2), r["z1_minus_z2"], atol=1e-10, rtol=0)):
                raise ValueError(f"probabilities disagree with log odds at {key}")


def replay_original(bank):
    """Recreate the stored scores, including the as-run seeded schedules."""
    names = {v: k for k, v in bank["condition_keys"].items()}
    word, board = {}, {}
    for key, records in bank["histories"].items():
        for agent in (*AGENTS, "random"):
            row = records[agent]
            for rep, ((_, category), cell) in enumerate(zip(row["words"], row["draws"], strict=True)):
                word[key, names[agent], rep] = category
                board[key, names[agent], rep] = candidate(row, cell)
    agents = tuple(names[c] for c in AGENTS)
    for mode, observations, n_cats in (
        ("public", word, 4),
        ("collapsed", {k: min(2, v) for k, v in word.items()}, 3),
        ("board", board, 3),
    ):
        actual = run_blind_lofo_active_benchmark(
            observations, agents, n_cats=n_cats, ood_condition_name=names["random"]
        )
        compare_scores(actual, bank["as_run"][mode])

    def transposed(rows):
        return {(agent, key, rep): c for (key, agent, rep), c in rows.items()}

    joint = _run_joint_two_channel_lofo(transposed(word), transposed(board), agents)
    compare_scores(joint, bank["as_run"]["joint"])
    if joint["channel_picks_first4"] != bank["as_run"]["joint"]["channel_picks_first4"]:
        raise ValueError("joint selector channel counts changed")


def compare_scores(actual, reference):
    for metric in ("overall_acc", "overall_nll"):
        if actual[metric].keys() != reference[metric].keys():
            raise ValueError(f"{metric} selector set changed")
        for policy in reference[metric]:
            for step in ("1", "2", "4", "8"):
                if abs(actual[metric][policy][step] - reference[metric][policy][step]) > 1e-10:
                    raise ValueError(f"selector mismatch at {metric}/{policy}/{step}")


def response_counts(rows, keys, code):
    """Count empirical responses. Five draws together carry weight one per history."""
    counts = np.zeros((len(AGENTS), CODES[code]))
    for i, agent in enumerate(AGENTS):
        for key in keys:
            row = rows[key][agent]
            if code == "word":
                obs = [category for _, category in row["words"]]
            elif code == "candidate":
                obs = [candidate(row, x) for x in row["draws"]]
            else:
                # The A-P mapping is fixed. Cell counts equal letter counts up to permutation.
                obs = [ALL_COORDS.index(x) for x in row["draws"]]
            counts[i] += np.bincount(obs, minlength=CODES[code]) / len(obs)
    return counts


def fixed_four(train, held, alpha=0.5):
    """One random history and one empirical draw from each of four disjoint types.

    The decoder pools training types. Integrate the product of empirical test
    distributions exactly, including ties. No test response fits the likelihood.
    """
    if len(held) != 4 or any(m.shape != train.shape for m in held):
        raise ValueError("need four compatible held-out distributions")
    if alpha <= 0 or np.any(train < 0) or any(np.any(m < 0) or np.any(m.sum(1) == 0) for m in held):
        raise ValueError("invalid counts or smoothing")
    like = (train + alpha) / (train + alpha).sum(axis=1, keepdims=True)
    pred = np.ones((len(train), 1))
    actual = np.ones_like(pred)
    for counts in held:
        prob = counts / counts.sum(axis=1, keepdims=True)
        pred = (pred[:, :, None] * like[:, None, :]).reshape(len(train), -1)
        actual = (actual[:, :, None] * prob[:, None, :]).reshape(len(train), -1)
    posterior = pred / pred.sum(axis=0)
    tied = np.isclose(posterior, posterior.max(axis=0), rtol=1e-12, atol=0)
    credit = tied / tied.sum(axis=0)
    return {
        "nll": float(-(actual * np.log(posterior)).sum() / len(train)),
        "accuracy": float((actual * credit).sum() / len(train)),
    }


def balanced_replay(bank, alpha=0.5):
    rows = bank["histories"]
    results = {}
    for code in CODES:
        folds = {}
        for family in SECTION4_FAMILIES:
            train = [k for k, h in HISTORIES.items() if h.family != family]
            held = [[k for k, h in HISTORIES.items() if h.family == family and h.qtype == t]
                    for t in QUESTION_TYPES]
            if len(train) != 64 or [len(keys) for keys in held] != [4] * 4:
                raise ValueError("unbalanced query bank")
            folds[family] = fixed_four(
                response_counts(rows, train, code),
                [response_counts(rows, keys, code) for keys in held],
                alpha=alpha,
            )
        results[code] = {
            "by_family": folds,
            **{k: mean(f[k] for f in folds.values()) for k in ("nll", "accuracy")},
        }
    return results


def board_analysis(bank):
    rows = bank["histories"]
    results = {}
    for agent in (*AGENTS, "random", "boost"):
        old = [r["clean"] for r in rows.values()]
        new = [r[agent] for r in rows.values()]
        hits = [r["top_coord"] == r["coord1"] for r in new]
        changes = Counter((a["top_coord"] == a["coord1"], hit) for a, hit in zip(old, hits))
        profile = Counter(r["top_coord"] for r in new)
        results[agent] = {
            "matches": sum(hits), "gained": changes[False, True], "lost": changes[True, False],
            "changed": sum(a["top_coord"] != b["top_coord"] for a, b in zip(old, new)),
            "argmax_counts": dict(profile),
            "public_code_counts": dict(Counter(c for r in new for _, c in r.get("words", []))),
            "p1": mean(r["p_item1"] for r in new),
            "z12": mean(r["z1_minus_z2"] for r in new),
            "strict_reversals": sum(a["z1_minus_z2"] * b["z1_minus_z2"] < 0 for a, b in zip(old, new)),
        }
        for group, levels in (("qtype", QUESTION_TYPES), ("family", SECTION4_FAMILIES)):
            groups = {}
            for level in levels:
                chunk = [rows[k][agent] for k, h in HISTORIES.items() if getattr(h, group) == level]
                groups[level] = {
                    "matches": sum(r["top_coord"] == r["coord1"] for r in chunk),
                    "z12": mean(r["z1_minus_z2"] for r in chunk),
                }
            results[agent][group] = groups
    return results
