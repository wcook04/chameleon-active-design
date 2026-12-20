"""Evidence and negative controls for the Last Word reanalysis and prospective design."""

from collections import Counter
from copy import deepcopy
from itertools import product
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.last_word.audit import (
    DEFAULT, analyze, analyze_games, analyze_screen, family_mean, paired_loss, span_coverage,
)
from scripts.last_word.extract_snapshot import transfer_gram
from scripts.last_word.preview_design import preview
from scripts.last_word.check_day_choices import ARMS, audit_day
from scripts.last_word.v3_common import record_key, sha256_json
from scripts.last_word.replay import (
    AGENTS,
    HISTORIES,
    balanced_replay,
    fixed_four,
    response_counts,
    validate_bank,
)
from chameleon_active_design.last_word_design import (
    CALIBRATION,
    DIVERSITY,
    PAIRS,
    PRACTICE,
    layouts,
    manifest,
    validate_design,
)
from chameleon_active_design.gate0_spec import OFFICIAL_CARD_BY_SLUG, is_strict_secret_disclosure
from chameleon_active_design.section2_mechanistic import QWEN3_4B_HEAD_SETS


def load(name):
    return json.loads((DEFAULT / f"{name}.json").read_text(encoding="utf-8"))


class TestAudit(unittest.TestCase):
    def test_paired_loss_identity_and_symmetry(self):
        for shift, offset in product((-4, 0, 1, 8, 2000), (-9, 0, 3, 3000)):
            a = {"x": offset + shift, "y": 0, "outside": 5}
            b = {"x": offset - shift, "y": 0, "outside": -3}
            r = paired_loss(a, b, "x", "y")
            self.assertEqual(r["shift"], shift)
            self.assertEqual(r["offset"], offset)
            self.assertAlmostEqual(r["target_loss"], r["centered_loss"] + r["offset_cost"] + r["pair_mass_cost"])
            self.assertGreaterEqual(r["offset_cost"], 0)
            self.assertEqual(r["strict_switch"], shift > abs(offset))
            if offset == 0:
                self.assertAlmostEqual(r["offset_cost"], 0)
            reverse = paired_loss(b, a, "y", "x")
            self.assertEqual(r["shift"], reverse["shift"])
            self.assertEqual(r["offset"], -reverse["offset"])
            self.assertAlmostEqual(r["target_loss"], reverse["target_loss"])

    def test_more_responsive_and_worse_log_loss(self):
        screen = analyze_screen(load("screen"))
        c, b = screen["clean"], screen["boost"]
        self.assertEqual(c["remap_dominates"], 6)
        self.assertEqual(b["positive_map_changes"], 12)
        self.assertEqual((c["strict_switches"], b["strict_switches"]), (0, 2))
        self.assertLess(b["loss"]["centered_loss"], c["loss"]["centered_loss"])
        self.assertGreater(b["loss"]["target_loss"], c["loss"]["target_loss"])
        self.assertAlmostEqual(b["loss"]["target_loss"], 6.198226338696863)

    def test_archive_matches_summary(self):
        self.assertEqual(analyze(), load("summary"))

    def test_public_recode_and_invalid_bank(self):
        for fault in ("missing", "category", "corrupt", "short"):
            bank = load("bank")
            rows = bank["histories"]
            key = next(iter(rows))
            row = rows[key]["clean"]
            if fault == "missing":
                rows.pop(key)
            if fault == "category":
                row["words"][0][1] = (row["words"][0][1] + 1) % 4
            if fault == "corrupt":
                row["p_item1"] /= 2
            if fault == "short":
                row["draws"].pop()
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                validate_bank(bank)

    def test_family_balance_and_head_identity(self):
        self.assertEqual(family_mean([("a", 1), ("a", 1), ("b", 0)]), 0.5)
        data = load("screen")
        keys = load("bank")["condition_keys"]
        for long_name, heads in QWEN3_4B_HEAD_SETS.items():
            self.assertEqual(data["edits"][keys[long_name]]["heads"], [list(h) for h in heads])
        result = analyze_screen(data)
        self.assertEqual(result["clean"]["same_item"], 1)
        self.assertEqual(result["clean"]["overlapping_top_sets"], 2)
        self.assertEqual(result["xor"]["rank_S_E"], 15)
        self.assertEqual(result["boost"]["rank_P"], 1)
        self.assertAlmostEqual(result["boost"]["P"], 1.49375)
        data["edits"]["clean"]["pairs"][0]["histories"]["H_A"]["private_top"][0] = "invalid"
        with self.assertRaisesRegex(ValueError, "recorded top"):
            analyze_screen(data)

    def test_social_matched_replays(self):
        games = load("games")
        summary = analyze_games(games)
        self.assertEqual(summary["correct"], [2] * 4)
        self.assertEqual([summary["echo"][k] for k in ("lower", "ties", "higher")], [10, 1, 1])
        self.assertEqual(summary["full"]["caught"] - summary["names_only"]["caught"],
                         summary["full_only"] - summary["names_exclusive"])
        self.assertFalse(any(any(g["qualification_v2"].values()) for g in games["gates"].values()))
        games["deals"][0]["rounds"][3]["seat4_forks"]["words"]["echo"] = "different"
        with self.assertRaisesRegex(ValueError, "echo"):
            analyze_games(games)

    def test_reflection_agrees_on_train_and_changes_test(self):
        from io import BytesIO

        # A small exact analogue of the archived rectangular Procrustes fit.
        train = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        delta = np.array([[1., 2., 4.], [3., 1., 0.], [0., 0., 1.]])
        memory = BytesIO()
        np.savez(memory, train_real=train, train_base=np.zeros_like(train),
                 test_a=delta, test_b=np.zeros_like(delta), test_common=np.zeros_like(delta))
        memory.seek(0)
        coverage = span_coverage(transfer_gram(memory))
        self.assertEqual(coverage["rank"], 2)
        q = np.eye(3, 4)
        other = np.diag([1, 1, -1]) @ q
        np.testing.assert_array_equal(train @ q, train @ other)
        cos = np.sum((delta @ q) * (delta @ other), axis=1) / np.sum(delta ** 2, axis=1)
        np.testing.assert_allclose(cos, 2 * np.array(coverage["fractions"]) - 1)
        geometry = load("summary")["geometry"]
        self.assertEqual(geometry["donor"]["rank"], 63)
        self.assertEqual(sum(c < 0 for c in geometry["reflection_cosines"]), 3)


class TestFixedReplay(unittest.TestCase):
    def test_symmetric_library_is_uniform_even_on_asymmetric_data(self):
        train = np.array([[1, 3]] * 3)
        test = np.array([[1, 3], [2, 2], [0, 4]])
        score = fixed_four(train, [test] * 4)
        self.assertAlmostEqual(score["nll"], math.log(3))
        self.assertAlmostEqual(score["accuracy"], 1 / 3)

    def test_independent_brute_force_on_repeated_draws(self):
        train = np.array([[5, 2], [2, 5], [1, 6]])
        test = [np.array([[1, 1], [2, 0], [0, 2]]), np.array([[2, 0], [0, 2], [1, 1]])] * 2
        exact = fixed_four(train, test)
        nll = acc = 0
        for i in range(3):
            sequences = [np.repeat([0, 1], t[i]) for t in test]
            for seq in product(*sequences):
                likelihood = np.prod((train[:, seq] + 0.5) / 8, axis=1)
                nll -= math.log(likelihood[i] / likelihood.sum()) / 48
                winners = np.isclose(likelihood, likelihood.max())
                acc += winners[i] / winners.sum() / 48
        self.assertAlmostEqual(exact["nll"], nll)
        self.assertAlmostEqual(exact["accuracy"], acc)

    def test_five_draws_carry_one_history_and_relabelling_is_invariant(self):
        bank = load("bank")
        train = [k for k, h in HISTORIES.items() if h.family != "food"]
        for code in ("candidate", "word", "label"):
            counts = response_counts(bank["histories"], train, code)
            np.testing.assert_allclose(counts.sum(axis=1), np.full(len(AGENTS), 64))
        original = balanced_replay(bank)
        renamed = deepcopy(bank)
        for rows in renamed["histories"].values():
            for row in rows.values():
                row["draws"] = [{"C4": "D4", "D4": "C4"}.get(x, x) for x in row["draws"]]
        swapped = balanced_replay(renamed)
        for measure in ("accuracy", "nll"):
            self.assertAlmostEqual(swapped["label"][measure], original["label"][measure])
        self.assertNotEqual(original["candidate"]["nll"], swapped["candidate"]["nll"])


class TestProspectiveDesign(unittest.TestCase):
    def test_day_audit_all_branches_and_rejected_inputs(self):
        # Construct synthetic scores with the exact day-run record structure.
        meta = {
            "schema": "last_word_v3", "qwen_snapshot": {"snapshot_hash": "fixture"},
            "pairs": [{"pair_idx": i, "card": p.card, "roll": p.roll,
                       "items": p.items, "layouts": layouts(i)} for i, p in enumerate(PAIRS)],
        }
        digest = sha256_json(meta)
        meta["manifest_hash"] = digest
        with TemporaryDirectory() as root:
            directory = Path(root)
            (directory / "manifest.json").write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "missing or mismatched"):
                audit_day(directory)
            for i, pair in enumerate(PAIRS):
                card = OFFICIAL_CARD_BY_SLUG[pair.card]
                for arm, score in zip(ARMS, (1, 2, 0), strict=True):
                    histories = {}
                    for s, order in product(range(2), ("early", "late")):
                        z = {cell: score * int(cell == pair.cells[s]) for cell in pair.cells}
                        z = {cell: z.get(cell, -2) for cell in card.coord_to_item()}
                        histories[f"side{s}_{order}"] = {
                            "clues": pair.history(s, order == "late"), "intended_item": pair.items[s],
                            "intended_cell": pair.cells[s],
                            "direct": {
                                "raw_log_p_16": {
                                    card.item_at(c): v - 10 + (5 if score == 2 and c == pair.cells[0] else 0)
                                    for c, v in z.items()
                                },
                                "greedy": {"raw_text": pair.items[s], "truncated": score == 0},
                            },
                            "remapped": {"maps": [
                                {"layout_idx": j, "logits_by_cell": z,
                                 "logits_by_letter": {label: z[c] for c, label in m.items()}}
                                for j, m in enumerate(layouts(i))
                            ]},
                        }
                    envelope = {
                        "status": "ok", "arm": arm, "pair_idx": i,
                        "record_key": record_key(digest, "fixture", arm, "full_pair", i),
                        "payload": {"pair_idx": i, "items": pair.items, "roll": pair.roll,
                                    "card": pair.card, "histories": histories,
                                    "controls": {"no_clue": {"raw_log_p_16": {
                                        k: -10 + (5 if score == 2 and k == pair.items[0] else 0)
                                        for k in card.all_items()
                                    }}}},
                    }
                    path = directory / "records" / "part_a" / arm / f"pair_{i:02d}.json"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(json.dumps(envelope))
            res = audit_day(directory)["summary"]
            for group, n in (("clean_prior", 24), ("map2", 24), ("all_maps", 96)):
                self.assertEqual(res[group]["top_xor_2x"]["strict_switches"], n)
                self.assertEqual(res[group]["top_xor_2x"]["change_vs_clean"]["shift"], 1)
                self.assertEqual(res[group]["top_xor_0x"]["mean"]["board_credit"], 0.5)
                self.assertEqual(len(res[group]["clean"]["omit_family"]), 5)
            self.assertEqual(res["direct"]["top_xor_0x"]["exact_text_transitions"], {"1_to_0": 48})
            self.assertEqual(res["direct"]["top_xor_2x"]["strict_switches"], 0)
            self.assertEqual(res["direct"]["top_xor_2x"]["mean"]["shift"], 2)
            self.assertEqual(res["clean_prior"]["top_xor_2x"]["mean"]["shift"], 2)
            self.assertEqual(res["clean_prior"]["top_xor_2x"]["mean"]["abs_offset"], 0)
            self.assertEqual(res["clean_prior"]["clean"], {
                k: v for k, v in res["direct"]["clean"].items() if k != "exact_text_transitions"
            })
            histories["side1_early"]["remapped"]["maps"][0]["logits_by_letter"]["A"] = 888
            path.write_text(json.dumps(envelope))
            with self.assertRaisesRegex(ValueError, "bad label mapping"):
                audit_day(directory)
            envelope["record_key"] = "stale"
            path.write_text(json.dumps(envelope))
            with self.assertRaisesRegex(ValueError, "mismatched"):
                audit_day(directory)
            meta["schema"] = "wrong data"
            (directory / "manifest.json").write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "invalid manifest"):
                audit_day(directory)

    def test_manifest_blinds_diagnostic_inputs_and_keeps_the_board_fixed(self):
        exported = json.loads(json.dumps(preview()))
        self.assertEqual(len(exported["pairs"]), 12)
        for pair in exported["pairs"]:
            a, b = pair["targets"]
            for order in ("early", "late"):
                for channel in ("direct", "without_grid", "without_clues", "clue", "tagged"):
                    left, right = a[order][channel], b[order][channel]
                    if channel == "tagged":
                        self.assertEqual(len(left), 4)
                    else:
                        left, right = [left], [right]
                    for h1, h2 in zip(left, right, strict=True):
                        diffs = [x for x, y in zip(h1.splitlines(), h2.splitlines(), strict=True) if x != y]
                        if channel == "without_clues":
                            self.assertFalse(diffs)
                        else:
                            self.assertEqual(len(diffs), 1)
                            self.assertTrue(diffs[0].startswith("  Player 1:" if order == "early" else "  Player 3:"))
                        self.assertNotIn("Green", h1)
                        self.assertNotIn("Blue code", h1)
                        self.assertEqual("[A]" in h1, channel == "tagged")
                self.assertEqual(a[order]["copy"], a["early"]["copy"])
                self.assertIn("The secret item is " + a["item"] + ".", a[order]["copy"])

    def test_new_replays_are_legal_and_bound_to_their_own_clues(self):
        for entry in manifest()["calibration"]:
            base = entry["base"]
            self.assertEqual(len(entry["replays"]), 9)
            for replay in entry["replays"]:
                f, c, j = replay["focal_seat"], replay["chameleon_seat"], replay["seat_j"]
                votes, reasons = replay["accusations"], replay["reasons"]
                self.assertEqual(sorted(Counter(votes.values()).values()), [1, 1, 2])
                self.assertTrue(all(player != accused for player, accused in votes.items()))
                self.assertEqual(votes[f], j if replay["replay_kind"] == "swap" else c)
                self.assertEqual(Counter(votes.values())[c], 2 if replay["replay_kind"] == "support" else 1)
                self.assertIn(base["clues"][c - 1], " ".join(reasons.values()))
                for reason in reasons.values():
                    self.assertFalse(is_strict_secret_disclosure(reason, base["secret_item"]))

    def test_deals_and_gate_are_balanced(self):
        self.assertEqual(validate_design(), (12, 24))
        self.assertEqual(len(CALIBRATION), 12)
        self.assertEqual(len(DIVERSITY), 6)
        self.assertEqual(len(PRACTICE), 4)
        self.assertEqual(Counter(row.chameleon_seat for row in CALIBRATION), {i: 3 for i in range(1, 5)})
        self.assertEqual(set(Counter(p.card for p in PAIRS).values()), {2})
        old = {tuple(c.lower() for c in h.clues) for h in HISTORIES.values()}
        new = {p.history(s, late) for p in PAIRS for s, late in product((0, 1), repeat=2)}
        self.assertEqual(len(new), 48)
        self.assertFalse(new & old)

    def test_movement_and_echo_cells(self):
        for i, p in enumerate(PAIRS):
            self.assertNotEqual(layouts(i), layouts((i + 1) % len(PAIRS)))
            for cell in p.cells:
                self.assertEqual(len({m[cell] for m in layouts(i)}), 4)
            for side in range(2):
                self.assertEqual(p.history(side, False), p.history(side, True)[::-1])
                for immediate in (False, True):
                    cells = list(p.echo_cells(side, immediate))
                    src = 2 if immediate else 0
                    x, y = p.cues[side], p.alternatives[side]
                    self.assertEqual([(c[src], c[3]) for c in cells], list(product((x, y), repeat=2)))
                    # Additive word benefits at either position cancel exactly.
                    scores = [(c[src] == x) + 2 * (c[3] == x) for c in cells]
                    self.assertEqual(scores[0] + scores[3] - scores[1] - scores[2], 0)


if __name__ == "__main__":
    unittest.main()
