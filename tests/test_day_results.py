"""Tests for the completed comparisons in the interrupted December experiment."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest

from scripts.last_word.day_results import (
    ARMS, BASE, BOOST, ZERO, DEFAULT, PARTIAL, analyze, controls, paired_outcomes, render_cases,
)
from scripts.last_word.run_v3_part_a import summarize_part_a


class DayEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report, cls.cases = analyze(DEFAULT)
        cls.main = cls.report["arms"]

    def test_snapshot_and_tables(self):
        self.assertEqual(self.report, json.loads((DEFAULT / "summary.json").read_text()))
        self.assertEqual(render_cases(self.cases), (DEFAULT / "choices.csv").read_text())
        self.assertEqual(self.report["raw_sha256"],
                         "b1ad0b355ca4e840850c2aeecbaa99f32d08364ecb5f63f81bf3aeb886e816f8")
        self.assertEqual(len(self.cases[PARTIAL]), 20)
        self.assertNotIn(PARTIAL, self.report["measures"]["direct"])

    def test_both_sides_on_the_full_board(self):
        for arm, counts in [(ZERO, (7, 11, 6)), (BASE, (12, 9, 3)), (BOOST, (15, 8, 1))]:
            outcomes = paired_outcomes(self.cases[arm][::-1])
            board = outcomes["board"]
            self.assertEqual(tuple(board[k] for k in ("both", "one", "neither")), counts)
            self.assertEqual(board["hits"], self.main[arm]["groups"]["all"]["hit"])
            self.assertEqual(outcomes["rival"]["both"], 11 if arm == ZERO else 19)
            scores = self.main[arm]["groups"]["all"]
            self.assertAlmostEqual(outcomes["loss"]["advantage"], scores["D"])
            self.assertAlmostEqual(outcomes["loss"]["random"], scores["nll"] + scores["D"]/2)
        before, after = (paired_outcomes(self.cases[k])["loss"] for k in (BASE, BOOST))
        self.assertAlmostEqual(after["random"] - before["random"], 0.6227873655)
        rows = self.cases[BASE]
        with self.assertRaisesRegex(ValueError, "incomplete"):
            paired_outcomes(rows[1:])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            paired_outcomes(rows + rows[:1])

    def test_all_competitors(self):
        from scripts.last_word.day_results import render_rivals
        text = render_rivals(DEFAULT)
        self.assertEqual(text, (DEFAULT / "rivals.csv").read_text())
        rows = list(csv.DictReader(io.StringIO(text)))
        self.assertEqual(len(rows), 720)
        self.assertEqual(sum(r["designated"] == "True" for r in rows), 48)
        changes = [r for r in rows if r["pair_change"] != "unchanged"]
        self.assertFalse(any(r["designated"] == "True" for r in changes))
        self.assertEqual(sum(r["pair_change"] == "gained" for r in changes), 23)
        self.assertEqual(sum(r["pair_change"] == "lost" for r in changes), 2)
        fixed = [r for r in changes if r["board_change"] == "fixed"]
        self.assertEqual(len(fixed), 5)
        self.assertEqual({r["competitor"] for r in fixed},
                         {"Chicken", "Pizza", "Titanic", "Beauty and the Beast", "Hamilton"})

    def test_compare_original_scoring_implementation(self):
        def read(folder):
            paths = (DEFAULT / "records" / "part_a" / folder).glob("*.json")
            return [json.loads(p.read_text())["payload"] for p in sorted(paths)]
        original = summarize_part_a({arm: read(arm) for arm in ARMS}, read("boost_controls_19"))
        for arm in ARMS:
            record = original["clean"] if arm == BASE else original["comparisons"][arm]
            g = self.main[arm]["groups"]["all"]
            self.assertAlmostEqual(g["D"], record["D_equal_family"]["overall"])
            self.assertEqual(g["hit"], record["totals_48"]["direct_top_hits"])
            self.assertAlmostEqual(g["nll"], record["totals_48"]["mean_target_log_loss"])
            self.assertEqual(g["exact"], record["totals_48"]["greedy_hits"])
            self.assertEqual(g["truncated"] + g["tie"] + g["off_board"], 0)
        self.assertEqual(original["matched_boost_controls_19"]["directional_rank_ties_against"], 1)
        self.assertTrue(all(v["rank"] == 1 for v in self.report["exclude"].values()))

    def test_pair_identity_and_changes(self):
        clean, doubled = self.cases[BASE], self.cases[BOOST]
        self.assertEqual([r["rival_margin"] > 0 for r in clean], [r["rival_margin"] > 0 for r in doubled])
        self.assertEqual(sum(r["rank"] == 2 for r in clean), 7)
        self.assertEqual(sum(r["hit"] for r in self.cases[ZERO]), 25)
        self.assertEqual(sum(r["hit"] for r in clean), 33)
        self.assertEqual(sum(r["hit"] for r in doubled), 38)
        self.assertEqual(len(self.main[BOOST]["changed"]), 7)
        for a, b in zip(clean, doubled, strict=True):
            self.assertTrue(a["agree"] and b["agree"])
            if a["hit"] != b["hit"]:
                self.assertEqual((a["rank"], b["rank"]), (2, 1))
                self.assertNotIn(a["top"], (a["target"], a["rival"]))
        self.assertTrue(all(a["loss"] > b["loss"] for a, b in
                            zip(self.main[BASE]["pairs"], self.main[BOOST]["pairs"], strict=True)))

    def test_loss_contributions_and_tag_ties(self):
        x = self.main[BOOST]
        for mode, branch in (("direct", "direct"), ("letters", "all_maps")):
            parts = x[mode + "_loss_change"]
            expected = self.report["measures"][branch][BOOST]["change_vs_clean"]["target_loss"]
            self.assertAlmostEqual(sum(parts.values()), expected)
        self.assertLess(x["direct_loss_change"]["0_to_0"], 0)
        self.assertGreater(x["letters_loss_change"]["0_to_0"], 0)
        self.assertEqual(x["tags"]["ties"], 15)
        self.assertEqual(x["tag_transitions"], {"1_to_1": 34, "0_to_1": 24, "0_to_0": 134})
        self.assertEqual(self.main[ZERO]["copies"]["text"], 24)

    def test_control_identity_and_raw_odds(self):
        with TemporaryDirectory() as tmp:
            sub = Path("records/part_a/boost_controls_19")
            copytree(DEFAULT / sub, Path(tmp) / sub)
            info = json.loads((DEFAULT / "manifest.json").read_text())
            path = next((Path(tmp) / sub).glob("*.json"))
            rec = json.loads(path.read_text())
            rec["payload"]["pairs"][0]["L_by_history"]["side0_late"] += 1
            path.write_text(json.dumps(rec))
            with self.assertRaisesRegex(ValueError, "inconsistent measurements"):
                controls(Path(tmp), info)
            rec["payload"]["heads"].pop()
            path.write_text(json.dumps(rec))
            with self.assertRaisesRegex(ValueError, "control edit mismatch"):
                controls(Path(tmp), info)


class OpenWordRecount(unittest.TestCase):
    def test_private_answer_changes_and_spoken_word_changes_are_distinct(self):
        from scripts.last_word.day_results import open_word_comparison
        result = open_word_comparison()
        d = result["day"]
        self.assertEqual([d["responses"], d["one_content_token"], d["space_word_stop"]], [432,429,432])
        self.assertEqual([d["distinct_words"], d["multiple_observed_encodings"]], [40,0])
        self.assertEqual([d[f"name_{a}_any_word_{b}"] for a in range(2) for b in range(2)], [24,17,6,1])
        self.assertEqual([d["within_original"], d["within_doubled"], d["cross_opposite_seed"],
                          d["cross_same_seed"], d["crossed_sum"]], [37,30,66,78,1])
        fixes = [x for x in result["changed_names"] if x["corrected"]]
        self.assertEqual(len(fixes), 5)
        self.assertTrue(all(r["words_before"][1:] == r["words_after"][1:] for r in fixes))
        for key, expected in (("full", (27,4,2,46)), ("names", (29,3,4,41))):
            t = result["pilot_totals"][key]
            self.assertEqual(tuple(t[k] for k in ("catches","scoring_rescues","unscored_correct","points")),
                             expected)
        self.assertEqual(sum(g["full_minus_names_points"] for g in result["paired_verdicts"].values()),5)

    def test_saved_name_information_and_score_coarsening(self):
        from scripts.last_word.day_results import open_word_comparison
        result = open_word_comparison()["private_score_information"]
        all_rows, stable = result["all"], result["unchanged"]
        self.assertEqual((all_rows["n"], stable["n"], result["changed"]["n"]), (48, 41, 7))
        self.assertEqual((all_rows["target_gains"], stable["target_gains"]), (44, 37))
        self.assertEqual((stable["gains_at_least_one_pp"], stable["losses_at_least_one_pp"]), (14, 2))
        self.assertEqual(stable["tv_at_least_tenth"], 10)
        self.assertAlmostEqual(all_rows["median_target_delta"], .0010682728604316516)
        self.assertAlmostEqual(all_rows["mean"]["target_delta"], .09106353759830162)
        self.assertAlmostEqual(all_rows["mean"]["name_bits"], .05794360873951789)
        self.assertAlmostEqual(all_rows["mean"]["correctness_bits"], .037637843532908784)
        self.assertAlmostEqual(all_rows["equal_family"]["target_delta"], .10698052016492082)
        for row in result["rows"]:
            self.assertAlmostEqual(row["within_error_bits"] + row["correctness_bits"], row["name_bits"])
            self.assertGreaterEqual(row["within_error_bits"], -1e-12)
            self.assertGreaterEqual(row["score_tv"], abs(row["target_delta"])-1e-12)
        worst = max((x for x in result["rows"] if x["same_winner"]), key=lambda x: x["score_tv"])
        self.assertEqual((worst["pair"], worst["history"], worst["target"]), (10, "side0_late", "Mamma Mia"))
        self.assertAlmostEqual(worst["score_tv"], .5908311879687596)
        self.assertEqual([worst[k]["target_rank"] for k in ("original","doubled")], [4,5])
