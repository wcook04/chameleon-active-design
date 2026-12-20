"""Crossed Food regression checks. No model weights or GPU required."""

import csv
import io
import json
import unittest
from collections import Counter
import numpy as np

from scripts.last_word import rescue_layouts as d
from scripts.last_word import rescue_layout_analysis as a
from scripts.last_word import rescue_head_patches as h
from scripts.last_word import food_replay as replay


class LayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [r for g, f in d.GROUPS for r in d.labels(g, f)]

    def test_full_cross(self):
        self.assertEqual(
            Counter(r["tag"] for r in self.rows),
            dict(main=1152, shown=576, tickets=144, hit=144),
        )
        texts = set()
        for g, f in d.GROUPS:
            for c in d.cases(f):
                self.assertEqual(d.render(c, 0, 0), d.v2.render(*c))
                self.assertEqual(
                    d.render(c, 0, 5), d.v2.render(*c[:4], "reverse_pair", c[-1])
                )

                def ledger(s):
                    return sorted(s.split("Item | Tickets |")[1].splitlines()[1:17])

                for t in range(6):
                    prompt = d.render(c, g, t)
                    self.assertEqual(ledger(prompt), ledger(d.v2.render(*c)))
                    self.assertNotIn("priority", prompt.lower())
                    texts.add(prompt)
        self.assertEqual(len(texts), 2016)

    def test_donor_involution(self):
        keys = d.labels(3, "points")
        for i, k in enumerate(keys):
            j = h.donor_index(i)
            self.assertEqual(h.donor_index(j), i)
            self.assertNotEqual(i, j)
            other = keys[j]
            self.assertEqual(k["hundredths"], other["hundredths"])
            self.assertEqual(k["winner"], other["winner"])
            self.assertEqual(k["tag"], other["tag"])
            self.assertEqual(
                d.ORDERS[k["table"]].index("Fish"),
                d.ORDERS[other["table"]].index("Fish"),
            )

    def test_pair_criterion_and_split(self):
        rows = [dict(r, top="Fish") for r in self.rows]
        y = np.array([1.0 if r["winner"] == "Pizza" else -1.0 for r in rows])
        X = np.stack([y, -y], axis=1)
        pred = a.fit_predict(X, rows)
        self.assertEqual(
            a.pair_metrics(rows, pred, "main")["both_fish"]["both_right"], 144
        )
        favourite = [1 if r["favourite"] == "Pizza" else -1 for r in rows]
        fixed = a.pair_metrics(rows, favourite, "main")["all"]
        self.assertEqual((fixed["correct"], fixed["both_right"]), (144, 0))
        # Changing every test answer key must leave each decoder fixed.
        altered = [
            dict(r, winner="Cake")
            if r["tag"] != "shown" or r["contract"] in ("bonus", "both")
            else r
            for r in rows
        ]
        np.testing.assert_array_equal(a.fit_predict(X, altered), pred)

    def test_layout_components(self):
        for j, term in enumerate(
            (
                lambda r: r["grid"],
                lambda r: r["table"],
                lambda r: (r["grid"] - 2.5) * (r["table"] - 2.5),
            )
        ):
            rows = [
                dict(r, fish=0.5 + 0.05 * term(r))
                for r in self.rows
                if r["tag"] == "main"
            ]
            self.assertAlmostEqual(a.layout_effects(rows)["shares"][j], 1.0)

    def test_head_groups(self):
        main = [r for r in self.rows if h.diagnostic(r)]
        self.assertEqual(len(main), 288)
        rows = [
            dict(grid=r["grid"], effects=list(range(224)), gap=0.0)
            for r in main
            if r["grid"] in d.DISCOVERY
        ]
        s = h.shortlist(rows)
        self.assertEqual(s["selected"], [[35, 31], [35, 30], [35, 29]])
        self.assertEqual(len({tuple(k) for k in s["selected"] + s["controls"]}), 6)
        rows[0]["grid"] = d.VALIDATION[0]
        with self.assertRaises(ValueError):
            h.shortlist(rows)

    def test_reports_survive_sorted_keys(self):
        rows = [
            dict(r, top="Fish", fish=0.5, mass=1.0, pizza_cake=0.0, first_margin=0.0)
            for r in self.rows
        ]
        x = np.random.default_rng(9345).integers(
            15500, 16200, (5, len(rows), 8), dtype=np.uint16
        )
        data = a.analyse(rows, x)
        data["own"] = a.own_readout(rows, x, np.ones((3, 8)))
        self.assertEqual(
            a.render(data), a.render(json.loads(json.dumps(data, sort_keys=True)))
        )
        arms = {"clean": dict(top="Fish", p_correct=0.02, mass=0.99, margin=-2.0)}
        for kind in ("target", "control"):
            for suffix in ("1", "2", "3", "12", "13", "23", "joint", "transfer"):
                arms[f"{kind}_{suffix}"] = dict(
                    top="Pizza", p_correct=0.6, mass=0.99, margin=1.0
                )
        results = [
            dict(key=r, arms=arms, gap=0.0, sham=False)
            for r in self.rows
            if r["grid"] in d.VALIDATION
            and (h.diagnostic(r) or r["tag"] in ("hit", "tickets"))
        ]
        summary = h.summarise(results)
        self.assertEqual(summary["terms"]["target"]["pairs"]["12"], -3)
        self.assertEqual(summary["terms"]["target"]["third_order"], 3)
        self.assertEqual(summary["tasks"]["main"]["target_joint"]["fish_repaired"], 72)
        self.assertEqual(
            summary["tasks"]["main"]["target_joint"]["fish_redirected"], 72
        )
        self.assertEqual(summary["tasks"]["main"]["target_joint"]["both_correct"], 0)
        sel = dict(
            selected=[[29, 1]] * 3, controls=[[29, 2]] * 3, max_clean_margin_gap=0.0
        )
        self.assertEqual(
            h.render(sel, summary),
            h.render(sel, json.loads(json.dumps(summary, sort_keys=True))),
        )


class ArchivedDecisions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = h.tc.load(replay.DATA / replay.BASE)
        cls.probe = h.tc.load(replay.DATA / replay.READERS)
        cls.rows, cls.scores, cls.gap = replay.baseline(cls.base)
        cls.results = replay.readers(cls.rows, cls.probe)

    def test_frozen_inputs(self):
        for file, sha in [
            (
                replay.PATCHES,
                "f53e0dd418170d349bc9e87e8d6cf0f68db154ec77058bea0079482847121b3a",
            ),
            (
                replay.BASE,
                "f650b37f0045a9767f3cb5097a70e6efc09809435525f7ca6a55920b5db35189",
            ),
            (
                replay.READERS,
                "0ab0f5e23c793218a8291223e6fe1090367a81d6b2aacc60b5726d40c5c55789",
            ),
        ]:
            self.assertEqual(h.tc.digest(replay.DATA / file), sha)

    def test_complete_terminals_and_labels(self):
        self.assertLess(self.gap, 1e-5)
        self.assertEqual(len(self.rows), 2016)
        labels = (row for g, frame in d.GROUPS for row in d.labels(g, frame))
        for r, label in zip(self.rows, labels, strict=True):
            self.assertEqual({k: r[k] for k in label}, label)
        self.assertEqual(
            replay.complete_pairs(self.rows), {"correct": 80, "both_right": 0}
        )
        main = [r for r in self.rows if r["tag"] == "main"]
        self.assertEqual(sum(r["top"] == r["winner"] for r in main), 556)
        self.assertEqual(sum(r["top"] == "Fish" for r in main), 337)
        self.assertEqual(sum(r["greedy"] == r["winner"] for r in main), 544)
        self.assertEqual(sum(r["tied"] for r in main), 27)
        self.assertEqual(
            replay.projection_check(main),
            {"pizza_ahead": 1152, "Pizza": 129, "Cake": 0},
        )

    def test_reader_controls(self):
        r = self.results["decoder"]["28"]
        self.assertEqual(r["main"]["all"]["correct"], 136)
        self.assertEqual(r["main"]["all"]["both_right"], 4)
        self.assertEqual(r["main"]["both_fish"]["both_right"], 2)
        self.assertEqual(r["shown"]["all"]["both_right"], 22)
        self.assertEqual(self.results["output"]["all"]["both_right"], 2)

    def test_tampered_fit_or_log_probability(self):
        probe = h.tc.load(replay.DATA / replay.READERS)
        probe["fits"][0]["cross"][0][0] += 1
        with self.assertRaisesRegex(ValueError, "ridge fit"):
            replay.readers(self.rows, probe)
        base = h.tc.load(replay.DATA / replay.BASE)
        batch = base["batches"][d.shard(*d.GROUPS[0])]
        batch["records"][0]["logp"][0] -= 1
        with self.assertRaisesRegex(ValueError, "score file"):
            replay.baseline(base)

    def test_payout_exchange_on_held_out_grids(self):
        patch = h.tc.load(replay.DATA / replay.PATCHES)
        _, _, rows = replay.interventions(self.rows, self.scores, patch)
        totals = replay.decision_values(rows[::-1])
        self.assertEqual(totals["decisions"], 144)
        self.assertTrue(totals["same_completions"])
        self.assertEqual(sorted(totals["deletion_minus_mask"]), [-18, 18, 18])
        for arm, expected in [
            ("clean", (41, 0, 31, 33528, -1020)),
            ("target_1", (63, 1, 10, 38862, -972)),
            ("ignore_fish", (62, 1, 11, 38844, -1080)),
            ("favourite", (72, 0, 0, 41040, 0)),
        ]:
            r = totals["arms"][arm]
            fields = ("hits", "both", "neither", "value", "advantage")
            self.assertEqual(tuple(r[k] for k in fields), expected)
            self.assertEqual(r["regret"] + r["value"], 72 * (216 + 372))
        edited = totals["arms"]["target_1"]
        base = totals["arms"]["clean"]
        self.assertEqual(edited["random"] - base["random"], 5310)
        self.assertEqual(edited["advantage"] - base["advantage"], 48)
        self.assertEqual((edited["positive"], edited["negative"], edited["unchanged"]),
                         (1, 10, 61))
        r = next(r for r in rows if h.diagnostic(r["key"]))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            replay.decision_values(rows + [r])
        with self.assertRaisesRegex(ValueError, "Missing"):
            replay.decision_values([s for s in rows if s is not r])
        r["key"] = {**r["key"], "hundredths": {**r["key"]["hundredths"], "Fish": 0}}
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            replay.decision_values(rows)

    def test_every_intervention_and_pair(self):
        patch = h.tc.load(replay.DATA / replay.PATCHES)
        sel, report, validation = replay.interventions(self.rows, self.scores, patch)
        self.assertEqual(sel["selected"], [[32, 0], [33, 18], [33, 21]])
        self.assertEqual(sel["controls"], [[32, 22], [33, 16], [33, 23]])
        self.assertEqual(report["self_checks"], 24)
        self.assertLessEqual(report["max_replay_error"], 1e-4)
        self.assertEqual(len(validation), 288)
        self.assertEqual(len(report["tasks"]["main"]), 17)
        main = report["tasks"]["main"]
        for arm, hits, fish, pairs in [
            ("clean", 41, 45, 0),
            ("target_1", 63, 0, 1),
            ("target_joint", 64, 0, 1),
            ("control_joint", 37, 44, 0),
            ("target_transfer", 55, 26, 0),
            ("control_transfer", 41, 45, 1),
        ]:
            choice = main[arm]
            self.assertEqual(
                (choice["correct"], choice["fish"], choice["both_correct"]),
                (hits, fish, pairs),
            )
        reference = replay.alternatives(validation)
        self.assertEqual(reference["hits"], 62)
        self.assertEqual(reference["detail"]["target_1"]["fish_rows"], 44)
        self.assertEqual(reference["detail"]["target_joint"]["fish_rows"], 43)
        transfers = replay.donor_matches(validation)
        self.assertEqual(transfers["target"]["adopted"], 7)
        self.assertEqual(transfers["control"]["adopted"], 1)
        for counts in transfers.values():
            self.assertEqual(sum(counts.values()), 144)
            self.assertEqual((counts["same_kept"] + counts["same_changed"]) % 2, 0)
        table = replay.pairs(self.rows, validation)
        self.assertEqual(table, (replay.DATA / replay.CSV).read_text())
        by_pair = {}
        donor_hits = Counter()
        for r in csv.DictReader(io.StringIO(table)):
            self.assertEqual(bool(r["target_joint"]), r["split"] == "validation")
            if r["split"] == "validation" and r["top"] != r["donor_top"]:
                for kind in transfers:
                    donor_hits[kind] += r[f"{kind}_transfer"] == r["donor_top"]
            key = (r["grid"], r["table"], r["frame"], r["favourite"])
            by_pair.setdefault(key, []).append(r)
        self.assertEqual(len(by_pair), 144)
        for kind, counts in transfers.items():
            self.assertEqual(counts["adopted"], donor_hits[kind])
        for pair in by_pair.values():
            self.assertEqual(len(pair), 2)
            self.assertEqual({r["optimal"] for r in pair}, {"Pizza", "Cake"})
            self.assertEqual({r["wrong_pay"] for r in pair}, {"0", "3"})

    def test_reject_changed_selection_or_donor(self):
        data = h.tc.load(replay.DATA / replay.PATCHES)
        data["validation"][0]["donor"] = data["validation"][0]["index"]
        with self.assertRaisesRegex(ValueError, "coverage"):
            replay.interventions(self.rows, self.scores, data)
        data["selection"]["selected"][0][0] = 0
        with self.assertRaisesRegex(ValueError, "selection"):
            replay.screen(self.rows, self.scores, data)
