"""Small finite experiments with verifiable optimum decisions and completions."""

import itertools
import math
import unittest

import numpy as np

from chameleon_active_design.free_play import choice_frontier, display
from chameleon_active_design.order_evidence import (
    calibrated_name_tv,
    comparisons,
    evidence_law,
    first_constraint,
    prefix_bound,
    prefix_curve,
    single_prefix,
    witness,
)


class TestPrefixDecision(unittest.TestCase):
    def test_end_does_not_break_spelling(self):
        for text in (
            "",
            " ",
            " ice",
            "can't",
            " hello.",
            " foo-",
            "a'",
            "x-1",
            "¿",
            "x--",
            "’x",
            "_x",
            "23:",
            "x\n",
        ):
            rule = first_constraint(text)
            for suffix in (
                "",
                "s",
                "ab",
                "-s",
                "'s",
                "’s",
                "_new",
                "श",
                "œ",
                " +y",
                "💡",
            ):
                word = display(text + suffix, False)["word"]
                if rule.endswith("|"):
                    self.assertEqual(word, rule[:-1])
                else:
                    self.assertTrue(word.startswith(rule))
        self.assertEqual(first_constraint("stop", True), "#")
        self.assertEqual(first_constraint(" �"), "")
        self.assertEqual(first_constraint(" blue_"), "blue|")

    def test_common_prefix_may_hide_all_change(self):
        q = [[0.5, 0.5]] * 2
        d = prefix_bound(q, {"sun": 1.0}, {"sunny|": 1.0})
        self.assertAlmostEqual(d["word_gap_prefix"], 0.0)
        d = prefix_bound(q, {"sun|": 1.0}, {"sunny|": 1.0})
        self.assertAlmostEqual(d["word_gap_prefix"], 0.5)
        left = {"red": 0.7, "": 0.3}
        right = {"blue": 0.7, "": 0.3}
        self.assertAlmostEqual(prefix_bound(q, left, right)["word_tv_prefix"], 0.4)
        self.assertAlmostEqual(single_prefix(left, right)["advantage"], 0.4)

    def test_exhaust_every_visible_decision(self):
        # A branch has exact answers and open masses at different depths.
        # c| and b| also permit the complements of occupied child sets.
        rng = np.random.default_rng(84461)
        leaves = ["a|", "ab|", "aa|", "c|", "b|", "#"]
        atoms = ["a|", "ab|", "aa|", "a", "c|", "#", ""]
        decisions = [
            {w for w, take in zip(leaves, yes) if take}
            for yes in itertools.product([0, 1], repeat=len(leaves))
        ]

        def accuracy(event, a, b, p):
            forced = sum(
                x
                for k, x in a.items()
                if all(w in event for w in leaves if w.startswith(k))
            )
            possible = sum(
                x
                for k, x in b.items()
                if any(w in event for w in leaves if w.startswith(k))
            )
            return p * forced + (1 - p) * (1 - possible)

        for _ in range(35):
            a, b = [
                dict(zip(atoms, r)) for r in rng.dirichlet(np.ones(len(atoms)), size=2)
            ]
            priors = [0.0, 0.5, 1.0, rng.random()]
            for p, s in zip(priors, prefix_curve(a, b, priors)):
                optimum = max(accuracy(d, a, b, p) for d in decisions)
                self.assertAlmostEqual(s, optimum)
                rule = witness(a, b, p)
                event = {w for w in leaves if any(w.startswith(k) for k in rule)}
                self.assertAlmostEqual(s, accuracy(event, a, b, p))

    def test_probability_bounds_hold_for_completed_paths(self):
        rng = np.random.default_rng(1027)
        tokens = [" sea", " sea!", " seaweed", " ", "ocean", ""]
        for _ in range(60):
            p = rng.dirichlet(np.ones(len(tokens)), size=2)
            q = rng.dirichlet(np.ones(4), size=2)
            complete, partial = [], []
            for row in p:
                words = {}
                endings = {j: rng.random() for j in range(5)}
                partial.append(
                    evidence_law(range(6), row, 5, tokens.__getitem__, endings)
                )
                for j, text in enumerate(tokens):
                    end = endings.get(j, 1.0)
                    for suffix, prob in [("", end), ("s", 1 - end)]:
                        w = display(text + suffix, False)["word"]
                        words[w] = words.get(w, 0.0) + row[j] * prob
                complete.append(words)
            keys = sorted(set(complete[0]) | set(complete[1]))
            w = np.array([[v.get(k, 0.0) for k in keys] for v in complete])
            actual = choice_frontier(q, w)
            lower = prefix_bound(q, *partial)
            self.assertLessEqual(lower["word_gap_prefix"], actual["token_gap"] + 1e-10)
            self.assertLessEqual(lower["word_tv_prefix"], actual["token_tv"] + 1e-10)
            self.assertLessEqual(
                single_prefix(*partial)["advantage"], lower["word_tv_prefix"] + 1e-10
            )

    def test_power_calibration_encloses_all_sampled_betas(self):
        rng = np.random.default_rng(449)
        for case in range(25):
            q = rng.dirichlet(np.ones(16), size=2)
            if case % 2 == 0:
                q[:, 0] = q[:, 1] = 0.6
                q /= q.sum(1, keepdims=True)
            u = calibrated_name_tv(q, 128)
            beta = np.geomspace(1e-12, 1e12, 501)
            w = (q / q.max(axis=1, keepdims=True)) ** beta[:, None, None]
            z = w / w.sum(2, keepdims=True)
            best = abs(z[:, 0] - z[:, 1]).sum(1).max() * 0.5
            self.assertLessEqual(best, u["upper"] + 1e-10)
            self.assertLessEqual(u["attained"], u["upper"] + 1e-10)
        self.assertEqual(calibrated_name_tv([[0.5, 0.5]] * 2)["upper"], 0.0)

    def test_sufficient_one_draw_and_two_draw_examples(self):
        q = np.array([[0.8, 0.2], [0.2, 0.8]])
        p = (q[:, :, None] * q[:, None, :]).reshape(2, -1)
        a, b = [{str(i) + "|": v for i, v in enumerate(r)} for r in p]
        d = comparisons(q, p, a, b)
        self.assertGreater(d["word_gap_prefix"], 0.01)
        self.assertLess(d["two_draw_gap_lower"], 1e-12)
        self.assertLessEqual(d["uniform_temperature_lower"], 1e-12)
        for law in [{"a": 0.8}, {"b": -1.0, "": 2.0}, {"a": math.nan}]:
            with self.assertRaises(ValueError):
                prefix_curve(law, b, [0.5])

    def test_analyzer_is_read_only_and_uses_verified_replays(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from scripts.last_word import open_table as game, order_analysis as diagnostic

        spec = game.spec_for("opening-smoke", 1, 127, "synthetic")
        with TemporaryDirectory() as d:
            root = Path(d)
            game.execute(root, spec, "opening", game.Fixture, math.inf)
            with self.assertRaisesRegex(ValueError, "complete order"):
                diagnostic.compare_panel(root, None)
            game.execute(root, spec, "order", game.Fixture, math.inf)
            before = {f: f.read_bytes() for f in root.rglob("*.json")}
            analysis = diagnostic.compare_panel(root, None)
            self.assertEqual(analysis["blocks"], 1)
            self.assertEqual(before, {f: f.read_bytes() for f in root.rglob("*.json")})
            self.assertLess(
                analysis["totals"]["repeat"]["equal_family"]["word_gap_prefix"], 1e-10
            )
            with self.assertRaisesRegex(ValueError, "tokenizer"):
                diagnostic.decoder(root / "manifest.json")

    def test_archive_is_terminal_and_has_no_new_speech(self):
        from scripts.last_word.order_analysis import archive

        groups = archive()["arms"]
        self.assertEqual(
            groups["clean"]["above_one_point"],
            {"token_gap": 19, "two_draw_gap_lower": 17, "uniform_temperature_lower": 8},
        )
        for vals in groups.values():
            self.assertEqual(len(vals["pairs"]), 24)
            for r in vals["pairs"]:
                self.assertGreaterEqual(r["token_gap"] + 1e-10, r["two_draw_gap_lower"])
                self.assertGreaterEqual(
                    r["token_gap"] + 1e-10, r["uniform_temperature_lower"]
                )

    def test_adverse_bound_handles_copies_and_unlisted_responses(self):
        from chameleon_active_design.order_evidence import (
            adverse_comparison,
            mask_copies,
        )

        a = {"B": 0.2, "Beef|": 0.2, "bread": 0.2, "beefy": 0.3, "#": 0.1}
        masked = mask_copies(a, {"beef"})
        self.assertAlmostEqual(masked[""], 0.8)
        self.assertAlmostEqual(masked["bread"], 0.2)
        left = dict(q=np.array([0.8, 0.2]), mass=0.9, atoms={"bus": 1.0})
        right = dict(q=np.array([0.8, 0.2]), mass=0.7, atoms={"sea": 1.0})
        d = adverse_comparison(left, right, set())
        self.assertAlmostEqual(d["initial_accuracy_floor"], 1.0)
        self.assertAlmostEqual(d["private_accuracy_ceiling"], 0.65)
        self.assertAlmostEqual(d["private_ten_ceiling"], 1 - 0.7**10 / 2)
        self.assertAlmostEqual(d["initial_excess_over_ten"], 0.7**10 / 2)
        self.assertAlmostEqual(
            adverse_comparison(left, right, {"bus"})["robust_word_gap"], 0.0
        )

    def test_extremal_conditioning_for_every_pairing(self):
        from chameleon_active_design.order_evidence import (
            event_range,
            event_contrast,
            shared_name,
        )

        self.assertEqual(
            event_range({"a": 0.2, "abc": 0.5, "q": 0.3}, ["ab"]), (0.5, 0.7)
        )
        rng = np.random.default_rng(123)
        for _ in range(50):
            p = rng.dirichlet(np.ones(6), size=2)
            laws = [{str(i) + "|": x for i, x in enumerate(row)} for row in p]
            m = rng.uniform(0.25, 1.0, 2)
            result = event_contrast(laws[:1], laws[1:], m)
            # For point displays one can fill common capacity first,
            # then use the remaining disjoint capacities.
            a, b = p / m[:, None]
            sharp = max(0.0, 1.0 - np.minimum(a, b).sum())
            self.assertAlmostEqual(result["lower"], sharp)
        for masses in [[0.0, 1.0], [0.5], [-1.0, 0.5], [1.1, 1.0], [math.nan, 1.0]]:
            with self.assertRaises(ValueError):
                event_contrast(laws[:1], laws[1:], masses)
        data = [dict(mass=1.0, q=x) for x in [[1.0, 0.0], [0.0, 1.0]]]
        self.assertIsNone(shared_name(data, laws)["index"])

    def test_interactions_need_a_common_event(self):
        from chameleon_active_design.order_evidence import (
            event_contrast,
            order_interaction,
        )

        def make(x):
            return dict(
                q=np.array([1.0]),
                mass=1.0,
                p=np.array([x, 1.0 - x]),
                atoms={"ab": x, "cd": 1.0 - x},
            )

        base = [make(0.8), make(0.4)]
        shifted = [make(0.7), make(0.3)]
        self.assertAlmostEqual(
            order_interaction(base, shifted, set())["word"]["lower"], 0.0
        )
        flipped = order_interaction(base, base[::-1], set())
        for key in ("word", "within_name"):
            self.assertAlmostEqual(flipped[key]["lower"], 0.8)
        self.assertAlmostEqual(flipped["first_token"], 0.8)
        rng = np.random.default_rng(733)
        for _ in range(50):
            m = rng.uniform(0.6, 1.0, 4)
            a, b = rng.dirichlet(np.ones(5), size=(2, 4))
            p = m[:, None] * a + (1 - m[:, None]) * b
            # Make one start fully ambiguous. Known names can have arbitrary couplings.
            laws = [{k: x for k, x in zip(["", "a", "b", "c", "d"], r)} for r in p]
            result = event_contrast(laws[:2], laws[2:], m)
            actual = np.abs(a[:2].sum(0) - a[2:].sum(0)).sum() / 2
            self.assertLessEqual(result["lower"], actual + 1e-10)

    def test_six_orders_additive_projection(self):
        from chameleon_active_design.order_evidence import six_orders

        rng = np.random.default_rng(15)
        for _ in range(15):
            grid = rng.normal(size=(3, 3, 7))
            permutations = list(itertools.permutations(range(3)))
            z = np.array([grid[range(3), order].sum(0) for order in permutations])
            q = np.exp(z)
            q /= q.sum(1, keepdims=True)
            self.assertAlmostEqual(six_orders(q)["additive_upper"], 0.0)
            # Construct data with a known exact optimizer q by adding a
            # small signed residual orthogonal to every position score.
            d = rng.normal(size=7)
            d -= d.mean()
            d *= 0.6 * q.min() / abs(d).max()
            p = q + np.array([1, -1, -1, 1, 1, -1])[:, None] * d
            exact = (p * np.log2(p / q)).sum() / 6
            obs = six_orders(p)
            self.assertLessEqual(obs["additive_lower"], exact + 1e-12)
            self.assertGreaterEqual(obs["additive_upper"], exact - 1e-12)
            self.assertLess(obs["additive_upper"] - obs["additive_lower"], 1e-10)
            for i, key in enumerate(["first_known", "middle_known", "last_known"]):
                fitted = np.array(
                    [
                        p[[v[i] == u[i] for v in permutations]].mean(0)
                        for u in permutations
                    ]
                )
                self.assertAlmostEqual(obs[key], (p * np.log2(p / fitted)).sum() / 6)
        p = np.array(
            [[0.8, 0.2], [0.2, 0.8], [0.2, 0.8], [0.8, 0.2], [0.8, 0.2], [0.2, 0.8]]
        )
        self.assertAlmostEqual(
            six_orders(p)["additive_lower"], 0.8 * math.log2(1.6) + 0.2 * math.log2(0.4)
        )
        with self.assertRaises(ValueError):
            six_orders(p[:4])

    def test_information_integral_is_conservative(self):
        from chameleon_active_design.order_evidence import order_bits

        rng = np.random.default_rng(1453)
        for p in [
            *rng.dirichlet(np.ones(5), size=(30, 2)),
            np.eye(2),
            np.ones((2, 3)) / 3,
        ]:
            laws = [{str(i) + "|": x for i, x in enumerate(row)} for row in p]
            d = order_bits(*laws, p, bins=512)
            x = p > 0.0
            exact = (
                p[x] * np.log2(p[x] / np.broadcast_to(p.mean(0), p.shape)[x])
            ).sum() / 2
            self.assertAlmostEqual(d["private_upper"], exact)
            self.assertLessEqual(d["word_lower"], exact + 1e-10)
            self.assertGreaterEqual(d["word_lower"], exact - 1e-4)
            self.assertAlmostEqual(
                order_bits(*laws, p * 0.7)["private_upper"], 0.3 + 0.7 * exact
            )
        self.assertAlmostEqual(
            order_bits({"": 1.0}, {"a": 1.0}, np.eye(2))["word_lower"], 0.0
        )
