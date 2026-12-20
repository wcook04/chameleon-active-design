"""Regression and identity checks for the offline analysis, without model calls."""

import json
import math
from pathlib import Path
import unittest

import numpy as np

from scripts.last_word.clue_channel import evaluate, sensitivity
from scripts.last_word.day_results import BASE, BOOST, DEFAULT, analyze, macro
from chameleon_active_design.active_design import expected_information_gain
from chameleon_active_design.clue_channel import (
    clue_tree, evidence, example, independent_secret, reader_losses, response_controls, trajectory,
)


class ClueChannelTests(unittest.TestCase):
    def test_copying_and_public_detection_can_move_in_opposite_directions(self):
        fresh, copy = [response_controls(*example(r)) for r in (0, 1)]
        self.assertAlmostEqual(fresh["uniform_word_uptake_bits"], 0.)
        self.assertAlmostEqual(copy["uniform_word_uptake_bits"], 2.)
        self.assertAlmostEqual(fresh["live_minus_replay_edit_bits"], 0.)
        self.assertAlmostEqual(fresh["same_secret_replay_edit_bits"], .5310044064)
        self.assertAlmostEqual(copy["same_secret_replay_edit_bits"], 0.)

    def test_identical_word_frequencies_different_meanings(self):
        for rate, expected in [(0, .9), (.5, .7), (1, .5)]:
            rows = trajectory(*example(rate))
            self.assertAlmostEqual(rows[0]["edit_bits_public"], 0)
            self.assertAlmostEqual(rows[0]["edit_accuracy_public"], .5)
            self.assertAlmostEqual(rows[-1]["edit_accuracy_public"], expected)
            self.assertAlmostEqual(rows[-1]["edit_accuracy_given_secret"], .9)
            self.assertAlmostEqual(rows[-1]["secret_accuracy_public"], 1 - rate / 2)
            self.assertAlmostEqual(rows[-1]["edit_bits_given_secret"],
                                   1 + .9 * math.log2(.9) + .1 * math.log2(.1))

    def test_random_conditional_policies_against_existing_information_gain(self):
        rng = np.random.default_rng(948)
        for _ in range(12):
            b = rng.dirichlet(np.ones(3), (2, 16))
            c = rng.dirichlet(np.ones(4), (16, 3))
            d = rng.dirichlet(np.ones(5), (16, 3, 4))
            rows = trajectory(b, c, d)
            null = trajectory(independent_secret(b), c, d)
            for row, control, p in zip(rows, null, clue_tree(b, c, d), strict=True):
                self.assertAlmostEqual(p.sum(), 1.)
                info = expected_information_gain(np.array([.5, .5]), 2 * p.sum(axis=1))
                self.assertAlmostEqual(info / math.log(2), row["edit_bits_public"])
                self.assertAlmostEqual(control["edit_bits_public"], rows[0]["edit_bits_public"])
                self.assertAlmostEqual(control["secret_loss_from_hidden_edit_bits"], 0.)
                self.assertGreaterEqual(row["secret_loss_from_hidden_edit_bits"], -1e-10)

    def test_crossed_readers_and_price_of_missing_policy(self):
        # A symmetric binary channel and its reversal. Later clues are constants.
        b = np.array([[[.9, .1], [.1, .9]], [[.1, .9], [.9, .1]]])
        c, d = np.ones((2, 2, 1)), np.ones((2, 2, 1, 1))
        p = clue_tree(b, c, d)[-1]
        matched = reader_losses(p, b)
        pooled = reader_losses(p, np.full_like(b, .5))
        report = evaluate(b, c, d, b)
        self.assertAlmostEqual(report["match_contrast_bits"], 1.6 * math.log2(9))
        self.assertAlmostEqual((pooled - matched).trace() / 2,
                               evidence(p)["secret_loss_from_hidden_edit_bits"])
        self.assertAlmostEqual(evaluate(b, c, d, np.full_like(b, .5))["match_contrast_bits"], 0.)

    def test_reject_invalid_channels(self):
        b, c, d = example(0)
        for invalid in (b * .5, b - .3, b * np.nan, b[:1], b[:, :0]):
            with self.assertRaises(ValueError):
                clue_tree(invalid, c, d)
        with self.assertRaises(ValueError):
            clue_tree(b, np.stack([c, c]), d)
        with self.assertRaises(ValueError):
            reader_losses(clue_tree(b, c, d)[-1], np.zeros((2, 64, 16)))
        with self.assertRaises(ValueError):
            evidence(np.ones((2, 16, 4)))


class ReliabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.rows = analyze(DEFAULT)

    def test_against_sixteen_name_scores(self):
        report = sensitivity(self.rows)
        self.assertAlmostEqual(report["crossover"], .7027621346)
        for t in (0., .5, .75, 1.):
            scores = {}
            for arm in (BASE, BOOST):
                res = []
                for name in sorted((Path(DEFAULT) / "records" / "part_a" / arm).glob("pair_*.json")):
                    row = json.loads(name.read_text())["payload"]
                    for h in row["histories"].values():
                        q = h["direct"]["probs_16"]
                        s, v = h["intended_item"], row["items"][1 - h["side"]]
                        res.append(dict(family=row["family"],
                                        loss=-t * math.log(q[s]) - (1 - t) * math.log(q[v])))
                scores[arm] = macro(res, "loss")
            key = str(int(t)) if t.is_integer() else str(t)
            self.assertAlmostEqual(scores[BOOST] - scores[BASE],
                                   report["delta_nats_at_reliability"][key])

    def test_reliability_bounds_and_heterogeneity(self):
        report = sensitivity(self.rows)
        for arm in (BASE, BOOST):
            stats = report[arm]
            self.assertAlmostEqual(stats["pair_cost_nats"] + stats["within_pair_nats_at_half"],
                                   stats["intended_nats"] + stats["margin_nats"] / 2)
        self.assertAlmostEqual(report[BOOST]["pair_mass"], .8214727941)
        self.assertAlmostEqual(report[BASE]["pair_mass"], .7246261172)
        for name in ("hit_if_intended", "hit_if_rival"):
            self.assertGreater(report[BOOST][name], report[BASE][name])
        self.assertIsNone(sensitivity(self.rows, family="musicals")["crossover"])
        self.assertLess(sensitivity(self.rows, order="early")["crossover"],
                        sensitivity(self.rows, order="late")["crossover"])
        for f in {r["family"] for r in self.rows[BASE]}:
            self.assertGreater(sensitivity(self.rows, omit=f)["delta_nats_at_reliability"]["0.5"], 0)
