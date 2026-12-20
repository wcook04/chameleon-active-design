"""No model dependencies. Known information limits and fault injection for the relay."""
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import math
import unittest

import numpy as np

from scripts.last_word import relay as run
from chameleon_active_design.relay import (
    M, N, deals, forecast_scores, observer_scores, open_echo_scores,
    sequential_scores, source_laws, temperature_reference,
)


class InformationChecks(unittest.TestCase):
    def setUp(self):
        # Four balanced groups. Keep positive support for finite false-notice KL.
        self.b = (1 - 1e-9) * np.eye(M)[np.arange(N) // 4] + 1e-9 / M
        self.c = np.repeat(self.b[:, None, :], M, axis=1)
        self.d = np.full((N, M, M, M), 1 / M)

    def test_corroboration_without_reaction_approaches_sharp_bound(self):
        out = sequential_scores(self.b, self.c, self.d)
        a, b, c = out["prefixes"]
        self.assertAlmostEqual(a["source_accuracy"], .5)
        self.assertAlmostEqual(c["source_accuracy"], .875)
        self.assertAlmostEqual(b["source_bits"], c["source_bits"])
        self.assertAlmostEqual(out["uptake_bits"], 0)
        self.assertAlmostEqual(out["live_minus_redrawn_bits"], 0)
        self.assertAlmostEqual(a["oracle_wrong_notice_cost_bits"],
                               c["public_sym_kl_bits"] + c["oracle_wrong_notice_cost_bits"])

    def test_copying_with_no_new_information(self):
        copy = np.tile(.999999 * np.eye(4) + .000001 / 4, (16, 1, 1))
        out = sequential_scores(self.b, copy, self.d)
        self.assertGreater(out["uptake_bits"], 1.99)
        self.assertAlmostEqual(out["final_source_bits"], 0)
        self.assertAlmostEqual(out["prefixes"][2]["source_accuracy"], .5)

    def test_random_positive_laws_and_exact_optimal_reader(self):
        rng = np.random.default_rng(3408)
        for _ in range(10):
            b, c, d = [rng.dirichlet(np.ones(4), (16,) + (4,) * i) for i in range(3)]
            laws = source_laws(b).transpose(0, 2, 1)
            self.assertTrue(np.allclose(laws.sum(-1)[0], laws.sum(-1)[1]))
            # A source-blind predictor averages likelihoods before normalization.
            post = laws / laws.sum(-1, keepdims=True)
            q = np.concatenate((post, post.mean(0, keepdims=True)))
            out = forecast_scores(b, q, 0)
            path = sequential_scores(b, c, d)
            first, _, last = path["prefixes"]
            self.assertAlmostEqual(out["notice_gain_bits"], first["oracle_notice_value_bits"])
            self.assertAlmostEqual(out["wrong_minus_true_bits"], first["oracle_wrong_notice_cost_bits"])
            self.assertAlmostEqual(out["reader_excess_hidden_bits"], 0)
            self.assertAlmostEqual(first["oracle_notice_value_bits"] - last["oracle_notice_value_bits"],
                                   path["final_source_bits"])
            self.assertLessEqual(last["source_accuracy"], .875)
            result = observer_scores(b, c, d, np.full((4, 2), .5), np.full((64, 2), .5))
            self.assertAlmostEqual(result["late"]["reader_accuracy"], .5)
            self.assertAlmostEqual(result["gain_over_coin_bits"], 0)

    def test_echo_probability_is_raw_union_mass_not_normalized_spelling(self):
        q = np.full((3, 16), 1 / 16)
        out = open_echo_scores(np.log(self.b[:, 0] / 10), q)
        self.assertAlmostEqual(out["open_echo_probability"], .025)
        self.assertAlmostEqual(out["open_echo_oracle_shared_bits"], 2, places=6)
        self.assertAlmostEqual(out["open_echo_gain_bits"], 0)
        self.assertAlmostEqual(sum(out["open_echo_posterior_shared"]), 1)

    def test_wrong_source_risk_cannot_masquerade_as_information(self):
        q = np.full((3, 4, 16), 1 / 16)
        out = forecast_scores(self.b, q, 1)
        self.assertAlmostEqual(out["notice_gain_bits"], 0)
        self.assertGreater(out["oracle_notice_value_bits"], 0)
        self.assertAlmostEqual(out["top1"][0][0], 1 / 16)
        self.assertAlmostEqual(out["notice_gain_bits"], out["oracle_notice_value_bits"] +
                               out["reader_excess_hidden_bits"] - out["reader_excess_true_bits"])
        self.assertAlmostEqual(out["echo_contribution_bits"], out["word_gain_contributions_bits"][1])
        with self.assertRaises(ValueError):
            sequential_scores(np.zeros_like(self.b), self.c, self.d)
        with self.assertRaises(ValueError):
            forecast_scores(self.b, q[:, :, :2], 1)

    def test_information_boundaries(self):
        case = deals()[0]
        self.assertEqual((len(deals()), len(set(c.family for c in deals()))), (12, 5))
        base = run.Block(case, "prefix", "second")
        self.assertEqual(list(base.queries()), list(replace(base, arm="double").queries()))
        self.assertNotIn("shared", case.speaker("Toy Story", ("danger",)).lower())
        for i in range(16):
            message = list(base.queries())[i][0]
            self.assertIn("Your secret item is " + case.card.all_items()[i] + ".", message)
            self.assertNotIn("Player 3:", message)
        for user, _, items in run.Block(case, "prefix", "reader").queries():
            self.assertEqual(items, case.card.all_items())
            self.assertNotIn("Your secret item", user)
            self.assertNotIn("Player 3:", user)
        self.assertNotIn("permitted", case.speaker("Toy Story", (), open_word=True).lower())
        self.assertNotIn("permitted", case.reader("ocean", "hidden", open_word=True).lower())

    def test_temperature_rival_fitted_away_from_test_item(self):
        clean = .5 * self.b + .5 / 4
        doubled = clean ** 2
        doubled /= doubled.sum(1, keepdims=True)
        alpha, prediction = temperature_reference([("a", clean, doubled)], clean)
        self.assertAlmostEqual(alpha, 2.)
        np.testing.assert_allclose(prediction, doubled)
        uniform = np.full((16, 4), .25)
        _, flat = temperature_reference([("a", clean, uniform)], clean)
        np.testing.assert_allclose(flat, uniform)

    def test_topic_weighting(self):
        row = run.aggregate(deals(), [int(c.family == "countries") for c in deals()])
        self.assertAlmostEqual(row["equal_family"], .2)
        self.assertEqual(row["leave_one_family_out"]["countries"], 0)


class OfflineRunnerTests(unittest.TestCase):
    def setUp(self):
        td = TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.directory = Path(td.name)
        self.spec = {"kind": "synthetic", "plan": run.plan("smoke")}

    def execute(self, through="endings", factory=run.Synthetic, deadline=math.inf):
        return run.execute(self.directory, self.spec, through, factory, deadline)

    def test_resume_no_extra_queries_and_all_controls(self):
        first = self.execute("prefix")
        self.assertNotIn("absolute_rank_interval", first["scores"]["notice_gain_bits"])
        full = self.execute()
        self.assertEqual(full, run.audit(self.directory))
        self.assertEqual(full["completed"], list(run.PHASES))
        self.assertEqual(full["scores"]["notice_gain_bits"]["absolute_rank_interval"], [1, 20])
        self.assertEqual(full["table_counts"]["clean"]["deals"], 1)
        self.assertEqual(self.execute(factory=lambda: self.fail("recomputed a block")), full)
        self.spec["kind"] = "model"
        with self.assertRaisesRegex(ValueError, "cannot mix"):
            self.execute()

    def test_corrupt_cache_never_silently_reused(self):
        self.execute("prefix")
        target = next(self.directory.glob("prefix/*/second-clean*.json"))
        payload = json.loads(target.read_text())
        payload["scores"][0]["probabilities"][0] = .123
        target.write_text(json.dumps(payload))
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.execute("prefix")

    def test_no_partial_publication_on_restore_or_time_failure(self):
        class Broken(run.Synthetic):
            @contextmanager
            def intervention(self, heads, gain):
                yield {"verified": not heads}
        with self.assertRaisesRegex(ValueError, "unverified"):
            self.execute("prefix", Broken)
        self.assertEqual(run.audit(self.directory)["completed"], [])
        self.assertFalse(list(self.directory.glob("prefix/*/second-double*.json")))
        self.assertNotIn("scores", self.execute(deadline=0))
        self.assertEqual(self.execute("prefix")["completed"], ["prefix"])

    def test_raw_mass_and_query_tampering_fail(self):
        block = run.Block(deals()[0], "prefix", "second")
        self.execute("prefix")
        data = run.read_block(self.directory, block, run.audit(self.directory)["id"])
        data["scores"][0]["log_mass"] = .1
        with self.assertRaisesRegex(ValueError, "incoherent"):
            run.validate(block, data, data["id"])
        data["scores"][0]["query"] = "wrong"
        with self.assertRaisesRegex(ValueError, "query"):
            run.validate(block, data, data["id"])
