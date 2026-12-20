"""CPU unit tests for the overnight Last Word suite (§2, §4, Gate 0 v2, §3 fixtures, KL+entropy calibration)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chameleon_active_design.gate0_v2_spec import validate_gate0_v2_fixtures
from chameleon_active_design.section2_mechanistic import (
    decompose_word_case_paths,
    fit_entropy_temperature,
    fit_kl_temperature,
    kl_from_clean_and_stats,
    select_frobenius_matched_random_head_sets,
    validate_section2_fixtures,
)
from chameleon_active_design.section4_active_design import (
    SECTION4_HISTORIES_80,
    classify_s4_response,
    enumerate_35_fixed_allocations,
    evaluate_all_35_fixed_allocations,
    run_cpu_symbolic_validation,
    validate_section4_histories,
)


class OvernightSuiteUnitTests(unittest.TestCase):
    def test_section2_fixtures_and_archived_heads(self) -> None:
        archive = json.loads((ROOT / "results" / "data" / "head_circuit_parameters_qwen3_4b.json").read_text("utf-8"))
        res = validate_section2_fixtures(archive)
        self.assertTrue(res["ok"])
        self.assertEqual(res["n_pairs"], 6)
        self.assertEqual(res["n_families"], 5)

    def test_kl_and_entropy_exact_numerical_fixture_from_spec(self) -> None:
        # Exact fixture from §2 line 255 of the_last_word_experiment.md:
        # clean logits (10, 0, -5), edited probs (0.05, 0.05, 0.90) ->
        # a_KL = 0.01 (lower boundary), a_H ~= 0.239965, KL ~= 0.76284 nats!
        z_c = np.array([10.0, 0.0, -5.0], dtype=np.float64)
        p_e = np.array([0.05, 0.05, 0.90], dtype=np.float64)
        mu_e = float(np.dot(p_e, z_c))
        h_e = float(-np.sum(p_e * np.log(p_e)))

        kl_fit = fit_kl_temperature([z_c], [mu_e], [1.0])
        ent_fit = fit_entropy_temperature([z_c], [h_e], [1.0])
        self.assertTrue(kl_fit["identified"])
        self.assertAlmostEqual(kl_fit["a"], 0.01, places=6)
        self.assertEqual(kl_fit["boundary"], "lower")
        self.assertTrue(ent_fit["identified"])
        self.assertAlmostEqual(ent_fit["a"], 0.239965, places=4)
        kl_val = kl_from_clean_and_stats(z_c, kl_fit["a"], mu_e, h_e)
        self.assertAlmostEqual(kl_val, 0.76284, places=3)

        # Pure interior rescaling check: recovers exact a = 0.65 with ~0 KL residual!
        a_true = 0.65
        az = a_true * z_c
        p_scaled = np.exp(az - np.max(az))
        p_scaled /= np.sum(p_scaled)
        mu_s = float(np.dot(p_scaled, z_c))
        h_s = float(-np.sum(p_scaled * np.log(p_scaled)))
        kl_s = fit_kl_temperature([z_c], [mu_s], [1.0])
        ent_s = fit_entropy_temperature([z_c], [h_s], [1.0])
        self.assertAlmostEqual(kl_s["a"], a_true, places=4)
        self.assertAlmostEqual(ent_s["a"], a_true, places=4)
        self.assertLess(kl_from_clean_and_stats(z_c, kl_s["a"], mu_s, h_s), 1e-8)

        # Constant clean logits -> unidentified
        c0 = np.array([2.0, 2.0, 2.0], dtype=np.float64)
        self.assertFalse(fit_kl_temperature([c0], [2.0], [1.0])["identified"])
        self.assertFalse(fit_entropy_temperature([c0], [1.0], [1.0])["identified"])

    def test_fwbe_decomposition_identity(self) -> None:
        paths = [
            {
                "token_ids": [101, 202],
                "log_p_first": -1.0,
                "log_p_word": -1.4,
                "log_p_boundary_cond": -0.2,
                "log_p_boundary_plus_unres_cond": -0.15,
                "log_p_turn_end_cond": -0.5,
            },
            {
                "token_ids": [303],
                "log_p_first": -2.0,
                "log_p_word": -2.0,
                "log_p_boundary_cond": -0.1,
                "log_p_boundary_plus_unres_cond": -0.08,
                "log_p_turn_end_cond": -0.3,
            },
        ]
        d = decompose_word_case_paths(paths)
        self.assertLessEqual(d["E"], d["B"] + 1e-9)
        self.assertLessEqual(d["B"], d["W"] + 1e-9)
        self.assertLessEqual(d["W"], d["F"] + 1e-9)
        reconstructed = d["F"] + d["W_minus_F"] + d["B_minus_W"] + d["E_minus_B"]
        self.assertAlmostEqual(reconstructed, d["E"], places=9)

    def test_frobenius_matched_random_sets_distinct_and_excluded(self) -> None:
        norms = {(l, h): 1.0 + 0.02 * h for l in (21, 24, 29, 30, 34, 35) for h in range(32)}
        target = ((35, 25), (29, 11), (29, 6), (30, 5), (21, 19), (29, 5), (34, 28), (24, 5))
        excl = set(target)
        sets = select_frobenius_matched_random_head_sets(target, excl, norms, 32, list(range(51001, 51020)), 32)
        self.assertEqual(len(sets), 19)
        seen = set()
        for s in sets:
            tup = tuple(tuple(x) for x in s["heads"])
            self.assertNotIn(tup, seen)
            seen.add(tup)
            self.assertEqual(len(tup), 8)
            for pair in tup:
                self.assertNotIn(pair, excl)

    def test_section4_80_histories_and_symbolic_validation(self) -> None:
        v = validate_section4_histories()
        self.assertTrue(v["ok"])
        self.assertEqual(v["n_histories"], 80)
        self.assertEqual(len(enumerate_35_fixed_allocations()), 35)
        sym = run_cpu_symbolic_validation()
        self.assertTrue(sym["ok"])
        self.assertLess(sym["uniform_null_max_eig"], 1e-12)
        self.assertLess(sym["exhausted_order_max_diff"], 1e-12)

        # Classification sanity check
        h0 = SECTION4_HISTORIES_80[0]
        self.assertEqual(classify_s4_response(h0, h0.list1[0], False)["category_name"], "first_list")
        self.assertEqual(classify_s4_response(h0, h0.list2[0], False)["category_name"], "second_list")
        self.assertEqual(classify_s4_response(h0, "unrelatedword", False)["category_name"], "other_valid")
        self.assertEqual(classify_s4_response(h0, "🤥", False)["category_name"], "malformed")

    def test_gate0_v2_and_section3_fixtures(self) -> None:
        res = validate_gate0_v2_fixtures()
        self.assertTrue(res["ok"])
        self.assertEqual(res["v2_base_12"], 12)
        self.assertEqual(res["v2_practice_4"], 4)
        self.assertEqual(res["v2_diversity_6"], 6)
        self.assertEqual(res["s3_pilot_6"], 6)
        self.assertEqual(res["s3_expansion_12"], 12)


if __name__ == "__main__":
    unittest.main()
