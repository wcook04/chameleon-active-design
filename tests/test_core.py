"""Unit tests for GameSpec, Python policies, active experiment design, and Plato's Key math."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chameleon_active_design.active_design import (
    atlas_pairwise_kl,
    expected_information_gain,
    identifiability_audit,
    precompute_predictions,
    run_active_session,
)
from chameleon_active_design.platos_key import (
    decompose_against_answer_gradients,
    fit_orthogonal_procrustes,
    fit_ridge_alignment,
    linear_cka,
)
from chameleon_active_design.policies import (
    CombineCluesPolicy,
    HardVetoFallbackPolicy,
    LastClueOnlyPolicy,
    SpeakerReliabilityPolicy,
    core_policy_library,
)
from chameleon_active_design.spec import build_synthetic_game_pool


class TestSpecPoliciesAndActiveDesign(unittest.TestCase):
    def test_synthetic_pool_structure_and_identifiability_ladder(self) -> None:
        games = build_synthetic_game_pool()
        core = core_policy_library(beta=1.6)
        self.assertGreaterEqual(len(games), 150)

        static_only = [g for g in games if g.round_class == "static_single"]
        clue_forks = [g for g in games if g.round_class in ("static_single", "clue_fork")]
        full_audit = identifiability_audit(core, games, threshold_nats=0.02)
        static_audit = identifiability_audit(core, static_only, threshold_nats=0.02)
        fork_audit = identifiability_audit(core, clue_forks, threshold_nats=0.02)

        # Static boards leave almost all policies indistinguishable
        self.assertGreater(len(static_audit["indistinguishable_pairs"]), 5)
        # Clue forks without reliability forks still leave CombineClues vs SpeakerReliability equivalent
        pair_set = {tuple(sorted((a, b))) for a, b, _ in fork_audit["indistinguishable_pairs"]}
        self.assertIn(("combine_all_clues", "speaker_reliability_combiner"), pair_set)
        # Full pool makes every core policy distinguishable
        self.assertTrue(full_audit["fully_identifiable"])

    def test_eig_and_atlas_kl_nonnegative_and_prefer_forks_over_static(self) -> None:
        games = build_synthetic_game_pool()
        policies = [CombineCluesPolicy(beta=1.6), LastClueOnlyPolicy(beta=1.6)]
        preds = precompute_predictions(policies, games)
        uniform = np.array([0.5, 0.5])

        static_scores = [
            expected_information_gain(uniform, preds[:, i, :])
            for i, g in enumerate(games)
            if g.round_class == "static_single"
        ]
        fork_scores = [
            expected_information_gain(uniform, preds[:, i, :])
            for i, g in enumerate(games)
            if g.round_class == "clue_fork"
        ]
        atlas_fork_scores = [
            atlas_pairwise_kl(uniform, preds[:, i, :])
            for i, g in enumerate(games)
            if g.round_class == "clue_fork"
        ]
        self.assertGreater(max(fork_scores), max(static_scores) + 0.05)
        self.assertGreater(max(atlas_fork_scores), 0.1)

    def test_active_eig_recovers_in_set_policy_quickly(self) -> None:
        games = build_synthetic_game_pool()
        pool = [g for g in games if g.family != "clothing"]
        heldout = [g for g in games if g.family == "clothing"]
        core = core_policy_library(beta=1.6)
        target = SpeakerReliabilityPolicy(beta=1.6)
        rng = np.random.default_rng(42)
        res = run_active_session("eig", core, pool, heldout, target, budget=15, rng=rng)
        self.assertEqual(res.final_map_policy, target.name)
        self.assertIsNotNone(res.rounds_to_recovery)
        self.assertLessEqual(res.rounds_to_recovery, 10)

    def test_misspecified_policy_has_higher_excess_nll(self) -> None:
        games = build_synthetic_game_pool()
        pool = [g for g in games if g.family != "clothing"]
        heldout = [g for g in games if g.family == "clothing"]
        core = core_policy_library(beta=1.6)
        oos = HardVetoFallbackPolicy()
        rng = np.random.default_rng(7)
        res = run_active_session("random", core, pool, heldout, oos, budget=30, rng=rng)
        self.assertFalse(res.in_candidate_set)
        self.assertGreater(res.ppc_excess_nll, 0.05)


class TestPlatosKeyMath(unittest.TestCase):
    def test_procrustes_recovers_exact_rotation_across_different_widths(self) -> None:
        rng = np.random.default_rng(123)
        n, d_a, d_b = 80, 16, 24
        X = rng.standard_normal((n, d_a)) + np.linspace(-1, 1, d_a)
        # True isometric embedding R of shape (d_b, d_a) with R^T R = I
        Q, _ = np.linalg.qr(rng.standard_normal((d_b, d_a)))
        shift = rng.standard_normal(d_b)
        scale = 1.75
        Y = shift + scale * (X @ Q.T)

        mapper = fit_orthogonal_procrustes(X[:50], Y[:50], allow_isotropic_scale=True)
        Y_pred = mapper.transform(X[50:])
        rel_err = np.linalg.norm(Y_pred - Y[50:]) / np.linalg.norm(Y[50:])
        self.assertLess(rel_err, 1e-10)
        self.assertGreater(linear_cka(X[50:], Y[50:]), 0.999999)

        ridge = fit_ridge_alignment(X[:50], Y[:50], alpha=1e-6)
        ridge_err = np.linalg.norm(ridge.transform(X[50:]) - Y[50:]) / np.linalg.norm(Y[50:])
        self.assertLess(ridge_err, 1e-5)

    def test_answer_gradient_orthogonal_invariants(self) -> None:
        rng = np.random.default_rng(99)
        d = 64
        clean = rng.standard_normal(d)
        injected = clean + rng.standard_normal(d) * 2.0
        gd = rng.standard_normal(d)
        gr = rng.standard_normal(d)

        arms = decompose_against_answer_gradients(clean, injected, gd, gr, rng)
        self.assertLess(arms.reconstruction_rel_error, 1e-12)
        self.assertLess(arms.norm_match_rel_error, 1e-12)
        self.assertLess(arms.max_first_order_null_abs, 1e-11)


if __name__ == "__main__":
    unittest.main()
