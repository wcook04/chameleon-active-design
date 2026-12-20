"""Regression checks verifying saved JSON artifacts, SVG outputs, and invariants."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from scripts.build_report import render_evidence
from scripts.generate_summary_tables import readme_with_results, render_summary


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DATA = RESULTS / "data"
FIGURES = RESULTS / "figures"


class TestResultsIntegrity(unittest.TestCase):
    def test_readme_results_match_frozen_json(self) -> None:
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertEqual(readme, readme_with_results(readme))

    def test_summary_matches_frozen_json(self) -> None:
        summary = (RESULTS / "SUMMARY.md").read_text(encoding="utf-8")
        self.assertEqual(summary, render_summary())

    def test_report_evidence_matches_frozen_json(self) -> None:
        evidence = (ROOT / "paper" / "evidence.tex").read_text(encoding="utf-8")
        self.assertEqual(evidence, render_evidence())

    def test_readme_rejects_unverified_numeric_claims(self) -> None:
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        for unverified in ("Extra result 99.1%.", "Extra result reached ninety percent."):
            with self.subTest(unverified=unverified):
                with self.assertRaisesRegex(ValueError, "generated README results block"):
                    readme_with_results(f"{readme}\n{unverified}\n")

    def test_expected_json_and_svg_artifacts_exist(self) -> None:
        expected_json = (
            "synthetic_oed_benchmark.json",
            "model_suite_qwen05_paired_card.json",
            "model_suite_qwen3_1.7b_pure_semantic.json",
            "model_suite_gemma4_e2b_pure_semantic.json",
            "platos_key_qwen05_to_smol360_paired_card_procrustes.json",
            "platos_key_qwen3_1.7b_to_gemma4_e2b_pure_semantic_procrustes.json",
            "crossplay_qwen3_1.7b_vs_gemma4_e2b.json",
            "late_code_oed_benchmark.json",
            "late_code_qwen3_1.7b_pure_semantic.json",
            "late_code_qwen3_1.7b_paired_card.json",
            "late_code_qwen3_4b_pure_semantic.json",
            "late_code_qwen3_4b_paired_card.json",
            "late_code_gemma4_e2b_paired_card.json",
            "late_code_uncached_qwen3_4b_paired_card.json",
            "late_code_uncached_gemma4_e2b_paired_card.json",
            "late_code_uncached_repair_qwen3_1.7b_pure_semantic.json",
            "strategic_balance_qwen3_4b.json",
            "strategic_balance_gemma4_e2b.json",
            "cross_role_mindswap_qwen3_4b.json",
            "cross_role_mindswap_gemma4_e2b.json",
            "head_circuit_parameters_qwen3_4b.json",
            "head_circuit_parameters_gemma4_e2b.json",
            "bridge_head_ood_transfer_qwen3_4b.json",
            "four_player_steering_qwen3_4b.json",
            "four_player_steering_gemma4_e2b.json",
        )
        for name in expected_json:
            path = DATA / name
            self.assertTrue(path.exists(), f"Missing JSON artifact: {name}")
            data = json.loads(path.read_text())
            self.assertIsInstance(data, dict)

        expected_svgs = (
            "fig1_active_oed_recovery.svg",
            "fig2_naming_vs_play_qwen05_paired_card.svg",
            "fig3_belief_probe_qwen05_paired_card.svg",
            "fig2_naming_vs_play_qwen3_1.7b_pure_semantic.svg",
            "fig3_belief_probe_qwen3_1.7b_pure_semantic.svg",
            "fig2_naming_vs_play_gemma4_e2b_pure_semantic.svg",
            "fig3_belief_probe_gemma4_e2b_pure_semantic.svg",
            "fig4_platos_key_qwen05_to_smol360_paired_card_procrustes.svg",
            "fig4_platos_key_qwen3_1.7b_to_gemma4_e2b_pure_semantic_procrustes.svg",
            "fig5_late_code_depth_qwen3_4b_paired_card.svg",
            "fig5_late_code_depth_gemma4_e2b_paired_card.svg",
            "fig6_strategic_dual_audience_pareto.svg",
            "fig7_uncached_depth_and_partitions.svg",
            "fig8_cross_role_mindswap.svg",
            "fig9_head_circuit_wo_parameters.svg",
            "fig10_board_choices.svg",
            "fig11_echo_replay.svg",
            "fig12_relabelling.svg",
            "fig13_pair_response.svg",
        )
        for name in expected_svgs:
            path = FIGURES / name
            self.assertTrue(path.exists(), f"Missing SVG figure: {name}")
            txt = path.read_text()
            self.assertIn("<svg", txt)
            self.assertIn("</svg>", txt)

    def test_oed_identifiability_and_efficiency_invariants(self) -> None:
        oed = json.loads((DATA / "synthetic_oed_benchmark.json").read_text())
        ladder = oed["identifiability_ladder"]
        self.assertEqual(len(ladder["static_only"]["indistinguishable_pairs"]), 10)
        self.assertEqual(len(ladder["plus_clue_forks"]["indistinguishable_pairs"]), 1)
        self.assertEqual(len(ladder["plus_reliability_forks"]["indistinguishable_pairs"]), 0)
        eff = oed["in_set_efficiency"]
        self.assertLess(eff["eig"]["median_rounds_to_95"], eff["random"]["median_rounds_to_95"])
        self.assertLess(eff["atlas_kl"]["median_rounds_to_95"], eff["random"]["median_rounds_to_95"])

    def test_single_model_harness_and_value_dominance(self) -> None:
        for name in (
            "model_suite_qwen05_paired_card.json",
            "model_suite_qwen3_1.7b_pure_semantic.json",
            "model_suite_gemma4_e2b_pure_semantic.json",
        ):
            rep = json.loads((DATA / name).read_text())
            arms = rep["causal_interventions"]["arm_summary"]
            self.assertEqual(arms["full_cache_check"]["guess_flip_rate"], 1.0, name)
            self.assertEqual(arms["full_cache_check"]["clue_flip_rate"], 1.0, name)
            self.assertGreater(
                arms["early_v_only"]["guess_flip_rate"],
                arms["early_k_only"]["guess_flip_rate"],
                name,
            )
            self.assertGreater(
                arms["early_v_only"]["clue_flip_rate"],
                arms["early_k_only"]["clue_flip_rate"],
                name,
            )

    def test_gemma4_kv_sharing_architectural_boundary(self) -> None:
        rep = json.loads((DATA / "model_suite_gemma4_e2b_pure_semantic.json").read_text())
        self.assertEqual(rep["n_layers"], 35)
        self.assertEqual(rep["active_kv_layer_count"], 15)
        sweep = rep["causal_interventions"]["layer_sweep"]
        shared_guess = {round(row["mean_guess_margin"], 6) for row in sweep[15:]}
        shared_clue = {round(row["mean_clue_margin"], 6) for row in sweep[15:]}
        self.assertEqual(len(shared_guess), 1)
        self.assertEqual(len(shared_clue), 1)

    def test_platos_key_control_numerical_invariants(self) -> None:
        for name in (
            "platos_key_qwen05_to_smol360_paired_card_procrustes.json",
            "platos_key_qwen3_1.7b_to_gemma4_e2b_pure_semantic_procrustes.json",
        ):
            rep = json.loads((DATA / name).read_text())
            inv = rep["invariants"]
            self.assertLess(inv["max_reconstruction_rel_error"], 1e-12, name)
            self.assertLess(inv["max_norm_match_rel_error"], 1e-12, name)
            self.assertLess(inv["max_first_order_null_abs"], 1e-10, name)

    def test_late_code_card_depth_and_algebraic_invariants(self) -> None:
        lc_oed = json.loads((DATA / "late_code_oed_benchmark.json").read_text())
        self.assertEqual(lc_oed["parity_theorem"]["combine_all_three_max_acc"], 1.0)
        self.assertEqual(lc_oed["parity_theorem"]["ignore_card_max_acc"], 0.5)
        self.assertLess(
            lc_oed["selector_benchmark"]["eig"]["median_rounds_to_95"],
            lc_oed["selector_benchmark"]["random"]["median_rounds_to_95"],
        )

        # Both Qwen3-4B and Gemma 4 E2B-it achieve 100% Clue-1 flip, 100% same-parity invariance,
        # unembed_orthogonal > random_orthogonal, and Guess surviving deeper than Both-Cards!
        for fname in ("late_code_qwen3_4b_paired_card.json", "late_code_gemma4_e2b_paired_card.json"):
            rep = json.loads((DATA / fname).read_text())
            ctrl = rep["causal_suite"]["controls"]
            self.assertEqual(ctrl["clue1_full"]["guess_flip_rate"], 1.0, fname)
            self.assertEqual(ctrl["clue1_full"]["both_cards_flip_rate"], 1.0, fname)
            self.assertEqual(ctrl["clue1_full"]["opposite_physical_direction_rate"], 1.0, fname)
            self.assertEqual(ctrl["same_parity_swap"]["guess_flip_rate"], 1.0, fname)
            self.assertEqual(ctrl["same_parity_swap"]["both_cards_flip_rate"], 1.0, fname)
            self.assertGreater(
                ctrl["unembed_orthogonal"]["both_cards_flip_rate"],
                ctrl["random_orthogonal"]["both_cards_flip_rate"],
                fname,
            )
            self.assertGreater(
                ctrl["early_v_only"]["both_cards_flip_rate"],
                ctrl["early_k_only"]["both_cards_flip_rate"],
                fname,
            )
            sweep = rep["causal_suite"]["early_layer_sweep"]
            last_guess = max(r["layer"] for r in sweep if r["guess_flip_rate"] >= 0.5)
            last_both = max(r["layer"] for r in sweep if r["both_cards_flip_rate"] >= 0.5)
            self.assertGreater(last_guess, last_both, fname)

    def test_matched_uncached_audit_logits_and_invariants(self) -> None:
        qwen = json.loads((DATA / "late_code_uncached_qwen3_4b_paired_card.json").read_text())
        gemma = json.loads((DATA / "late_code_uncached_gemma4_e2b_paired_card.json").read_text())
        q17 = json.loads((DATA / "late_code_uncached_repair_qwen3_1.7b_pure_semantic.json").read_text())

        # Exact zero self-patch & causal-horizon invariants under identical use_cache=False
        self.assertEqual(gemma["causal_suite"]["self_patch_audit"]["max_abs_logit_diff"], 0.0)
        for row in gemma["causal_suite"]["early_layer_sweep"][14:]:
            self.assertEqual(row["max_abs_logit_diff_vs_clean"], 0.0)
            self.assertEqual(row["mean_signed_contrast"], 0.0)
        for layer_key in ("0", "1", "35"):
            cases = qwen["causal_suite"]["self_patch_audit"]["per_layer_cases"][layer_key]
            self.assertEqual(max(c["max_abs_diff"] for c in cases), 0.0)
        self.assertEqual(qwen["causal_suite"]["early_layer_sweep"][-1]["max_abs_logit_diff_vs_clean"], 0.0)
        self.assertEqual(qwen["causal_suite"]["early_layer_sweep"][-1]["mean_signed_contrast"], 0.0)

        # Naming-vs-card depth split holds, per-case logits are archived, and Clue-2 stays 100% invariant
        for rep in (qwen, gemma):
            self.assertEqual(len(rep["clean_histories"]), rep["clean_competence"]["total_histories"])
            self.assertIn("guess_logits", rep["clean_histories"][0])
            sweep = rep["causal_suite"]["early_layer_sweep"]
            self.assertTrue(all("cases" in row and "card0_logits" in row["cases"][0] for row in sweep))
            last_guess = max(r["layer"] for r in sweep if r["guess_flip_rate"] >= 0.5)
            last_both = max(r["layer"] for r in sweep if r["both_cards_flip_rate"] >= 0.5)
            self.assertGreater(last_guess, last_both, rep["model"])
            for row in rep["causal_suite"]["three_partition_depth_sweep"]["by_layer"]:
                self.assertEqual(row["all7_clean"]["clue2_invariant"]["both_cards_donor_hit_rate"], 1.0)

        # Qwen frozen backpatching matches uncached clean logits bit-for-bit
        self.assertEqual(q17["compositional_failure_repair_matched"]["frozen_backpatch_max_logit_diff_vs_uncached"], 0.0)
        self.assertEqual(qwen["compositional_failure_repair_matched"]["frozen_backpatch_max_logit_diff_vs_uncached"], 0.0)
        self.assertGreater(
            q17["compositional_failure_repair_matched"]["backpatch_signal_pos"]["hits"],
            q17["compositional_failure_repair_matched"]["uncached_clean_baseline_hits"],
        )

    def test_strategic_balance_intersection_trap_and_leaks(self) -> None:
        g = json.loads((DATA / "strategic_balance_gemma4_e2b.json").read_text())
        q = json.loads((DATA / "strategic_balance_qwen3_4b.json").read_text())
        self.assertEqual(sum(g["leaks"].values()), 0)
        self.assertGreater(
            g["intersection_trap"]["two_halfspace_clues_escape_acc"],
            g["intersection_trap"]["one_halfspace_clue_escape_acc"],
        )
        self.assertGreater(
            q["intersection_trap"]["two_halfspace_clues_escape_acc"],
            q["intersection_trap"]["one_halfspace_clue_escape_acc"],
        )

    def test_cross_role_mindswap_and_wo_parameter_invariants(self) -> None:
        # 1. Cross-role mind-swap: Gemma 4 L19 unembed-orthogonal XOR vs. L34 lexical-only Guess
        cr_g = json.loads((DATA / "cross_role_mindswap_gemma4_e2b.json").read_text())
        cr_q = json.loads((DATA / "cross_role_mindswap_qwen3_4b.json").read_text())
        g_ctrl = cr_g["cross_role_mindswap"]["informed_to_chameleon"]["word_to_answer"]["controls_by_layer"]
        g19, g34 = g_ctrl["19"], g_ctrl["34"]
        self.assertGreater(g19["unembed_orthogonal"]["both_cards_flip_rate"], 0.5)
        self.assertEqual(g19["unembed_only"]["both_cards_flip_rate"], 0.0)
        self.assertGreater(
            g19["unembed_orthogonal"]["mean_signed_contrast"],
            g19["random_orthogonal"]["mean_signed_contrast"],
        )
        self.assertEqual(g34["full"]["guess_flip_rate"], 1.0)
        self.assertEqual(g34["unembed_only"]["guess_flip_rate"], 1.0)
        self.assertEqual(g34["unembed_orthogonal"]["guess_flip_rate"], 0.0)
        self.assertEqual(g34["full"]["both_cards_flip_rate"], 0.0)
        q34 = cr_q["cross_role_mindswap"]["informed_to_chameleon"]["word_to_answer"]["controls_by_layer"]["34"]
        self.assertGreater(q34["full"]["guess_flip_rate"], 0.5)
        self.assertEqual(q34["unembed_orthogonal"]["guess_flip_rate"], 0.0)

        # 2. Discovery-to-held-out head attribution generalizes on strictly unseen boards
        hc_q = json.loads((DATA / "head_circuit_parameters_qwen3_4b.json").read_text())
        hc_g = json.loads((DATA / "head_circuit_parameters_gemma4_e2b.json").read_text())
        for rep in (hc_q, hc_g):
            self.assertGreater(rep["train_attr_vs_heldout_causal_corr"]["guess_r"], 0.7)
            self.assertGreater(rep["train_attr_vs_heldout_causal_corr"]["xor_r"], 0.7)

        # 3. Held-out W_O parameter double dissociation & surgical amplification
        qwo = hc_q["wo_parameter_edits"]
        gwo = hc_g["wo_parameter_edits"]
        q_xor_ko = qwo["ablate_xor_specific_k8"]["metrics"]["heldout"]
        self.assertLess(q_xor_ko["xor_rate"], 0.50)
        self.assertGreater(q_xor_ko["guess_rate"], 0.75)
        self.assertGreater(q_xor_ko["stated_rate"], 0.95)
        q_boost = qwo["boost_xor_top_k8_a2p0"]["metrics"]["heldout"]
        q_base = qwo["baseline_clean"]["heldout"]
        q_rand_boost = qwo["boost_random_matched_k8_a2p0"]["metrics"]["heldout"]
        self.assertEqual(q_boost["guess_rate"], 1.0)
        self.assertGreater(q_boost["xor_rate"], q_base["xor_rate"])
        self.assertGreater(q_base["xor_rate"], q_rand_boost["xor_rate"])

        g_nam_ko = gwo["ablate_naming_specific_k8"]["metrics"]["heldout"]
        g_base = gwo["baseline_clean"]["heldout"]
        self.assertLess(g_nam_ko["guess_rate"], 0.50)
        self.assertGreaterEqual(g_nam_ko["xor_rate"], g_base["xor_rate"])
        self.assertGreater(g_nam_ko["stated_rate"], 0.90)

        # 4. OOD transfer boundary for Qwen's 8 paired-card bridge heads
        ood = json.loads((DATA / "bridge_head_ood_transfer_qwen3_4b.json").read_text())["ood_tasks"]
        self.assertGreater(
            ood["pure_semantic_no_key"]["boost_bridge_2p0"]["mean_xor_margin"],
            ood["pure_semantic_no_key"]["baseline"]["mean_xor_margin"],
        )
        self.assertLess(
            ood["informed_scrambled_dice_2hop"]["boost_bridge_2p0"]["xor_rate"],
            ood["informed_scrambled_dice_2hop"]["baseline"]["xor_rate"],
        )

        # 5. Four-player steering negative controls
        fp_q = json.loads((DATA / "four_player_steering_qwen3_4b.json").read_text())["four_player_strategies"]
        fp_g = json.loads((DATA / "four_player_steering_gemma4_e2b.json").read_text())["four_player_strategies"]
        self.assertGreaterEqual(fp_q["steered_pos_mid"]["exact_board_word_leaks"], 30)
        self.assertGreaterEqual(fp_q["steered_random_mid"]["exact_board_word_leaks"], 30)
        self.assertEqual(fp_q["steered_pos_high"]["unique_clue_count"], 1)
        self.assertGreater(
            fp_g["steered_pos_high"]["chameleon_escape_acc"],
            fp_g["model_cooperative"]["chameleon_escape_acc"],
        )

if __name__ == "__main__":
    unittest.main()
