"""Unit tests for the 8-row XOR Late Code Card construction, parity theorem, and signed contrasts."""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chameleon_active_design.boards import FACTORED_BOARDS
from chameleon_active_design.late_code_card import (
    BALANCED_PARTITIONS,
    build_informed_dice_prompts,
    compute_signed_card_contrast,
    decompose_against_subspace,
    eight_row_block,
    late_code_policy_library,
    partition_label_bit,
    run_late_code_active_oed_synthetic,
    verify_xor_parity_theorem,
)


class TestLateCodeCard(unittest.TestCase):
    def test_informed_dice_prompt_keeps_exact_prefix_and_continuations(self) -> None:
        tokenizer = Mock()
        tokenizer.apply_chat_template.return_value = "<user>__CHAMELEON_INFORMED__</user><assistant>"
        lm = SimpleNamespace(tokenizer=tokenizer, encode=lambda text: list(text.encode()))
        prompts = build_informed_dice_prompts(lm, FACTORED_BOARDS[0], 0, 7, labels=("X", "Y"))

        tokenizer.apply_chat_template.assert_called_once_with(
            [{"role": "user", "content": "__CHAMELEON_INFORMED__"}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        texts = {
            "prefix": (
                "<user>You are an Informed Player in The Chameleon. "
                "Use the Code Card to map the Dice Roll to a coordinate, then read the secret word from the Topic Grid.\n"
                "Topic Grid:\nA1 = king\nA2 = boy\nB1 = queen\nB2 = girl\n"
                "Code Card:\nYellow 1, Blue 1 -> B1\nYellow 1, Blue 2 -> A1\n"
                "Yellow 2, Blue 1 -> B2\nYellow 2, Blue 2 -> A2\n"
                "Dice Roll: Yellow 1, Blue 2"
            ),
            "guess_suffix": "\nGive the secret word.</user><assistant>Word:",
            "card0_suffix": (
                "\nGive only the public signal for the secret word, using this code card.\n"
                "king = X\nboy = Y\nqueen = Y\ngirl = X</user><assistant>Signal:"
            ),
            "card1_suffix": (
                "\nGive only the public signal for the secret word, using this code card.\n"
                "king = Y\nboy = X\nqueen = X\ngirl = Y</user><assistant>Signal:"
            ),
        }
        self.assertEqual(prompts["prefix_text"], texts["prefix"])
        for key, expected in texts.items():
            with self.subTest(key=key):
                self.assertEqual(prompts[f"{key}_ids"], list(expected.encode()))
                if key != "prefix":
                    self.assertEqual(prompts[key], expected)
        self.assertEqual((prompts["y_die"], prompts["b_die"], prompts["coord"]), (1, 2, "A1"))

    def test_exact_4_of_8_parity_theorem(self) -> None:
        proof = verify_xor_parity_theorem()
        self.assertEqual(proof["ignore_clue1_max_acc"], 0.5)
        self.assertEqual(proof["ignore_clue2_max_acc"], 0.5)
        self.assertEqual(proof["ignore_card_max_acc"], 0.5)
        self.assertEqual(proof["constant_signal_max_acc"], 0.5)
        self.assertEqual(proof["combine_all_three_max_acc"], 1.0)
        self.assertEqual(len(eight_row_block()), 8)

    def test_policy_library_accuracies(self) -> None:
        pols = {p.name: p.exact_block_accuracy() for p in late_code_policy_library()}
        self.assertEqual(pols["two_clues_plus_card"], 1.0)
        for name, acc in pols.items():
            if name != "two_clues_plus_card":
                self.assertEqual(acc, 0.5, f"{name} should be capped at 4/8")

    def test_signed_card_contrast_cancels_fixed_letter_bias(self) -> None:
        # Clean recipient: royal(0), male(0) -> king: Card 0 wants A(0), Card 1 wants B(1)
        # Donor: young(1), male(0) -> boy: Card 0 wants B(1), Card 1 wants A(0)
        c0_clean = [5.0, 1.0]  # favors A
        c1_clean = [1.0, 5.0]  # favors B
        # Add pure fixed bias +10 toward B on BOTH cards:
        c0_bias = [5.0, 11.0]
        c1_bias = [1.0, 15.0]
        res_bias = compute_signed_card_contrast(c0_clean, c1_clean, c0_bias, c1_bias, 1, 0, 0, 0)
        self.assertAlmostEqual(res_bias["signed_contrast_mean"], 0.0, places=12)
        self.assertAlmostEqual(res_bias["fixed_letter_bias_est"], 10.0, places=12)
        self.assertFalse(res_bias["both_cards_positive_delta"])
        self.assertFalse(res_bias["opposite_physical_direction"])

        # True opposite-direction secret transfer (Card 0 moves to B, Card 1 moves to A):
        c0_true = [1.0, 6.0]
        c1_true = [6.0, 1.0]
        res_true = compute_signed_card_contrast(c0_clean, c1_clean, c0_true, c1_true, 1, 0, 0, 0)
        self.assertAlmostEqual(res_true["delta_c0"], 9.0, places=12)
        self.assertAlmostEqual(res_true["delta_c1"], 9.0, places=12)
        self.assertAlmostEqual(res_true["signed_contrast_mean"], 9.0, places=12)
        self.assertAlmostEqual(res_true["fixed_letter_bias_est"], 0.0, places=12)
        self.assertTrue(res_true["both_cards_donor_hit"])
        self.assertTrue(res_true["opposite_physical_direction"])

        # Same-parity swap: king (0,0) <-> girl (1,1)
        res_same = compute_signed_card_contrast(c0_clean, c1_clean, c0_clean, c1_clean, 1, 1, 0, 0)
        self.assertTrue(res_same["same_parity"])
        self.assertTrue(res_same["both_cards_donor_hit"])

    def test_subspace_decomposition_invariants(self) -> None:
        rng = np.random.default_rng(42)
        clean = rng.standard_normal(64)
        donor = rng.standard_normal(64)
        basis = [rng.standard_normal(64) for _ in range(4)]
        dec = decompose_against_subspace(clean, donor, basis, rng)
        self.assertLess(dec["reconstruction_rel_error"], 1e-12)
        self.assertLess(dec["norm_match_rel_error"], 1e-12)
        self.assertLess(dec["max_orthogonal_leak"], 1e-12)

    def test_three_balanced_partitions_uniquely_identify_all_four_words(self) -> None:
        codewords = {
            (e, f): tuple(partition_label_bit(e, f, 0, p) for p in BALANCED_PARTITIONS)
            for e in (0, 1)
            for f in (0, 1)
        }
        # All 4 words get distinct 3-bit codewords with pairwise Hamming distance exactly 2
        self.assertEqual(len(set(codewords.values())), 4)
        items = list(codewords.values())
        for i in range(4):
            for j in range(i + 1, 4):
                hamming = sum(a != b for a, b in zip(items[i], items[j]))
                self.assertEqual(hamming, 2)
        # Fixed letter bias cancels identically on every balanced partition
        c0_clean, c1_clean = [4.0, 1.0], [1.0, 4.0]
        c0_bias, c1_bias = [4.0, 9.0], [1.0, 12.0]
        for p in BALANCED_PARTITIONS:
            res = compute_signed_card_contrast(c0_clean, c1_clean, c0_bias, c1_bias, 1, 0, 0, 0, partition=p)
            self.assertAlmostEqual(res["signed_contrast_mean"], 0.0, places=12)

    def test_late_code_active_oed_beats_random_and_fixed_card(self) -> None:
        rep = run_late_code_active_oed_synthetic(n_seeds=6, budget=12)
        bm = rep["selector_benchmark"]
        self.assertGreater(bm["eig"]["recovery_rate_95"], bm["fixed_card1_only"]["recovery_rate_95"])
        self.assertLessEqual(bm["eig"]["median_rounds_to_95"], bm["random"]["median_rounds_to_95"])


if __name__ == "__main__":
    unittest.main()
