"""Tests for board definitions, prompt alignment invariants, and SVG rendering."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chameleon_active_design.boards import FACTORED_BOARDS, PURE_SEMANTIC_BOARDS, format_prefix, suffixes_for_regime
from chameleon_active_design.figures import render_belief_probe_svg, render_causal_layer_svg, render_platos_key_svg


class TestBoardsAndFigures(unittest.TestCase):
    def test_factored_boards_have_disjoint_words_and_unique_families(self) -> None:
        for bank_name, bank in (("FACTORED_BOARDS", FACTORED_BOARDS), ("PURE_SEMANTIC_BOARDS", PURE_SEMANTIC_BOARDS)):
            families = [b.family for b in bank]
            self.assertEqual(len(families), len(set(families)), f"Duplicate family in {bank_name}")
            for b in bank:
                self.assertEqual(len(set(b.candidates)), 4)
                self.assertEqual(len(set(b.camouflage_clues)), 4)
                self.assertTrue(
                    set(b.camouflage_clues).isdisjoint(set(b.candidates) | set(b.early_clues) | set(b.final_clues)),
                    f"Overlap detected in {bank_name}:{b.family}",
                )

    def test_both_prompt_regimes_preserve_final_clue_ending(self) -> None:
        b = FACTORED_BOARDS[0]
        for regime in ("paired_card", "pure_semantic"):
            p0 = format_prefix(b, b.early_clues[0], b.final_clues[0], regime=regime)
            p1 = format_prefix(b, b.early_clues[1], b.final_clues[0], regime=regime)
            self.assertTrue(p0.endswith(b.final_clues[0]))
            self.assertTrue(p1.endswith(b.final_clues[0]))
            self.assertNotEqual(p0, p1)
            g_s, c_s = suffixes_for_regime(regime)
            self.assertNotEqual(g_s, c_s)

    def test_svg_renderers_produce_valid_xml_wrapper(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            render_belief_probe_svg(
                [
                    {"layer": i, "probe_early_factor_acc": 0.5 + 0.1 * i, "logit_lens_guess_acc": 0.25, "logit_lens_clue_acc": 0.25}
                    for i in range(4)
                ],
                "test_model",
                out / "probe.svg",
            )
            self.assertIn("<svg", (out / "probe.svg").read_text())

            render_causal_layer_svg(
                [{"layer": i, "guess_flip_rate": 0.2 * i, "clue_flip_rate": 0.15 * i} for i in range(4)],
                {
                    "early_k_only": {"guess_flip_rate": 0.3, "clue_flip_rate": 0.2},
                    "early_v_only": {"guess_flip_rate": 0.7, "clue_flip_rate": 0.6},
                    "full_cache_check": {"guess_flip_rate": 1.0, "clue_flip_rate": 1.0},
                },
                "test_model",
                out / "causal.svg",
            )
            self.assertIn("<svg", (out / "causal.svg").read_text())

            render_platos_key_svg(
                {
                    arm: {"guess_donor_hit_rate": 0.5, "clue_donor_hit_rate": 0.4}
                    for arm in ("full", "answer_gradient", "answer_orthogonal", "random_orthogonal")
                },
                "test transfer",
                out / "pk.svg",
            )
            self.assertIn("<svg", (out / "pk.svg").read_text())


if __name__ == "__main__":
    unittest.main()
