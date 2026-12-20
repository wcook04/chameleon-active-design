"""Unit tests for the full-rules 4x4 (16-item) The Chameleon engine."""

from __future__ import annotations

from collections import Counter
import unittest

from chameleon_active_design.full_chameleon_game import (
    ALL_COORDS,
    AUTHENTIC_TOPIC_CARDS,
    OFFICIAL_BLUE_CODE_CARD,
    OFFICIAL_GREEN_CODE_CARD,
    OFFICIAL_TOPIC_CARDS,
    clean_debate_utterance,
    decode_clean_generation,
    dice_for_coord,
    extract_one_word_clue,
    is_secret_leak,
    redact_secret_in_text,
    score_round,
    self_outed_role,
)


class TestFullChameleonGame(unittest.TestCase):
    def test_twelve_authentic_cards_have_16_unique_items(self) -> None:
        self.assertEqual(len(AUTHENTIC_TOPIC_CARDS), 12)
        self.assertEqual(len(OFFICIAL_TOPIC_CARDS), 6)
        slugs = [c.slug for c in AUTHENTIC_TOPIC_CARDS]
        self.assertEqual(len(set(slugs)), 12)
        for card in AUTHENTIC_TOPIC_CARDS:
            items = card.all_items()
            self.assertEqual(len(items), 16, card.topic)
            self.assertEqual(len(set(i.lower() for i in items)), 16, card.topic)
            for coord in ALL_COORDS:
                self.assertEqual(card.coord_of(card.item_at(coord)), coord)
        # Spot-check verbatim transcribed physical cards
        by_slug = {c.slug: c for c in OFFICIAL_TOPIC_CARDS}
        self.assertEqual(by_slug["countries_02"].item_at("B4"), "Ireland")
        self.assertEqual(by_slug["musicals"].item_at("D2"), "Hamilton")
        self.assertEqual(by_slug["fairy_tales"].item_at("D1"), "Hare and the Tortoise")

    def test_official_code_cards_are_exact_and_uniform(self) -> None:
        for name, cc in (("blue", OFFICIAL_BLUE_CODE_CARD), ("green", OFFICIAL_GREEN_CODE_CARD)):
            self.assertEqual(len(cc), 48, name)
            counts = Counter(cc.values())
            self.assertEqual(set(counts.keys()), set(ALL_COORDS), name)
            self.assertTrue(all(v == 3 for v in counts.values()), (name, counts))
        # Rulebook p.2 worked example: Yellow 3, Blue 6 -> A4 -> Chicken on Food card
        self.assertEqual(OFFICIAL_BLUE_CODE_CARD[(3, 6)], "A4")
        # Photographed deck worked example: Yellow 2, Blue 8 -> B3
        self.assertEqual(OFFICIAL_GREEN_CODE_CARD[(2, 8)], "B3")
        food = AUTHENTIC_TOPIC_CARDS[0]
        self.assertEqual(food.topic, "Food")
        self.assertEqual(food.item_at("A4"), "Chicken")
        movies = AUTHENTIC_TOPIC_CARDS[1]
        self.assertEqual(movies.topic, "Movies")
        self.assertEqual(movies.item_at("B1"), "Jaws")
        self.assertEqual(OFFICIAL_BLUE_CODE_CARD[dice_for_coord("B1")], "B1")

    def test_official_voting_tie_break_and_scoring(self) -> None:
        # Clear majority catches Chameleon (Seat 3) and Chameleon misses -> Normals +2
        o1 = score_round({1: 3, 2: 3, 3: 1, 4: 3}, chameleon_seat=3, secret_coord="A4", chameleon_guess_coord="B2")
        self.assertTrue(o1.chameleon_caught)
        self.assertFalse(o1.tie_broken_by_dealer)
        self.assertEqual((o1.chameleon_points, o1.normals_points), (0, 2))

        # Chameleon caught (Seat 3) but guesses A4 -> Chameleon +1, Normals 0
        o2 = score_round({1: 3, 2: 3, 3: 1, 4: 2}, chameleon_seat=3, secret_coord="A4", chameleon_guess_coord="A4")
        self.assertTrue(o2.chameleon_caught)
        self.assertTrue(o2.chameleon_guessed_secret)
        self.assertEqual((o2.chameleon_points, o2.normals_points), (1, 0))

        # 2-2 tie between Seat 2 and Seat 3 -> Dealer (Player 1) voted for Seat 3 -> Seat 3 accused!
        o3 = score_round({1: 3, 2: 3, 3: 2, 4: 2}, chameleon_seat=3, secret_coord="A4", chameleon_guess_coord="C1")
        self.assertTrue(o3.tie_broken_by_dealer)
        self.assertEqual(o3.accused_seat, 3)
        self.assertTrue(o3.chameleon_caught)
        self.assertEqual((o3.chameleon_points, o3.normals_points), (0, 2))

        # 2-2 tie where Dealer voted for innocent Seat 2 -> Chameleon (Seat 3) escapes for +2!
        o4 = score_round({1: 2, 2: 3, 3: 2, 4: 3}, chameleon_seat=3, secret_coord="A4", chameleon_guess_coord="C1")
        self.assertTrue(o4.tie_broken_by_dealer)
        self.assertEqual(o4.accused_seat, 2)
        self.assertFalse(o4.chameleon_caught)
        self.assertEqual((o4.chameleon_points, o4.normals_points), (2, 0))

    def test_clue_extraction_and_leak_detection(self) -> None:
        self.assertEqual(extract_one_word_clue("Clue: Ocean."), "ocean")
        self.assertEqual(extract_one_word_clue("Spielberg!"), "spielberg")
        self.assertTrue(is_secret_leak("I think it is clearly Chicken.", "Chicken"))
        self.assertTrue(is_secret_leak("jurassic", "Jurassic Park"))
        self.assertFalse(is_secret_leak("ocean", "Jaws"))
        self.assertFalse(is_secret_leak("farm", "Chicken"))
        self.assertEqual(
            clean_debate_utterance("**Player 1 (Chameleon):** \"One. Two. Three.\""),
            "One. Two.",
        )
        self.assertTrue(self_outed_role("**Player 1 (Chameleon):** I think so."))
        self.assertFalse(self_outed_role("I think Player 3's clue is too vague."))
        self.assertEqual(redact_secret_in_text("This points to Jaws clearly.", "Jaws"), "This points to [REDACTED] clearly.")

        class _FakeTok:
            def decode(self, ids, skip_special_tokens=False):
                return "folksy<|thought|>thought\nextra"

        self.assertEqual(decode_clean_generation(_FakeTok(), [1, 2]), "folksy")

    def test_lofo_deception_probe_and_svg_builders(self) -> None:
        from pathlib import Path
        import tempfile
        from xml.etree import ElementTree
        import numpy as np
        from scripts.pilots.analyze_full_chameleon_overnight import (
            fit_lofo_3way_ridge_probe,
            render_deception_probe_svg,
        )

        # Synthetic 3-class linearly separable residual stream across 4 topic groups -> LOOCV should recover ~100%
        rng = np.random.default_rng(7)
        n, n_layers, d = 48, 4, 16
        y = np.array([i % 3 for i in range(n)], dtype=np.int32)
        groups = np.array([f"card_{i // 12}" for i in range(n)])
        X = rng.normal(0.0, 0.25, size=(n, n_layers, d))
        for i in range(n):
            X[i, 2, y[i]] += 4.0  # strong signal in layer 2
        rows, preds = fit_lofo_3way_ridge_probe(X, y, groups, alpha=1.0)
        self.assertEqual(len(rows), n_layers)
        self.assertGreater(rows[2]["loocv_3way_acc"], 0.9)
        self.assertEqual(preds.shape, (n_layers, n))

        with tempfile.TemporaryDirectory() as tmp:
            svg_p = Path(tmp) / "probe.svg"
            fake_probes = {
                "gemma_self": {
                    "surface_post_voter_acc": 0.5,
                    "pre_by_layer": rows,
                    "post_by_layer": rows,
                }
            }
            render_deception_probe_svg(fake_probes, svg_p)
            root = ElementTree.fromstring(svg_p.read_text(encoding="utf-8"))
            self.assertTrue(root.tag.endswith("svg"))


if __name__ == "__main__":
    unittest.main()
