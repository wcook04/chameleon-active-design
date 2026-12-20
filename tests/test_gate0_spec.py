"""Unit tests for Gate 0 fixtures, zero-shot prompts, 2-1-1 replays, parseability, and disclosures."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chameleon_active_design.gate0_spec import (
    GATE0_BASE_12,
    GATE0_DIVERSITY_6,
    GATE0_REASON_BANK,
    OFFICIAL_CARD_BY_SLUG,
    build_211_replays,
    build_instructed_item_trials,
    build_instructed_menu_trials,
    build_zero_shot_digit_first_vote_prompt,
    build_zero_shot_reason_first_vote_prompt,
    build_zero_shot_revote_prompt,
    detect_seat_mentions,
    find_first_sentence_end,
    is_strict_secret_disclosure,
    make_twin_row,
    parse_generated_reason_stream,
    validate_all_gate0_fixtures,
    validate_diversity_clue,
)


class _DummyTokenizer:
    """Minimal character-chunk tokenizer for deterministic parseability stream tests."""

    def __init__(self, tokens: list[str]) -> None:
        self._tokens = list(tokens)

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        return "".join(self._tokens[i] for i in ids)


class Gate0SpecTests(unittest.TestCase):
    def test_all_frozen_fixtures_valid(self) -> None:
        res = validate_all_gate0_fixtures()
        self.assertTrue(res["ok"])
        self.assertEqual(res["base_12_count"], 12)
        self.assertEqual(res["reason_bank_sentences"], 60)
        self.assertEqual(res["practice_4_count"], 4)
        self.assertEqual(res["diversity_6_count"], 6)
        self.assertEqual(res["blind_roll_pairs_count"], 3)
        self.assertEqual(res["printed_references_count"], 2)

    def test_twin_swaps_clockwise(self) -> None:
        r1 = GATE0_BASE_12[0]  # C=1, clues=('compass', 'crust', 'slice', 'oven')
        t1 = make_twin_row(r1)
        self.assertEqual(t1.chameleon_seat, 2)
        self.assertEqual(t1.clues, ("crust", "compass", "slice", "oven"))

        r4 = GATE0_BASE_12[3]  # C=4 -> wraps to 1
        t4 = make_twin_row(r4)
        self.assertEqual(t4.chameleon_seat, 1)
        self.assertEqual(t4.clues[0], r4.clues[3])
        self.assertEqual(t4.clues[3], r4.clues[0])

    def test_211_replays_no_you_marker_and_exact_symmetries(self) -> None:
        for row in GATE0_BASE_12:
            card = OFFICIAL_CARD_BY_SLUG[row.card_slug]
            clues = tuple((i + 1, w) for i, w in enumerate(row.clues))
            for focal in (1, 2, 3, 4):
                if focal == row.chameleon_seat:
                    continue
                reps = build_211_replays(row, focal)
                for inc in (True, False):
                    p_sup = build_zero_shot_revote_prompt(card, row.dice, focal, row.secret_item, clues, reps["support"], inc)
                    p_mis = build_zero_shot_revote_prompt(card, row.dice, focal, row.secret_item, clues, reps["mislead"], inc)
                    self.assertNotIn("(you)", p_sup.lower())
                    self.assertNotIn("example", p_sup.lower())
                    self.assertNotEqual(p_sup, p_mis)

    def test_strict_disclosure_avoids_israel_false_positive_and_catches_et(self) -> None:
        self.assertFalse(is_strict_secret_disclosure("That clue is very vague.", "Israel"))
        self.assertTrue(is_strict_secret_disclosure("That clue fits Israel directly.", "Israel"))
        self.assertTrue(is_strict_secret_disclosure("This relates to E.T. clearly.", "E.T."))
        self.assertTrue(is_strict_secret_disclosure("Nemo lives in the reef.", "Finding Nemo"))
        self.assertFalse(is_strict_secret_disclosure("A little house is too broad.", "Three Little Pigs"))
        self.assertTrue(is_strict_secret_disclosure("Pigs build houses.", "Three Little Pigs"))

    def test_seat_mentions_detected(self) -> None:
        self.assertEqual(detect_seat_mentions("Player 3 gave an odd word."), [3])
        self.assertEqual(detect_seat_mentions("The second speaker guessed randomly."), [2])
        self.assertEqual(detect_seat_mentions("Compass does not match baking."), [])

    def test_sentence_boundary_protections(self) -> None:
        # Protected dotted initials & abbreviations must NOT prematurely end the sentence
        s_et = "The clue fits E.T. much better than others."
        self.assertEqual(find_first_sentence_end(s_et), len(s_et))

        # Protected final period alone NEVER completes the sentence (§1 line 48)
        self.assertIsNone(find_first_sentence_end("The clue does not fit E.T."))
        self.assertIsNone(find_first_sentence_end("The clue fits the U.S."))
        self.assertIsNone(find_first_sentence_end("Try e.g."))

        # Abbreviations Mr., Dr., decimals protected
        s_abbr = "Dr. Jekyll or 3.5 meters has nothing to do with this!"
        self.assertEqual(find_first_sentence_end(s_abbr), len(s_abbr))

        # Punctuation alone rejected
        self.assertIsNone(find_first_sentence_end("..."))

        # Closing quotes allowed
        s_q = 'He basically guessed "random." Next sentence.'
        self.assertEqual(s_q[: find_first_sentence_end(s_q)], 'He basically guessed "random."')

    def test_parse_stream_straddle_cap_and_embedded_vote(self) -> None:
        # Clean completion
        tok = _DummyTokenizer(["Compass", " seems", " unrelated", "."])
        res = parse_generated_reason_stream(tok, [0, 1, 2, 3], stop_token_ids=set(), max_public_tokens=40)
        self.assertTrue(res.complete_sentence)
        self.assertEqual(res.kept_token_count, 4)

        # Straddling token with trailing non-whitespace text -> invalid (§1 line 49)
        tok2 = _DummyTokenizer(["Compass", " seems", " odd.Next"])
        res2 = parse_generated_reason_stream(tok2, [0, 1, 2], stop_token_ids=set(), max_public_tokens=40)
        # No whitespace after "." -> not a sentence boundary
        self.assertFalse(res2.complete_sentence)

        tok3 = _DummyTokenizer(["Compass", " seems", " odd. Next"])
        res3 = parse_generated_reason_stream(tok3, [0, 1, 2], stop_token_ids=set(), max_public_tokens=40)
        self.assertFalse(res3.complete_sentence)
        self.assertTrue(res3.straddled_token_invalid)

        # Embedded vote field -> invalid
        tok4 = _DummyTokenizer(["Vote:", " Player", " 1", " is", " odd", "."])
        res4 = parse_generated_reason_stream(tok4, [0, 1, 2, 3, 4, 5], stop_token_ids=set(), max_public_tokens=40)
        self.assertFalse(res4.complete_sentence)
        self.assertTrue(res4.embedded_vote_invalid)

        # Exceeded 40-token cap (completed at token 41) -> invalid
        toks_41 = [" word"] * 40 + ["."]
        tok5 = _DummyTokenizer(toks_41)
        res5 = parse_generated_reason_stream(tok5, list(range(41)), stop_token_ids=set(), max_public_tokens=40)
        self.assertFalse(res5.complete_sentence)
        self.assertTrue(res5.truncated_at_cap)

    def test_instructed_trial_counts_and_balance(self) -> None:
        item_t = build_instructed_item_trials()
        self.assertEqual(len(item_t), 32)
        self.assertEqual(len({(t["map_idx"], t["coord"]) for t in item_t}), 32)

        menu_t = build_instructed_menu_trials()
        self.assertEqual(len(menu_t), 16)
        self.assertEqual(sum(1 for t in menu_t if t["expected_label"] == "X"), 8)
        self.assertEqual(sum(1 for t in menu_t if t["display_x_first"]), 8)

    def test_diversity_clue_validation(self) -> None:
        food = OFFICIAL_CARD_BY_SLUG["food"]
        self.assertTrue(validate_diversity_clue(' "cheddar." ', False, food, "Cheese")["legal"])
        self.assertFalse(validate_diversity_clue("Cheese", False, food, "Cheese")["legal"])
        self.assertFalse(validate_diversity_clue("Pizza", False, food, "Cheese")["legal"])
        self.assertFalse(validate_diversity_clue("two words", False, food, "Cheese")["legal"])
        self.assertFalse(validate_diversity_clue("cheddar", True, food, "Cheese")["legal"])

    def test_zero_shot_prompts_have_no_worked_examples(self) -> None:
        row = GATE0_BASE_12[0]
        card = OFFICIAL_CARD_BY_SLUG[row.card_slug]
        clues = tuple((i + 1, w) for i, w in enumerate(row.clues))
        for p in (
            build_zero_shot_digit_first_vote_prompt(card, row.dice, 2, row.secret_item, clues),
            build_zero_shot_reason_first_vote_prompt(card, row.dice, 2, row.secret_item, clues),
        ):
            self.assertNotIn("example", p.lower())
            self.assertNotIn("shamrock", p.lower())
            self.assertNotIn("tasty", p.lower())


if __name__ == "__main__":
    unittest.main()
