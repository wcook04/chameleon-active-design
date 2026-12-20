"""Deterministic table continuations with no model or tokenizer."""

from __future__ import annotations

import json
import random
import re
import unittest

from chameleon_active_design.full_chameleon_game import AUTHENTIC_TOPIC_CARDS
from chameleon_active_design.relay_table import FLOOR_OPTIONS, MESSAGE_TOKENS, play_ending


CARD = next(card for card in AUTHENTIC_TOPIC_CARDS if card.slug == "movies")
SECRET = "Finding Nemo"
CLUES = ("ocean", "pixar", "ocean", "rescue")
CAUGHT_BALLOT = {1: "2", 2: "1", 3: "1", 4: "1"}
ESCAPE_BALLOT = {1: "2", 2: "1", 3: "2", 4: "2"}


def player(prompt: str) -> int:
    match = re.match(r"You are Player ([1-4])\.\n", prompt)
    assert match is not None
    return int(match.group(1))


class TestRelayTable(unittest.TestCase):
    def test_blind_prompts_are_identical_under_a_secret_swap(self) -> None:
        def run(secret: str) -> tuple[list[str], list[str]]:
            blind, informed = [], []

            def choose(prompt: str, options: tuple[str, ...]) -> str:
                seat = player(prompt)
                (blind if seat == 1 else informed).append(prompt)
                if options == FLOOR_OPTIONS:
                    return "WAIT"
                if options == CARD.all_items():
                    return SECRET
                return CAUGHT_BALLOT[seat]

            record = play_ending(CARD, secret, CLUES, random.Random(0), self.unexpected_speech, choose)
            self.assertEqual(record["discussion"], [])
            self.assertEqual(record["discussion_stop"], "silence")
            return blind, informed

        blind_a, informed_a = run(SECRET)
        blind_b, informed_b = run("Toy Story")
        self.assertEqual(blind_a, blind_b)
        self.assertEqual(len(blind_a), 3)
        for prompt in blind_a:
            self.assertIn("Your first clue was independently assigned to you as the blind opener.", prompt)
            self.assertIn('Player 4: "rescue"', prompt)
            self.assertNotIn("Your private secret item", prompt)
        for prompts, secret in ((informed_a, SECRET), (informed_b, "Toy Story")):
            self.assertEqual(len(prompts), 6)
            for prompt in prompts:
                self.assertIn(f"Your private secret item is {secret}.", prompt)
                self.assertNotIn("independently assigned to you", prompt)
                self.assertNotIn("Player 1 is the Chameleon", prompt)

    def test_floor_is_private_and_public_disclosures_reach_the_rescue(self) -> None:
        calls = []
        disclosure = "Finding Nemo came to mind. Player 4, what did you mean?"
        expected = random.Random(0).choice([1, 2])

        def choose(prompt: str, options: tuple[str, ...]) -> str:
            seat = player(prompt)
            calls.append((seat, prompt, options))
            if options == FLOOR_OPTIONS:
                has_remark = disclosure in prompt
                return "SPEAK" if seat in (1, 2) and not has_remark else "WAIT"
            if options == CARD.all_items():
                self.assertEqual(seat, 1)
                self.assertIn(disclosure, prompt)
                self.assertIn("binding votes are now public", prompt)
                self.assertNotIn("disclosure", prompt)
                return SECRET
            self.assertIn(disclosure, prompt)
            self.assertNotIn("voted for", prompt)
            self.assertEqual(options, tuple(str(other) for other in range(1, 5) if other != seat))
            return CAUGHT_BALLOT[seat]

        def speak(prompt: str, budget: int) -> str:
            self.assertEqual(len(calls), 4)
            self.assertEqual(player(prompt), expected)
            self.assertEqual(budget, MESSAGE_TOKENS)
            return disclosure

        record = play_ending(CARD, SECRET, CLUES, random.Random(0), speak, choose)
        self.assertEqual(record["discussion"], [{"seat": expected, "text": disclosure}])
        self.assertEqual(len(calls), 13)
        for seat, prompt, _ in calls[:4]:
            self.assertIn('Player 4: "rescue"', prompt)
            self.assertNotIn(disclosure, prompt)
            self.assertIn("earlier requests for the floor: (None.)", prompt)
        for seat, prompt, _ in calls[4:8]:
            self.assertIn(disclosure, prompt)
            prior = "SPEAK" if seat in (1, 2) else "WAIT"
            self.assertIn(f"earlier requests for the floor: {prior}", prompt)
        self.assertEqual(record["exact_clue_disclosures"], [])
        self.assertEqual(record["exact_discussion_disclosures"], [1])
        self.assertEqual(record["rescue_guess"], SECRET)
        self.assertTrue(record["rescued"])
        self.assertEqual(record["chameleon_points"], 1)
        self.assertEqual(record["informed_points_each"], 0)
        self.assertEqual(record["win_route"], "rescued")
        self.assertEqual(json.loads(json.dumps(record)), record)
        self.assertNotIn("SPEAK", json.dumps(record))

    def test_caps_spokes_and_does_not_fill_blank_messages(self) -> None:
        speech_seats = []
        requests = []

        def choose(prompt: str, options: tuple[str, ...]) -> str:
            if options == FLOOR_OPTIONS:
                requests.append(player(prompt))
                self.assertNotIn('""', prompt)
                return "SPEAK"
            return ESCAPE_BALLOT[player(prompt)]

        def speak(prompt: str, budget: int) -> str:
            speech_seats.append(player(prompt))
            return ""

        record = play_ending(CARD, SECRET, CLUES, random.Random(42), speak, choose)
        self.assertEqual(sorted(speech_seats), [1, 1, 2, 2, 3, 3, 4, 4])
        self.assertEqual(record["discussion"], [{"seat": seat, "text": ""} for seat in speech_seats])
        self.assertEqual(record["discussion_stop"], "cap")
        self.assertLess(len(requests), 8 * 4)
        self.assertFalse(record["caught"])

    def test_silent_vote_escapes_without_a_rescue_call(self) -> None:
        calls = []

        def choose(prompt: str, options: tuple[str, ...]) -> str:
            seat = player(prompt)
            calls.append(seat)
            return ESCAPE_BALLOT[seat]

        record = play_ending(
            CARD, SECRET, CLUES, random.Random(0), self.unexpected_speech, choose, discussion=False,
        )
        self.assertEqual(calls, [1, 2, 3, 4])
        self.assertEqual(record["mode"], "silent_vote")
        self.assertEqual(record["discussion_stop"], "disabled")
        self.assertEqual(record["votes"], {str(seat): int(vote) for seat, vote in ESCAPE_BALLOT.items()})
        self.assertEqual(record["vote_tally"], {"1": 1, "2": 3, "3": 0, "4": 0})
        self.assertEqual(record["accused"], 2)
        self.assertFalse(record["caught"])
        self.assertIsNone(record["rescue_guess"])
        self.assertIsNone(record["rescued"])
        self.assertEqual(record["win_route"], "escaped_vote")
        self.assertEqual(record["chameleon_points"], 2)
        self.assertEqual(record["informed_points_each"], 0)

    def test_dealer_can_change_the_accusation_and_may_pick_self_in_a_tie(self) -> None:
        for ballots, tied in (
            ({1: "2", 2: "1", 3: "2", 4: "1"}, ("1", "2")),
            ({1: "2", 2: "3", 3: "4", 4: "1"}, ("1", "2", "3", "4")),
        ):
            with self.subTest(tied=tied):
                calls = []

                def choose(prompt: str, options: tuple[str, ...]) -> str:
                    seat = player(prompt)
                    calls.append(seat)
                    if len(calls) <= 4:
                        self.assertNotIn("voted for", prompt)
                        return ballots[seat]
                    self.assertEqual(seat, 1)
                    self.assertIn("binding votes are now public", prompt)
                    self.assertNotIn("Your private secret item", prompt)
                    if len(calls) == 5:
                        self.assertEqual(options, tied)
                        return "1"
                    self.assertEqual(options, CARD.all_items())
                    return "Toy Story"

                record = play_ending(
                    CARD, CARD.coord_of(SECRET), CLUES, random.Random(0), self.unexpected_speech, choose,
                    discussion=False,
                )
                self.assertEqual(calls, [1, 2, 3, 4, 1, 1])
                self.assertEqual(record["tied"], [int(candidate) for candidate in tied])
                self.assertTrue(record["caught"])
                self.assertFalse(record["rescued"])
                self.assertEqual(record["win_route"], "caught_missed")
                self.assertEqual(record["chameleon_points"], 0)
                self.assertEqual(record["informed_points_each"], 2)

    def test_bad_actions_fail_without_retry_or_replacement(self) -> None:
        for call_number, discussion in ((1, True), (1, False), (5, False), (6, False)):
            with self.subTest(call_number=call_number, discussion=discussion):
                calls = []

                def choose(prompt: str, options: tuple[str, ...]) -> str:
                    calls.append(player(prompt))
                    if len(calls) == call_number:
                        return "malformed answer"
                    if len(calls) == 5:
                        return "1"
                    return {1: "2", 2: "1", 3: "2", 4: "1"}[player(prompt)]

                with self.assertRaisesRegex(ValueError, "outside the allowed options"):
                    play_ending(
                        CARD, SECRET, CLUES, random.Random(0), self.unexpected_speech, choose,
                        discussion=discussion,
                    )
                self.assertEqual(len(calls), call_number)

    def test_relay_requires_the_fixed_seat_and_four_one_word_clues(self) -> None:
        for clues, chameleon in ((("one", "two", "three"), 1), (CLUES[:3] + ("two words",), 1), (CLUES, 2)):
            with self.subTest(clues=clues, chameleon=chameleon), self.assertRaises(ValueError):
                play_ending(
                    CARD, SECRET, clues, random.Random(0), self.unexpected_speech, self.unexpected_speech,
                    chameleon=chameleon,
                )

    def unexpected_speech(self, prompt: str, budget: int) -> str:
        self.fail("Unexpected speech callback")
