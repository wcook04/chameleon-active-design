"""Check the archived scores, probability identities and public/private boundary."""

import json
import math
import unittest

from chameleon_active_design.free_play import CARDS, word_prompt
from chameleon_active_design.informed_play import (
    OPEN, POLICIES, PUBLIC, decision_gain, matched_token_laws, pair_success, prefix_scores,
    reader_prompt, rival_ceiling, speaker_prompt, surviving_rival, track_opening_rival,
)
from scripts.last_word import informed_play as study


class Evidence(unittest.TestCase):
    def test_original_prompts_and_terminated_paths(self):
        doc = json.loads(study.ARCHIVE.read_bytes())
        v = doc["manifest"]["views"][0]
        card = CARDS["food"]
        self.assertIn(reader_prompt(card, v["words"]), v["guess"])
        self.assertIn(speaker_prompt(card, 4, None, v["words"], "shared"), v["public"])
        for bad in ({" word": [1]}, {" word": [1, 2], " Word": [1, 2]}):
            with self.assertRaises(ValueError):
                study.path_masses({"speech": bad}, {"speech": bad}, "speech", 2)

    def test_paired_histories(self):
        audit = study.audit_pilot()
        for arm in ("clean", "double", "control0", "control1"):
            result = audit[arm]["pepperoni_to_crust"]
            self.assertEqual(result["pairs"], 20)
            self.assertEqual(result["robust_decreases"], 20)
            self.assertEqual(result["higher_two_live"], 20)
        clean = audit["clean"]
        self.assertAlmostEqual(clean["pepperoni"]["target"], .99779, places=5)
        self.assertAlmostEqual(clean["crust"]["target"], .57792, places=5)
        self.assertAlmostEqual(clean["crust"]["printed"], .246404, places=6)
        self.assertEqual(clean["crust"]["top_counts"], {"pizza": 12, "soup": 4, "cake": 4})
        self.assertEqual(clean["birthday_to_buttercream"]["lower_target"], 7)
        self.assertAlmostEqual(audit["double"]["displaced"]["coordinate"], .01287563)


class Ambiguity(unittest.TestCase):
    def test_pairs(self):
        self.assertEqual(pair_success(0), 1/16)
        self.assertEqual(pair_success(3, keep=1.), .5)
        self.assertEqual(pair_success(3, size=2), .5)
        self.assertAlmostEqual(pair_success(2, size=3, keep=.5), .625)
        self.assertEqual(study.exact_pair_game()["hits"], 53880)
        for size in range(2, 7):
            for t in (1, 2, 3):
                self.assertEqual(study.exact_pair_game(size, t)["worlds"], size * (size-1)**t)

    def test_gain_equals_improvement_in_expectation_only(self):
        prior = [.6, .4]
        post = [[.9, .1], [.3, .7]]
        gains = [decision_gain(prior, p) for p in post]
        self.assertAlmostEqual(sum(gains)/2, sum(map(max, post))/2 - max(prior))
        self.assertEqual(gains[0], 0.)
        self.assertAlmostEqual(decision_gain([.5, .5], [.4, .6]), .1)
        with self.assertRaises(ValueError):
            decision_gain([.2, .3], [.4, .6])

    def test_unscored_mass_is_spent_only_once(self):
        self.assertAlmostEqual(rival_ceiling([[.1, .2, .2, .2]], 0)["ceiling"], .3)
        self.assertAlmostEqual(rival_ceiling([[.9, .02, .05]], 0)["ceiling"], .08)
        self.assertAlmostEqual(rival_ceiling([[.04, .9]], 0)["ceiling"], .1)
        # Enumerate every allocation on a half-step grid to both items.
        rows = [[.35, .45, .10], [.55, .15, .20], [.40, .10, .40]]
        brute = max(min(max(min(row[0]+k/40, row[j]+(4-k)/40)
                            for k in range(5)) for row in rows) for j in (1,2))
        self.assertAlmostEqual(rival_ceiling(rows, 0)["ceiling"], brute)
        self.assertLess(brute, rival_ceiling(rows, 0)["opening_ceiling"])

    def test_fixed_rival_and_coverage(self):
        rows = [[.5, .25, .12], [.3, .1, .2], [.4, .05, .20]]
        result = track_opening_rival(rows, 0)
        self.assertEqual(result["opening_rival"], 1)
        self.assertAlmostEqual(result["fixed_floor"], .05)
        self.assertAlmostEqual(result["selection_gain"], .07)
        self.assertAlmostEqual(result["within_pair"] + result["pair_mass_effect"], -.1)
        self.assertGreater(result["within_pair"], 0.)
        self.assertLess(result["pair_mass_effect"], 0.)
        with self.assertRaises(ValueError):
            track_opening_rival([[.5, .3, .1], [0, 0, .8]], 0)

    def test_token_interval_coupling(self):
        # The two CDFs agree only on half the unit interval. The middle
        # token alone has half the mass under both policies.
        p, q = [.25, .50, .25], [0., .50, .50]
        result = matched_token_laws(p, q)
        self.assertAlmostEqual(result["tv"], .25)
        self.assertAlmostEqual(result["same_seed_disagreement"], .5)
        self.assertEqual(matched_token_laws(p, p)["excess"], 0.)
        reordered = matched_token_laws([.50, .25, .25], [.50, .50, 0.])
        self.assertEqual(reordered["tv"], result["tv"])
        self.assertEqual(reordered["excess"], 0.)
        with self.assertRaises(ValueError):
            matched_token_laws([.1, .2], [.5, .5])

    def test_new_rival_each_turn(self):
        x = [.45, .4, .05]
        y = [.45, .05, .4]
        r = surviving_rival([x, y], 0)
        self.assertEqual(r["persistent"], .05)
        self.assertEqual(r["any"], .4)
        self.assertAlmostEqual(r["gap"], .35)
        self.assertEqual(surviving_rival([x, x], 0)["rivals"], [1])
        self.assertEqual(surviving_rival([[.5, .5, 0]], 0)["persistent"], .5)
        self.assertEqual(surviving_rival([[0, .5, .5]], 0)["persistent"], 0)
        self.assertAlmostEqual(prefix_scores(x, 0)["given_board"], .5)
        self.assertFalse(prefix_scores([.4, .4], 0)["strict_top"])
        for bad in ([], [[.1]], [[0, 1.01]], [[-1, 0]], [[math.nan, 0]], [[1, 0], [1]]):
            with self.assertRaises(ValueError):
                surviving_rival(bad, 0)


class Round(unittest.TestCase):
    def test_private_instructions_only(self):
        card = CARDS["food"]
        words = ("crust", "slice", "party")
        for policy in POLICIES:
            for seat in range(1, 5):
                item = None if seat == 4 else "Pizza"
                prior = words[:seat-1]
                original = word_prompt(card, seat, item, prior, PUBLIC)
                user = speaker_prompt(card, seat, item, prior, policy)
                if policy == "usual" or seat == 4 or (seat > 1 and policy == "first"):
                    self.assertEqual(original, user)
                else:
                    self.assertIn(OPEN, user)
                self.assertIn("Repeats are allowed", user)
            with self.assertRaises(ValueError):
                speaker_prompt(card, 4, "Pizza", words, policy)
        self.assertNotIn("private secret item", reader_prompt(card, ()))
        self.assertNotIn("Player 2:", reader_prompt(card, words[:1]))

    def test_rehearsal_and_probe_isolation(self):
        card = CARDS["food"]
        rows = {}
        for policy in POLICIES:
            trace = study.Trace(study.Fixture(), 17, math.inf)
            rows[policy] = row = study.trial(trace, card, "Pizza", policy, raw_observer=True)
            replay = study.Trace(None, 17, math.inf, saved=trace.events)
            self.assertEqual(study.trial(replay, card, "Pizza", policy, raw_observer=True), row)
            self.assertEqual(replay.position, len(trace.events))
            self.assertEqual(len(row["path_observer"]), 3)
            self.assertEqual(len(row["reader"]), 4)
            self.assertEqual(row["result"]["clues"], [x["word"] for x in row["words"]])
            self.assertEqual(row["correct_rescue_mass"] is not None, row["result"]["caught"])
            light = study.trial(study.Trace(study.Fixture(), 17, math.inf), card, "Pizza", policy)
            self.assertEqual(row["result"], light["result"])
        paired = study.contrast(rows)
        for diff in paired.values():
            self.assertEqual(diff["informed_points"], diff["one_capture_points"] + diff["both_caught_points"])
        self.assertEqual(paired["shared_minus_local"]["target_1"], 0)
        rows["local"]["words"][0]["word"] = "changed"
        with self.assertRaises(ValueError):
            study.contrast(rows)
