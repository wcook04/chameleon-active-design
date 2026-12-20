"""Protocol tests with no model weights or tokenizer."""

import json
import math
import unittest
from itertools import product

from chameleon_active_design.copy_context import (
    DESIGNS,
    SETTINGS,
    TRIES,
    blocked,
    excess_mass,
    interval_effect,
    log_contrast,
    prefix_bounds,
    prompt,
    public_action,
    repeated,
    retry_factor,
    validate_circle,
)
from chameleon_active_design.free_play import CARDS, seed_for
from scripts.last_word import copy_context as study
from scripts.last_word.open_table import Fixture


class Guard(unittest.TestCase):
    def test_private_data_never_selects_the_filter(self):
        for d in DESIGNS:
            card = CARDS[d.card]
            self.assertEqual(len(card.all_items()), 16)
            for w in card.all_items():
                self.assertTrue(blocked(card, w))
                self.assertTrue(blocked(card, "I vote for **" + w.upper() + "**."))
            for w in d.words:
                self.assertFalse(blocked(card, w))
            self.assertFalse(blocked(card, "Player 2 gave a very broad word."))
            self.assertTrue(blocked(card, "B2"))
        for word in ("PiZzA", "Pizza's", "ＰＩＺＺＡ", "P-i-z-z-a", "piz\u200bza"):
            self.assertTrue(blocked(CARDS["food"], word))
        for word in ("Toy", "story", "Toy-Story", "Nemo", "E.T.", "Home"):
            self.assertTrue(blocked(CARDS["movies"], word))
        self.assertTrue(blocked(CARDS["countries_01"], "U.K."))
        self.assertFalse(blocked(CARDS["movies"], "the other player"))
        self.assertFalse(blocked(CARDS["movies"], "Movie"))

    def test_rejected_proposals_and_new_words(self):
        card = CARDS["food"]
        raw = ["Pizza", "Cheese", "Crust"]

        def draw(i):
            return {"raw": raw[i], "capped": False}

        self.assertEqual(public_action(card, draw), ("Crust", ["board", "board", "ok"]))
        self.assertIn("Player 1: Crust", prompt(card, 2, "Pizza", ("Crust",)))
        raw[:] = ["Pizza"] * TRIES
        self.assertEqual(public_action(card, draw)[0], "[pass]")
        self.assertEqual(public_action(card, draw, True)[0], "")
        raw[:] = ["Crust. I know the secret is Pizza."] * TRIES
        self.assertEqual(public_action(card, draw, True)[0], "")
        self.assertEqual(public_action(card, draw)[0], "Crust")
        with self.assertRaises(ValueError):
            prompt(card, 2, "Pizza", ("Bread",))

    def test_no_repeats_even_for_chameleon(self):
        card = CARDS["food"]
        earlier = ("Crust", "Dough", "Oven")
        for w in (
            "Crust",
            "CRUST",
            "Ｃｒｕｓｔ",
            "C-r-u-s-t",
            "Crusts",
            "Dough",
            "Oven",
            "**oven**",
        ):
            self.assertTrue(repeated(w, earlier))
            self.assertEqual(
                public_action(
                    card, lambda i: dict(raw=w, capped=False), history=earlier
                ),
                ("[pass]", ["repeat"] * 3),
            )
        self.assertEqual(
            public_action(
                card,
                lambda i: dict(raw=("Oven", "Crust", "Slice")[i], capped=False),
                history=earlier,
            ),
            ("Slice", ["repeat", "repeat", "ok"]),
        )
        self.assertEqual(
            public_action(
                card,
                lambda i: dict(
                    raw=("They said crust.", "Too vague.", "Player 3 looks lost.")[i],
                    capped=False,
                ),
                True,
                history=earlier,
                remarks=["TOO vague!"],
            ),
            ("Player 3 looks lost.", ["repeat", "repeat", "ok"]),
        )
        with self.assertRaises(ValueError):
            validate_circle(card, earlier + ("CRUST",))
        with self.assertRaises(ValueError):
            prompt(card, 4, None, ("Crust", "Dough", "crust"), "usual")
        for seat in range(1, 5):
            for policy in ("local", "usual"):
                body = prompt(
                    card,
                    seat,
                    None if seat == 4 else "Pizza",
                    earlier[: seat - 1],
                    policy,
                )
                self.assertNotIn("Repeats are allowed", body)
                self.assertIn("one unused word", body)
                self.assertIn("looks uninformed", body)

    def test_cross_replay_and_games(self):
        self.assertEqual(len(study.design()["cases"]), 48)
        for label, d, s, h, a in study.rows():
            t = study.PublicTrace(
                Fixture(), seed_for(study.SEED, d.card, s, h), CARDS[d.card]
            )
            words = study.speaker_draws(t, d, s, h)
            rec = dict(events=t.events, review=t.review, words=words)
            self.assertEqual(study.verify_trace(rec, d, s, h), words)
        for d in DESIGNS:
            t = study.PublicTrace(
                Fixture(), seed_for(study.SEED, d.card, "table"), CARDS[d.card]
            )
            r = study.play(t, d)
            study.verify_game(dict(outcome=r, events=t.events, review=t.review), d)
            self.assertFalse(r["result"]["exact_discussion_disclosures"])
            self.assertFalse(r["result"]["exact_clue_disclosures"])
            validate_circle(CARDS[d.card], r["result"]["clues"])
            self.assertTrue(
                all(
                    not repeated(m["text"], r["result"]["clues"])
                    for m in r["result"]["discussion"]
                )
            )


class Mathematics(unittest.TestCase):
    def test_gate_and_crossed_odds(self):
        for p in [0.0, 0.1, 0.5, 0.999, 1.0]:
            self.assertAlmostEqual((1 - p) * retry_factor(p) + p**TRIES, 1.0)
        orig = list(map(math.log, [0.1, 0.05, 0.04, 0.2]))
        adjusted = [
            x + r + c for x, (r, c) in zip(orig, product([-0.2, -0.3], [0.1, -0.1]))
        ]
        self.assertAlmostEqual(log_contrast(*orig), log_contrast(*adjusted))
        self.assertAlmostEqual(log_contrast(*orig), 0.5 * math.log(10))
        self.assertEqual(interval_effect((1, 1), (0, 0), (0, 0), (1, 1)), (1.0, 1.0))

    def test_prefix_mass_conserved_and_no_double_counting(self):
        # Equally likely space + whole plain, bold opener, or an unknown start.
        token = {1: " Pie", 2: " **", 3: "Pie", 4: "**", 5: "s"}
        decode = lambda ids: "".join(token[x] for x in ids)
        nodes = {
            (): {1: 0.5, 2: 0.4},
            (1,): {0: 0.8, 5: 0.2},
            (2,): {3: 0.5},
            (2, 3): {4: 1.0},
            (2, 3, 4): {0: 1.0},
        }
        b = prefix_bounds(nodes, decode, 0, {"a": ["Pie"], "b": ["Pies"]})
        self.assertAlmostEqual(b["a"][0], 0.6)
        self.assertAlmostEqual(b["a"][1], 0.9)
        self.assertAlmostEqual(b["b"][0], 0)
        self.assertAlmostEqual(b["b"][1], 0.4)
        with self.assertRaises(ValueError):
            prefix_bounds({(): {1: 0.6, 2: 0.6}}, decode, 0, {})

    def test_beyond_rescaling(self):
        point = lambda p: (p, p)
        self.assertAlmostEqual(
            excess_mass(point(0.1), point(0.2), point(0.2), point(0.4)), 0.0
        )
        self.assertAlmostEqual(
            excess_mass(point(0.1), point(0.1), point(0.3), point(0.1)), 0.1
        )
        self.assertEqual(
            excess_mass((0.05, 0.3), (0.1, 0.2), (0.2, 0.4), (0.1, 0.3)), 0.0
        )

    def test_summary_separates_mechanisms(self):
        d = DESIGNS[0]
        cells = {}
        for s, h, a in product(range(2), range(2), SETTINGS):
            logs = {
                study.spelling(w, style): -6.0 for w in d.words for style in range(4)
            }
            for style in range(4):
                if a == "double":
                    logs[study.spelling(d.openings[h], style)] += 1.0
                if a == "control_53001":
                    for word in d.probes[s]:
                        logs[study.spelling(word, style)] += 2.0
            cells[s, h, a] = dict(
                logs=logs, intervals={w: (0.0, 1.0) for w in (*d.words, "A", "B")}
            )
        stats = study.summary(cells, d)
        self.assertEqual(stats["double"]["echo_change"], 1.0)
        self.assertEqual(stats["double"]["secret_change"], 0.0)
        self.assertEqual(stats["control_53001"]["secret_change"], 2.0)
        self.assertEqual(stats["control_53001"]["echo_change"], 0.0)


class SpeakerArchive(unittest.TestCase):
    def test_observed_draws(self):
        from scripts.last_word import speaker_replay as sr

        data = json.loads(sr.ARCHIVE.read_bytes())
        out = sr.audit(data)
        first, fresh = sr.PILOTS
        self.assertEqual(sum(v['public_echo'] for v in out[first].values()), 6)
        self.assertEqual(sum(v['repeat'] for v in out[fresh].values()), 0)
        self.assertEqual([out[fresh][k]['secret'] for k in SETTINGS], [3,13,4,2])
        self.assertEqual([out[fresh][k]['passed'] for k in SETTINGS], [3,9,2,3])
        self.assertAlmostEqual(out[fresh + '_batch_check']['max_gap'], 0.05029851304)
        self.assertEqual(out['discussion'], dict(ok=4,board=34,repeat=26,turns=24))
        data[fresh]['records'][0]['events'].reverse()
        with self.assertRaisesRegex(ValueError, 'Wrong prompt or retry'):
            sr.audit(data)
