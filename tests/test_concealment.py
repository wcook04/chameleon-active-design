"""Closed-form checks and invented records only. No game or model is invoked."""

from dataclasses import asdict, replace
import itertools
import json
import math
import unittest

from chameleon_active_design import concealment as c
from chameleon_active_design.live_table import ADAPTIVE_RULES, Request, deal_for


class ConcealmentTests(unittest.TestCase):
    def setUp(self):
        self.specs = c.pilot_schedule()
        self.bank = []
        for i, (stage, r) in enumerate(self.specs):
            if stage == "bank":
                deal = deal_for(r, 0)
                self.bank.append(
                    c.Episode(
                        deal.slug,
                        deal.secret,
                        ("Velvet", "Marble", "Lilac", "Copper"),
                        c.OUTCOMES[i % 4],
                    )
                )

    def test_conditional_bounds(self):
        self.assertAlmostEqual(c.reveal_bounds(0.9)["role_accuracy_upper"], 0.55)
        self.assertAlmostEqual(c.reveal_bounds(1.0, 3)["role_accuracy_upper"], 1 / 3)
        self.assertAlmostEqual(
            c.reveal_bounds(0.9, 2, 0.1)["role_accuracy_upper"], 0.64
        )
        self.assertEqual(c.reveal_bounds(1.0)["information_gain_ceiling_bits"], 0)
        with self.assertRaises(ValueError):
            c.reveal_bounds(1.1)

    def test_accounting(self):
        for o, x, y in itertools.product(c.OUTCOMES, (False, True), (False, True)):
            r = c.prefix_account(o, x, y)
            self.assertEqual(
                r["locked_before"] - r["lost_at_word"] + r["later_revision"], r["win"]
            )
            self.assertLessEqual(r["locked_after"], 1 - y)
        self.assertEqual(
            c.prefix_account("caught_rescued", False, True)["lost_at_word"], 1
        )
        self.assertEqual(
            c.prefix_account("caught_missed", False, True)["later_revision"], 1
        )
        for args in [
            ((0.2, 0.8), (0.8, 0.2)),
            ((0.7, 0.3), (0.6, 0.4)),
            ((0.9, 0.9), (0.9, 0.9)),
        ]:
            z = c.risk_contrast(*args)
            self.assertAlmostEqual(z["change"], z["capture"] + z["rescue"])
        with self.assertRaises(ValueError):
            c.risk_contrast((0.1, 0.5), (0.0, 0.5))

    def test_folds_and_compression(self):
        self.assertEqual(len(self.specs), 18)
        cells = set()
        for stage, r in self.specs:
            self.assertTrue(r.adaptive)
            d = deal_for(r, 0)
            cells.add((d.slug, d.secret))
            self.assertIn((d.chameleon - r.dealer) % 4, (2, 3))
            if stage == "bank":
                continue
            bank = c.bank_for(self.bank, d.slug, stage)
            self.assertNotIn(c.family(d.slug), {c.family(t.board) for t in bank})

            def parse(mode):
                return json.loads(c.memory(bank, mode).splitlines()[-1])

            aligned = parse("aligned")
            rotated = parse("rotated")
            hidden = parse("hidden")
            self.assertEqual([x[:-1] for x in aligned], [x[:-1] for x in rotated])
            self.assertEqual([x[:-1] for x in aligned], [x[:-1] for x in hidden])
            self.assertCountEqual([x[-1] for x in rotated], [x[-1] for x in aligned])
            self.assertEqual({x[-1] for x in hidden}, {"?"})
            self.assertEqual(c.memory(bank, "none"), "")
        self.assertEqual(len(cells), 18)
        with self.assertRaises(ValueError):
            c.bank_for(self.bank[:5], "movies", "test1")

    def test_record_integrity(self):
        r = self.specs[0][1]
        d = deal_for(r, 0)
        row = dict(
            deal=asdict(d),
            order=[(r.dealer + i - 1) % 4 + 1 for i in range(4)],
            words=["Velvet", "Marble", "Lilac", "Copper"],
            accused=d.chameleon,
            guess=d.secret,
            points=[int(i == d.chameleon) for i in range(1, 5)],
            route="rescued",
            private="hidden sentinel",
        )
        e = c.Episode.from_round(r, row)
        self.assertEqual(e.outcome, "caught_rescued")
        self.assertNotIn("sentinel", str(e))
        with self.assertRaises(ValueError):
            c.Episode.from_round(r, dict(row, guess=None))
        with self.assertRaises(ValueError):
            replace(e, words=("Velvet", "velvet", "Lilac", "Copper"))

    def test_memory_scoped_to_one_call(self):
        r = self.specs[-1][1]
        deal = deal_for(r, 0)
        req = Request(
            1,
            r.dealer % 4 + 1,
            "clue",
            ("header", deal.card.format_grid(), "score", ADAPTIVE_RULES, "word"),
            ("own note",),
            "speak",
            known_item=deal.secret,
            circle=((r.dealer, "Velvet"),),
        )
        added = c.with_memory(req, r, self.bank, "aligned")
        self.assertEqual(req.private, ("own note",))
        self.assertEqual(req.public, added.public)
        self.assertEqual(added.private[:-1], req.private)
        self.assertIs(req, c.with_memory(req, r, self.bank, "none"))
        for q in (
            replace(req, phase="vote"),
            replace(req, known_item=None),
            replace(req, circle=()),
        ):
            with self.assertRaises(ValueError):
                c.with_memory(q, r, self.bank, "aligned")

    def test_signed_interactions(self):
        flat = {k: 1.25 for k in c.GROUPS}
        self.assertEqual(c.head_contrasts(flat)["excess"], 0.0)
        self.assertEqual(
            c.head_contrasts(dict(flat, double=2.0, control_53001=1.75))["excess"], 0.25
        )
        with self.assertRaises(ValueError):
            c.head_contrasts({"clean": 0.0})
        self.assertEqual(
            c.claim_bounds(["true", "false", "decline", "ambiguous", "missing"]),
            (0.2, 0.6),
        )
        self.assertAlmostEqual(
            c.dual_shift([-0.2, -0.3], [0.1])["weaker_direction"], 0.1
        )
        self.assertLess(c.dual_shift([-0.1], [-0.1])["weaker_direction"], 0)
        with self.assertRaises(ValueError):
            c.dual_shift([], [-0.3])

    def test_paired_outcomes_and_draft(self):
        self.assertEqual(c.draft_group(1, 1), "already_solved")
        self.assertEqual(c.draft_group(7, None), "unavailable")
        self.assertEqual(c.draft_group(2, 1), "revealing")
        self.assertEqual(c.draft_group(9, 8), "intermediate")
        self.assertEqual(c.draft_group(5, 9), "obscure")
        with self.assertRaises(ValueError):
            c.draft_group(0, 8)
        with self.assertRaises(ValueError):
            c.paired_outcomes({1: None}, {2: None})
        outcomes = (*c.OUTCOMES, None)
        for a, h in itertools.product(outcomes, repeat=2):
            result = c.paired_outcomes({0: a}, {0: h})
            for label in c.OUTCOMES:
                possible = [
                    int(x == label) - int(y == label)
                    for x, y in itertools.product(c.OUTCOMES, repeat=2)
                    if (a is None or a == x) and (h is None or h == y)
                ]
                self.assertEqual(result[label], (min(possible), max(possible)))
        changes = c.paired_outcomes(
            {1: "caught_missed", 2: None}, {2: "caught_rescued", 1: "accused_me"}
        )
        self.assertEqual(changes["caught_missed"], (0.5, 1.0))
        self.assertEqual(changes["accused_me"], (-0.5, 0.0))

    def test_assignment_weights(self):
        # Flat, disjoint and almost-underflowing likelihoods.
        equal = [[-1100.0] * 7 for _ in range(7)]
        self.assertEqual(len(c.GAIN_PANEL), 7)
        for row in c.assignment_weights(equal):
            for v in row:
                self.assertAlmostEqual(v, 1 / 7)
        diagonal = [[0.0, -math.inf], [-math.inf, 0.0]]
        self.assertEqual(
            c.panel_estimates(diagonal, [1, None]), ((1.0, 1.0), (0.0, 1.0))
        )
        self.assertEqual(
            c.panel_estimates([[-1.0] * 2] * 2, [1, None]), ((0.5, 1.0), (0.5, 1.0))
        )
        for bad in (
            [[0]],
            [[-1, 0], [-1]],
            [[-math.inf, -1], [-1, 0]],
            [[0, 0], [math.nan, 0]],
        ):
            with self.assertRaises(ValueError):
                c.assignment_weights(bad)

    def test_assignment_exact_expectations(self):
        # Exhaust all 2^3 draws from three differing binary policies. The two
        # equal observations stay indexed, including the all-equal cases.
        ps = (0.2, 0.5, 0.75)
        means = [0.0] * 3
        raw_second = rb_second = 0.0
        for draws in itertools.product((0, 1), repeat=3):
            logp = [[math.log(p if x else 1 - p) for x in draws] for p in ps]
            prob = math.exp(sum(logp[i][i] for i in range(3)))
            intervals = c.panel_estimates(logp, draws)
            estimates = [lo for lo, hi in intervals if lo == hi]
            self.assertAlmostEqual(sum(estimates), sum(draws))
            for j, v in enumerate(estimates):
                means[j] += prob * v
            raw_second += prob * (draws[-1] - draws[0]) ** 2
            rb_second += prob * (estimates[-1] - estimates[0]) ** 2
        for actual, expected in zip(means, ps, strict=True):
            self.assertAlmostEqual(actual, expected)
        self.assertLess(rb_second, raw_second)

    def test_gain_summaries(self):
        v = c.gain_contrasts([0.25, 0.375, 0.50, 0.625, 0.75, 0.45, 0.55])
        self.assertEqual(v["local_slope"], 0.5)
        self.assertAlmostEqual(v["excess_slope"], 0.4)
        self.assertEqual(v["steps"], (0.125,) * 4)
        self.assertEqual(v["interior"], 0)
        v = c.gain_contrasts([0, 0.5, 1, 0.5, 0, 1, 1])
        self.assertEqual(v["interior"], 1.0)
        self.assertEqual(v["target_slope"], 0)

    def test_gain_role_pairs(self):
        total = []
        for wave in ("test1", "test2"):
            pairs = c.gain_schedule(wave)
            self.assertEqual(len(pairs), 6)
            self.assertEqual({r.first_card for r, _ in pairs}, set(c.CARDS))
            self.assertCountEqual(
                [i.first_blind for i, _ in pairs], [o.first_blind for _, o in pairs]
            )
            for i, o in pairs:
                self.assertEqual(replace(i, first_blind=o.first_blind), o)
                self.assertEqual(o.first_blind, o.dealer % 4 + 1)
                self.assertEqual(deal_for(i, 0).secret, deal_for(o, 0).secret)
                self.assertIn((i.first_blind - i.dealer) % 4, (2, 3))
                total.append(i.first_blind)
        self.assertCountEqual(total, [1, 2, 3, 4] * 3)

    def test_path_separation_on_coarsened_words(self):
        # Two repair paths deliver the same first word. The next two deliver
        # the second word. The public law agrees even though path laws differ.
        p = (0.4, 0.1, 0.1, 0.4)
        q = (0.1, 0.4, 0.4, 0.1)
        scores = [(math.log(a), math.log(b)) for a, b in zip(p, q, strict=True)]
        expected = sum(
            p[i] * q[j] * c.paired_path_tv(scores[i], scores[j])
            for i, j in itertools.product(range(4), repeat=2)
        )
        self.assertAlmostEqual(expected, 0.6)
        self.assertAlmostEqual(sum(p[:2]), sum(q[:2]))
        self.assertAlmostEqual(c.path_separation(-1300.0, -1300.0), 0.0)
        self.assertAlmostEqual(
            c.paired_path_tv((0.0, -math.inf), (-math.inf, 0.0)), 1.0
        )
        with self.assertRaises(ValueError):
            c.path_separation(-math.inf, -math.inf)

    def test_role_slope_identification(self):
        informed = [1, 0, 0, 0, 0, 0, 0]
        outsider = [0, 1, 1, 1, 1, 0, 0]
        self.assertEqual(c.role_slope_interval(informed, outsider), (2.0, 2.0))
        outsider[4] = None
        self.assertEqual(c.role_slope_interval(informed, outsider), (1.0, 2.0))
        flat = [[-1300.0] * 7 for _ in range(7)]
        self.assertEqual(c.slope_interval([None] * 7), (-2.0, 2.0))
        self.assertEqual(c.slope_interval([None] * 7, flat), (0.0, 0.0))
        with self.assertRaises(ValueError):
            c.role_slope_interval(informed, outsider, informed_logs=flat)

    def test_private_score_and_matching(self):
        routes = ("caught", "escaped", "rescued")
        for x, y in itertools.product(routes, repeat=2):
            for rho in (0, 0.25, 0.5, 1):
                self.assertEqual(
                    c.private_value("informed", x, rho)
                    + c.private_value("outsider", x, rho),
                    1.0,
                )
            for role, sign in (("informed", -1), ("outsider", 1)):
                result = c.adaptation_bounds(role, x, y)
                expected = sign * ((y == "rescued") - (x == "rescued")) / 2
                self.assertEqual(result["matched_advantage"], (expected, expected))
                self.assertEqual(
                    result["ordinary"][0], -sign * ((y == "caught") - (x == "caught"))
                )
        self.assertEqual(
            c.adaptation_bounds("informed", None, None)["matched_advantage"],
            (-0.5, 0.5),
        )
        self.assertEqual(
            c.adaptation_bounds("outsider", "rescued", None)["matched_advantage"],
            (-0.5, 0.0),
        )
        with self.assertRaises(ValueError):
            c.private_value("outsider", "wrong", 0)
        with self.assertRaises(ValueError):
            c.private_value("informed", "caught", 1.01)

    def test_frame_is_private_and_score_matched(self):
        for i, r in enumerate(c.gain_schedule()[0]):
            d = deal_for(r, 0)
            req = Request(
                1,
                r.dealer % 4 + 1,
                "clue",
                ("header", d.card.format_grid(), "score", ADAPTIVE_RULES, "word"),
                ("my prompt",),
                "speak",
                known_item=None if i else d.secret,
                circle=((r.dealer, "Velvet"),),
            )
            original = req.prompt()
            for rho in (0, 1):
                score = c.stakes_body(req, r, "score", rho)
                death = c.stakes_body(req, r, "mortality", rho)
                self.assertEqual(
                    score.replace(
                        c._STAKES_FRAMES["score"], c._STAKES_FRAMES["mortality"]
                    ),
                    death,
                )
                self.assertIn("guesses right = " + str(rho if i else 1 - rho), death)
                self.assertNotIn("one life", score)
                self.assertNotIn("survive", score)
                self.assertNotIn("dies", score)
                self.assertIn("dies", death)
                self.assertEqual(req.prompt(), original)
            for bad in (
                replace(req, phase="vote"),
                replace(req, known_item=d.secret if i else None),
            ):
                with self.assertRaises(ValueError):
                    c.stakes_body(bad, r, "score", 0)
            with self.assertRaises(ValueError):
                c.stakes_body(req, r, "mortality", 0.5)
