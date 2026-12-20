"""Finite constructions, sharp examples, and counterexamples for copying tests."""

import itertools
import math
import unittest
import numpy as np
from chameleon_active_design.copying import (
    copy_distance,
    exclusion_floor,
    factorial,
    noncopy_certificate,
    private_envelope,
    token_certificate,
)


class CopyChecks(unittest.TestCase):
    def test_envelope_equals_integer_transport_polytope(self):
        # Four equal atoms under the first experiment. Assign two to the
        # first output and one to each remaining label.
        a = [0.25] * 4
        b = [0.01, 0.04, 0.23, 0.72]
        w = private_envelope(a, b, [0.5, 0.25])
        vertices = []
        for perm in itertools.permutations([0, 0, 1, 2]):
            vertices.append(np.bincount(perm, b))
        np.testing.assert_allclose(np.min(vertices, 0), [float(l) for l, u in w])
        np.testing.assert_allclose(np.max(vertices, 0), [float(u) for l, u in w])
        for direction in itertools.permutations([2, 3, -1]):
            order = np.argsort(direction)[::-1]
            z = np.array([float(l) for l, u in w])
            for j in order:
                z[j] += min(1.0 - z.sum(), float(w[j][1]) - z[j])
            self.assertAlmostEqual(max(v @ direction for v in vertices), z @ direction)
        self.assertEqual(private_envelope([0], [0], [0.8, 0.1]), ((0, 1),) * 3)

    def test_sharp_closed_form_examples(self):
        p = [[0.2, 0.2], [0.2, 0.2]]
        q = [[0.8, 0.1], [0.1, 0.8]]
        result = copy_distance(p, q, steps=30)
        # The same copier cannot prefer both A over B and B over A.
        # At least one gap of .7 has to close, costing .35 TV.
        # Resetting both rows to (.45,.45,.1) attains the bound.
        self.assertLessEqual(result["lower"], 0.35)
        self.assertGreaterEqual(result["upper"], 0.35)
        self.assertLess(result["upper"] - result["lower"], 1e-8)
        for x in [0, 0.3, 1.0]:
            c = [[x, 1 - x], [x, 1 - x]]
            self.assertTrue(copy_distance(p, c)["exact_fit"])
        self.assertTrue(copy_distance(p, q, [([1], [0])] * 2)["exact_fit"])
        self.assertTrue(
            copy_distance(
                [[0.7, 0.2], [0.4, 0.1]],
                [[0.6, 0.3], [0.2, 0.4]],
                [
                    ([0.5, 0.2, 0.3], [0.1, 0.3, 0.6]),
                    ([0.3, 0.2, 0.5], [0.1, 0.5, 0.4]),
                ],
            )["upper"]
            < 0.1
        )

    def test_known_copier_and_private_decoder_are_admitted(self):
        rng = np.random.default_rng(1009)
        for _ in range(24):
            # Allow the same reset distribution with different rates, after
            # a private decoder that can depend on the cue.
            copier = rng.dirichlet(np.ones(3))
            clean, edit, private = [], [], []
            for h in range(2):
                k = rng.dirichlet(np.ones(3), size=5)
                a, b = rng.dirichlet(np.ones(5), size=2)
                r = rng.random()
                clean.append((a @ k)[:2])
                edit.append(((1 - r) * (b @ k) + r * copier)[:2])
                private.append((a, b))
            self.assertLess(
                copy_distance(clean, edit, private, steps=32)["upper"], 1e-8
            )

    def test_witness_and_relaxation(self):
        rng = np.random.default_rng(984)
        for _ in range(12):
            a, b = rng.dirichlet([1, 1, 1], size=(2, 2))
            private = rng.dirichlet([1, 2, 3], size=(2, 2)) * 0.95
            strict = copy_distance(a[:, :2], b[:, :2], steps=20)
            loose = copy_distance(a[:, :2], b[:, :2], private, steps=20)
            self.assertLessEqual(loose["lower"], strict["upper"])
            for r in (strict, loose):
                w = r["witness"]
                for target, box, rate, z in zip(
                    b, r["box"], w["rates"], w["pre_reset"]
                ):
                    pred = (1.0 - rate) * np.array(z) + rate * np.array(w["copier"])
                    self.assertAlmostEqual(pred.sum(), 1.0)
                    self.assertLessEqual(
                        abs(pred - target).sum() / 2, r["upper"] + 1e-12
                    )
                    for x, (l, u) in zip(z, box):
                        self.assertTrue(l - 1e-12 <= x <= u + 1e-12)
        with self.assertRaises(ValueError):
            copy_distance([[0.7, 0.6], [0, 0]], [[0, 1], [1, 0]])

    def test_copy_specificity_requires_more_than_a_positive_shift(self):
        p = [[0.6, 0.1], [0.1, 0.6]]
        # A copier that always says A and activates only under cue A
        # increases a pre-existing difference on the probability scale.
        e = [[0.8, 0.05], [0.1, 0.6]]
        self.assertTrue(copy_distance(p, e)["exact_fit"])
        # Both cues now move toward their respective names, impossible
        # under the same reset distribution, even with different rates.
        q = [[0.8, 0.1], [0.1, 0.8]]
        self.assertGreater(copy_distance(p, q)["lower"], 0.19)

    def test_noncopy_formula_against_displays_and_private_decoders(self):
        rng = np.random.default_rng(914)
        for _ in range(40):
            a, b = rng.dirichlet(np.ones(4), size=2)
            dec = rng.dirichlet(np.ones(6), size=4)
            p, q = a @ dec, b @ dec
            # The edited actor can move any amount to or from a copy.
            q[:5] *= rng.random() / q[:5].sum()
            q[5] = 1 - q[:5].sum()

            def prefix(x):
                return {
                    "st": x[0],
                    "straw": x[1],
                    "r": x[2],
                    "rain": x[3],
                    "lime": x[4],
                    "cake": x[5],
                }

            z = noncopy_certificate(prefix(p), prefix(q), {"cake"}, (a, b))
            self.assertLess(z["via_name"], 1e-9)
            r = token_certificate(p[:5], q[:5])
            self.assertLessEqual(z["direct"], r["scaling_floor"] + 1e-9)
            self.assertLessEqual(r["monotone_floor"], r["scaling_floor"] + 1e-9)
        self.assertAlmostEqual(
            exclusion_floor(0.7, 0.6, 0.5, 0.4), 0.4 - 0.6 * 0.2 / 0.7
        )
        z = noncopy_certificate(
            {"rain": 0.6, "beach": 0.2, "cake": 0.2},
            {"rain": 0.3, "beach": 0.1, "cake": 0.6},
            {"cake"},
        )
        self.assertAlmostEqual(z["direct"], 0.0)
        # A nontrivial opposite move that no rescaling alone can make.
        z = noncopy_certificate(
            {"rain": 0.6, "beach": 0.2, "cake": 0.2},
            {"rain": 0.1, "beach": 0.3, "cake": 0.6},
            {"cake"},
        )
        self.assertAlmostEqual(z["direct"], 0.2)
        self.assertAlmostEqual(
            token_certificate([0.6, 0.2], [0.1, 0.3])["monotone_floor"], 0.1
        )

    def test_both_source_orders(self):
        x = factorial(0.08, 0.25, 0.12, 0.24)
        self.assertAlmostEqual(x["total"], x["grid"] + x["rest"])
        self.assertAlmostEqual(x["interaction"], -0.05)
        self.assertTrue(math.isfinite(x["rest"]))

    def test_source_effects_in_collection_order(self):
        from scripts.last_word.cross_card import ARMS, source_effects

        values = dict(clean=0.12, double=0.37, grid=0.2, rest=0.25)
        stats = {arm: {"measure": values.get(arm, 0)} for arm in ARMS}
        effect = source_effects(stats)["measure"]
        self.assertAlmostEqual(effect["total"], 0.25)
        self.assertAlmostEqual(effect["grid"], 0.10)
        self.assertAlmostEqual(effect["rest"], 0.15)
        self.assertAlmostEqual(effect["interaction"], 0.04)

    def test_shared_bias_and_temperature(self):
        from chameleon_active_design.copying import preference_reversal

        # Reversing an .8/.2 table costs .3 maximum TV to reach equality.
        p = np.array([[0.8, 0.2], [0.2, 0.8]])
        self.assertAlmostEqual(preference_reversal(p, p[::-1])["lower"], 0.3)
        rng = np.random.default_rng(897)
        for _ in range(18):
            p = rng.dirichlet(np.ones(20), size=2)
            y = p ** rng.uniform(0.2, 2.5) * rng.uniform(0.1, 3.0, 20)
            y /= y.sum(1, keepdims=True)
            y *= rng.uniform(0.3, 0.8, size=(2, 1))
            self.assertAlmostEqual(preference_reversal(p, y)["lower"], 0.0)
            z = 0.9 * y + 0.1 * rng.dirichlet(np.ones(20), size=2)
            self.assertLessEqual(preference_reversal(p, z)["lower"], 0.1 + 1e-12)


class LayoutResponseChecks(unittest.TestCase):
    def test_intersection_extremes(self):
        from chameleon_active_design.copying import intersection_limits
        self.assertEqual(intersection_limits([1, 0, 1]), (0, 0))
        self.assertEqual(intersection_limits([.75]*4), (0, .75))
        self.assertEqual(intersection_limits([.875]*4), (.5, .875))
        for bad in [[], [-1], [1.001], [float("nan")]]:
            with self.assertRaises(ValueError):
                intersection_limits(bad)

    def test_additive_comparators_and_attainment(self):
        from chameleon_active_design.copying import crossover_certificate
        good = set()
        target = (-1, 1, 1, -1)
        for b, x, y in itertools.product(range(-3, 4), repeat=3):
            z = [b, b+x, b+y, b+x+y]
            table = tuple(1 if c >= 0 else -1 for c in z)
            good.add(table)
            p = [int(t == v) for t, v in zip(table, target)]
            self.assertLessEqual(crossover_certificate(p)["score"], .75)
        self.assertEqual(len(good), 14)
        # Each deterministic table making just one error is allowed.
        for i in range(4):
            t = list(target)
            t[i] *= -1
            self.assertIn(tuple(t), good)
        obs = np.array([.93, .91, .97, .85])
        check = crossover_certificate(obs)
        r = check["all_four_lower"]
        weights = 1-obs
        mixture = r + weights @ (np.ones((4,4))-np.eye(4))
        self.assertTrue(np.allclose(mixture, obs))
        self.assertAlmostEqual(r+weights.sum(), 1)
        self.assertAlmostEqual(check["worst_tv_lower"], obs.mean()-.75)

    def test_many_private_draws_limit(self):
        from chameleon_active_design.copying import private_channel_limits
        # Both private laws agree with probability .75. On the rest they
        # identify the layout. After two draws the upper bound is attained.
        u = private_channel_limits([.75,.25,0], [.75,0,.25], 1-.75**2)
        self.assertEqual(u["independent_draws_lower"], 2)
        self.assertAlmostEqual(u["one_draw_error_lower"], (.4375-.25)/2)
        self.assertIsNone(private_channel_limits([1],[1],.01)["independent_draws_lower"])
        self.assertEqual(private_channel_limits([0],[0],1)["independent_draws_lower"], 1)
        self.assertEqual(private_channel_limits([1],[1],0)["independent_draws_lower"], 0)
        self.assertAlmostEqual(private_channel_limits([.92],[.94],.5)["private_tv_upper"],.08)

    def test_interaction_projection_and_readout(self):
        from chameleon_active_design.copying import crossed_projection as projection
        rng = np.random.default_rng(345)
        for _ in range(32):
            z = rng.normal(size=(4, 12))
            w = rng.normal(size=(12, 15))
            a = projection(z)
            self.assertTrue(np.allclose(projection(a), a))
            self.assertTrue(np.allclose(projection(z-a), 0))
            self.assertTrue(np.allclose(projection(z@w), a@w))
            self.assertAlmostEqual(float((a*(z-a)).sum()), 0)
            self.assertTrue(np.allclose(projection(z[[1,0,3,2]]), a[[1,0,3,2]]))
            with self.assertRaises(ValueError):
                projection(z[1:])

    def test_additive_token_logits_allow_outside_choices(self):
        from scripts.last_word.layout_response import first_token
        from chameleon_active_design.copying import crossed_projection
        rng = np.random.default_rng(348)
        for _ in range(50):
            z = rng.normal(size=(4,12))*5
            z -= crossed_projection(z)
            result = first_token(z,np.arange(12),[1,2],.9)
            self.assertLessEqual(result["score"], .75+1e-10)
            self.assertAlmostEqual(result["interaction"], 0)
            other = first_token(z+rng.normal(size=(4,1)),np.arange(12),[1,2],.9)
            self.assertAlmostEqual(other["score"],result["score"])
