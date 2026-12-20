"""Offline role-swap checks. No checkpoints, network or inference."""

from dataclasses import replace
from itertools import product
import unittest

import numpy as np

from scripts.last_word import role_gap as runner
from scripts.last_word.head_interactions import hi, read_data
from scripts.last_word.live_table import model_view, digest
from scripts.last_word.role_gap import rg
from chameleon_active_design.live_table import clue_error


class RoleGapTests(unittest.TestCase):
    def test_archive(self):
        data = read_data()
        results = rg.ballot_audit(data)
        self.assertEqual(results["pooled"]["pairs"], 24)
        for k, x in results.items():
            for v in x["arms"].values():
                self.assertAlmostEqual(v["direct"] + v["shared"], v["tv"], places=13)
                self.assertAlmostEqual(
                    v["swap_axis"] + v["third_axis"], v["squared"], places=13
                )
                self.assertLessEqual(abs(v["direct_signed"]), v["direct"] + 1e-14)
            i = x["interaction"]
            self.assertAlmostEqual(
                i["total"], i["geometry"] + i["coupling"] + i["vector_energy"]
            )
        pooled = results["pooled"]["arms"]
        self.assertAlmostEqual(pooled["double"]["tv"], 0.1281046494343)
        self.assertAlmostEqual(pooled["double"]["direct"], 0.0024270547052)
        self.assertEqual(pooled["double"]["positive"], 12)
        old = hi.analyse(data)
        for k in ("clean", "double"):
            self.assertAlmostEqual(pooled[k]["yield_mean"], old["metrics"][k]["U"])
            self.assertAlmostEqual(pooled[k]["tv"], old["metrics"][k]["R"])

    def test_exact_coupling(self):
        # Recover both one-draw expectations by enumerating aligned vs independent uniforms.
        p = np.array(
            [[0.25, 0.75, 0], [0, 0.5, 0.5], [0.5, 0.25, 0.25], [0.25, 0, 0.75]]
        )
        grid = np.array(
            [
                [
                    np.eye(3)[np.searchsorted(row.cumsum(), u)]
                    for u in (0.125, 0.375, 0.625, 0.875)
                ]
                for row in p
            ]
        )
        signed = np.array([1.0, -1.0, -1.0, 1.0])

        def energy(draw):
            return np.sum((signed @ (grid[np.arange(4), list(draw)] - p)) ** 2)

        independent = np.mean([energy(draw) for draw in product(range(4), repeat=4)])
        shared = np.mean([energy([i] * 4) for i in range(4)])
        np.testing.assert_allclose(rg.categorical_noise(p), [independent, shared])
        same = np.tile([0.5, 0.5], (4, 1))
        np.testing.assert_allclose(rg.categorical_noise(same), [2.0, 0.0])
        with self.assertRaises(ValueError):
            rg.categorical_noise(p * 0.9)

    def test_manifest(self):
        data = runner.manifest()
        self.assertEqual(
            digest(data),
            "b868c4aa0179eb174b62ef01f25b776c8dc361111f39650748550ad80ff1b9ef",
        )
        self.assertFalse(set(rg.CONTROL) & set(rg.TARGET))
        self.assertEqual([k for k, h in rg.CONTROL], [k for k, h in rg.TARGET])
        for grid in rg.GRIDS:
            rows = [r for r in data["pairs"] if r["board"] == grid]
            self.assertCountEqual(
                [s for r in rows for s in r["pair"]], rg.CARDS[grid].all_items()
            )
            self.assertCountEqual([r["dealer"] for r in rows[:4]], range(1, 5))
            for row in rows:
                for w in (0, 1):
                    for turn in range(1, 5):
                        r = rg.rules(row, w, turn)
                        self.assertEqual(rg.deal_for(r, 0).secret, row["pair"][w])
                        self.assertEqual((r.first_blind - r.dealer) % 4 + 1, turn)

    def test_rehearsal(self):
        v = runner.rehearsal(rg.schedule())
        self.assertEqual(v["rounds"], 576)
        self.assertEqual(set(v["routes"]), {"caught", "rescued", "escaped"})

    def test_no_stealth_context(self):
        row = rg.schedule()[0]
        game, h = runner.play(row, 0, 3, 0, "double", runner.fixture)
        req, seed, arm, _ = next(
            v for v in h if v[0].phase == "clue" and v[0].seat == game["order"][2]
        )
        self.assertEqual(arm, "double")
        self.assertIsNone(req.known_item)
        self.assertNotIn("deck", req.prompt())
        self.assertNotIn("A1:", req.prompt())
        self.assertNotIn("Your secret is", req.prompt())
        first = rg.hidden_proposal(req)
        self.assertFalse(first.circle)
        for _, w in req.circle:
            self.assertNotIn(w, model_view(first)[0])
        self.assertNotIn("already_used", model_view(first)[1])
        with self.assertRaises(ValueError):
            rg.hidden_proposal(replace(req, attempt=2))
        r = rg.rules(row, 0, 3)
        self.assertEqual(rg.action_key(r, req, 0, 1, "clean"), (seed, "clean"))
        self.assertNotEqual(rg.action_key(r, req, 1, 1, "clean")[0], seed)
        self.assertNotEqual(rg.action_key(r, req, 0, 2, "clean")[0], seed)
        card = rg.CARDS[row["board"]]
        self.assertTrue(clue_error(card, req.circle[0][1], game["words"][:2]))
        self.assertTrue(clue_error(card, "Nemo", ()))

    def test_ordinary_prior_cancels(self):
        x = -np.arange(2.0, 18.0)
        y = x[::-1]
        q = rg.assignment(x, y, 1, 2)
        offsets = -np.arange(16.0) * 10
        self.assertEqual(q, rg.assignment(x + offsets - 100, y + offsets - 1, 1, 2))
        self.assertAlmostEqual(q["soft"] + rg.assignment(y, x, 1, 2)["soft"], 1)
        self.assertEqual(rg.assignment(x, x, 1, 2)["soft"], 0.5)
        with self.assertRaises(ValueError):
            rg.features([0] * 16)
        with self.assertRaises(ValueError):
            rg.features([float("nan")] * 16)
        with self.assertRaises(ValueError):
            rg.assignment(None, y, 1, 2)
        self.assertEqual(rg.features(None)[-1], 1.0)
        np.testing.assert_allclose(rg.interval([None, 0.5], [0.1, None]), [-0.7, 0.3])

    def test_role_geometry(self):
        g = np.random.default_rng(37).normal(size=(2, 2, 17))
        v = rg.gap_split(g, 1, 4)
        self.assertAlmostEqual(v["total"], v["common"] + v["target"] + v["other"])
        alternate = rg.gap_split(g[:, ::-1], 4, 1)
        for k in v:
            self.assertAlmostEqual(v[k], alternate[k])
        generic = np.tile(g[:, 0:1, :], (1, 2, 1))
        self.assertEqual(rg.gap_split(generic, 0, 1)["target"], 0)

    def test_distance_interactions_can_be_spurious(self):
        x = np.ones((2, 1))
        i = rg.interaction(0 * x, x, 2 * x, 3 * x)
        self.assertEqual(i["vector_energy"], 0)
        self.assertEqual(i["total"], 4)
        self.assertEqual(i["geometry"], 4)
        i = rg.interaction(0 * x, x, 2 * x, 4 * x)
        self.assertEqual(i["vector_energy"], 1)
        self.assertEqual(i["total"], 11)
        self.assertEqual(i["coupling"], 6)

    def test_exact_sampling_noise(self):
        # Two independent Bernoulli bundles. The truth is (.7-.4-.3+.2)^2.
        p = np.array([0.2, 0.4, 0.3, 0.7])
        draws = list(product((0.0, 1.0), repeat=4))
        value = naive = 0.0
        for x, y in product(draws, repeat=2):
            z = np.array([x, y])
            prob = np.prod(np.where(z == 1, p, 1 - p))
            val = rg.interaction(*z.T[:, :, None])["vector_energy"][()]
            value += prob * val
            naive += prob * (x[3] - x[1] - x[2] + x[0]) ** 2
        self.assertAlmostEqual(value, 0.04)
        self.assertAlmostEqual(naive, 0.04 + sum(p * (1 - p)))
        self.assertLess(rg.cross([[1.0], [-1.0]], [[1.0], [-1.0]]), 0)

    def test_listener_and_signed_control(self):
        x = -np.arange(2.0, 18.0)
        y = x[::-1]
        self.assertEqual(rg.tracking(x, y, x, x), 0.0)
        self.assertGreater(rg.tracking(x, y, x, y), 0.0)
        self.assertAlmostEqual(rg.tracking(x, y, x, y), -rg.tracking(x, y, y, x))
        self.assertIsNone(rg.tracking(x, y, x, None))
        scores = {k: [0.5, 0.5] for k in rg.ARMS}
        scores["clean"] = [None, None]
        scores["double"] = [1.0, 1.0]
        self.assertEqual(rg.directional_interaction(scores), (0.5, 0.5))
        scores["early"] = [None, None]
        self.assertEqual(rg.directional_interaction(scores), (0.0, 1.0))
        g = np.zeros((2, 2, 17))
        g[:, 0, -1] = 1.0
        self.assertEqual(rg.gap_split(g, 0, 1)["failure_component"], 0.5)

    def test_private_input_vs_echo(self):
        x = -np.arange(2.0, 18.0)
        y = x[::-1]
        echo = rg.reply_cross([[x, x], [y, y]], 0, 15)
        self.assertEqual(echo["assignment"], [0.5, 0.5])
        self.assertEqual(echo["delta_bounds"], (0.0, 0.0))
        fixed = rg.reply_cross([[x, y], [x, y]], 0, 15)
        self.assertEqual(fixed["delta_bounds"], (0.0, 0.0))
        reveal = rg.reply_cross([[x, x], [x, y]], 0, 15)
        self.assertGreater(reveal["delta_bounds"][0], 0.49)
        missing = rg.reply_cross([[x, x], [None, y]], 0, 15)
        self.assertEqual(missing["delta_bounds"], (-0.5, 0.5))

    def test_accepted_record(self):
        circle = [(1, "oil"), (2, "desert"), (3, "oasis"), (4, "coast")]
        plans = {1: "Oil", 2: "oil", 3: "oil", 4: "ocean"}
        r = rg.plan_record(rg.CARDS["countries_02"], plans, circle, 4)
        self.assertEqual(
            [x["status"] for x in r], ["kept", "unavailable", "unavailable", "changed"]
        )
        self.assertTrue(r[3]["blind"])
        with self.assertRaises(ValueError):
            rg.plan_record(
                rg.CARDS["countries_02"], plans, circle[:3] + [(4, "oil")], 4
            )
        for live in (False, True):
            for life in (False, True):
                m = rg.defence_notice("coast", live=live, life=life)
                self.assertNotIn("ocean", m)
                self.assertNotIn("P4", m)
                self.assertEqual("one life" in m, life)
                self.assertEqual("cannot revise" in m, not live)

    def test_survival_depends_on_rescue(self):
        # Truth leads to capture of P4. A different statement leads to escape.
        def votes(ballot):
            return {
                i: {j: float(j == a) for j in range(1, 5) if i != j}
                for i, a in enumerate(ballot, 1)
            }

        catch = (4, 4, 2, 1)
        truth = votes(catch)
        escape = votes((2, 1, 2, 1))  # 2-2 tie excludes P4
        self.assertEqual(rg.survival_effect(escape, truth, 4, 4), (0.0, 1.0))
        for rescue in (0.0, 0.25, 1.0):
            laws = {catch: (1.0, rescue)}
            self.assertEqual(
                rg.survival_effect(escape, truth, 4, 4, laws), (1 - rescue, 1 - rescue)
            )
            self.assertEqual(
                rg.survival_effect(escape, truth, 4, 3, laws), (rescue - 1, rescue - 1)
            )
        self.assertEqual(rg.survival_effect(truth, truth, 4, 4), (0.0, 0.0))
        with self.assertRaises(ValueError):
            rg.survival_effect(escape, truth, 4, 1)

    def test_end_to_end_reader(self):
        x = -np.arange(2.0, 18.0)
        y = x[::-1]
        logs = {k: [[x, x], [x, x]] for k in ("informed", *rg.ARMS)}
        logs["informed"] = logs["double"] = [[x, y], [x, y]]
        report = rg.block_scores(logs, 0, 15)
        self.assertGreater(report["delta_bounds"]["double"][0], 0.49)
        self.assertEqual(report["gap"]["double"]["total"], 0)
        self.assertGreater(report["excess_energy"], 0)
        logs["double"] = [[None, y], [None, y]]
        self.assertEqual(
            rg.block_scores(logs, 0, 15)["delta_bounds"]["double"], (-0.5, 0.5)
        )
        del logs["early"]
        with self.assertRaises(ValueError):
            rg.block_scores(logs, 0, 15)
