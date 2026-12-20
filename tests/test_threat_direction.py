"""Deterministic weight geometry and matched-context checks. No inference."""

import json
import unittest

import numpy as np

from chameleon_active_design import threat_direction as td
from scripts.last_word.threat_direction import GROUPS, REPORT


class ThreatDirectionTests(unittest.TestCase):
    def test_logit_identity(self):
        rng = np.random.default_rng(43)
        rows = {w: rng.normal(size=14) for words in td.BANKS.values() for w in words}
        gamma = rng.normal(size=14)
        h = rng.normal(size=14)
        r = np.sqrt(h @ h / len(h) + 1e-6)
        axes, retained, rank = td.lexical_axes(rows, gamma)

        def center(bank):
            return np.mean([rows[w] for w in td.BANKS[bank]], axis=0)

        raw = gamma * (center("fear") - center("calm"))
        actual = (center("fear") - center("calm")) @ (h * gamma / r)
        self.assertAlmostEqual(actual, axes["raw"] @ h * np.linalg.norm(raw) / r)
        self.assertEqual(rank, 5)
        self.assertAlmostEqual(retained, (axes["raw"] @ axes["adjusted"]) ** 2)
        for k in td.CONTROLS:
            self.assertAlmostEqual(axes[k] @ axes["adjusted"], 0.0)

    def test_projection_and_collinearity(self):
        u, fraction, rank = td.separate([3.0, 4.0], [[0, 1], [0, 2]])
        self.assertEqual(rank, 1)
        np.testing.assert_allclose(u, [1, 0], atol=1e-12)
        self.assertAlmostEqual(fraction, 0.36)
        with self.assertRaises(ValueError):
            td.separate([1, 0], [[1, 0]])

    def test_fixed_effects_cancel(self):
        rng = np.random.default_rng(91)
        conditions = ("fear", *td.CONTROLS)
        samples = {}
        for i, name in enumerate(conditions):
            baseline = rng.normal(size=(6, 1, 9))
            a = np.repeat(baseline, 4, axis=1)
            a[:, [0, 2], 6] += 10.0  # Situation cue shared across own and other.
            a[:, :2, 7] += 21.0  # Self-reference.
            a[:, 0, i] += 1.0
            if not i:
                a[:, 0, 1] += 8.0  # Strong control contamination.
            samples[name] = a
        v, scale, _, rank = td.contextual_axis(samples)
        self.assertGreater(scale, 0.0)
        self.assertEqual(rank, 5)
        np.testing.assert_allclose(v, np.eye(9)[0], atol=1e-12)
        with self.assertRaises(ValueError):
            td.contextual_axis(dict(samples, urgency=samples["urgency"][:-1]))

    def test_patch_and_rank_one(self):
        rng = np.random.default_rng(9)
        v = td.unit(rng.normal(size=9))
        a, b = rng.normal(size=(2, 9))
        patched = td.patch_coordinate(a, b, v)
        self.assertAlmostEqual(v @ patched, v @ b)
        orthogonal = np.eye(9) - np.outer(v, v)
        np.testing.assert_allclose(orthogonal @ patched, orthogonal @ a)
        block = rng.normal(size=(9, 5))
        x = rng.normal(size=5)
        for g in (0.0, 0.75, 1.0, 1.5):
            update = td.rank_one_delta(block, v, g)
            y = (block + update) @ x
            self.assertLessEqual(np.linalg.matrix_rank(update), 1)
            self.assertAlmostEqual(v @ y, g * (v @ block @ x))
            np.testing.assert_allclose(orthogonal @ y, orthogonal @ block @ x)

    def test_alignment_blocks(self):
        w = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]])
        np.testing.assert_allclose(td.head_alignment(w, [1.0, 0.0], 2), [2, 0])
        np.testing.assert_allclose(td.head_alignment(5 * w, [-1.0, 0.0], 2), [2, 0])
        with self.assertRaises(ValueError):
            td.head_alignment(w, [1.0, 0.0], 3)

    def test_archived_groups(self):
        d = json.loads(REPORT.read_text())
        self.assertEqual(len(d["ids"]), 40)
        self.assertEqual(len(set(d["ids"].values())), 40)
        layers = d["all_adjusted_head_alignments"]
        self.assertEqual(len(layers), 7)
        for name, heads in GROUPS.items():
            stats = d["groups"][name]["adjusted"]
            ratios = []
            for (layer, head), r in zip(heads, stats["heads"], strict=True):
                self.assertEqual((r["layer"], r["head"]), (layer, head))
                row = np.asarray(layers[str(layer)])
                self.assertEqual(row.shape, (32,))
                ratios.append(row[head] / row.mean())
                self.assertEqual(
                    r["rank_from_highest"], 1 + int(np.sum(row > row[head]))
                )
            self.assertAlmostEqual(stats["mean_relative"], np.mean(ratios))
            self.assertAlmostEqual(
                d["sensitivity"]["adjusted"][name]["without_layer35"],
                np.mean(ratios[:-1]),
            )
        self.assertEqual(d["control_rank"], 5)
        self.assertAlmostEqual(
            d["cosine"]["raw"]["adjusted"] ** 2, d["retained_squared"]
        )
