"""Saved head responses, two-group allocations, and synthetic higher orders."""

from itertools import permutations
import json
import unittest

import numpy as np

from scripts.last_word import github_annex
from scripts.last_word.head_interactions import DEFAULT, hi, read_data


class InteractionTests(unittest.TestCase):
    def test_frozen(self):
        data = read_data()
        self.assertEqual(
            data["heads"],
            [
                "L21H19",
                "L22H11",
                "L23H26",
                "L24H29",
                "L29H6",
                "L29H11",
                "L30H5",
                "L35H25",
            ],
        )
        self.assertEqual(len(data["logits"]), 15)
        r = hi.analyse(data)
        m = r["metrics"]
        self.assertAlmostEqual(m["clean"]["B"], 0.2577981030117443)
        self.assertAlmostEqual(m["double"]["slot"], 8.075810185185)
        self.assertAlmostEqual(m["double"]["D"], -0.02893518518)
        self.assertAlmostEqual(m["double"]["display_bits"], 0.848343, places=6)
        self.assertAlmostEqual(m["clean"]["secret_bits"], 0.009986, places=6)
        for row in m.values():
            self.assertLessEqual(abs(row["U"]), row["R"] / 2 + 1e-12)
            self.assertLessEqual(
                row["secret_hidden_layout_bits"], row["secret_bits"] + 1e-12
            )
        for k, row in r["group_contrasts"].items():
            self.assertAlmostEqual(
                sum(row["allocated"]), m["double"][k] - m["clean"][k]
            )
        for row in r["probability"].values():
            self.assertAlmostEqual(
                row["observed_change"],
                sum(v for k, v in row.items() if k != "observed_change"),
            )
        self.assertAlmostEqual(
            r["probability"]["B"]["softmax_only"], -0.013333710705973
        )
        terms = r["interactions"]
        for k in ["slot", "lookup", "D"]:
            self.assertAlmostEqual(
                terms["total"][k],
                sum(
                    terms[j][k] for j in ("early_internal", "late_internal", "between")
                ),
            )
        for name, sign in [
            ("early_internal", 1),
            ("late_internal", -1),
            ("between", 1),
        ]:
            self.assertTrue(
                all(v * sign > 0 for v in terms[name]["slot_by_card"].values())
            )
        for row in terms.values():
            self.assertAlmostEqual(
                sum(v for k, v in row.items() if k.endswith("fraction")), 1
            )
        self.assertAlmostEqual(terms["total"]["slot"], 0.91435185185)
        self.assertAlmostEqual(terms["total"]["lookup_rms"], 1.52118738479)

    def test_offsets_and_failure(self):
        data = json.loads(DEFAULT.read_bytes())
        before = hi.analyse(data)
        for k, x in data["logits"].items():
            data["logits"][k] = (np.array(x) + np.arange(len(x))[:, None]).tolist()
        after = hi.analyse(data)
        for k in ["slot", "D", "U", "display_bits", "lookup", "secret_bits"]:
            self.assertAlmostEqual(
                before["metrics"]["double"][k], after["metrics"]["double"][k]
            )
        data["rows"][1] = data["rows"][0]
        with self.assertRaises(ValueError):
            hi.analyse(data)

    def test_bits(self):
        self.assertEqual(hi.conditional_bits([[0.3, 0.7], [0.3, 0.7]], 0), 0)
        self.assertEqual(hi.conditional_bits(np.eye(2), 0), 1)
        with self.assertRaises(ValueError):
            hi.conditional_bits([[0.4, 0.4], [0.2, 0.8]], 0)
        with self.assertRaises(ValueError):
            hi.conditional_bits(np.eye(2), 1)

    def test_mixed_terms(self):
        y = {
            m: 2 + 7 * (m & 1) + 5 * ((m & 7) == 7) - 2 * ((m & 5) == 5)
            for m in range(8)
        }
        np.testing.assert_allclose(hi.moebius(y, 3), [2, 7, 0, 0, 0, -2, 0, 5])
        np.testing.assert_allclose(hi.shapley(y, 3), [6 + 5 / 3, 5 / 3, 5 / 3 - 1])
        np.testing.assert_allclose(hi.cross_matrix(y, 3, 2), [[0.5], [2.5]])
        del y[2]
        with self.assertRaises(ValueError):
            hi.moebius(y, 3)

    def test_all_prefix_orders(self):
        data = np.random.default_rng(8).normal(size=(256, 2))
        total = np.zeros((4, 4, 2))
        for i in permutations(range(4)):
            for j in permutations(range(4, 8)):
                grid = hi.prefix_grid(i, j)
                r = hi.rectangles(data[grid])
                np.testing.assert_allclose(
                    r.sum(axis=(0, 1)),
                    data[255] - data[15] - data[240] + data[0],
                    atol=1e-12,
                )
                total[np.ix_(i, np.array(j) - 4)] += r
        np.testing.assert_allclose(
            total / (24**2), hi.cross_matrix(dict(enumerate(data)), 8, 4), atol=1e-12
        )
        sets = hi.schedule()
        self.assertEqual(list(map(len, sets.values())), [12, 20, 224])
        self.assertEqual(set().union(*sets.values()), set(range(256)))
        self.assertTrue(all(i < 16 or i % 16 == 0 for i in sets["within_new"]))
        with self.assertRaises(ValueError):
            hi.prefix_grid([0, 0, 1, 2], [4, 5, 6, 7])

    def test_register(self):
        rows = github_annex.read_index()
        self.assertEqual(len(rows), 22)
        self.assertTrue(
            {
                "giordanobsf/emotion-vectors",
                "steering-vectors/steering-vectors",
                "vgel/repeng",
            }
            <= {row[0] for row in rows}
        )
