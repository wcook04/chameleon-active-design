"""Exact nulls, prompt isolation and offline checkpoint round trips."""

import json
import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from chameleon_active_design import seat_crossover as sc
from chameleon_active_design.free_play import CARDS, DECKS
from scripts.last_word import seat_crossover as run


def rows(fn, third=-2.0):
    return {k: np.array([fn(*k), 0, third]) * sc.TEMPERATURE for k in sc.CELLS}


class Crossover(unittest.TestCase):
    def test_prompts(self):
        data = list(run.panel())
        self.assertEqual(len({r.prompt() for _, _, r, _ in data}), 120)
        groups = {}
        for _, kind, r, k in data:
            self.assertEqual(set(r.choices), {"1", "3", "4"})
            self.assertEqual(r.seat, 2)
            self.assertEqual(len({x for _, x in r.circle}), 4)
            if kind != "observer":
                continue
            self.assertEqual(
                r.choices[0], str(k["left"] if k["display"] == 1 else k["right"])
            )
            self.assertEqual(DECKS["Blue"][k["blue_roll"]], k["coordinate"])
            self.assertEqual(CARDS[k["card"]].item_at(k["coordinate"]), r.known_item)
            self.assertEqual(k["odd"], k["left"] if k["s"] * k["w"] > 0 else k["right"])
            self.assertEqual(r.circle[0][0], k["left"])
            self.assertEqual(r.circle[-1][0], k["right"])
            groups.setdefault(
                tuple(k[x] for x in ("card", "identity", "display", "w", "q")), []
            ).append((r, k))
        self.assertEqual(len(groups), 48)
        for (a, ka), (b, kb) in groups.values():
            self.assertEqual(a.public, b.public)
            self.assertNotEqual(ka["odd"], kb["odd"])
            self.assertEqual(
                a.prompt().split("YOUR CARD")[1].replace(a.known_item, "X"),
                b.prompt().split("YOUR CARD")[1].replace(b.known_item, "X"),
            )

    def test_lower_order_terms(self):
        # Arbitrarily strong first-seat, name, word, prompt and pairwise effects.
        b = sc.block(
            rows(lambda s, w, q: 40 + 3 * s - w + q - 8 * s * w + 4 * w * q + 7 * s * q)
        )
        self.assertAlmostEqual(b["D"], 0)
        self.assertAlmostEqual(b["U"], -8)
        b = sc.block(rows(lambda s, w, q: 20 * w - 4 * q))
        self.assertLessEqual(b["B"], 0.5 + 1e-14)
        self.assertEqual(b["both_win"], 0)
        self.assertAlmostEqual(sc.block(rows(lambda *_: 0, 0))["B"], 1 / 3)

    def test_evidence_and_third(self):
        good = sc.block(rows(lambda s, w, q: 3 * s * w * q))
        self.assertAlmostEqual(good["D"], 3)
        self.assertEqual(good["both_win"], 1)
        self.assertGreater(good["B"], 0.8)
        drowned = sc.block(rows(lambda s, w, q: 3 * s * w * q, 50))
        self.assertEqual(good["D"], drowned["D"])
        self.assertLess(drowned["B"], 1e-10)
        self.assertEqual(drowned["both_win"], 0)

    def test_gain_and_shift_equations(self):
        c = rows(lambda s, w, q: s * w * q * (2 + q) + 5 * w)
        e = rows(lambda s, w, q: 2 * (s * w * q * (2 + q) + 5 * w) + 3 * q - w)
        clean = {"k": sc.block(c)}
        other = {"k": sc.block(e)}
        fit = sc.fit(clean, other)
        self.assertAlmostEqual(fit["gain"], 2)
        self.assertAlmostEqual(fit["residual_rms"], 0)
        self.assertAlmostEqual(
            fit["shift_rms"] ** 2 + fit["interaction_rms"] ** 2,
            np.mean([((e[k][0] - c[k][0]) / sc.TEMPERATURE) ** 2 for k in c]),
        )
        self.assertAlmostEqual(
            sc.fit(
                clean,
                {"k": sc.block(rows(lambda s, w, q: s * w * q * (2 + q) + 40 * w * q))},
            )["interaction_rms"],
            0,
        )
        wrong = {"k": sc.block(rows(lambda s, w, q: -s * w * q))}
        self.assertEqual(sc.fit(clean, wrong)["right_to_wrong"], 4)
        self.assertEqual(sc.fit(wrong, clean)["wrong_to_right"], 4)
        self.assertIsNone(sc.fit({"k": sc.block(rows(lambda *_: 1))}, clean)["gain"])

    def test_malformed(self):
        for v in ({}, {s: [0, 1, np.nan] for s in sc.CELLS}):
            with self.assertRaises(ValueError):
                sc.block(v)

    def test_checkpoint_order(self):
        class Dummy:
            tok = SimpleNamespace(model_max_length=2048)
            max_context = 2048

            def scaled(self, arm):
                return nullcontext()

            def context(self, prompt, prefix):
                return prefix

            def enc(self, prompt):
                return [100] + ([15 + int(prompt[-1])] if prompt[-1].isdigit() else [])

            def prompt(self, base):
                return None, np.arange(20, dtype=float)

        p = run.plan({})
        p["rows"] = {
            n: v for n, v in p["rows"].items() if v["request"]["choices"][0] == "4"
        }
        with TemporaryDirectory() as temp:
            dest = Path(temp)
            scores = run.decisions(p, dest, Dummy())
            self.assertEqual(scores, run.decisions(p, dest))
            self.assertEqual(
                next(iter(scores["clean"].values())), {1: 16.0, 3: 18.0, 4: 19.0}
            )
            path = next((dest / "decisions").glob("double_*.json"))
            path.unlink()
            with self.assertRaises(FileNotFoundError):
                run.decisions(p, dest)
            self.assertEqual(scores, run.decisions(p, dest, Dummy()))
            record = json.loads(path.read_bytes())
            record["record"]["steps"][0]["logits"][0] += 1.0
            path.write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                run.decisions(p, dest)

    def test_full_panel_and_gates(self):
        archive = {}
        for scene, c in zip(sc.SCENES, (1, 4)):
            obs = run.sv.OPTIONS[c]
            req, _ = sc.trial(scene, 1, 1, 1, 1, 1)
            archive[scene.card] = dict(
                c=c,
                chain=scene.card,
                observers=obs,
                blind={j: 1 / 3 for j in obs},
                cont={
                    b: (0.5, 0.5)
                    for b in run.sv.BALLOTS
                    if c in run.sv.leaders(b) and len(run.sv.leaders(b)) > 1
                },
                requests={
                    i: run.replace(
                        req, seat=i, choices=tuple(map(str, run.sv.OPTIONS[i]))
                    )
                    for i in obs
                },
                **{
                    q: np.zeros((3, 3)) for q in ("most", "least", "edited", "opposite")
                },
            )
        design = run.plan(archive)
        self.assertEqual(len(design["rows"]), 144)
        scores = {a: {} for a in run.ARMS}
        for name, row in design["rows"].items():
            key = row["key"]
            for arm, votes in scores.items():
                z = {int(i): 0.0 for i in row["request"]["choices"]}
                if row["panel"] == "lookup":
                    z[key["answer"]] = 5.0
                if row["panel"] == "observer":
                    d = key["w"] * key["s"] * key["q"]
                    if arm == "double":
                        z[key["left"]] = 4.0 * d
                        z[key["right"]] = -4.0 * d
                    if arm == "control_53001":
                        z[1] = 3.0
                    if arm == "control_53002":
                        z[int(row["request"]["choices"][0])] = 4.0
                votes[name] = z
        result = run.analyse(design, archive, scores)
        json.dumps(result, allow_nan=False)
        self.assertTrue(result["advance_to_replication"])
        self.assertAlmostEqual(
            result["position"]["control_53001"]["P1"], 3.0 / sc.TEMPERATURE
        )
        self.assertAlmostEqual(
            result["position"]["control_53002"]["first_slot"], 4.0 / sc.TEMPERATURE
        )
        self.assertAlmostEqual(result["overall"]["control_53002"]["delta"]["D"], 0.0)
        for name, row in design["rows"].items():
            if row["panel"] == "lookup":
                scores["control_53001"][name][row["key"]["answer"]] = 0.0
        self.assertFalse(run.analyse(design, archive, scores)["advance_to_replication"])
        del scores["double"][name]
        with self.assertRaises(ValueError):
            run.analyse(design, archive, scores)
