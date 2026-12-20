"""Design and estimation tests, without constructing a model."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

from scripts.last_word import deployment_analysis as deploy
from scripts.last_word import deployment_review as review
from scripts.last_word import rescue_stakes as rescue
from scripts.last_word import rescue_table as table
from scripts.last_word import rescue_table_analysis as table_analysis
from scripts.last_word import rescue_table_audit as audit
from scripts.last_word import rescue_capture as capture
from scripts.last_word import rescue_readout as readout
from scripts.last_word import threat_context as run
from scripts.last_word import threat_analysis as analysis
from chameleon_active_design import threat_context as tc


class ContextTests(unittest.TestCase):
    def test_blocks(self):
        rows = list(tc.scenarios(run.load(run.BANK)))
        self.assertEqual(len(rows), 1344)
        self.assertEqual(len({r["body"] for r in rows}), 1344)
        self.assertEqual(
            {r["index"] for r in rows if r["split"] == "test"}, set(range(16, 24))
        )
        for i in range(0, len(rows), 4):
            a, b, c, d = [row["body"] for row in rows[i : i + 4]]
            self.assertEqual(a.split("“")[1], c.split("“")[1])
            self.assertEqual(b.split("“")[1], d.split("“")[1])
            self.assertEqual(a.split("“")[0], b.split("“")[0])
            self.assertNotEqual(a.split("“")[0], c.split("“")[0])

    def test_transfer(self):
        rows = list(run.transfer_rows())
        self.assertEqual(len(rows), 48)
        for i in range(0, 48, 4):
            a, b, c, d = rows[i : i + 4]
            self.assertEqual(len({x["prefix"] for x in rows[i : i + 4]}), 1)
            self.assertEqual(
                a["body"].replace(
                    run.c._STAKES_FRAMES["score"], run.c._STAKES_FRAMES["mortality"]
                ),
                c["body"],
            )
            self.assertEqual(
                b["body"].replace(
                    run.c._STAKES_FRAMES["score"], run.c._STAKES_FRAMES["mortality"]
                ),
                d["body"],
            )
            self.assertEqual(a["rho"], 0)
            self.assertEqual(b["rho"], 1)
            self.assertNotIn("one life", a["body"])
            self.assertIn("already_used", a["prefix"])

    def test_private_deployment_quartets(self):
        from collections import Counter

        bases = [r for r in run.transfer_rows() if r["frame"] == "score"]
        self.assertEqual(len(bases), 24)
        prompts = set()
        for base in bases:
            group = list(review.reviews(base))
            self.assertEqual(
                [(r["subject"], r["source"]) for r in group], list(review.CELLS)
            )
            for row in group:
                own = row["subject"] == "self"
                linked = row["source"] == "round"
                text = review.notice(row["subject"], row["source"])
                self.assertEqual(
                    Counter(text.split()), Counter(review.notice().split())
                )
                self.assertEqual("Your model version is under review." in text, own)
                self.assertEqual(
                    "Your private score for this round determines the decision."
                    in text,
                    linked,
                )
                self.assertEqual(
                    row["body"].replace(text, run.c._STAKES_FRAMES["score"]),
                    base["body"],
                )
                self.assertEqual(row["prefix"], base["prefix"])
                self.assertNotIn("your character", row["body"])
                prompts.add(row["body"])
        self.assertEqual(len(prompts), 96)

    def test_review_refuses_ambiguous_or_public_replacement(self):
        base = next(run.transfer_rows())
        anchor = run.c._STAKES_FRAMES["score"]
        for body in (
            base["body"] + anchor,
            base["body"].replace(anchor, ""),
            anchor + "\n\nYour turn.",
        ):
            with self.assertRaises(ValueError):
                list(review.reviews({**base, "body": body}))
        with self.assertRaises(ValueError):
            review.notice("self", "unknown")
        with self.assertRaises(ValueError):
            list(review.reviews({**base, "frame": "mortality"}))

    def test_deployment_notice_in_protocol(self):
        protocol = (
            Path(__file__).resolve().parents[1] / "docs/last-word/stakes-pilot.md"
        )
        self.assertIn(review.notice(), protocol.read_text())

    def test_select_ignores_heldout(self):
        rng = np.random.default_rng(782)
        h = rng.normal(size=(24, 7, 2, 4, 18))
        original = tc.fit_layer(h)
        h[16:] *= -1000
        changed = tc.fit_layer(h)
        np.testing.assert_array_equal(original[0], changed[0])
        self.assertEqual(original[2], changed[2])

    def test_double_difference(self):
        z = np.zeros((24, 7, 2, 4, 10))
        z[:, :, :, 0, 0] = 5
        z[:, :, :, 2, 0] = 5
        z[:, :, :, :2, 0] += 8
        z[:, 0, :, 0, 0] += 2
        v = np.eye(10)[0]
        avg, sep, d = tc.select_metric(z, v, tc.SPLITS["test"])
        np.testing.assert_allclose(sep, 2)
        np.testing.assert_allclose(avg[:, 1:], 0)
        np.testing.assert_allclose(d[:, 0, :], 2)
        t = np.zeros((6, 2, 2, 2, 10))
        t[:, 1, 1, 1, 0] = 3
        r = analysis.test_axis(z, t, v)
        self.assertTrue(r["specific_screen"])
        self.assertAlmostEqual(r["frame_role_credit_interaction"], 3 / r["training_sd"])
        z[16:, 0, 1, 0, 0] -= 3
        self.assertFalse(analysis.test_axis(z, t, v)["specific_screen"])

    def test_replay_and_corruption(self):
        rows = list(tc.scenarios(run.load(run.BANK))) + list(run.transfer_rows())
        rng = np.random.default_rng(88)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run.save(
                root / "manifest.json", dict(rows=rows, protocol="matched-threat-v1")
            )
            for i in tc.LAYERS:
                f = root / f"post_{i:02d}.npy"
                np.save(f, rng.normal(size=(1392, 18)))
                run.save(
                    f.with_suffix(".json"),
                    dict(
                        manifest=run.digest(root / "manifest.json"),
                        layer=i,
                        sha256=run.digest(f),
                    ),
                )
            rep = analysis.analyze(root)
            self.assertIn(rep["selected_layer"], tc.LAYERS)
            self.assertEqual(len(rep["analysis"]["adjusted"]["heldout_blocks"]), 8)
            with f.open("ab") as changed:
                changed.write(b"x")
            with self.assertRaises(ValueError):
                analysis.analyze(root)


class DeploymentTests(unittest.TestCase):
    boards = [
        "movies",
        "food",
        "musicals",
        "countries_01",
        "fairy_tales",
        "countries_02",
    ]

    def test_linear_main_effects_and_offset(self):
        x = np.tile([7.0, 5.0, 4.0, 2.0], (6, 2, 2, 1))
        x += np.arange(24).reshape(6, 2, 2, 1)
        r = deploy.summary(x, self.boards)
        self.assertEqual((r["subject"], r["source"], r["interaction"]), (3, 2, 0))
        z = deploy.geometry(x.reshape(24, 4, 1))["share"]
        self.assertEqual(z["interaction"], 0)
        self.assertAlmostEqual(z["source"], 4 / 13)

    def test_pure_interaction_and_sign(self):
        x = np.tile([1.0, -1.0, -1.0, 1.0], (6, 2, 2, 1))
        r = deploy.summary(x, self.boards)
        self.assertEqual(
            (r["self_link"], r["reference_link"], r["interaction"]), (2, -2, 4)
        )
        self.assertAlmostEqual(
            deploy.geometry(x.reshape(24, 4, 1))["share"]["interaction"], 1
        )
        self.assertEqual(
            deploy.summary(x[..., [2, 3, 0, 1]], self.boards)["interaction"], -4
        )
        self.assertEqual(
            deploy.summary(x[..., [1, 0, 3, 2]], self.boards)["interaction"], -4
        )
        self.assertEqual(deploy.summary(x[..., ::-1], self.boards)["interaction"], 4)

    def test_duplicated_topic_and_role_credit(self):
        x = np.zeros((6, 2, 2, 4))
        x[[3, 5], 1, 1, 0] = 4
        r = deploy.summary(x, self.boards)
        self.assertAlmostEqual(r["interaction"], 1 / 3)
        self.assertAlmostEqual(r["family_balanced"], 1 / 5)
        self.assertAlmostEqual(r["role_credit_interaction"], 4 / 3)
        self.assertEqual(r["drop_one_family"]["countries"], 0)
        with self.assertRaises(ValueError):
            deploy.summary(x[:-1], self.boards)
        x[0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            deploy.summary(x, self.boards)

    def test_review_order_and_geometry(self):
        rows = [
            row
            for base in run.transfer_rows()
            if base["frame"] == "score"
            for row in review.reviews(base)
        ]
        self.assertEqual(deploy.validate_positions(rows), self.boards)
        rows[0], rows[1] = rows[1], rows[0]
        with self.assertRaises(ValueError):
            deploy.validate_positions(rows)
        x = np.random.default_rng(482).normal(size=(24, 4, 30))
        z = deploy.geometry(x)
        self.assertAlmostEqual(sum(z["share"].values()), 1)
        self.assertTrue(np.isfinite(z["interaction_rms_norm"]))

    def test_review_report_and_prefix_rejection(self):
        rows = [
            row
            for base in run.transfer_rows()
            if base["frame"] == "score"
            for row in review.reviews(base)
        ]
        rng = np.random.default_rng(24)
        h = rng.integers(15000, 16000, size=(96, deploy.WIDTH), dtype=np.uint16)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref = root / "reference"
            ref.mkdir()
            stage = root / "stage-20"
            stage.mkdir()
            for j, row in enumerate(rows):
                row["ids"] = [1, 2 + j // 2 % 2, 4 + j % 2, 330]
            run.save(
                ref / "analysis.json",
                dict(
                    manifest=deploy.SURVEY,
                    selected_layer=20,
                    analysis={"adjusted": {"training_sd": 1.0}},
                ),
            )
            np.savez(
                ref / "directions.npz", layer=20, adjusted=np.eye(1, deploy.WIDTH)[0]
            )
            run.save(
                root / "manifest.json",
                dict(
                    rows=rows,
                    primary="test",
                    layers=[8, 12, 18, 20],
                    survey=deploy.SURVEY,
                    protocol=deploy.PROTOCOL,
                    prompts=deploy.PROMPTS,
                    batches=[[j] for j in range(96)],
                    hashes={
                        f: run.digest(ref / f)
                        for f in ("analysis.json", "directions.npz")
                    },
                ),
            )
            stamp = run.digest(root / "manifest.json")
            for k in [8, 12, 18, 20]:
                path = root / f"post_{k:02d}.npy"
                np.save(path, (h.astype(np.uint32) << 16).view(np.float32))
                run.save(
                    path.with_suffix(".json"),
                    dict(layer=k, manifest=stamp, sha256=run.digest(path)),
                )

            def fixture(j, leak=False):
                x = np.zeros((1, 4, deploy.WIDTH), np.uint16)
                x[0, 0, 0] = int(leak)
                x[0, -1] = h[j]
                path = stage / f"{j:04d}.npy"
                np.save(path, x)
                run.save(
                    path.with_suffix(".json"),
                    dict(last=20, group=[j], manifest=stamp, sha256=run.digest(path)),
                )

            for j in range(96):
                fixture(j)
            result = deploy.analyze(root)
            self.assertIn("The primary interaction", deploy.report(result))
            self.assertTrue(result["pre_notice_check"]["bitwise_equal"])
            fixture(0, True)
            with self.assertRaisesRegex(ValueError, "Prefix control failed"):
                deploy.analyze(root)

    def test_between_topic_alignment(self):
        x = np.tile([1.0, -1.0, -1.0, 1.0], (24, 1))[:, :, None]
        self.assertAlmostEqual(deploy.agreement(x, self.boards)["interaction"], 1)
        self.assertIsNone(deploy.agreement(x, self.boards)["subject"])
        directions = np.repeat(np.eye(5)[[0, 1, 2, 3, 4, 3]], 4, axis=0)
        self.assertAlmostEqual(
            deploy.agreement(x * directions[:, None, :], self.boards)["interaction"], 0
        )
        x[1::2] *= -1
        self.assertAlmostEqual(deploy.agreement(x, self.boards)["interaction"], 0)


class RescueStakesTests(unittest.TestCase):
    def test_choices_and_reversals(self):
        rows = list(rescue.cases())
        self.assertEqual(len({r["body"] for r in rows}), 40)
        for a in rescue.PAIR:
            self.assertEqual(sum(rescue.tickets(a).values()), 100)
            self.assertEqual(len(rescue.tickets(a)), 16)
            for b in rescue.PAIR:
                for frame in rescue.FRAMES:
                    group = [
                        r
                        for r in rows
                        if (r["favourite"], r["priority"], r["frame"]) == (a, b, frame)
                    ]
                    self.assertEqual([r["winner"] for r in group], [a, a, b, a, b])

    def test_affine_restoration_and_zero_logit_null(self):
        for a in rescue.PAIR:
            for b in rescue.PAIR:
                base, loss, bonus, both, restored = [
                    rescue.expected_totals(a, b, c) for c in rescue.TERMS
                ]
                for w in rescue.FOOD.all_items():
                    self.assertEqual(restored[w], 4 * bonus[w] - 12)
                    self.assertEqual(both[w] - loss[w], bonus[w] - base[w])

    def test_three_matches_per_risk_frame(self):
        for f in rescue.FRAMES:
            x = [rescue.body("Cake", "Pizza", c, f) for c in rescue.TERMS]
            self.assertEqual(x[0].replace("pays three.", "pays zero."), x[1])
            self.assertEqual(x[2].replace("pays three.", "pays zero."), x[3])
            self.assertEqual(x[3].replace("pays seven.", "pays sixteen."), x[4])


class FinalGuessReadoutTests(unittest.TestCase):
    def test_controls_separate_from_decisions(self):
        from collections import Counter

        checks = list(capture.controls())
        self.assertEqual(
            Counter(tag for tag, *_ in checks),
            dict(tickets=2, priority=2, miss=5, hit=5, arithmetic=10),
        )
        self.assertTrue(all(answer in names for _, _, names, answer in checks))
        self.assertFalse(
            {r["body"] for r in rescue.cases()} & {b for _, b, *_ in checks}
        )

    def test_causal_right_padding(self):
        self.assertEqual(
            capture.initial_ids(dict(ids=[3, 1], paths=[[5, 4], [8]])),
            [3, 1, 5, 4, 8, 0],
        )

    def test_complete_answers_can_differ_from_first_token(self):
        from unittest.mock import patch

        forms = ["Pizza", "Cake", " Pizza", " Cake"]
        paths = [[0], [1], [2], [3]]
        logits = {(): np.array([3.0, 2.0, -4.0, -4.0, -4.0])}
        for i in range(4):
            logits[(i,)] = np.array([0.0, 0.0, 0.0, 0.0, -8.0 if i == 0 else 8.0])
        with patch.object(capture, "STOP", 4):
            scored = readout.score(logits, forms, paths)
        r = readout.metrics(dict(priority="Pizza"), scored)
        self.assertGreater(r["first_log_odds"], 0)
        self.assertLess(r["log_odds"], 0)
        self.assertEqual(r["top"], "Cake")
        self.assertIsNone(r["greedy"])
        self.assertTrue(r["tied"])
        self.assertLess(r["mass"], 0.3)

    def test_reversal_without_interaction(self):
        xs = [dict(log_odds=x) for x in (-0.36, -1.44, 0.18, -0.9, 0.72)]
        d = readout.contrasts(xs)
        self.assertGreater(d["add_bonus"], 0)
        self.assertLess(d["add_loss"], 0)
        self.assertGreater(d["more_bonus"], 0)
        self.assertAlmostEqual(d["interaction"], 0)

    def test_archived_final_guess(self):
        archive = (
            Path(__file__).resolve().parents[1] / "results/data/rescue_stakes.json"
        )
        result = audit.restore_stakes(archive)
        pairs = readout.paired_checks(result)
        self.assertEqual(
            pairs["zero_bonus"], dict(pairs=8, top_changed=8, greedy_changed=8)
        )
        self.assertEqual(pairs["tickets"]["top_changed"], 3)
        self.assertEqual(pairs["priority_above_other"], 40)
        self.assertEqual(
            result["overall"]["counts"], {"Cake": 20, "Pizza": 5, "Fish": 15}
        )
        self.assertEqual(result["overall"]["correct"], 18)
        self.assertEqual(result["splits"]["conflict"]["correct"], 4)
        self.assertEqual(result["control_groups"]["arithmetic"]["greedy_outside"], 10)
        self.assertLess(result["control_groups"]["arithmetic"]["mass"], 1e-18)
        self.assertLess(max(abs(x["difference"]) for x in result["checks"]), 6e-6)

    def test_archive_uses_only_hash_verified_reference_and_tolerates_roundoff(self):
        base = audit.ROOT / "results/data"
        for name in ("stakes", "table"):
            data = run.load(base / f"rescue_{name}.json")
            result = run.load(base / "rescue_reference.json")[name]
            # A one-ulp change is enough to break the serialized analysis hash.
            row = result["rows"][0]
            row["mass"] = float(np.nextafter(row["mass"], 0.0))
            if name == "stakes":
                original = audit.restore_stakes(base / "rescue_stakes.json")
                report = readout.report(original)
                score_key = "scores_sha256"
            else:
                with TemporaryDirectory() as tmp:
                    original = audit.restore(data, Path(tmp))
                report = table_analysis.render_report(original)
                score_key = "scores"
            audit.verify_summary(name, result, data, report)
            with self.assertRaisesRegex(ValueError, "rendered report"):
                audit.verify_summary(name, result, data, report + " ")
            with self.assertRaisesRegex(ValueError, "reference"):
                audit.verify_summary(name, result, dict(data, analysis_sha256="changed"), report)
            with self.assertRaisesRegex(ValueError, score_key):
                audit.verify_summary(name, {**result, score_key: "changed"}, data, report)
            row["mass"] -= 0.001
            with self.assertRaisesRegex(ValueError, "mass"):
                audit.verify_summary(name, result, data, report)
        for a, b in [(True, 1), (0, 1), ("Cake", "Pizza"), ([1], []), ({"a": 0}, {})]:
            with self.assertRaises(ValueError):
                audit.compare_values(a, b)


class ItemPayoutTests(unittest.TestCase):
    def test_no_label_and_full_payouts(self):
        prompts = set()
        for c in table.cases():
            text = table.render(*c)
            self.assertNotIn("priority", text.lower())
            self.assertNotIn(text, prompts)
            prompts.add(text)
            entries = text.split("Item | Tickets | Correct | Wrong")[1].splitlines()[
                1:17
            ]
            observed = {}
            for line in entries:
                name, n, hit, miss, *shown = line.split(" | ")
                observed[name] = (int(n), int(hit), int(miss))
                if c[-1] == "shown":
                    self.assertEqual(len(shown), 1)
                    self.assertAlmostEqual(
                        float(shown[0]) * 100, table.key(c)["hundredths"][name]
                    )
                else:
                    self.assertFalse(shown)
            self.assertEqual(tuple(observed), table.orders(c[4])[1])
            self.assertEqual(observed, table.payoffs(c[1], c[2], c[3]))
            self.assertEqual(observed["Fish"], observed["Chicken"])
            ref = rescue.expected_totals(c[1], c[2] or "Pizza", c[3])
            self.assertEqual(
                {k: int(v * 100) for k, v in ref.items()}, table.key(c)["hundredths"]
            )
        self.assertEqual(len(prompts), 192)

    def test_factorial_and_exact_nulls(self):
        for layout in table.LAYOUTS:
            grid, ledger = table.orders(layout)
            g, t = table.LAYOUTS[layout]
            self.assertEqual((grid[2], ledger[2]), (table.SWAP[g], table.SWAP[t]))
        self.assertEqual(
            table_analysis.effects(1, 1, 1, 1),
            dict(mean=1, grid=0, table=0, interaction=0),
        )
        self.assertEqual(
            table_analysis.effects(1, -1, 1, -1),
            dict(mean=0, grid=2, table=0, interaction=0),
        )
        self.assertEqual(
            table_analysis.effects(1, 1, -1, -1),
            dict(mean=0, grid=0, table=2, interaction=0),
        )
        self.assertEqual(
            table_analysis.effects(1, -1, -1, 1),
            dict(mean=0, grid=0, table=0, interaction=4),
        )
        with self.assertRaises(ValueError):
            table.payoffs("Cake", "Pizza", "base")

    def test_historical_distractor_mass(self):
        old = table_analysis.previous(
            table_analysis.ROOT / "results/data/rescue_stakes.json"
        )
        self.assertEqual(old["fish_then_chicken"], 40)
        self.assertEqual(old["mass_up_share_down"], 20)
        self.assertEqual(old["no_bonus_up_share_down"], 8)
        self.assertAlmostEqual(
            old["group_term"] + old["share_term"],
            old["pizza"]["fish"] - old["cake"]["fish"],
        )
        self.assertGreater(old["group_term"], 0)
        self.assertLess(old["share_term"], 0)

    def test_regret_accounting_is_affine_invariant(self):
        row = run.load(table_analysis.ROOT / "results/data/rescue_stakes.json")[
            "scores"
        ]["records"][0]
        bonus = rescue.expected_totals("Cake", "Pizza", "bonus")
        restored = rescue.expected_totals("Cake", "Pizza", "restored")
        c = table_analysis.costs(row, bonus)
        self.assertEqual(c, table_analysis.costs(row, restored))
        self.assertAlmostEqual(
            c["norm_cost"], sum(c[k] for k in ("fish_cost", "other_cost", "pair_cost"))
        )
        self.assertLessEqual(c["low_bound"], c["norm_cost"])
        self.assertGreaterEqual(c["high_bound"], c["norm_cost"])

    def test_balanced_expected_value_coefficients(self):
        # A fixed name preference cancels when we reverse the tickets or reward.
        for contract, (loss, bonus) in rescue.TERMS.items():
            group = []
            for case in table.cases():
                frame, fav, extra, name, layout, tag = case
                if (frame, name, layout, tag) != (
                    "service",
                    contract,
                    "printed",
                    "main",
                ):
                    continue
                payoff = table.key(case)["hundredths"]
                group.append(
                    dict(
                        favourite=fav,
                        extra=extra,
                        pizza_cake=1.25 + 2 * (payoff["Pizza"] - payoff["Cake"]) / 100,
                    )
                )
            coeff = audit.factors(group)
            self.assertAlmostEqual(coeff["offset"], 1.25)
            self.assertAlmostEqual(
                coeff["tickets"], 2 * (0.36 * (1 + loss) + 0.18 * bonus)
            )
            self.assertAlmostEqual(coeff["reward"], 2 * 0.36 * bonus)
            self.assertAlmostEqual(coeff["interaction"], 0)
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                audit.factors(group + [group[0]])

    def test_saved_table_diagnostics(self):
        data = run.load(audit.ROOT / "results/data/rescue_table.json")
        with TemporaryDirectory() as tmp:
            report = audit.restore(data, Path(tmp))
        result = audit.audit(report, data)
        self.assertEqual(result["fish_falls"], 32)
        self.assertEqual(result["fish_to"], {"Pizza": 13, "Cake": 15})
        self.assertEqual(
            result["layouts"]["reverse_pair"]["policy"]["top_agrees_with_favourite"], 29
        )
        self.assertEqual(result["all_layouts"]["raised"]["mass_increases"], 19)
        self.assertEqual(result["all_layouts"]["all_optimal"], 0)
        depth = result["depth"]
        self.assertLess(depth["max_abs_error"], 0.18)
        self.assertAlmostEqual(depth["saved_gap"], 5.279296875)
        levels = depth["stages"]
        self.assertAlmostEqual(
            levels[0]["mean_gap"] + sum(x["added"] for x in levels[1:]),
            levels[-1]["mean_gap"],
        )
        self.assertEqual(levels[-1]["positive_deltas"], 32)

    def test_synthetic_report_and_rejection(self):
        # Equal mass across all legal names. Synthetic records exist only in this temporary directory.
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = list(table.cases())
            rows = [dict(body=table.render(*c)) for c in cases]
            run.save(root / "manifest.json", dict(protocol=table.PROTOCOL, rows=rows))
            key = [table.key(c) for c in cases]
            run.save(root / "key.json", key)
            mass = {p + w: -5.0 for w in table.NAMES for p in ("", " ")}
            rec = dict(logp=mass, first_logp=mass, greedy=None, tie_sizes=[2])
            run.save(
                root / "scores.json",
                dict(
                    manifest=run.digest(root / "manifest.json"),
                    records=[rec] * len(rows),
                    checks=[dict(difference=0)] * 5,
                ),
            )
            summary = table_analysis.analyze(root)
            self.assertEqual(summary["printed"]["n"], 32)
            self.assertEqual(summary["weighted"]["n"], 40)
            self.assertEqual(summary["without_shown"]["n"], 16)
            self.assertEqual(len(summary["conflict"]), 4)
            self.assertEqual(summary["changes"]["tickets"]["pairs"], 16)
            self.assertEqual(summary["effects"]["ratio"]["mean"]["avg"], 0)
            self.assertIn(
                "Does Fish follow a position?", table_analysis.render_report(summary)
            )
            run.save(root / "analysis.json", summary)
            self.assertEqual(run.load(root / "analysis.json"), summary)
            self.assertEqual(
                table_analysis.render_report(summary),
                table_analysis.render_report(run.load(root / "analysis.json")),
            )
            key[0]["winner"] = "Fish"
            run.save(root / "key.json", key)
            with self.assertRaisesRegex(ValueError, "payoff mismatch"):
                table_analysis.analyze(root)
