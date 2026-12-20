"""Finite examples, exhaustive ballot checks and a weight-free end-to-end probe."""

from __future__ import annotations

import io
import itertools
import json
import math
import unittest
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from chameleon_active_design import sealed_votes as sv
from scripts.last_word import live_table as live
from scripts.last_word import sealed_votes as runner
from scripts.last_word import strict_table


def fixed(b):
    return {s: {x: float(x == b[s - 1]) for x in sv.OPTIONS[s]} for s in sv.SEATS}


def flat():
    return {s: dict.fromkeys(sv.OPTIONS[s], 1 / 3) for s in sv.SEATS}


class VoteMath(unittest.TestCase):
    def test_every_profile_and_hidden_seat(self):
        self.assertEqual(len(set(sv.BALLOTS)), 81)
        for blind, b in itertools.product(sv.SEATS, sv.BALLOTS):
            c = sv.coordination(fixed(b), blind)
            win = sv.leaders(b)
            self.assertEqual(c["sole"], float(win == (blind,)))
            self.assertEqual(c["tied"], float(blind in win and len(win) > 1))
            self.assertEqual(
                c["collision"], float(b.count(blind) == 2 and len(win) == 2)
            )
            self.assertEqual(c["at_least_two"], float(b.count(blind) >= 2))

    def test_more_correct_voters_can_leave_fewer_unique_catches(self):
        # Hidden seat 1 votes for 2. P2, P3 both accuse 1, P4 wrong.
        a = fixed((2, 1, 1, 3))
        b = fixed((2, 1, 1, 2))
        a[3] = {1: 0.8, 2: 0.0, 4: 0.2}
        self.assertGreater(
            sv.coordination(b, 1)["mean_informed"],
            sv.coordination(a, 1)["mean_informed"],
        )
        self.assertLess(sv.coordination(b, 1)["sole"], sv.coordination(a, 1)["sole"])

    def test_linked_envelopes_and_rescue(self):
        # A shared uncertain event cancels even though both arm levels are uncertain.
        law = sv.ballot_law(flat())
        same = sv.envelopes(sv.changes(law, law), 2)
        for interval in same.values():
            self.assertEqual(interval, [0, 0])
        b = (2, 1, 1, 2)
        single = sv.ballot_law(fixed(b))
        self.assertEqual(sv.envelopes(single, 1)["blind_points"], [0, 2])
        resolved = sv.envelopes(single, 1, {b: (0.25, 0.8)})
        self.assertAlmostEqual(resolved["blind_points"][0], 1.7)
        self.assertAlmostEqual(resolved["informed_points"][1], 0.1)
        self.assertAlmostEqual(resolved["rescued"][0], 0.2)
        self.assertAlmostEqual(resolved["team_win"][0], 0.05)
        with self.assertRaises(ValueError):
            sv.envelopes(single, 1, {(2, 1, 1, 1): (0.5, 0.5)})
        with self.assertRaises(ValueError):
            sv.envelopes(single, 1, {b: (0.5, 1.1)})

    def test_attainment_and_query_order(self):
        a, b = sv.ballot_law(flat()), sv.ballot_law(fixed((2, 1, 1, 2)))
        delta = sv.changes(b, a)
        base = sv.envelopes(delta, 1)
        picks = sv.prioritize({"clean": a, "double": b}, 1, {})
        self.assertEqual(picks[0], (2, 1, 1, 2))
        for name, (c, d, e) in sv.METRICS.items():
            for j, opt in enumerate((min, max)):
                resolved = {}
                for profile, w in delta.items():
                    t, f = opt(
                        sv.corners(profile, 1, {}),
                        key=lambda x: w * (c + d * x[0] + e * x[1]),
                    )
                    resolved[profile] = (t, 1 - f / t if t else None)
                final = sv.envelopes(delta, 1, resolved)
                self.assertAlmostEqual(base[name][j], final[name][0])
                self.assertEqual(final[name][0], final[name][1])
        widths = []
        for profile in picks:
            value = sv.envelopes(delta, 1, {profile: (1.0, 0.4)})["blind_points"]
            widths.append(value[1] - value[0])
        self.assertTrue(all(x <= y + 1e-12 for x, y in zip(widths, widths[1:])))

    def test_shapley_matches_each_order(self):
        a = flat()
        b = fixed((2, 3, 4, 2))
        effects = sv.roles(a, b, 2)
        for seat in sv.SEATS:
            direct = 0
            for order in itertools.permutations(sv.SEATS):
                before = order[: order.index(seat)]
                r = {i: (b if i in before else a)[i] for i in sv.SEATS}
                v = sv.coordination(r, 2)["sole"]
                r[seat] = b[seat]
                direct += (sv.coordination(r, 2)["sole"] - v) / 24
            value = math.fsum(
                w
                for profile, w in effects[str(seat)].items()
                if sv.leaders(profile) == (2,)
            )
            self.assertAlmostEqual(direct, value)

    def test_fail_closed(self):
        for val in [float("nan"), 1.2, -0.1, True]:
            a = flat()
            a[1][3] = val
            with self.assertRaises(ValueError):
                sv.ballot_law(a)
        a = flat()
        a[2][2] = a[2].pop(1)
        with self.assertRaises(ValueError):
            sv.ballot_law(a)


class Tiny:
    """Deterministic finite-action test double. Only these tests use it."""

    max_context = 65536
    model_max_length = max_context
    stop = 0
    scale = 0.0

    def __init__(self):
        self.tok = self

    def enc(self, text):
        return tuple((15 + int(c) if c in "1234" else ord(c)) for c in text)

    def decode(self, tokens):
        return "".join(map(chr, tokens))

    def context(self, text, prefix):
        return text + prefix

    def logits(self):
        z = np.zeros(256)
        z[17] = self.scale
        return z

    def prompt(self, base):
        return None, self.logits()

    def predict(self, x, cache):
        return self.logits()[None, None, :]

    @contextmanager
    def scaled(self, name):
        self.scale = 2.0 if name == "double" else 0.0
        try:
            yield
        finally:
            self.scale = 0.0


class Replay(unittest.TestCase):
    def game(self, root):
        path = root / "fixture"
        rules = live.Rules(
            42, first_card="food", first_roll=(3, 6), first_blind=3, sweeps=1
        )

        def actor(req, seed):
            ans, meta = live.Rehearsal()(req, seed)
            if req.choices:
                x = runner.evaluate(
                    Tiny(), req, ans.text if req.phase == "guess" else None
                )
                meta = dict(
                    provider="qwen",
                    tokens=x["paths"][ans.text],
                    action_steps=[
                        dict(ids=s["ids"], probability=s["p"]) for s in x["steps"]
                    ],
                )
            return ans, meta

        with redirect_stdout(io.StringIO()):
            live.begin(path, live.config(rules, "test", None), actor)
        return runner.load_game(path), path

    def test_counterfactuals_branch_from_the_actual_referee(self):
        with TemporaryDirectory() as tmp:
            g, _ = self.game(Path(tmp))
            for b in sv.BALLOTS:
                asks = runner.follow(g, b)
                self.assertEqual("tie" in asks, len(sv.leaders(b)) > 1)
                self.assertEqual("guess" in asks, 3 in sv.leaders(b))
                if "guess" in asks:
                    self.assertIn("Votes revealed", asks["guess"].prompt())
                    self.assertNotIn("Round over", asks["guess"].prompt())
            for s in sv.SEATS:
                a, c = g["pre"][s], g["post"][s]
                self.assertIn("Your private observation", a.prompt())
                self.assertNotIn("You said to", a.prompt())
                self.assertNotIn("What made you choose", a.prompt())
                self.assertIn("What made you choose", c.prompt())
                self.assertEqual(a.choices, c.choices)
            self.assertEqual(
                runner.follow(g, (3, 3, 2, 3))["guess"].prompt(),
                g["entries"][-1]["input"]["prompt"],
            )

    def test_collect_cpu_verify_and_tamper(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            game, folder = self.game(root)
            out = root / "scores"
            a = runner.collect(folder, out, SimpleNamespace(engine=Tiny()), per_table=3)
            same = runner.process(game, out, 3)
            self.assertEqual(a, same)
            self.assertEqual(a["clean_replay_error"], 0)
            self.assertEqual(a["profiles"][0]["source"], "game")
            self.assertTrue(any(row["source"] == "query" for row in a["profiles"]))
            file = out / "clean-1.json"
            data = runner.read(file)
            data["payload"]["law"]["2"] = 0.0
            file.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                runner.process(game, out, 3)

    def test_filter_is_public_whole_circle_word_and_finite_choices_are_untouched(self):
        q = live.Request(
            1,
            3,
            "clue",
            ("public",),
            ("private",),
            "task",
            circle=((1, "ocean"), (2, "sand")),
        )
        engine = Tiny()

        class Words(Tiny):
            def __init__(self):
                super().__init__()
                self.words = [""]

            def enc(self, text):
                if text not in self.words:
                    self.words.append(text)
                return (self.words.index(text),)

            def decode(self, ids):
                return self.words[ids[0]]

        engine = Words()
        f = strict_table.onset_filter(engine, live.CARDS["food"], q)
        self.assertIn(engine.enc("ocean")[0], f(q, (), None))
        self.assertIn(engine.enc("Pizza")[0], f(q, (), None))
        self.assertNotIn(engine.stop, f(q, (), None))
        self.assertFalse(f(q, (27,), None))
        ballot = runner.replace(q, phase="vote", choices=("1", "2", "4"))
        self.assertIs(strict_table.adapt(ballot), ballot)
        self.assertFalse(
            strict_table.onset_filter(engine, live.CARDS["food"], ballot)(
                ballot, (), None
            )
        )

    def test_english_decoder_restricts_script_and_preserves_finite_actions(self):
        import sys
        from unittest.mock import patch

        class Alphabet:
            ids = np.arange(9)
            stop = 0
            model_max_length = max_context = 4096
            pieces = ["<stop>", "沙特", "\\", "oil", '"', "2", "3", "4", "—"]

            def __init__(self):
                self.tok = self

            def context(self, b, p):
                return b + p

            def enc(self, text):
                return (9, self.pieces.index(text[-1])) if text[-1] in "234" else (9,)

            def decode(self, tokens, **kwargs):
                return "".join(self.pieces[i] for i in tokens)

            def prompt(self, base):
                # The translated alias and escape start are more likely than 'oil'.
                return None, np.array([-100, 5, 3, 1, -100, -100, -100, -100, -100.0])

            def predict(self, tokens, cache):
                return np.array(
                    [-100, -100, -100, -100, 100, -100, -100, -100, -100.0]
                )[None, None, :]

        policy = live.Qwen.__new__(live.Qwen)
        policy.engine = Alphabet()
        mask, h = strict_table.english_charset(policy.engine)
        self.assertEqual(
            mask.tolist(), [True, False, False, True, True, True, True, True, True]
        )
        self.assertTrue(strict_table.allowed_text("I linked ‘oil’—why?"))
        for text in ("沙特", "\\u6c99", "P2\u200b", "Р2"):
            self.assertFalse(strict_table.allowed_text(text))
        r = live.Request(1, 1, "clue", (), (), "give a word")
        policy.charset = mask, h
        with patch.dict(
            sys.modules,
            {"scripts.last_word.apple_backend": SimpleNamespace(guard=lambda: None)},
        ):
            answer, meta = policy(r, 42)
            self.assertEqual(answer.text, "oil")
            self.assertEqual(meta["charset_hash"], h)
            self.assertGreater(meta["exclusions"][0]["mass"], 0.9)
            v = runner.replace(r, phase="vote", choices=("2", "3", "4"))
            _, vote = policy(v, 42)
            self.assertEqual(vote["action_steps"][0]["ids"], [5, 6, 7])
            self.assertNotIn("exclusions", vote)
            self.assertNotIn("charset_hash", vote)

    def test_tight_action_gain_bounds_allow_interior_minimum(self):
        mix = {1: 0.2, 2: 0.5, 3: 0.3}
        # Lower end requires setting action 3 to 1 inside its interval.
        intervals = {1: (1.0, 1.8), 2: (0.2, 0.6), 3: (0.5, 2.0)}
        low, high = sv.regret_bounds(mix, intervals)
        self.assertAlmostEqual(low, 0.2)
        gains = []
        for values in itertools.product(
            (1.0, 1.4, 1.8), (0.2, 0.4, 0.6), (0.5, 1.0, 1.5, 2.0)
        ):
            gains.append(
                max(values)
                - sum(p * x for p, x in zip(mix.values(), values, strict=True))
            )
        self.assertAlmostEqual(high, max(gains))
        self.assertAlmostEqual(low, min(gains))
        self.assertEqual(
            sv.regret_bounds({1: 1.0, 2: 0.0}, {1: (1.0, 1.0), 2: (1.5, 1.5)}),
            [0.5, 0.5],
        )
        with self.assertRaises(ValueError):
            sv.regret_bounds({1: 1.0}, {1: (0.7, 0.6)})

    def test_gain_recovers_exhaustive_known_points_and_role(self):
        rows = flat()
        for c in sv.SEATS:

            def outcome(b):
                tie = sv.leaders(b)
                return (1 / len(tie), 0.8) if c in tie else (0.0, None)

            measured = {b: outcome(b) for b in sv.BALLOTS}
            for seat in sv.SEATS:
                r = sv.choice_value(rows, c, seat, measured)
                value = {}
                for a in sv.OPTIONS[seat]:
                    pts = []
                    for b in sv.BALLOTS:
                        if b[seat - 1] != a:
                            continue
                        t, g = measured[b]
                        pts.append(
                            2 * (1 - t) + t * (g or 0)
                            if seat == c
                            else 2 * t * (1 - (g or 0))
                        )
                    value[a] = sum(pts) / len(pts)
                    for bound in r["payoffs"][a]:
                        self.assertAlmostEqual(bound, value[a])
                for bound in r["best_constant_gain"]:
                    self.assertAlmostEqual(
                        bound, max(value.values()) - sum(value.values()) / 3
                    )

    def test_timing_keeps_continuations_separate_and_reports_history_order(self):
        r = sv.timing(flat(), flat(), 1)
        self.assertLess(r["catch_change"][0], 0)
        self.assertGreater(r["catch_change"][1], 0)
        self.assertEqual(r["sole_change"]["all"], 0)
        lines = [
            'P4 to P3 · "Sinking? 沙特"',
            'P3 to the table · "I meant oil and ocean, not sinks."',
            "P2 to P1 · stands by discussion message 1.",
        ]
        messages = runner.text_audit(
            lines, {"order": [4, 1, 2, 3], "words": ["ocean", "oil", "sinking", "sink"]}
        )["remarks"]
        self.assertEqual(messages[0]["mentions"], {"sinking": "later"})
        self.assertTrue(messages[0]["outside_alphabet"])
        self.assertEqual(
            messages[1]["mentions"], {"oil": "earlier", "ocean": "earlier"}
        )
        self.assertIn("reference", messages[2])

    def test_filter_likelihood_is_of_the_same_path_with_the_same_prompt(self):
        e = {
            "meta": {
                "exclusions": [{"step": 0, "mass": 0.5}, {"step": 1, "mass": 0.75}],
                "tokens": [1, 2],
                "logp": [math.log(0.4), math.log(0.3)],
            },
            "input": {
                "request": {"seat": 1, "phase": "speak", "attempt": 1, "choices": []}
            },
        }
        (row,) = runner.filtering([e])
        self.assertAlmostEqual(row["path_lift_nats"], math.log(8))
        self.assertAlmostEqual(
            math.exp(row["filtered_log_probability"] - row["path_lift_nats"]), 0.015
        )
        e["meta"]["exclusions"][1]["mass"] = 1
        self.assertIsNone(runner.filtering([e])[0]["path_lift_nats"])
        e["input"]["request"]["choices"] = ["1", "2"]
        with self.assertRaises(ValueError):
            runner.filtering([e])

    def test_informed_instruction_controls_do_not_change_the_table(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            g, folder = self.game(root)
            out = root / "scores"
            blind = g["deal"].chameleon
            before = (folder / "result.json").read_bytes()
            with self.assertRaises(ValueError):
                runner.reading_request(g["post"][blind], "least_named")
            s = sv.OPTIONS[blind][0]
            old = g["post"][s]
            new = runner.reading_request(old, "least_named")
            self.assertEqual(old, runner.replace(new, task=old.task))
            self.assertIn(old.known_item, new.task)
            self.assertEqual(
                new.task.replace("least likely", "most likely"),
                runner.reading_request(old, "most_named").task,
            )
            primary = runner.collect(
                folder, out, SimpleNamespace(engine=Tiny()), per_table=2
            )
            a = runner.reading_check(folder, out, Tiny())
            self.assertEqual(runner.reading_check(folder, out), a)
            self.assertEqual(a["polarity"], dict.fromkeys(sv.OPTIONS[blind], 0.0))
            self.assertNotIn("most_named", a["comparisons"]["levels"])
            self.assertEqual(
                a["named_edit"],
                primary["after"]["contrasts"]["double"]["by_seat"]["informed_only"],
            )
            self.assertEqual((folder / "result.json").read_bytes(), before)
            (out / "reading" / "restored.json").unlink()
            with self.assertRaises(ValueError):
                runner.reading_check(folder, out)

    def test_dealer_cost_two_way_and_four_way_and_impossible_ties(self):
        b = (2, 1, 2, 1)
        self.assertIsNone(sv.dealer_cost(fixed(b), 1, 2, {}))
        data = sv.dealer_cost(fixed(b), 1, 1, {b: (0.8, 0.25)})
        self.assertEqual(data["catch_avoiding_self"], 0.0)
        self.assertEqual(data["ties"]["2"]["conditional_self"], [0.8, 0.8])
        self.assertAlmostEqual(data["ties"]["all"]["point_loss"][0], 1.4)
        self.assertIsNone(data["ties"]["4"]["conditional_self"])
        four = sv.dealer_cost(fixed((2, 1, 4, 3)), 1, 1, {})
        self.assertEqual(four["ties"]["4"]["point_loss"], [0.0, 2.0])
        self.assertEqual(four["ties"]["all"]["mass"], 1.0)
        sole = sv.dealer_cost(fixed((2, 1, 1, 1)), 1, 1, {})
        self.assertEqual(sole["catch_avoiding_self"], 1.0)
        self.assertEqual(sole["ties"]["all"]["point_loss"], [0.0, 0.0])

    def test_series_rebuilds_adapter_views_and_resumes_only_unfinished_work(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            journal = root / "games"
            probes = root / "probes"

            class Actor:
                engine = Tiny()

                def __call__(self, req, seed):
                    ans, _ = live.Rehearsal()(req, seed)
                    # Exercise one closed stop and one valid four-seat game.
                    if "Countries" in req.public[1] and req.phase == "clue":
                        ans = live.Answer("not a word")
                    body, prefix, field = live.model_view(req)
                    meta = dict(provider="qwen", body=body, prefix=prefix, field=field)
                    if req.choices:
                        x = runner.evaluate(
                            self.engine, req, ans.text if req.phase == "guess" else None
                        )
                        meta.update(
                            tokens=x["paths"][ans.text],
                            action_steps=[
                                dict(ids=s["ids"], probability=s["p"])
                                for s in x["steps"]
                            ],
                        )
                    return ans, meta

            actor = Actor()
            summary = strict_table.play(journal, actor)
            self.assertEqual(bool(summary["countries_02"]["stopped"]), True)
            self.assertIsNone(summary["food"]["stopped"])
            self.assertEqual(summary, strict_table.check_series(journal))
            self.assertEqual(summary, strict_table.play(journal, None))
            self.assertEqual(
                ["food"],
                strict_table.measure(
                    journal, probes, summary, actor=actor, profiles=1, reading=True
                ),
            )
            self.assertEqual(
                ["food"],
                strict_table.measure(
                    journal, probes, summary, profiles=1, reading=True
                ),
            )
            self.assertFalse((probes / "countries_02").exists())
            with self.assertRaises(ValueError):
                strict_table.check_series(journal, restricted=True)
            with self.assertRaises(ValueError):
                strict_table.measure(journal, journal, summary)
            with self.assertRaises(ValueError):
                strict_table.measure(journal, probes, summary, profiles=2)
            (journal / "games.json").write_text("{}")
            with self.assertRaises(ValueError):
                strict_table.check_series(journal)

    def test_reminder_uses_own_role_and_never_supplies_the_other_card(self):
        blind = live.Request(1, 1, "note", ("public",), ("own",), "Remember.")
        for phase in ["plan", "clue", "speak", "reply", "vote", "tie", "guess"]:
            req = runner.replace(blind, phase=phase)
            self.assertEqual(
                strict_table.policy_request(req, True, True),
                strict_table.policy_request(req, True),
            )
        task = strict_table.policy_request(blind, True, True)
        self.assertIn("only Chameleon", task.task)
        self.assertNotIn("Pizza", task.task)
        other = runner.replace(blind, seat=3, known_item="Pizza")
        self.assertIn("Pizza", strict_table.policy_request(other, True, True).task)
        from dataclasses import asdict

        req = runner.replace(other, phase="clue")
        row = dict(
            input=dict(request=asdict(req), prompt=req.prompt(), seed=789),
            answer=asdict(live.Answer("crust")),
            meta={},
            hash="parent",
        )
        ans, meta = strict_table.copied_decision(row, req, 789)
        self.assertEqual(ans.text, "crust")
        self.assertEqual(meta["reused_from"], "parent")
        with self.assertRaises(ValueError):
            strict_table.copied_decision(row, req, 1)
        with self.assertRaises(ValueError):
            strict_table.copied_decision(row, runner.replace(req, seat=2), 789)

    def test_sharp_three_voter_bounds_include_both_extremal_constructions(self):
        def tail(a, b, c):
            return a * b + a * c + b * c - 2 * a * b * c

        for s in [0, 0.25, 0.75, 1.0, 1.125, 1.2, 1.5, 1.9, 2.0, 2.7, 3.0]:

            def opt(total):
                if total >= 2:
                    return [1.0, 1.0, total - 2]
                if total <= 1.125:
                    return [total / 3] * 3
                return [total / 2, total / 2, 0.0]

            low, high = sv.majority_range(s)
            self.assertAlmostEqual(high, tail(*opt(s)))
            self.assertAlmostEqual(low, tail(*(1 - x for x in opt(3 - s))))
        for choices in itertools.product(range(17), repeat=3):
            voters = [x / 16 for x in choices]
            low, high = sv.majority_range(sum(voters))
            self.assertLessEqual(low - 1e-13, tail(*voters))
            self.assertLessEqual(tail(*voters), high + 1e-13)
        for s in [-0.001, 3.001, float("nan")]:
            with self.assertRaises(ValueError):
                sv.majority_range(s)

    def test_one_voter_gets_better_but_the_majority_gets_worse(self):
        a = flat()
        b = flat()
        for i, p, q in [(1, 0.02, 0.01), (2, 0.04, 0.02), (3, 0.7, 0.95)]:
            for rows, t in [(a, p), (b, q)]:
                rows[i] = {k: t if k == 4 else (1 - t) / 2 for k in sv.OPTIONS[i]}
        r = sv.majority_bridge(a, b, 4)
        self.assertGreater(r["after"]["mean"], r["before"]["mean"])
        self.assertLess(r["threshold_change"], 0)
        self.assertLess(r["sole_change"], 0)
        for i in (1, 2, 3):
            bridge = r["informed"][i]
            self.assertAlmostEqual(
                bridge["contribution"],
                sum(
                    x
                    for ballot, x in sv.roles(a, b, 4)[str(i)].items()
                    if ballot.count(4) >= 2
                ),
            )
            self.assertGreaterEqual(bridge["pivotal_weight"], 0)
            self.assertLessEqual(bridge["pivotal_weight"], 1)

    def test_rank_witness_exhaustive_discrete_marginals(self):
        distributions = [
            dict(enumerate((a / 8, b / 8, (8 - a - b) / 8), 1))
            for a in range(9)
            for b in range(9 - a)
        ]
        for p, q in itertools.product(distributions, repeat=2):
            r = sv.ranking_check(p, q)
            joint = r["minimum_witness"]
            for s in p:
                self.assertAlmostEqual(sum(joint[s].values()), p[s])
                self.assertAlmostEqual(sum(row[s] for row in joint.values()), q[s])
                self.assertGreaterEqual(min(joint[s].values()), 0)
            self.assertAlmostEqual(r["min_agreement"], sum(joint[s][s] for s in p))
            self.assertEqual(r["compatible"], all(p[i] + q[i] <= 1 for i in p))
            self.assertLessEqual(r["min_agreement"], r["max_agreement"])
        p = {1: 0.86, 2: 0.12, 3: 0.02}
        q = {1: 0.96, 2: 0.03, 3: 0.01}
        self.assertAlmostEqual(sv.ranking_check(p, q)["min_agreement"], 0.82)
        self.assertEqual(sv.ranking_check(p, q)["forced_target"], 1)
        with self.assertRaises(ValueError):
            sv.ranking_check(p, {2: 1})
        with self.assertRaises(ValueError):
            sv.ranking_check(p, {1: 0, 2: 0, 3: 0.95})

    def test_all_reachable_endings_reuse_primary_budget_and_keep_controls_separate(
        self,
    ):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            g, folder = self.game(root)
            out = root / "scores"
            data = runner.collect(
                folder, out, SimpleNamespace(engine=Tiny()), per_table=3
            )
            runner.reading_check(folder, out, Tiny())
            first = (out / "summary.json").read_bytes()
            final = runner.finish_table(folder, out, Tiny())
            self.assertEqual(final, runner.finish_table(folder, out))
            self.assertEqual(first, (out / "summary.json").read_bytes())
            self.assertEqual(len(final["continuations"]), 30)
            self.assertNotIn("most_double", final["after"]["levels"])
            self.assertEqual(final["effects"]["item_interaction"]["catch"], [0.0, 0.0])
            for name in data["after"]["levels"]:
                lo, hi = data["after"]["levels"][name]["bounds"]["team_win"]
                x, y = final["after"]["levels"][name]["bounds"]["team_win"]
                self.assertAlmostEqual(x, y)
                self.assertTrue(lo - 1e-12 <= x <= hi + 1e-12)
            score = next((out / "complete").glob("guess-*.json"))
            score.unlink()
            with self.assertRaises(ValueError):
                runner.finish_table(folder, out)
