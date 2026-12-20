"""State, information boundaries, human controls and resumable traces. CPU only."""

from __future__ import annotations

import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from chameleon_active_design.live_table import (
    CARDS,
    DECKS,
    Answer,
    Incomplete,
    Rules,
    Table,
    clue_error,
    comment_error,
    deal_for,
)
from scripts.last_word import live_table as runner

FOOD = Rules(31, first_card="food", first_roll=(3, 6), first_blind=3, sweeps=1)


class Player:
    """Use only the observation to act. Mark private notes so cross-seat leaks are visible."""

    def __init__(self, custom=None):
        self.calls = []
        self.custom = custom or (lambda req: None)

    def __call__(self, r):
        self.calls.append(r)
        special = self.custom(r)
        if special is not None:
            return special if isinstance(special, Answer) else Answer(str(special))
        default = {
            "plan": "Idea" + chr(64 + r.seat),
            "note": f"unshared-{r.seat}",
            "clue": ("Velvet", "Lilac", "Marble", "Copper", "Topaz", "Ember")[
                r.seat - 1
            ],
            "speak": "READY",
            "preview": "2",
            "reply": "The material is often polished.",
            "vote": str(1 if r.seat != 1 else 2),
            "tie": r.choices[-1] if r.choices else "",
            "guess": "Chicken",
        }
        return Answer(default[r.phase])

    def phase(self, name):
        return [r for r in self.calls if r.phase == name]


class LiveTableTests(unittest.TestCase):
    def test_adaptive_clockwise_across_boards_labels_and_roles(self):
        for board in CARDS:
            for dealer in range(1, 5):
                for blind in range(1, 5):
                    with self.subTest(board=board, dealer=dealer, blind=blind):
                        rules = Rules.adaptive_round(
                            31, first_card=board, dealer=dealer, first_blind=blind
                        )
                        player = Player(
                            lambda r: r.choices[0] if r.phase == "guess" else None
                        )
                        game = Table(rules, player).run()
                        order = [1 + (dealer - 1 + k) % 4 for k in range(4)]
                        pre = player.phase("plan")
                        self.assertEqual(
                            [q.seat for q in pre], [i for i in order if i != blind]
                        )
                        self.assertTrue(
                            all(q.public == pre[0].public and not q.circle for q in pre)
                        )
                        self.assertTrue(
                            all(
                                q.public[:4] == pre[0].public and q.adaptive
                                for q in player.calls
                            )
                        )
                        self.assertTrue(
                            all(
                                "yellow " not in q.public[0]
                                and "deck" not in q.public[0]
                                for q in pre
                            )
                        )
                        self.assertEqual(
                            [q.phase for q in player.calls[:7]],
                            ["plan"] * 3 + ["clue"] * 4,
                        )
                        self.assertEqual([q.seat for q in player.phase("clue")], order)
                        secret = deal_for(rules, 0).secret
                        for t, q in enumerate(player.phase("clue")):
                            self.assertEqual(
                                q.circle,
                                tuple(
                                    zip(
                                        order[:t],
                                        game["rounds"][0]["words"][:t],
                                        strict=True,
                                    )
                                ),
                            )
                            self.assertEqual(len(q.public), 4 + t)
                            self.assertEqual(
                                q.known_item, None if q.seat == blind else secret
                            )
                            self.assertEqual(
                                "tentative word" in q.prompt(), q.seat != blind
                            )
                            self.assertNotIn("private_secret", runner.model_view(q)[1])
                            self.assertIn(CARDS[board].format_grid(), q.public)
                        self.assertTrue(
                            all(len(q.circle) == 4 for q in player.calls[7:])
                        )
                        self.assertEqual(
                            len({q.public for q in player.phase("vote")}), 1
                        )
                        self.assertIn(
                            game["winners"],
                            [[blind], [s for s in range(1, 5) if s != blind]],
                        )

    def test_adaptive_draft_changes_and_private_retry(self):
        import io
        from contextlib import redirect_stdout

        rules = Rules.adaptive_round(20, first_card="movies", first_blind=4)

        def act(req, seed):
            if req.phase == "plan":
                return Answer(("Island", "Island", "Velvet")[req.seat - 1]), {}
            if req.phase == "clue":
                if req.seat == 3 and req.attempt == 1:
                    return Answer("ISLANDS"), {}
                return Answer(("Island", "Height", "Bridge", "Tower")[req.seat - 1]), {}
            if req.phase == "speak":
                return Answer("READY"), {}
            return runner.Rehearsal()(req, seed)

        cfg = runner.config(rules, "fixture", None)
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            path = Path(tmp) / "trial"
            game = runner.begin(path, cfg, act)
            self.assertNotIn("ISLANDS", str(game["public"]))
            self.assertIn("ISLANDS", str(game["private"][3]))
            self.assertNotIn("ISLANDS", str(game["private"][4]))
            check = runner.audit(path, game)["rounds"][0]
            self.assertEqual(check["words_heard_before_each_turn"], [0, 1, 2, 3])
            self.assertTrue(check["shared_rules"])
            self.assertEqual(
                [x["status"] for x in check["preparation_outcomes"]],
                ["kept", "unavailable", "changed_while_available", "no_draft"],
            )
            self.assertEqual(check["rejected_by_phase"], {"clue": 1})
            calls = [
                json.loads(f.read_text())
                for f in sorted((path / "calls").glob("*.json"))
            ]
            calls[4]["input"]["request"]["public"].append("future speech")
            with self.assertRaises(ValueError):
                runner.audit_sequence(
                    [(e["input"]["request"], e["answer"]) for e in calls],
                    game["rounds"][0],
                )

    def test_adaptive_tie_guess_and_survival(self):
        rules = Rules.adaptive_round(
            31, dealer=2, first_card="food", first_roll=(3, 6), first_blind=3
        )
        for vote, guess, route, winners in [
            (4, None, "escaped", [3]),
            (3, "Chicken", "rescued", [3]),
            (3, "Pizza", "caught", [1, 2, 4]),
        ]:

            def moves(req):
                if req.phase == "vote":
                    return {1: 3, 2: 4, 3: 4, 4: 3}[req.seat]
                if req.phase == "tie":
                    return vote
                if req.phase == "guess":
                    return guess

            player = Player(moves)
            game = Table(rules, player).run()
            self.assertEqual(player.phase("tie")[0].seat, 2)
            self.assertEqual(len(player.phase("guess")), int(vote == 3))
            self.assertEqual(game["rounds"][0]["route"], route)
            self.assertEqual(game["winners"], winners)
            self.assertEqual(game["scores"], [int(i in winners) for i in range(1, 5)])

    def test_adaptive_replay_and_old_schema(self):
        import io
        from contextlib import redirect_stdout

        self.assertNotIn("adaptive", runner.config(FOOD, "fixture", None)["rules"])
        rules = Rules.adaptive_round(
            31, first_card="food", first_roll=(3, 6), first_blind=3
        )
        with self.assertRaises(ValueError):
            replace(rules, offer_preview=True)
        with self.assertRaises(ValueError):
            replace(rules, match=True)
        cfg = runner.config(rules, "fixture", None)

        def stop(r, seed):
            if r.phase == "note":
                raise KeyboardInterrupt
            return runner.Rehearsal()(r, seed)

        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            path = Path(tmp) / "trial"
            with self.assertRaises(KeyboardInterrupt):
                runner.begin(path, cfg, stop)
            self.assertEqual(len(list((path / "calls").glob("*.json"))), 7)
            result = runner.run(path, cfg, runner.Rehearsal())
            self.assertEqual(result, runner.run(path, cfg, read_only=True))
            with self.assertRaises(ValueError):
                runner.run(path, dict(cfg, version=runner.VERSION), read_only=True)

    def test_authentic_deals(self):
        self.assertEqual(deal_for(FOOD, 0).secret, "Chicken")
        self.assertEqual(len(CARDS), 6)
        for deck in DECKS.values():
            self.assertEqual(len(deck), 48)
            self.assertEqual(len(set(deck.values())), 16)
        for args in (
            dict(players=3),
            dict(first_blind=5),
            dict(dealer=0),
            dict(first_roll=(7, 1)),
            dict(first_card="unknown"),
            dict(attempts=0),
        ):
            with self.assertRaises(ValueError):
                Rules(1, **args)

    def test_separate_perspectives_and_sealed_stages(self):
        player = Player()
        result = Table(replace(FOOD, dealer=4), player).run()
        self.assertEqual([a.seat for a in player.phase("clue")], [4, 1, 2, 3])
        self.assertEqual(len({r.public for r in player.phase("plan")}), 1)
        for ix, r in enumerate(player.phase("clue")):
            self.assertEqual(sum(" said " in x for x in r.public), ix)
            self.assertIn("Idea" + chr(64 + r.seat), r.prompt())
        self.assertEqual(len({r.public for r in player.phase("note")}), 1)
        self.assertEqual(len({r.public for r in player.phase("vote")}), 1)
        for req in player.calls:
            self.assertIn("Topic Card: Food", req.prompt())
            self.assertIn("yellow 3, blue 6", req.prompt())
            self.assertEqual("A4 = Chicken" in req.prompt(), req.seat != 3)
            self.assertNotIn("sealed vote was", req.prompt())
            for other in set(range(1, 5)) - {req.seat}:
                self.assertNotIn("Idea" + chr(64 + other), req.prompt())
                self.assertNotIn(f"unshared-{other}", req.prompt())
        for r in player.phase("vote"):
            self.assertIn(f"unshared-{r.seat}", r.prompt())
            self.assertNotIn(str(r.seat), r.choices)
            self.assertNotIn("Votes revealed", r.prompt())
        self.assertNotIn("unshared", str(result["public"]))
        self.assertEqual(result["rounds"][0]["discussion_stop"], "consensus")
        self.assertFalse(player.phase("guess"))

    def test_debate_private_revision_quote_and_immediate_reply(self):
        def moves(r):
            if r.phase == "speak" and r.seat == 2:
                return (
                    "The item is Chicken, why Marble?"
                    if r.attempt == 1
                    else "P3, How does Marble connect to the other words?"
                )
            if r.phase == "reply":
                return "It is often polished, unlike Velvet."

        p = Player(moves)
        data = Table(FOOD, p).run()
        r = p.phase("reply")[0]
        self.assertEqual((r.seat, r.target), (3, 2))
        self.assertIn("How does Marble", r.prompt())
        self.assertNotIn("The item is", r.prompt())
        self.assertEqual(p.calls[p.calls.index(r) - 1].phase, "speak")
        for req in p.phase("vote"):
            self.assertIn("How does Marble", req.prompt())
            self.assertIn("often polished", req.prompt())
            self.assertEqual("The item is" in req.prompt(), req.seat == 2)
        self.assertEqual(len(data["repairs"]), 1)
        self.assertEqual(data["rounds"][0]["replies"], 1)
        self.assertNotIn("[pass]", str(data["public"]))

    def test_invalid_clue_and_cutoff_recover_privately(self):
        def moves(r):
            if r.phase == "clue" and r.seat == 3:
                return ["velvet", "C1", Answer("tra", True), "Wool"][r.attempt - 1]

        p = Player(moves)
        out = Table(FOOD, p).run()
        self.assertEqual(out["rounds"][0]["words"][2], "Wool")
        self.assertEqual(len(out["repairs"]), 3)
        for req in p.phase("vote"):
            self.assertEqual("Undelivered clue" in req.prompt(), req.seat == 3)
        self.assertNotIn("Undelivered", str(out["public"]))

    def test_invalid_output_never_casts_a_phantom_vote(self):
        p = Player(lambda r: "Chicken" if r.phase == "clue" else None)
        t = Table(FOOD, p)
        with self.assertRaises(Incomplete):
            t.run()
        self.assertEqual(len(t.repairs), 4)
        self.assertEqual(t.scores, [0] * 4)
        self.assertFalse(p.phase("vote"))
        self.assertNotIn("[pass]", str(t.public))
        p = Player(
            lambda r: (
                Answer("My unfinished point", True) if r.phase == "speak" else None
            )
        )
        with self.assertRaises(Incomplete):
            Table(FOOD, p).run()
        self.assertFalse(p.phase("vote"))

    def test_decline_is_a_choice(self):
        p = Player(
            lambda r: (
                "P3, what made you choose that?"
                if r.phase == "speak" and r.seat == 2
                else "YIELD"
                if r.phase == "reply"
                else None
            )
        )
        result = Table(FOOD, p).run()
        self.assertIn("P3 declined to answer P2.", result["public"])
        self.assertFalse(result["repairs"])
        self.assertIn(
            "voluntarily declined",
            p.phase("reply")[0].phase + " " + str(result["private"][3]),
        )

    def test_vote_tie_actual_dealer_and_one_rescue(self):
        def moves(r):
            if r.phase == "vote":
                return {1: 3, 2: 4, 3: 4, 4: 3}[r.seat]
            if r.phase == "tie":
                return 3

        p = Player(moves)
        result = Table(replace(FOOD, dealer=2), p).run()
        req = p.phase("tie")[0]
        self.assertEqual(req.seat, 2)
        self.assertEqual(req.choices, ("3", "4"))
        self.assertIn("Votes revealed", req.prompt())
        self.assertEqual(result["scores"], [0, 0, 1, 0])
        self.assertEqual(len(p.phase("guess")), 1)
        r = p.phase("guess")[0]
        self.assertEqual(r.seat, 3)
        self.assertIn("decides the tie", r.prompt())
        self.assertNotIn("A4 = Chicken", r.prompt())
        self.assertNotIn("Round over", r.prompt())
        self.assertEqual(len(r.choices), 16)

    def test_every_dealer_hidden_seat_and_size(self):
        for n in (4, 5, 6):
            for dealer in range(1, n + 1):
                for blind in range(1, n + 1):
                    p = Player(lambda r: "Pizza" if r.phase == "guess" else None)
                    out = Table(
                        replace(FOOD, players=n, dealer=dealer, first_blind=blind), p
                    ).run()
                    self.assertEqual(out["rounds"][0]["order"][0], dealer)
                    self.assertEqual(len(p.phase("vote")), n)
                    if blind == 1:
                        self.assertEqual(out["scores"], [0] + [2] * (n - 1))
                    else:
                        self.assertEqual(out["scores"][blind - 1], 2)

    def test_match_carry_and_memory(self):
        p = Player(lambda r: r.choices[0] if r.phase == "guess" else None)
        data = Table(replace(FOOD, match=True), p).run()
        self.assertTrue(data["winners"])
        rounds = data["rounds"]
        self.assertEqual(rounds[1]["dealer"], 3)
        for i, row in enumerate(rounds):
            self.assertEqual(row["deal"]["deck"], ("Blue", "Green")[i % 2])
            if i:
                self.assertEqual(row["dealer"], rounds[i - 1]["deal"]["chameleon"])
        for r in p.phase("plan")[4:]:
            self.assertIn("Round over", r.prompt())
            self.assertIn("R1 · Your sealed vote", r.prompt())
        self.assertEqual(
            len({row["deal"]["slug"] for row in rounds[:6]}), min(6, len(rounds))
        )

    def test_human_boundaries(self):
        c = CARDS["movies"]
        for word in (
            "Toy",
            "Nemo",
            "A1",
            "CARTOON",
            "cartoons",
            "cartoon-s",
            "cArToOn",
            "two words",
            "123",
        ):
            self.assertTrue(clue_error(c, word, ["cartoon"]))
        self.assertIsNone(comment_error(c, "Why soundtrack?", ["soundtrack"], []))
        for text in (
            "Soundtrack",
            "I know Toy Story.",
            "Player 3: I think so.",
            "Check that.",
        ):
            self.assertTrue(comment_error(c, text, ["soundtrack"], ["Check that!"]))
        field = runner.submitted_field
        self.assertIsNone(field("Ocean"))
        self.assertEqual(field("Ocean", True), "")
        self.assertEqual(field('Ocean"}'), "Ocean")
        self.assertEqual(field('Café"}'), "Café")
        self.assertEqual(field('P3, why \\"Ocean\\"?"}'), 'P3, why "Ocean"?')
        self.assertEqual(field('\\ud800"}'), "")

    def test_replay_corruption_and_resume(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "trial"
            cfg = runner.config(FOOD, "fixture", None)

            def stop(r, seed):
                if r.phase == "note":
                    raise KeyboardInterrupt
                return runner.Rehearsal()(r, seed)

            with self.assertRaises(KeyboardInterrupt):
                runner.begin(path, cfg, stop)
            self.assertEqual(len(list((path / "calls").glob("*.json"))), 8)
            result = runner.run(path, cfg, runner.Rehearsal())
            self.assertEqual(result, runner.run(path, cfg, read_only=True))
            file = path / "calls/00000.json"
            obj = json.loads(file.read_text())
            obj["answer"]["text"] = "Replaced"
            file.write_text(json.dumps(obj))
            with self.assertRaises(ValueError):
                runner.run(path, cfg, read_only=True)

    def test_direct_challenge_routes_and_public_stream(self):
        from chameleon_active_design.live_table import addressee

        seats = (1, 2, 3, 4)
        for speech, target in [
            ("P3, why did you accuse P1?", 3),
            ("P3’s answer doesn’t match mine.", 3),
            ("What about Player 4?", 4),
            ("P1 or P3 seems plausible.", None),
            ("I am P2.", None),
            ("An unrelated word is risky.", None),
        ]:
            self.assertEqual(addressee(speech, 2, seats), target)
        events = []

        def turns(r):
            if r.phase == "speak" and r.seat == 1:
                return "P9, do you agree?" if r.attempt == 1 else "P4, why Copper?"
            if r.phase == "reply":
                return "It brings to mind the colour."

        actor = Player(turns)
        report = Table(FOOD, actor, events.append).run()
        self.assertEqual(events, report["public"])
        self.assertEqual(len(actor.phase("reply")), 1)
        self.assertNotIn("P9", str(events))
        self.assertNotIn("unshared", str(events))
        self.assertNotIn("unshared-4", actor.phase("vote")[0].prompt())

    def test_reply_can_change_decision_without_rewriting_previous_turns(self):
        # A deterministic sensitivity test of the wiring, not a claim about a model.
        observations = []
        for defense in ("My link was the colour.", "I picked it at random."):

            def moves(r):
                if r.phase == "speak" and r.seat == 2:
                    return "P3, why that association?"
                if r.phase == "reply":
                    return defense
                if (
                    r.phase == "vote"
                    and r.seat != 3
                    and "picked it at random" in r.prompt()
                ):
                    return "3"

            actor = Player(moves)
            result = Table(FOOD, actor).run()
            observations.append((actor, result))
        (first, a), (second, b) = observations
        cutoff = first.calls.index(first.phase("reply")[0]) + 1
        self.assertEqual(first.calls[:cutoff], second.calls[:cutoff])
        self.assertEqual(a["rounds"][0]["words"], b["rounds"][0]["words"])
        self.assertNotEqual(a["rounds"][0]["accused"], b["rounds"][0]["accused"])
        for r in second.phase("vote"):
            self.assertIn("picked it at random", r.prompt())
            self.assertNotIn("My link was the colour", r.prompt())

    def test_previous_quotation_and_leak(self):
        card = CARDS["countries_01"]
        msg = "Why did Player 4 choose Tropicália when the others suggest a completely different region?"
        self.assertIsNone(comment_error(card, msg, ["Tropicália"], []))
        self.assertTrue(
            comment_error(card, "Tropicália belongs to Brazil.", ["Tropicália"], [])
        )
        self.assertTrue(clue_error(card, "tropicalia", ["Tropicália"]))
        self.assertTrue(
            comment_error(CARDS["movies"], "It sounds like Titanic.", [], [])
        )

    def test_no_invented_word_or_cut_off_name(self):
        for text in (
            "D5",
            "E.",
            "E.T.",
            "Darth Vader",
            "**E.T.**",
            "Dinner is my word",
        ):
            self.assertIsNone(runner.submitted_field(text))
            word = runner.submitted_field(text + '"}')
            self.assertEqual(word, text)
            self.assertTrue(clue_error(CARDS["movies"], word, []), word)
        self.assertEqual(runner.submitted_field('Breeze"}'), "Breeze")
        self.assertEqual(runner.submitted_field('Darth Vader"}'), "Darth Vader")

    def test_human_procedure_and_seat_replay(self):
        import io
        from contextlib import redirect_stdout
        from unittest.mock import patch

        if __import__("importlib.util").util.find_spec("rich") is None:
            self.skipTest("interactive terminal uses the table extra")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "seat"
            cfg = runner.config(FOOD, "fixture", 2)
            capture = io.StringIO()
            replies = [
                "/rules",
                "Coop",
                "/history",
                "Coop",
                "private-canary",
                "/notes",
                "P3, why dinner?",
                "3",
            ]
            with redirect_stdout(capture), patch("builtins.input", side_effect=replies):
                result = runner.begin(path, cfg, runner.Rehearsal())
            self.assertIn("private-canary", capture.getvalue())
            self.assertNotIn("private-canary", (path / "table.txt").read_text())
            self.assertEqual(result["rounds"][0]["replies"], 1)
            replay = io.StringIO()
            with redirect_stdout(replay):
                runner.review(path, 3, False)
            self.assertIn("why dinner?", replay.getvalue())
            self.assertNotIn("private-canary", replay.getvalue())
            (path / "table.txt").write_text("different")
            with self.assertRaises(ValueError):
                runner.run(path, cfg, read_only=True)

    def test_audit_distinguishes_explicit_ready_from_a_broken_turn(self):
        import io
        from contextlib import redirect_stdout

        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            cfg = runner.config(FOOD, "fixture", None)
            path = Path(tmp) / "ok"
            ok = runner.begin(path, cfg, runner.Rehearsal())
            checks = runner.audit(path, ok)["rounds"][0]
            self.assertEqual(checks["explicit_ready"], 3)
            self.assertEqual(checks["immediate_answers"], 1)
            self.assertEqual(checks["messages_by_seat"], {"P2": 1, "P3": 1})
            self.assertEqual(checks["reply_opportunities"], 1)
            self.assertEqual(checks["voters"], 4)
            self.assertTrue(checks["same_public_ballot_view"])
            self.assertTrue(checks["retained_history"])
            path = Path(tmp) / "failed"

            def actor(req, seed):
                if req.phase == "reply":
                    return Answer("A truncated answer", True), {}
                return runner.Rehearsal()(req, seed)

            stopped = runner.begin(path, cfg, actor)
            checks = runner.audit(path, stopped)["rounds"][0]
            self.assertEqual(checks["capped"], 4)
            self.assertEqual(checks["explicit_yield"], 0)
            self.assertEqual(checks["voters"], 0)
            self.assertIsNone(checks["same_public_ballot_view"])
            self.assertEqual(checks["status"], "incomplete")
            self.assertEqual(checks["public_messages"], 1)
            self.assertEqual(checks["messages_by_seat"], {"P2": 1})
            self.assertEqual(checks["reply_opportunities"], 1)
            self.assertNotIn("A truncated answer", str(stopped["public"]))

    def test_backend_field_completion_and_finite_votes_without_weights(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch

        import numpy as np

        class CharacterEngine:
            ids = np.arange(128)
            stop = 0
            max_context = 4096
            model_max_length = 4096

            def __init__(self, text):
                self.tok = self
                self.text = iter(text + "\0")

            def context(self, body, prefix):
                return body + prefix

            def enc(self, text):
                return tuple(map(ord, text))

            def decode(self, tokens, **opts):
                return "".join(map(chr, tokens))

            def next(self):
                logits = np.full(128, -1000.0)
                logits[ord(next(self.text))] = 1000.0
                return logits

            def prompt(self, base):
                return None, self.next()

            def predict(self, tokens, cache):
                return self.next()[None, None, :]

        def act(text, phase="clue", choices=()):
            player = runner.Qwen.__new__(runner.Qwen)
            player.engine = CharacterEngine(text)
            req = runner.Request(
                1, 1, phase, ("public",), ("private",), "task", choices
            )
            backend = SimpleNamespace(guard=lambda: None)
            with patch.dict(sys.modules, {"scripts.last_word.apple_backend": backend}):
                return player(req, 42)

        answer, meta = act('Ocean"} and a private explanation')
        self.assertEqual(answer, Answer("Ocean"))
        self.assertEqual(meta["raw"], 'Ocean"')
        self.assertEqual(meta["prefix"], '{"word": "')
        self.assertEqual(act('Darth Vader"}')[0], Answer("Darth Vader"))
        self.assertEqual(act("unfinished")[0], Answer(""))
        self.assertTrue(act("x" * 17)[0].capped)
        self.assertEqual(
            act('P4, why \\"blue\\"?"}', "speak")[0], Answer('P4, why "blue"?')
        )
        answer, meta = act("3", "vote", ("2", "3", "4"))
        self.assertEqual(answer, Answer("3"))
        self.assertEqual(meta["action_steps"][0]["ids"], list(map(ord, "234")))
        answer, _ = act(" Ice Cream", "guess", ("Ice Cream", "Chicken", "Cake"))
        self.assertEqual(answer, Answer("Ice Cream"))

    def test_visible_form_fields_at_each_turn_and_role_transition(self):
        actor = Player(lambda r: r.choices[0] if r.phase == "guess" else None)
        out = Table(replace(FOOD, dealer=3, match=True), actor).run()
        for req in actor.calls:
            row = out["rounds"][req.round_no - 1]
            blind = row["deal"]["chameleon"]
            self.assertIs(req.known_item is None, blind == req.seat)
            prefix = runner.form_prefix(req, "word")
            fields = json.loads(prefix + 'ok"}')
            self.assertEqual("private_secret" in fields, blind != req.seat)
            if req.phase == "plan":
                self.assertEqual(req.circle, ())
            if req.phase == "clue":
                before = row["order"].index(req.seat)
                self.assertEqual(
                    req.circle, tuple(zip(row["order"][:before], row["words"][:before]))
                )
                self.assertEqual(fields.get("already_used", []), row["words"][:before])
            if req.phase == "speak":
                spoken = json.loads(runner.form_prefix(req, "message") + 'ok"}')
                self.assertNotIn("private_secret", spoken)
                self.assertEqual(
                    spoken["my_word"], row["words"][row["order"].index(req.seat)]
                )

    def test_literal_disclosures_on_every_grid_deck_and_roll(self):
        checked = 0
        for card in CARDS.values():
            for deck in DECKS.values():
                for coord in deck.values():
                    secret = card.item_at(coord)
                    self.assertTrue(clue_error(card, secret, []), secret)
                    self.assertTrue(
                        comment_error(
                            card, "I know " + secret + " is the answer.", [], []
                        ),
                        secret,
                    )
                    self.assertTrue(
                        comment_error(
                            card, "I think it is " + coord + " on the board.", [], []
                        ),
                        coord,
                    )
                    checked += 1
        self.assertEqual(checked, 576)

    def test_disclosure_preview_is_private_requires_consent_and_can_be_disabled(self):
        from chameleon_active_design.live_table import public_preview

        card = CARDS["food"]
        self.assertEqual(
            public_preview(card, "Chicken and Beef both fit."),
            "[hidden] and [hidden] both fit.",
        )
        self.assertEqual(
            public_preview(CARDS["movies"], "That could mean Nemo."),
            "That could mean that entry.",
        )
        self.assertEqual(
            public_preview(CARDS["movies"], "I meant Finding Nemo."),
            "I meant that entry.",
        )
        self.assertIsNone(public_preview(CARDS["movies"], "I meant Nobody."))
        self.assertIsNone(public_preview(card, "I see A2 on the topic card."))
        for name in ("Chicken", "Bread"):
            original = f"P3, is Marble a good word for {name}?"
            for offer, action in [(True, "1"), (True, "2"), (False, "1")]:

                def behavior(r):
                    if r.phase == "speak" and r.seat == 2:
                        return (
                            original
                            if r.attempt == 1
                            else "P3, what made you pick Marble?"
                        )
                    if r.phase == "preview":
                        return action

                actor = Player(behavior)
                result = Table(replace(FOOD, offer_preview=offer), actor).run()
                submitted = "P3, is Marble a good word for that entry?"
                self.assertEqual(len(actor.phase("preview")), int(offer))
                if offer:
                    self.assertIn(submitted, actor.phase("preview")[0].task)
                    self.assertEqual(result["repairs"][0]["approved"], action == "1")
                self.assertEqual(
                    submitted in str(result["public"]), offer and action == "1"
                )
                self.assertNotIn(original, str(result["public"]))
                self.assertEqual(len(actor.phase("reply")), 1)
                for req in actor.phase("vote"):
                    self.assertEqual(original in str(req.private), req.seat == 2)

    def test_direct_reaffirmation_is_a_decision_not_a_second_argument(self):
        for choice in ("1", "2"):

            def moves(r):
                if r.phase == "speak" and r.seat == 2:
                    return (
                        "P3, why Marble?"
                        if not any("why Marble" in x for x in r.public)
                        else "P3, can you explain Marble again?"
                    )
                if r.phase == "reference":
                    return choice
                if r.phase == "reply" and r.attempt == 2:
                    return "It catches the light."

            actor = Player(moves)
            data = Table(replace(FOOD, sweeps=2), actor).run()
            self.assertEqual(len(actor.phase("reference")), 1)
            req = actor.phase("reference")[0]
            self.assertEqual((req.seat, req.target), (3, 2))
            self.assertIn("discussion message 2", req.task)
            self.assertIn("often polished", req.task)
            self.assertEqual(
                sum("often polished" in line for line in data["public"]), 1
            )
            self.assertEqual(
                "stands by discussion message 2" in str(data["public"]), choice == "1"
            )
            self.assertEqual("catches the light" in str(data["public"]), choice == "2")
            self.assertEqual(data["rounds"][0]["replies"], 2)
            self.assertEqual(data["rounds"][0]["remarks"], 4)
            self.assertEqual(data["repairs"][0]["confirmed"], choice == "1")
