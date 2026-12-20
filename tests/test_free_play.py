"""Finite identities, observations and offline failure checks for open-word play."""

from collections import Counter
from contextlib import redirect_stderr
from io import StringIO
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.last_word import open_table as game
from chameleon_active_design.free_play import (
    CARDS, DECKS, Deal, ballot_bounds, display, filter_secrets, generate_path, notice_gain,
    schedule, seed_for, swap_weight, word_prompt,
)


class Math(unittest.TestCase):
    def test_swap_expectation_and_contraction_on_complete_sample_space(self):
        # Same response function downstream of either slot. Compare every ordered pair.
        p = np.array([.62, .28, .10])
        q = np.array([.15, .31, .54])
        y = np.array([0, 2, 1])
        raw, collapsed = [], []
        for a in range(3):
            for b in range(3):
                mass = p[a] * q[b]
                w = swap_weight(np.log([[p[a], q[a]], [p[b], q[b]]]))
                self.assertAlmostEqual(w, (mass - p[b]*q[a])/(mass + p[b]*q[a]))
                diff = y[b] - y[a]
                raw.append((mass, diff))
                collapsed.append((mass, diff * w))
        for samples in (raw, collapsed):
            self.assertAlmostEqual(sum(m * d for m, d in samples), (q - p) @ y)
        self.assertLess(sum(m * d*d for m, d in collapsed), sum(m * d*d for m, d in raw))
        self.assertEqual(swap_weight([[-2, -2], [-4, -4]]), 0)
        self.assertEqual(swap_weight([[-2, -10000], [-10000, -2]]), 1)

    def test_all_ballots_and_tie_bounds(self):
        seats = {1, 2, 3, 4}
        q = {i: {j: 1/3 for j in seats - {i}} for i in seats}
        out = ballot_bounds(q, 1)
        self.assertAlmostEqual(out["uniform_tie_capture"], .25)
        self.assertLess(out["unique_capture"], .25)
        self.assertGreater(out["possible_capture"], .25)
        v = {1: 2, 2: 1, 3: 1, 4: 2}
        forced = {i: {j: float(j == v[i]) for j in seats - {i}} for i in seats}
        out = ballot_bounds(forced, 1)
        self.assertEqual(out["unique_capture"], 0)
        self.assertEqual(out["uniform_tie_capture"], .5)
        self.assertEqual(out["possible_capture"], 1)
        with self.assertRaises(ValueError):
            ballot_bounds({1: {}}, 1)

    def test_secret_collision_bounds_for_four_and_sixteen(self):
        for size in (4, 16):
            k = np.eye(size)[np.arange(16) % size]
            overlap = np.minimum(k, k.mean(0)).sum() / 16
            self.assertAlmostEqual(1 - overlap/2, .875 if size == 4 else .96875)

    def test_notice_estimator_matches_explicit_independent_redraw(self):
        rng = np.random.default_rng(13)
        kernel = rng.dirichlet(np.ones(3), size=16)
        post = rng.dirichlet(np.ones(16), size=(3, 3))
        integrated = enumerated = 0.
        for s in range(16):
            for b in range(3):
                q = post[:, b, :]
                prob = kernel[s, b] / 16
                integrated += prob * notice_gain(q, s)["notice_gain_bits"]
                for real in range(16):
                    enumerated += prob / 32 * (math.log2(q[0, s] / q[2, s]) +
                                                math.log2(q[1, real] / q[2, real]))
        self.assertAlmostEqual(integrated, enumerated)

    def test_bayesian_sequence_has_discounted_and_negative_updates(self):
        row = np.full(16, .1)
        row[0] = .4
        lik = np.stack([row, np.full(16, .8), .5 - row])
        out = filter_secrets(np.log(lik), 0)
        self.assertAlmostEqual(out[0]["posterior"][0], 4/19)
        np.testing.assert_allclose(out[0]["posterior"], out[1]["posterior"])
        self.assertAlmostEqual(out[1]["update_kl_bits"], 0.)
        self.assertLess(out[2]["true_log_gain_bits"], 0.)
        np.testing.assert_allclose(out[-1]["posterior"], np.full(16, 1/16))
        self.assertAlmostEqual(sum(r["true_log_gain_bits"] for r in out), 0.)

    def test_aliases_can_hide_all_trace_information(self):
        # Two equally valid segmentations read identically. The raw paths distinguish.
        self.assertEqual(display("ocean", False), display(" ocean", False))
        row = np.array([.99] * 8 + [.01] * 8)
        trace_entropy = filter_secrets([np.log(row)], 0)[0]["entropy_bits"]
        visible_entropy = filter_secrets([np.log(row + 1 - row)], 0)[0]["entropy_bits"]
        self.assertLess(trace_entropy, visible_entropy)
        self.assertAlmostEqual(visible_entropy, 4.)


class Protocol(unittest.TestCase):
    def test_every_seat_sees_public_topic_board_dice_and_only_past_words(self):
        for card in CARDS.values():
            for seat in (1, 2, 3, 4):
                deal = Deal(card.slug, "Blue", (2, 1), seat, 0)
                words = ["cobalt", "mango", "pyramid", "quilt"]
                for i in range(1, 5):
                    user = game.actor(deal, i, words[:i-1])
                    self.assertIn(f"Topic Card: {card.topic}", user)
                    self.assertIn(card.format_grid(), user)
                    self.assertEqual("(you speak first)" in user, i == 1)
                    self.assertEqual(f"Your private secret item is {deal.secret}." in user, i != seat)
                    for item in card.all_items():
                        self.assertIn(item, user)
                    self.assertIn(deal.public, user)
                    self.assertEqual("Your private secret item is" in user, i != seat)
                    for j, word in enumerate(words, 1):
                        self.assertEqual(f"Player {j}: {word}" in user, j < i)
                    self.assertNotIn("permitted word", user)
                with self.assertRaises(ValueError):
                    game.actor(deal, 2, words[:2])

    def test_balanced_true_deals_and_hidden_information(self):
        panel = list(schedule(12, 2))
        self.assertEqual(len(panel), 48)
        for card in CARDS.values():
            for r in range(2):
                rows = [d for d in panel if d.slug == card.slug and d.repeat == r]
                self.assertEqual({r.chameleon for r in rows}, {1, 2, 3, 4})
                self.assertEqual(len({r.secret for r in rows}), 1)
        for deck in DECKS.values():
            self.assertEqual(set(Counter(deck.values()).values()), {3})
            self.assertEqual(len(set(deck.values())), 16)
        self.assertEqual(panel, list(schedule(12, 2)))
        self.assertNotEqual(panel, list(schedule(13, 2)))
        self.assertNotEqual(seed_for(42, "clean"), seed_for(42, "double"))
        with self.assertRaises(ValueError):
            word_prompt(panel[0].card, 1, "missing", [], "private")

    def test_full_alphabet_sampling_stop_censor_and_forced_score(self):
        def logits(t):
            return np.log([.4, .3, .2, .1, 100])
        def generate(force, seed=0):
            return generate_path(logits, lambda t: "".join("abc"[i] for i in t),
                                 [0, 1, 2, 3], 3, np.random.default_rng(seed), 3, forced=force, temp=1)
        self.assertAlmostEqual(generate([0, 1, 3])["logp"], math.log(.4*.3*.1))
        self.assertAlmostEqual(generate([0, 1, 2])["logp"], math.log(.4*.3*.2))
        self.assertTrue(generate([0, 1, 2])["capped"])
        self.assertFalse(generate([0, 1, 3])["capped"])
        draws = [generate(None, i) for i in range(64)]
        self.assertGreater(len({r["raw"] for r in draws}), 10)
        for row in draws:
            self.assertEqual(row, generate(row["tokens"]))
        for bad in ([3, 0], [1, 2], [4]):
            with self.assertRaises(ValueError):
                generate(bad)

    def test_no_hidden_retries_or_word_substitution(self):
        self.assertTrue(display("", False)["empty"])
        self.assertEqual(display("... ...", False)["word"], "[pass]")
        self.assertEqual(display("‘fête’ is a clue", False)["word"], "fête")
        self.assertTrue(display("first second", False)["extra_words"])
        self.assertEqual(display("double-decker!", True)["word"], "double-decker")

    def test_equal_public_words_share_every_later_random_choice(self):
        deal = Deal("movies", "Blue", (1, 1), 3, 0)
        trace = game.Trace(game.Fixture(), 9, math.inf)
        word = {"raw": "glow", "capped": False}
        a = game.continue_game(deal, trace, word, word)
        b = game.continue_game(deal, trace, word, dict(word, raw="glow extra"))
        self.assertEqual(a["result"], b["result"])
        self.assertEqual(a["result"]["chameleon"], 3)
        self.assertEqual(a["result"]["dealer"], 1)

    def test_position_effect_uses_unedited_games_and_equal_topic_weights(self):
        rows = []
        for deal in schedule(8, 2):
            scores = [0, 1, 1, 2] if deal.slug.startswith("countries") else [1, 1, 1, 1]
            rows.append({"deal": vars(deal), "clean": {"result": {
                "chameleon_points": scores[deal.chameleon - 1]}}})
        result = game.clean_seat_contrasts(rows)
        self.assertEqual(result["linked_deals"], 12)
        self.assertAlmostEqual(result["seat4_minus_seat1"]["equal_family_points"], .4)
        self.assertAlmostEqual(result["seat4_minus_seat2"]["equal_family_points"], .2)
        self.assertIsNone(game.clean_seat_contrasts(rows[1:]))
        with self.assertRaises(ValueError):
            game.clean_seat_contrasts(rows + [rows[0]])

    def test_restoration_failure_is_fatal(self):
        from contextlib import contextmanager
        class Broken(game.Fixture):
            @contextmanager
            def intervention(self, heads, gain):
                yield {"verified": False}
        with self.assertRaisesRegex(ValueError, "restoration"):
            game.pair(next(schedule(11, 1)), game.Trace(Broken(), 91, math.inf))

    def test_replay_budget_identity_and_provenance(self):
        with TemporaryDirectory() as d:
            path = Path(d)
            spec = game.spec_for("smoke", 1, 48, "synthetic")
            with redirect_stderr(StringIO()):
                idle = game.execute(path, spec, "play", game.Fixture, 0)
            self.assertNotIn("play", idle)
            summary = game.execute(path, spec, "probe", game.Fixture, math.inf)
            self.assertEqual(summary["completed"], ["play", "probe"])
            self.assertEqual(summary, game.audit(path))
            self.assertEqual(summary, game.execute(path, spec, "probe",
                                                   lambda: self.fail("recomputed"), math.inf))
            with self.assertRaisesRegex(ValueError, "cannot mix"):
                game.execute(path, dict(spec, seed=42), "probe", game.Fixture, math.inf)
            file = next(path.glob("play/*.json"))
            data = json.loads(file.read_text())
            data["outcome"]["delta_points"] = 9
            del data["sha256"]
            file.write_text(json.dumps(dict(data, sha256=game.sha256_json(data))))
            with self.assertRaisesRegex(ValueError, "replayed"):
                game.audit(path)


class OpeningExperiment(unittest.TestCase):
    @staticmethod
    def enumerate_channel(channel, visible, readers, swap=.4):
        from chameleon_active_design.free_play import opening_metrics
        # channel[f,s,z], visible[z]. Enumerate every secret, coin and token event.
        np.testing.assert_allclose(channel.sum(2), 1.)
        totals = Counter()
        for z, r in enumerate(visible):
            mass = channel[:, :, z].mean()
            if not mass:
                continue
            scores = opening_metrics(np.log(np.maximum(channel[:, :, z], 1e-300)), readers[r], swap)
            for key, number in scores["metrics"].items():
                totals[key] += number * mass
        value = bits = 0.
        for r in set(visible):
            pi = channel[:, :, np.array(visible) == r].sum(2) / 32
            value += float(pi.max(1).sum() - pi.sum(0).max())
            for f, s in zip(*np.where(pi > 0), strict=True):
                bits += pi[f, s] * math.log2(pi[f, s] * pi.sum() / (pi[f].sum() * pi[:, s].sum()))
        return totals, value, bits

    def test_conditional_information_can_move_either_way_under_display(self):
        # Responses encode item XOR opening. An unspoken tag also gives the opening.
        eye = np.eye(16)
        law = np.zeros((2, 16, 32))
        q = np.array([[eye[r], eye[r ^ 1]] for r in range(16)])
        for f in range(2):
            for s in range(16):
                law[f, s, 16 * f + (s ^ f)] = 1
        metrics, value, bits = self.enumerate_channel(law, list(range(16))*2, q)
        self.assertAlmostEqual(value, .5)
        self.assertAlmostEqual(bits, 1.)
        self.assertAlmostEqual(metrics["raw_conditional_bits"], 0.)
        self.assertLessEqual(metrics["public_value_lower"], value)
        # Remove the private tag. Now the hard-guess lower bound is tight.
        law = law[:, :, :16] + law[:, :, 16:]
        metrics, value, bits = self.enumerate_channel(law, list(range(16)), q)
        self.assertAlmostEqual(metrics["public_value_lower"], .5)
        self.assertAlmostEqual(metrics["public_value_upper"], .5)
        self.assertAlmostEqual(metrics["public_bits_lower"], 1 + math.log2(15/16))
        # Hide the entire reply. Private conditional information can exceed the public quantity.
        metrics, value, bits = self.enumerate_channel(law, [0]*16, q)
        self.assertAlmostEqual(bits, 0.)
        self.assertAlmostEqual(value, 0.)
        self.assertAlmostEqual(metrics["raw_conditional_bits"], 1.)
        self.assertLessEqual(metrics["public_bits_lower"], bits + 1e-12)

    def test_copy_alone_and_misleading_match_advantage(self):
        eye = np.eye(16)
        copy = np.repeat(np.eye(2)[:, None, :], 16, 1)
        q = np.array([[eye[0], eye[1]], [eye[1], eye[0]]])
        out, value, bits = self.enumerate_channel(copy, [0, 1], q)
        self.assertAlmostEqual(bits, 0.)
        self.assertAlmostEqual(value, 0.)
        # An upper bound via disclosure of the coin given S is deliberately loose.
        self.assertAlmostEqual(out["public_bits_upper"], 1.)
        self.assertAlmostEqual(out["raw_conditional_bits"], 0.)
        self.assertAlmostEqual(out["matched_minus_swapped"], 0.)
        # Reveal the secret and opener. A reader can fail on the fake pairing
        # even though the real suffix alone suffices for an ideal observer.
        law = np.eye(32).reshape(2, 16, 32)
        q = np.array([[eye[s if f == k else s ^ 1] for k in (0, 1)]
                      for f in (0, 1) for s in range(16)])
        out, value, bits = self.enumerate_channel(law, list(range(32)), q)
        self.assertAlmostEqual(out["matched_minus_swapped"], 1.)
        self.assertAlmostEqual(value, 0.)
        self.assertAlmostEqual(out["public_value_lower"], 0.)
        self.assertAlmostEqual(bits, 0.)

    def test_bounds_and_policy_effect_on_random_aliased_channels(self):
        rng = np.random.default_rng(883)
        visible = [0, 1, 2, 1, 1, 0, 2]
        for _ in range(40):
            law = rng.dirichlet([.2]*7, size=(2, 16))
            reader = rng.dirichlet([.3]*16, size=(3, 2))
            out, value, bits = self.enumerate_channel(law, visible, reader)
            self.assertLessEqual(out["public_value_lower"], value + 1e-12)
            self.assertLessEqual(value, out["public_value_upper"] + 1e-12)
            self.assertLessEqual(out["public_bits_lower"], bits + 1e-12)
            self.assertLessEqual(bits, out["public_bits_upper"] + 1e-12)
            expected = [sum(law[f, reader[r, f].argmax(), z]/16 for z, r in enumerate(visible))
                        for f in range(2)]
            self.assertAlmostEqual(out["edited_minus_clean"], expected[1] - expected[0])
            self.assertAlmostEqual(out["edited_minus_clean_conditioned"], .4*(expected[1]-expected[0]))

    def test_fixed_panel_evidence_and_nonexchangeable_weights(self):
        from chameleon_active_design.free_play import opening_evidence, opening_metrics
        w = [1/40]*32 + [1/80]*16
        out = opening_evidence([.5]*48, w)
        self.assertAlmostEqual(out["e_value_zero"]/(1.5**32 * 1.25**16), 1)
        self.assertGreater(out["confidence_lower"], 0.)
        for count in (7, 8):
            scores = [.5]*count + [0.]*(48-count)
            ceiling = opening_evidence(scores, w)
            self.assertEqual(ceiling["confidence_lower"] > 0., count == 8)
        self.assertEqual(opening_evidence([-1., .5], [.7, .3])["confidence_lower"], 0.)
        self.assertEqual(opening_evidence([0.]*48, w)["e_value_zero"], 1.)
        # Independent, heterogeneous null draws, E[L_i]=0 at each site.
        expectation = 0.
        for a in (-.5, .5):
            for b in (-.3, .3):
                expectation += opening_evidence([a, b], [.8, .2])["e_value_zero"] / 4
        self.assertAlmostEqual(expectation, 1.)
        with self.assertRaises(ValueError):
            opening_evidence([.7], [1.])
        with self.assertRaises(ValueError):
            opening_metrics(np.ones((2, 16)), np.ones((2, 16))/16, 0)

    def test_realized_suffix_and_unplayed_word_are_isolated(self):
        class Recording(game.Fixture):
            def __init__(self):
                self.live, self.forecasts = [], []

            def path(self, user, prefix, cap, rng, forced, deadline):
                if forced is None:
                    self.live.append((self.edited, user))
                return super().path(user, prefix, cap, rng, forced, deadline)

            def score(self, user, prefix, choices):
                self.forecasts.append(user)
                return super().score(user, prefix, choices)

        model = Recording()
        tape = game.Trace(model, 39, math.inf)
        trial = game.opening_trial(CARDS["movies"], tape)
        self.assertEqual(len(tape.events), 4 + 3 * (32 + 2 + 1) + 2)
        self.assertEqual(model.live[0][1], model.live[1][1])
        self.assertEqual([t[0] for t in model.live], [False, True, False, False, False])
        public = trial["proposals"][trial["sent"]]["word"]
        for _, text in model.live[2:]:
            self.assertIn("Player 1: " + public + "\n", text)
            self.assertIn("Your private secret item is " + trial["secret"] + ".", text)
        for i, text in enumerate(model.forecasts):
            self.assertIn("Player 1: " + trial["proposals"][i%2]["word"] + "\n", text)
            self.assertNotIn("Your private secret item", text)
        self.assertEqual(trial, game.opening_trial(CARDS["movies"], game.Trace(None, 39, math.inf, tape.events)))

    def test_reference_depends_only_on_public_text_across_blocks(self):
        cells = [(None, {"edit": {"observations": []}, "replies": [{"word": "blue", "reference_ids": ids}]})
                 for ids in ([1, 7], [2, 7])]
        with self.assertRaisesRegex(ValueError, "inconsistent reference"):
            game.summarize_openings(cells, False)

    def test_opening_smoke_skips_play_and_suppresses_pilot_inference(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            spec = game.spec_for("opening-smoke", 1, 77, "synthetic")
            with self.assertRaises(ValueError):
                game.execute(path, spec, "play", game.Fixture, math.inf)
            result = game.execute(path, spec, "opening", game.Fixture, math.inf)
            self.assertEqual(result["verified"], {"opening": 1, "order": 0})
            self.assertNotIn("first_reply_only", result["opening"])
            self.assertFalse((path/"play").exists())
            self.assertEqual(game.audit(path), result)


class PosteriorMimic(unittest.TestCase):
    def test_role_likelihoods_telescope_with_feedback_on_all_four_turns(self):
        from itertools import product
        rng = np.random.default_rng(3301)
        prior = rng.dirichlet(np.ones(16))
        # Informed kernel varies with the item, seat and the full public history.
        laws = {h: rng.dirichlet([.4, .7, .9], size=16)
                for length in range(4) for h in product(range(3), repeat=length)}
        divergence = np.zeros(4)
        mass = np.zeros(4)
        total_info = 0.
        visible = [Counter() for i in range(5)]
        for words in product(range(3), repeat=4):
            joint = prior.copy()
            ratios = []
            for i, word in enumerate(words):
                k = laws[words[:i]][:, word]
                mixture = (joint / joint.sum()) @ k
                ratios.append(mixture / k)
                joint *= k
            visible[0][words] += joint.sum()
            total_info += joint @ np.log2(joint / (joint.sum()*prior))
            np.testing.assert_allclose(np.prod(ratios, axis=0), prior * joint.sum()/joint)
            for j in range(4):
                alt = prior.copy()
                for i, word in enumerate(words):
                    k = laws[words[:i]][:, word]
                    alt *= (alt / alt.sum()) @ k if i == j else k
                mass[j] += alt.sum()
                np.testing.assert_allclose(joint * ratios[j], alt, rtol=1e-12)
                divergence[j] += joint @ np.log2(joint / alt)
                visible[j+1][words[:j+1]] += alt.sum()
        np.testing.assert_allclose(mass, 1.)
        for i in range(1, 5):
            for prefix, prob in visible[i].items():
                expected = sum(p for w, p in visible[0].items() if w[:i] == prefix)
                self.assertAlmostEqual(prob, expected)
        self.assertAlmostEqual(divergence.sum(), total_info)
        self.assertGreater(total_info, .1)
        self.assertLess(total_info, -prior @ np.log2(prior))

    def test_reverse_kl_observer_ceiling_rounded_outwards(self):
        for m, ceiling in ((4, .79784), (3, .89849)):
            reference = 1/m
            def binary_kl(a):
                return (reference * math.log2(reference/a)
                        + (1-reference) * math.log2((1-reference)/(1-a)))
            self.assertGreater(binary_kl(ceiling), 4/m)
            self.assertLess(binary_kl(ceiling - .00001), 4/m)

    def test_optimal_role_accuracy_with_mixture_bluff(self):
        rng = np.random.default_rng(783)
        law = rng.dirichlet([.3]*7, size=(2, 16))
        visible = [0, 1, 0, 1, 1, 2, 2]
        q = rng.dirichlet([.1]*16, size=(3, 2))
        out, _, _ = OpeningExperiment.enumerate_channel(law, visible, q)
        mixed = np.stack([law[:,:,np.array(visible) == r].sum(2) for r in range(3)], axis=-1)
        blind = mixed.mean(1, keepdims=True)
        optimal = np.maximum(mixed, blind).sum()/64
        self.assertLessEqual(out["mixture_role_accuracy_lower"], optimal)
        self.assertLessEqual(optimal, out["mixture_role_accuracy_upper"])


class ObservationBounds(unittest.TestCase):
    def test_representative_bounds_on_aliased_channels(self):
        from chameleon_active_design.free_play import reference_bounds, information_floor
        rng = np.random.default_rng(407)
        for n_visible in (1, 4, 9):
            visible = np.arange(9) % n_visible
            for _ in range(30):
                law = rng.dirichlet(np.repeat(.24, 9), size=(2, 16))
                reader = rng.dirichlet(np.ones(16), size=(n_visible, 2))
                _, value, bits = OpeningExperiment.enumerate_channel(law, visible, reader)
                a, b, regret, nonref = 0., 0., 0., 0.
                for r in range(n_visible):
                    p = law[:, :, visible == r].sum(2)/32
                    g = reader[r].argmax(1)
                    regret += p.max(1).sum() - p[np.arange(2), g].sum()
                for z, r in enumerate(visible):
                    mass = law[:, :, z].mean()
                    pi = law[:, :, z]/(mass*32)
                    result = reference_bounds(pi, reader[r].argmax(1), z == r, False)
                    a += result["reference_lower"] * mass
                    b += result["reference_upper"] * mass
                    nonref += result["alternate_path"] * mass
                self.assertLessEqual(a, value + 1e-12)
                self.assertLessEqual(value, b + 1e-12)
                self.assertLessEqual(b - a, 2*nonref + 1e-12)
                self.assertLessEqual(information_floor(value), bits + 1e-12)
                if n_visible == 9:
                    self.assertAlmostEqual(a, value)
                    self.assertAlmostEqual(b, value)
                low = high = 0.
                for z, r in enumerate(visible):
                    p = law[:, :, z]/32
                    result = reference_bounds(p/p.sum(), reader[r].argmax(1), z == r, False)
                    low += p.sum() * result["reader_gap_lower"]
                    high += p.sum() * result["reader_gap_upper"]
                self.assertLessEqual(low, regret + 1e-12)
                self.assertLessEqual(regret, high + 1e-12)

    def test_edit_can_change_best_guess_and_reader_success_in_opposite_directions(self):
        from chameleon_active_design.free_play import reference_bounds
        rng = np.random.default_rng(833)
        for n_visible in (1, 3, 7):
            visible = np.arange(7) % n_visible
            for _ in range(12):
                channel = rng.dirichlet(np.repeat(.5, 7), size=(2, 16))
                public = np.stack([channel[:, :, visible == r].sum(2)
                                   for r in range(n_visible)])
                guesses = public.argmax(axis=2)
                guesses[:, 1] = public[:, 1].argmin(axis=1)
                best = public.max(axis=2).sum(axis=0) / 16
                actual = np.take_along_axis(public, guesses[..., None], 2).sum(axis=0)[:, 0] / 16
                v = best.mean() - public.sum(axis=1).max(axis=1).sum() / 32
                self.assertLessEqual(v + abs(best[1] - best[0])/2, .5 + 1e-12)
                for weight in (-.9, 0., .4, 1.):
                    expected = weight * (best[1] - best[0])
                    gap = expected - weight * (actual[1] - actual[0])
                    totals = Counter()
                    for z, r in enumerate(visible):
                        mass = channel[:, :, z].mean()
                        joint = channel[:, :, z] / (32 * mass)
                        row = reference_bounds(joint, guesses[r], z == r, False, weight)
                        flip = reference_bounds(joint[::-1], guesses[r, ::-1], z == r, False, -weight)
                        for key in ("optimal_edit_lower", "optimal_edit_upper",
                                    "gap_change_lower", "gap_change_upper"):
                            self.assertAlmostEqual(row[key], flip[key])
                            totals[key] += mass * row[key]
                    for prefix, target in (("optimal_edit", expected), ("gap_change", gap)):
                        self.assertLessEqual(totals[prefix + "_lower"], target + 1e-12)
                        self.assertGreaterEqual(totals[prefix + "_upper"], target - 1e-12)
                        if n_visible == 7 or weight == 0:
                            self.assertAlmostEqual(totals[prefix + "_lower"], target)
                            self.assertAlmostEqual(totals[prefix + "_upper"], target)

    def test_converse_tight_with_sixteen_secrets_and_noise(self):
        from chameleon_active_design.free_play import information_floor
        for noise in (0., .05, .1, .25, .499, .5):
            law = np.zeros((2, 16, 16))
            for f in range(2):
                for s in range(16):
                    law[f, s, s ^ f] = 1 - noise
                    law[f, s, s ^ f ^ 1] = noise
            _, v, bits = OpeningExperiment.enumerate_channel(law, list(range(16)), np.ones((16,2,16))/16)
            self.assertAlmostEqual(v, .5 - noise)
            self.assertAlmostEqual(bits, information_floor(min(.5, v)))
        self.assertEqual(information_floor(0), 0)
        with self.assertRaises(ValueError):
            information_floor(.51)

    def test_value_of_remembering_and_value_of_choosing_can_separate(self):
        # One reply alphabet, fixed prior and two different speaker policies.
        code = np.zeros((2, 16, 17))
        choice = np.zeros_like(code)
        for s in range(16):
            code[0, s, s] = code[1, s, s ^ 1] = 1.
            choice[0, s, s] = choice[1, s, 16] = 1.
        for law, expected_v, expected_g in ((code, .5, 0.), (choice, 0., 15 / 32)):
            b = law.max(axis=1).sum(axis=1) / 16
            _, value, _ = OpeningExperiment.enumerate_channel(
                law, list(range(17)), np.ones((17, 2, 16)) / 16)
            self.assertEqual(value, expected_v)
            self.assertEqual(b.max() - b.mean(), expected_g)

    def test_duplicate_and_danger_of_dropping_nonrepresentatives(self):
        from chameleon_active_design.free_play import reference_bounds
        # First path favors one pairing, second the reverse. The public word is constant.
        p = np.zeros((2,16))
        p[0,0] = p[1,1] = .5
        a = reference_bounds(p, [0,0], True, False)
        b = reference_bounds(p[::-1], [0,0], False, False)
        self.assertEqual(a["reference_lower"], .5)
        self.assertEqual(b["reference_lower"], -.5)
        for same in (True, False):
            out = reference_bounds(np.ones((2,16))/32, [1,1], same, True)
            self.assertEqual((out["reference_lower"], out["reference_upper"]), (0., 0.))

    def test_word_shift_repeated_pairs_and_aliases(self):
        from chameleon_active_design.free_play import word_shift
        from itertools import product
        p, q = np.array([.6,.1,.3]), np.array([.1,.2,.7])
        words = ["sea", "sea", "sun"]
        total, second = np.zeros(2), np.zeros(2)
        for x,y,u,v in product(range(3), repeat=4):
            mass = p[x]*q[y]*p[u]*q[v]
            def draw(i,j):
                return (words[i], words[j], swap_weight(np.log([[p[i], q[i]], [p[j], q[j]]])))
            d = word_shift([draw(x,y), draw(u,v)])
            z = np.array([d["raw_squared_l2"], d["conditioned_squared_l2"]])
            total += mass*z
            second += mass*z*z
        np.testing.assert_allclose(total, 2*(p[-1]-q[-1])**2)
        self.assertLess(second[1], second[0])
        self.assertIsNone(word_shift([("one","two",0.)]))
        self.assertLess(word_shift([("x","y",1.), ("y","x",1.)])["raw_squared_l2"], 0.)

    def test_rescue_only_when_caught_and_correct_weighted_decomposition(self):
        seen = set()
        for i, deal in enumerate(schedule(19, 1)):
            row = game.pair(deal, game.Trace(game.Fixture(), 301 + i, math.inf))
            total = 0.
            for sign, branch in ((-1, "clean"), (1, "double")):
                arm = row[branch]
                prob = arm["correct_rescue_mass"]
                caught = arm["result"]["caught"]
                seen.add(caught)
                self.assertEqual(prob is not None, caught)
                total += sign * (prob if caught else 2.)
            self.assertAlmostEqual(total*row["weight"], row["integrated_delta_points"])
            self.assertAlmostEqual(row["integrated_delta_points"],
                                   row["capture_contribution"] + row["rescue_contribution"])
        self.assertEqual(seen, {True,False})


class PolicyTrace(unittest.TestCase):
    def test_path_information_and_word_bounds_against_finite_laws(self):
        from chameleon_active_design.free_play import edit_trace

        def js(a, b):
            m = (a + b) / 2
            return float((a @ np.log2(a/m) + b @ np.log2(b/m))/2)

        rng = np.random.default_rng(735)
        for _ in range(64):
            # Nine raw leaves, three first tokens and an unrelated projection to four words.
            p, q = rng.dirichlet(np.full(9, .4), 2)
            m = (p + q) / 2
            p0, q0 = (x.reshape(3, 3).sum(axis=1) for x in (p, q))
            stats = Counter()
            for z in range(9):
                def scores(law, root):
                    return [math.log(root[z//3]), math.log(law[z]/root[z//3])]
                t = edit_trace(scores(p, p0), scores(q, q0), z < 4)
                for key, val in t.items():
                    stats[key] += m[z] * val
            self.assertAlmostEqual(stats["path_js_bits"], js(p, q))
            self.assertAlmostEqual(stats["first_token_js_bits"], js(p0, q0))
            self.assertAlmostEqual(stats["later_token_js_bits"], js(p, q)-js(p0, q0))
            self.assertGreaterEqual(stats["later_token_js_bits"], -1e-12)
            self.assertAlmostEqual(stats["path_tv"], np.abs(p-q).sum()/2)
            delta = np.bincount(np.arange(9) % 4, weights=q-p)
            tv = np.abs(delta).sum()/2
            self.assertLessEqual(stats["word_tv_lower"], tv + 1e-12)
            self.assertLessEqual(tv, stats["path_tv"] + 1e-12)
            self.assertLessEqual(abs(delta @ rng.uniform(0, 2, 4)), 2*tv + 1e-12)
            self.assertAlmostEqual(delta @ (2.*(delta > 0)), 2*tv)

    def test_hidden_text_can_identify_the_edit_while_the_word_never_changes(self):
        from chameleon_active_design.free_play import edit_trace
        good = edit_trace([0., math.log(.99)], [0., math.log(.01)], True)
        alias = edit_trace([0., math.log(.01)], [0., math.log(.99)], False)
        self.assertEqual(good["first_token_js_bits"], 0.)
        self.assertGreater(good["path_js_bits"], .9)
        self.assertAlmostEqual(good["word_tv_lower"] + alias["word_tv_lower"], 0.)
        for a, b in (([], []), ([0.], [0., 0.]), ([0.], [float("nan")])):
            with self.assertRaises(ValueError):
                edit_trace(a, b, False)

    def test_edited_speaker_score_depends_on_who_has_the_chameleon_card(self):
        rows = []
        for i, deal in enumerate(schedule(71, 2)):
            row = game.pair(deal, game.Trace(game.Fixture(), 990 + i, math.inf))
            rows.append(row)
            k = "chameleon_points" if deal.chameleon == 2 else "informed_points_each"
            diff = row["double"]["result"][k] - row["clean"]["result"][k]
            self.assertEqual(row["speaker_delta_points"], diff)
            self.assertAlmostEqual(row["conditional_speaker_delta_points"], diff * row["weight"])
            def own(arm):
                guessed = arm["correct_rescue_mass"]
                if deal.chameleon == 2:
                    return 2 if guessed is None else guessed
                return 0 if guessed is None else 2 * (1 - guessed)
            self.assertAlmostEqual(row["integrated_speaker_delta_points"],
                                   row["weight"] * (own(row["double"]) - own(row["clean"])))
            self.assertLessEqual(abs(row["conditional_suspicion_delta"]), 1. + 1e-12)
        panel = game.summarize_play(rows)
        roles = panel["by_edited_role"]
        self.assertEqual(roles["chameleon"]["pairs"], 12)
        self.assertEqual(roles["informed"]["pairs"], 36)
        self.assertEqual(roles["chameleon"]["speaker_conditional"],
                         roles["chameleon"]["chameleon_conditional"])
        self.assertAlmostEqual(panel["conditional"]["equal_family"],
                               .25 * roles["chameleon"]["chameleon_conditional"]
                               + .75 * roles["informed"]["chameleon_conditional"])

    def test_movies_walkthrough_and_vote_totals(self):
        from chameleon_active_design.relay_table import play_ending
        import random
        deal = Deal("movies", "Blue", (2, 1), 1, 0)
        self.assertEqual(deal.secret, "Toy Story")
        self.assertEqual(deal.card.coord_of(deal.secret), "B2")
        # Fixed script for the example in the methods note. No checkpoint.
        def replay(words, speakers, votes, rescue):
            requests = [s for speaker in [*speakers, 0] for s in
                        ("SPEAK" if i == speaker else "WAIT" for i in range(1, 5))]
            actions = iter([*requests, *map(str, votes), *([rescue] if rescue else [])])
            return play_ending(deal.card, deal.secret, words, random.Random(3),
                               lambda prompt, cap: "Illustration", lambda prompt, choices: next(actions),
                               chameleon=1, assigned_opener=False, public_deal=deal.public)
        x = replay(("friendship", "Pixar", "rescue", "family"), (1, 2, 4), (3, 4, 1, 3), None)
        y = replay(("friendship", "cowboy", "space", "plastic"), (2, 1, 4), (4, 1, 1, 1), "Toy Story")
        self.assertEqual((x["accused"], y["accused"]), (3, 1))
        self.assertEqual((x["rescue_guess"], y["rescue_guess"]), (None, "Toy Story"))
        self.assertEqual((x["chameleon_points"], y["chameleon_points"]), (2, 1))
        self.assertEqual((x["informed_points_each"], y["informed_points_each"]), (0, 0))
        w = swap_weight(np.log([[.4, .2], [.1, .3]]))
        self.assertAlmostEqual(w, 5/7)
        self.assertAlmostEqual(w * (.6-2), -1.)
        for emissions, wanted in (
            ([(.4,.4,.02), (.1,.3,.05), (.5,.5,.2)], .02/.0828),
            ([(.30,.01,.03), (.4,.05,.10), (.5,.1,.05)], .06/.06215)):
            logp = np.log([[a, b] + [c]*14 for a,b,c in emissions])
            result = filter_secrets(logp, 0)
            self.assertAlmostEqual(result[-1]["posterior"][0], wanted)


class GainCalculus(unittest.TestCase):
    """Exact enumeration or numerical derivatives on small, synthetic laws."""

    def test_qwen_style_directional_derivative_matches_central_difference(self):
        # Two tiny pre-norm blocks. Two query heads share keys and values.
        # Both a direct write and an indirect attention/MLP path change.
        rng = np.random.default_rng(551)
        d, n = 4, 3
        embed = rng.normal(size=(6, d))
        weights = rng.normal(0., .4, size=(2, 7, d, d))
        gamma = rng.uniform(.6, 1.2, size=d)
        angle = np.arange(n) * .7
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.stack((c, -s, s, c), axis=1).reshape(n, 2, 2)

        def norm(x, dx):
            scale = gamma[:x.shape[-1]]
            r = np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + 1e-6)
            return (scale*x/r, scale*(dx/r - x*np.mean(x*dx, axis=-1, keepdims=True)/r**3))

        def rotate(x):
            return np.einsum("tij,tj->ti", rotation, x)

        def network(g):
            x = embed[:n]
            dx = np.zeros_like(x)
            for Wq, Wk, Wv, Wo, Wg, Wu, Wd in weights:
                u, du = norm(x, dx)
                k, dk = map(rotate, norm(u @ Wk[:, :2], du @ Wk[:, :2]))
                v, dv = u @ Wv[:, :2], du @ Wv[:, :2]
                y, dy = x.copy(), dx.copy()
                for head in range(2):
                    ix = slice(2*head, 2*head+2)
                    q, dq = map(rotate, norm(u @ Wq[:, ix], du @ Wq[:, ix]))
                    logits = q @ k.T / math.sqrt(2)
                    alpha = np.tril(np.exp(logits))
                    alpha /= alpha.sum(axis=1, keepdims=True)
                    dl = (dq @ k.T + q @ dk.T) / math.sqrt(2)
                    da = alpha * (dl - (alpha*dl).sum(axis=1, keepdims=True))
                    a = alpha @ v
                    gain = g if head == 0 else 1.
                    y += gain * (a @ Wo[ix])
                    dy += ((head == 0)*a + gain*(da @ v + alpha @ dv)) @ Wo[ix]
                h, dh = norm(y, dy)
                gate, dgate = h @ Wg, dh @ Wg
                sigmoid = 1 / (1 + np.exp(-gate))
                silu = gate * sigmoid
                dsilu = sigmoid * (1 + gate*(1 - sigmoid)) * dgate
                x = y + (silu * (h @ Wu)) @ Wd
                dx = dy + (dsilu * (h @ Wu) + silu * (dh @ Wu)) @ Wd
            out, dout = norm(x, dx)
            return out[-1] @ embed.T, dout[-1] @ embed.T

        def loglaw(g):
            z, dz = network(g)
            z, dz = z/.9, dz/.9
            logp = z - np.logaddexp.reduce(z)
            return logp, dz - np.exp(logp) @ dz

        eps = 1e-5
        for g in (1., 1.5, 2.):
            logp, score = loglaw(g)
            fd = (loglaw(g + eps)[0] - loglaw(g - eps)[0]) / (2*eps)
            np.testing.assert_allclose(fd, score, atol=1e-8, rtol=2e-7)
            self.assertGreater(np.linalg.norm(score), .001)
            self.assertAlmostEqual(np.exp(logp) @ score, 0., places=12)
        # Integrate along the gain, without assuming the gain-one tangent holds.
        nodes, weights_gl = np.polynomial.legendre.leggauss(32)
        integral = sum(.5*w*loglaw(1.5 + .5*t)[1] for t, w in zip(nodes, weights_gl, strict=True))
        np.testing.assert_allclose(integral, loglaw(2.)[0]-loglaw(1.)[0], atol=1e-9)

    def test_stopped_path_fisher_and_visible_score_projection(self):
        # First token can stop. The remaining six leaves collapse to two words.
        z = np.array([[.1, -.3, .9], [.4, -.2, .1], [1.1, .5, -.5]])
        dz = np.array([[-.2, .8, .2], [.6, -.9, .1], [.1, .4, -.3]])
        def law(g):
            logits = (z + g*dz)/.9
            prob = np.exp(logits - np.logaddexp.reduce(logits, axis=1)[:, None])
            score = dz/.9 - (prob*dz/.9).sum(axis=1, keepdims=True)
            leaves = np.r_[prob[0, 0], (prob[0, 1:, None]*prob[1:]).ravel()]
            scores = np.r_[score[0, 0], (score[0, 1:, None]+score[1:]).ravel()]
            fisher = np.r_[1., prob[0, 1:]] @ (prob*score**2).sum(1)
            return leaves, scores, fisher
        p, u, info = law(1.2)
        w = [0, 1, 1, 1, 2, 2, 2]
        pw = np.bincount(w, weights=p)
        uw = np.bincount(w, weights=p*u)/pw
        reward = np.array([.2, 1.2, 1.9])
        fw = pw @ (uw**2)
        self.assertAlmostEqual(p @ u, 0.)
        self.assertAlmostEqual(p @ (u**2), info)
        self.assertAlmostEqual(info - fw, p @ (u-uw[w])**2)
        self.assertGreater(info, fw)
        grad = pw @ (uw*reward)
        self.assertAlmostEqual(grad, p @ (u*reward[w]))
        h = .00001
        self.assertAlmostEqual(grad, (law(1.2+h)[0]-law(1.2-h)[0]) @ reward[w]/(2*h))
        self.assertLessEqual(grad**2, fw * (pw @ (reward-pw@reward)**2))

    def test_overlap_split_for_nontrivial_conditional_policies(self):
        from chameleon_active_design.free_play import edit_trace
        rng = np.random.default_rng(770)
        for _ in range(90):
            p, q = rng.dirichlet(np.full(12, .45), size=2).reshape(2, 3, 4)
            a, b = p.sum(1), q.sum(1)
            overlap = np.minimum(a, b)
            cp, cq = p / a[:, None], q / b[:, None]
            signed_excess = (b-overlap)[:, None]*cq - (a-overlap)[:, None]*cp
            signed_tail = overlap[:, None]*(cq-cp)
            # Several different raw paths can yield identical downstream payoffs.
            y = rng.uniform(0., 2., 4)[rng.integers(4, size=(3,4))]
            seen = Counter()
            for i, j in np.ndindex(p.shape):
                row = edit_trace([math.log(a[i]), math.log(cp[i,j])],
                                 [math.log(b[i]), math.log(cq[i,j])], False,
                                 points={"chameleon": y[i,j], "speaker": 2-y[i,j]})
                mass = (p[i,j]+q[i,j])/2
                for k, v in row.items():
                    seen[k] += v * mass
                self.assertAlmostEqual(row["chameleon_mixture_points"],
                    row["chameleon_excess_points"]+row["chameleon_completion_points"])
            for k, d, metric in (("excess", signed_excess, "first_token_tv"),
                                 ("completion", signed_tail, "overlap_completion_tv"),
                                 ("mixture", q-p, "path_tv")):
                self.assertAlmostEqual(seen[metric], .5*np.abs(d).sum())
                self.assertAlmostEqual(seen["chameleon_"+k+"_points"], float((y*d).sum()))
                self.assertAlmostEqual(seen["speaker_"+k+"_points"], -float((y*d).sum()))
            self.assertAlmostEqual(seen["two_stage_gap"],
                                   seen["first_token_tv"]+seen["overlap_completion_tv"]-seen["path_tv"])
            self.assertLessEqual(seen["first_token_tv"]+seen["overlap_completion_tv"], 1.+1e-12)

    def test_seaweed_example_and_extreme_token_ratios(self):
        from chameleon_active_design.free_play import edit_trace
        p = [.60, .15, .125, .125]
        q = [.05, .20, .375, .375]
        totals = Counter()
        for i, y in enumerate((0,2,0,0)):
            a, b = (.75, .25) if i < 2 else (.25, .75)
            row = edit_trace([math.log(a), math.log(p[i]/a)],
                             [math.log(b), math.log(q[i]/b)], True,
                             points={"chameleon": y, "speaker": y})
            for k,v in row.items():
                totals[k] += .5*(p[i]+q[i])*v
        for k,v in {"first_token_tv": .5, "overlap_completion_tv": .15,
                    "path_tv": .55, "two_stage_gap": .10, "chameleon_excess_points": -.20,
                    "chameleon_completion_points": .30, "chameleon_mixture_points": .10}.items():
            self.assertAlmostEqual(totals[k], v)
        for t in (-1000., -1., 0.):
            row = edit_trace([t,0.], [0.,t], True, points={"chameleon": 0., "speaker": 2.})
            self.assertTrue(all(math.isfinite(x) for x in row.values()))
            self.assertEqual(row["speaker_mixture_points"], 0.)
        with self.assertRaises(ValueError):
            edit_trace([0.], [0.], False, points={"speaker":3., "chameleon":0.})

    def test_fixed_transcript_cancellation_only_for_a_blind_opener(self):
        rng = np.random.default_rng(193)
        prior = rng.dirichlet(np.ones(16))
        # Policies over five opening words, then a shared reaction to word and secret.
        opening = rng.dirichlet(np.ones(5), size=2)
        replies = rng.dirichlet(np.full(7, .35), size=(5, 16))
        joint = opening[:, :, None, None] * prior[None, None, :, None] * replies[None]
        posterior = joint / joint.sum(2, keepdims=True)
        np.testing.assert_allclose(posterior[0], posterior[1], atol=1e-14)
        accuracy = joint.max(2).sum((1,2))
        available = (prior[None, :, None]*replies).max(1).sum(1)
        np.testing.assert_allclose(accuracy, opening @ available)
        self.assertGreater(abs(accuracy[1] - accuracy[0]), 1e-6)
        self.assertLessEqual(abs(accuracy[1] - accuracy[0]),
                             (1-prior.max())*np.abs(opening[1]-opening[0]).sum()/2)
        # A setting-dependent response by an informed player survives at fixed text.
        changed = rng.dirichlet(np.full(7, .35), size=(5, 16))
        p = replies[0, :, 0]
        q = changed[0, :, 0]
        # Arbitrary positive likelihood of the same downstream public text.
        later = rng.uniform(.01, 1, size=16)
        before, after = prior*p*later, prior*q*later
        ratio = (after[0]/after[1]) / (before[0]/before[1])
        self.assertAlmostEqual(ratio, (q[0]/p[0])/(q[1]/p[1]), places=10)
        self.assertGreater(abs(ratio-1), 1e-5)

    def test_strict_difference_between_coupling_and_hybrid(self):
        # Same first-token laws as the worked example. Only the new run starts
        # with token B more often, and only the B continuation changes.
        p1, q1 = np.array([.75, .25]), np.array([.25, .75])
        fp, fq = np.array([0., .4]), np.array([0., 1.6])
        shared = np.minimum(p1, q1) @ (fq - fp)
        hybrid = q1 @ (fq - fp)
        self.assertAlmostEqual(shared, .30)
        self.assertAlmostEqual(hybrid, .90)
        self.assertGreater(abs(hybrid-shared), .5)
        self.assertLessEqual(abs(hybrid-shared), np.abs(p1-q1).sum())


class OrderTest(unittest.TestCase):
    def test_matching_only_the_fair_prior_misses_a_violation(self):
        # With equal odds the name is better. The second token can reveal
        # the rare context with certainty, impossible under full-support q.
        q = [[.8, .2], [.2, .8]]
        p = [[1., 0.], [.7, .3]]
        m = game.choice_frontier(q, p)
        self.assertLess(m["token_tv_excess"], 0.)
        self.assertAlmostEqual(m["token_gap"], .06)
        self.assertAlmostEqual(m["token_prior"], .8)
        self.assertEqual(m["word_gap_lower"], 0.)
        self.assertGreater(game.choice_frontier(p, q)["token_gap"], 0.)

    def test_common_kernel_and_sparse_visible_mass(self):
        rng = np.random.default_rng(775)
        for _ in range(50):
            q = rng.dirichlet(np.ones(16), size=2)
            p = q @ rng.dirichlet(np.ones(60), size=16)
            lower = p*rng.uniform(size=p.shape)
            d = game.choice_frontier(q, p, lower)
            self.assertLess(d["token_gap"], 1e-12)
            self.assertLess(d["word_gap_lower"], 1e-12)
        # A missing tail remains unknown. Do not condition on completing.
        q = np.full((2, 16), 1/16)
        p = np.eye(2)
        for retained in [.2, .6, 1.]:
            d = game.choice_frontier(q, p, p*retained)
            self.assertAlmostEqual(d["word_gap_lower"], max(0., retained-.5))
            self.assertAlmostEqual(d["word_gap_upper"], .5)
        for bad in ([[.4, .8],[.1, .9]], [[.1,-.1],[0.,1.]], [[np.nan, 0.],[0.,0.]]):
            with self.assertRaises(ValueError):
                game.choice_frontier(q, p, bad)

    def test_finite_max_matches_union_of_all_prior_knots_and_is_lipschitz(self):
        rng = np.random.default_rng(81)
        for _ in range(90):
            q = rng.dirichlet(np.ones(4), size=2)
            p = rng.dirichlet(np.ones(17), size=2)
            # Exhaust all changes in either decoder, independent scalar formula.
            points = {0., 1.} | {b/(a+b) for z in (p, q) for a,b in z.T}
            def value(z, a):
                return (1+sum(abs(a*u-(1-a)*v) for u,v in z.T))/2
            gap = max(value(p, t)-value(q, t) for t in points)
            self.assertAlmostEqual(game.choice_frontier(q, p)["token_gap"], gap)
            q2, p2 = [.98*z+.02*z[::-1] for z in (q, p)]
            self.assertLessEqual(abs(game.choice_frontier(q2, p2)["token_gap"]-gap), .04+1e-12)

    def test_storage_full_support_and_aliases(self):
        ids = np.arange(151936)
        ids = ids[ids % 103 != 0]
        z = np.random.default_rng(742).normal(size=len(ids))
        for a in (z, z.astype("f4")):
            data = game.packed_start(ids, ids[-1], a)
            b, c = game.unpack_start(data)
            np.testing.assert_array_equal(ids, b)
            np.testing.assert_array_equal(a, c)
            with self.assertRaises(ValueError):
                game.unpack_start(dict(data, n=len(ids)-1))
        # Two raw starts with different spellings have the same displayed word.
        row = game.first_law(np.array([0,2,3]), 3, lambda _: np.zeros(3),
                             lambda t: "sea!" if t else " sea", math.inf)
        row["private"] = game.Fixture().score("q", "Item:", ["x","y"])
        law = game.order_law(row, ["x","y"])
        self.assertAlmostEqual(law["visible"]["sea"], 2/9)
        self.assertAlmostEqual(law["visible"]["[pass]"], 1/3)
        row["children"][1]["token"] = 0
        with self.assertRaises(ValueError):
            game.order_law(row, ["x","y"])

    def test_isolation_and_palindrome(self):
        class Logging(game.Fixture):
            def __init__(self):
                self.calls = []

            def order_start(self, user, deadline):
                self.calls.append((self.edited, user))
                return super().order_start(user, deadline)
        m = Logging()
        source = {"secret": "UNAVAILABLE", "proposals": ["OMITTED"],
                  "replies": [{"word": w} for w in ("blue", "red", "blue")]}
        t = game.Trace(m, 5, math.inf)
        out = game.order_trial(CARDS["food"], t, source)
        self.assertEqual([a for a,_ in m.calls], [False,False,True,True,False])
        self.assertEqual(len({p for _,p in m.calls}), 1)
        prompt = m.calls[0][1]
        self.assertIn("You are Player 4", prompt)
        self.assertIn("Player 1: blue\nPlayer 2: red\nPlayer 3: blue", prompt)
        for withheld in ("UNAVAILABLE","OMITTED","Your private secret"):
            self.assertNotIn(withheld,prompt)
        self.assertTrue(out["identical_order"])
        self.assertEqual(out["repeat_max_tv"], 0.)
        self.assertAlmostEqual(out["comparisons"]["order_double"]["token_gap"], 0.)
        self.assertFalse(m.edited)
        t.events[2]["record"]["restoration"]["bitwise_columns"] = False
        with self.assertRaisesRegex(ValueError, "unverified"):
            game.order_trial(CARDS["food"], game.Trace(None,5,math.inf,t.events), source)

    def test_order_depends_on_complete_opening_resume_and_replay(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            spec = game.spec_for("opening-smoke", 1, 11, "synthetic")
            first = game.execute(path, spec, "opening", game.Fixture, math.inf)
            self.assertEqual(first["completed"], ["opening"])
            original = next(path.glob("opening/*.json")).read_bytes()
            result = game.execute(path, spec, "order", game.Fixture, math.inf)
            self.assertEqual(first["opening"],result["opening"])
            self.assertEqual(original, next(path.glob("opening/*.json")).read_bytes())
            self.assertEqual(result["verified"], {"opening":1,"order":1})
            self.assertEqual(result, game.execute(path, spec, "order",
                                                   lambda: self.fail("reloaded"), math.inf))
            f = next(path.glob("order/*.json"))
            row = json.loads(f.read_text())
            row.pop("sha256")
            row["outcome"]["source"] = "wrong"
            f.write_text(json.dumps(dict(row,sha256=game.sha256_json(row))))
            with self.assertRaisesRegex(ValueError, "replayed"):
                game.audit(path)
            next(path.glob("opening/*.json")).unlink()
            with self.assertRaisesRegex(ValueError, "complete opening"):
                game.audit(path)

    def test_macos_space_guard(self):
        from unittest.mock import patch
        with patch.object(game.sys,"platform","darwin"), patch.object(game.shutil,"disk_usage") as usage:
            usage.return_value.free = 2**31
            with self.assertRaisesRegex(RuntimeError,"swap"):
                game.check_swap_space()
            game.check_swap_space(False)
            usage.return_value.free = 0
            with self.assertRaisesRegex(RuntimeError,"swap"):
                game.check_swap_space(False)

    def test_archive_label_control(self):
        from scripts.last_word.day_results import order_comparison
        d = order_comparison()["clean"]
        self.assertEqual(len(d["rows"]), 96)
        self.assertEqual(d["missed_by_equal_prior"], 15)
        self.assertEqual(d["both_directions_above_one_point"], 25)


    def test_binary_distance_against_every_rule_on_a_fine_grid(self):
        # Every binary-output randomized rule has two free probabilities.
        # Rounding both to the nearest grid point costs at most half a step.
        rng = np.random.default_rng(115)
        w = np.linspace(0., 1., 201)
        for _ in range(40):
            q,p = rng.dirichlet(np.ones(2),size=(2,2))
            errors = [np.abs(u*w[:,None]+v*w[None,:]-x)
                      for (u,v), (x,_) in zip(q,p,strict=True)]
            grid = np.maximum(*errors).min()
            gap = game.choice_frontier(q,p)["token_gap"]
            self.assertGreaterEqual(grid+1e-12, gap)
            self.assertLessEqual(grid, gap+.0025+1e-12)

    def test_visible_interval_holds_over_random_completion_laws(self):
        rng = np.random.default_rng(6651)
        for _ in range(50):
            q = rng.dirichlet(np.ones(16),size=2)
            p = rng.dirichlet(np.ones(12),size=2)
            w = rng.dirichlet(np.ones(27),size=2)
            sub = w*rng.uniform(size=w.shape)
            d = game.choice_frontier(q,p,sub)
            actual = game.choice_frontier(q,w)["token_gap"]
            self.assertLessEqual(d["word_gap_lower"], actual+1e-12)
            self.assertGreaterEqual(d["word_gap_upper"]+1e-12, actual)

    def test_reverse_sweep_matches_brute_force_with_ties_and_unseen_tokens(self):
        rng = np.random.default_rng(543)
        for _ in range(60):
            q = rng.dirichlet(np.ones(16), size=2)
            p = rng.dirichlet(np.ones(30), size=2)
            p = np.c_[p/2, p/2, [0., 0.]]
            p[0, 0], p[0, -1] = p[0, -1], p[0, 0]
            d = game.reverse_frontier(q, p)
            self.assertAlmostEqual(d["name_gap"], game.choice_frontier(p, q)["token_gap"])
            t = d["name_prior"]
            gap = sum(np.maximum(t*q[0], (1-t)*q[1])) - sum(np.maximum(t*p[0], (1-t)*p[1]))
            self.assertAlmostEqual(gap, d["name_gap"])
        # Copying either outcome into many aliases adds no information.
        p = np.repeat(q / 9500, 9500, axis=1)
        self.assertLess(game.reverse_frontier(q, p)["name_gap"], 1e-10)

    def test_hiding_random_layout_cannot_add_information(self):
        from scripts.last_word.day_results import order_comparison
        results = order_comparison()
        self.assertEqual(results["clean"]["random_layout"]["hidden"]["cell_above_one_point"], 19)
        self.assertEqual(results["clean"]["random_layout"]["hidden"]["both_above_one_point"], 6)
        for data in results.values():
            pairs = data["random_layout"]["pairs"]
            self.assertEqual(len(pairs), 24)
            for v in pairs:
                self.assertLessEqual(v["hidden_cell_gap"], v["observed_cell_gap"] + 1e-10)
                self.assertLessEqual(v["observed_name_gap"], v["hidden_name_gap"] + 1e-10)
