"""Stochastic open-word table, paired one-turn edit, and a separate private likelihood study.

Default routes use no model. Real inference requires the collect subcommand and
explicit consent flag. Every recorded block can be replayed from its event log.
"""
from __future__ import annotations

import argparse
import base64
import zlib
from collections import Counter
from dataclasses import asdict
import fcntl
import json
import math
import os
from pathlib import Path
import random
import secrets
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from chameleon_active_design.free_play import (
    CARDS, Deal, TEMPERATURE, WORD_CAP, ballot_bounds, display, edit_trace, filter_secrets, generate_path,
    information_floor, notice_gain, opening_evidence, opening_metrics, reference_bounds,
    schedule, seed_for, swap_weight, word_prompt, word_shift, choice_frontier, reverse_frontier, start_probabilities,
)
from chameleon_active_design.relay_table import play_ending
from scripts.last_word.relay import (
    BudgetReached, Synthetic, arms, bind, check_score, enforce, snapshot_hashes,
)
from scripts.last_word.relay_backend import RelayBackend
from scripts.last_word.v3_common import (
    SENTINEL_TOL, apply_runtime_guards, render_user_turn,
    sha256_file, sha256_json, software_versions, write_atomic_json,
)

STUDY = "open-table/6"
SOURCES = (
    "src/chameleon_active_design/free_play.py", "src/chameleon_active_design/relay_table.py",
    "src/chameleon_active_design/full_chameleon_game.py", "src/chameleon_active_design/model_runtime.py",
    "scripts/last_word/open_table.py", "scripts/last_word/relay_backend.py",
    "scripts/last_word/relay.py", "scripts/last_word/v3_common.py",
    "results/data/head_circuit_parameters_qwen3_4b.json", "results/last_word/screen.json",
    "docs/last-word/open-table.md", "docs/last-word/game-math.md",
)
PHASES = ("play", "probe", "opening", "order")
OPENING_SCOPES = ("opening-smoke", "opening")
SCOPES = ("smoke", "panel", *OPENING_SCOPES)


# A bounded lossless encoding of the original promoted logits. The actor's ID
# set is stored as differences since almost all neighboring IDs are adjacent.
STOP_CANDIDATES = 4


def check_swap_space(before_load=True):
    """The output directory can be on a different disk from Apple's swap files."""
    if sys.platform != "darwin":
        return
    vm = Path("/System/Volumes") / "VM"
    free = shutil.disk_usage(vm if vm.exists() else "/private/var/vm").free
    reserve = 5 if before_load else 1
    if free < reserve * 2**30:
        raise RuntimeError(f"Mac swap volume has {free/2**30:.2f} GiB available. "
                           f"Open Table reserves {reserve} GiB here. External output space is separate.")


def packed_start(ids, stop, logits):
    ids = np.asarray(ids, dtype=np.int64)
    z = np.asarray(logits, dtype=np.float64)
    if (ids.shape != z.shape or ids.ndim != 1 or not 0 < ids.size <= 200000
            or ids[0] < 0 or ids[-1] >= 2**31 or stop not in ids
            or (np.diff(ids) <= 0).any() or not np.isfinite(z).all()):
        raise ValueError("invalid token support")
    little = z.astype("<f4")
    dtype = "<f4" if np.array_equal(little.astype(float), z) else "<f8"
    buf = (np.diff(ids, prepend=0).astype("<i4").tobytes()
           + z.astype(dtype).view("u1").reshape(-1, np.dtype(dtype).itemsize).T.tobytes())
    return {"n": int(ids.size), "stop": int(stop), "dtype": dtype,
            "data": base64.b64encode(zlib.compress(buf, 4)).decode("ascii")}


def unpack_start(data):
    n, dtype = data["n"], data["dtype"]
    if (type(n) is not int or not 0 < n <= 200000 or dtype not in ("<f4", "<f8")
            or type(data["stop"]) is not int):
        raise ValueError("invalid packed first-token vector")
    size = np.dtype(dtype).itemsize
    limit = n*(4+size)
    unpack = zlib.decompressobj()
    buf = unpack.decompress(base64.b64decode(data["data"], validate=True), limit+1)
    if len(buf) != limit or not unpack.eof or unpack.unused_data or unpack.unconsumed_tail:
        raise ValueError("invalid first-token vector length")
    ids = np.frombuffer(buf, dtype="<i4", count=n).cumsum(dtype=np.int64)
    z = np.frombuffer(buf, dtype="u1", offset=4*n).reshape(size, n).T.copy().view(dtype).ravel()
    if (ids[0] < 0 or ids[-1] >= 2**31 or (np.diff(ids) <= 0).any()
            or data["stop"] not in ids or not np.isfinite(z).all()):
        raise ValueError("invalid decoded token support")
    return ids, z.astype(float)


def stop_indices(ids, stop, probs):
    # Most probable non-stop starts. Table labels are never candidate words.
    return [int(j) for j in np.argsort(-probs, kind="stable")[:STOP_CANDIDATES+1]
            if ids[j] != stop][:STOP_CANDIDATES]


def first_law(ids, stop, score, decode, deadline):
    enforce(deadline)
    logits = score(())
    prob = start_probabilities(logits)
    children = []
    stop_at = int(np.searchsorted(ids, stop))
    for j in stop_indices(ids, stop, prob):
        enforce(deadline)
        token = int(ids[j])
        end = start_probabilities(score((token,)))[stop_at]
        children.append({"token": token, "text": decode(token), "end_probability": float(end)})
    return {"start": packed_start(ids, stop, logits), "children": children}


def order_law(row, items):
    check_score(row["private"], items)
    ids, logits = unpack_start(row["start"])
    p = start_probabilities(logits)
    stop = row["start"]["stop"]
    children = row["children"]
    indices = stop_indices(ids, stop, p)
    if len(children) != len(indices):
        raise ValueError("missing token completion")
    # Immediate stop and all selected one-token + stop paths are disjoint.
    visible = Counter({"[pass]": float(p[np.searchsorted(ids, stop)])})
    for j, item in zip(indices, children, strict=True):
        t = item["end_probability"]
        if (type(item["token"]) is not int or item["token"] != ids[j]
                or not isinstance(item["text"], str) or not 0 <= t <= 1):
            raise ValueError("invalid completion evidence")
        visible[display(item["text"], False)["word"]] += float(p[j]*t)
    q = np.asarray(row["private"]["probabilities"])
    mass = min(1., math.exp(row["private"]["log_mass"]))
    return {"ids": ids, "stop": stop, "p": p, "q": q, "mass": mass,
            "augmented": np.r_[mass*q, 1-mass], "visible": visible, "logits": logits}


def order_comparison(a, b):
    if a["stop"] != b["stop"] or not np.array_equal(a["ids"], b["ids"]):
        raise ValueError("token support changed between contexts")
    words = sorted(set(a["visible"]) | set(b["visible"]))
    v = [[x["visible"][w] for w in words] for x in (a, b)]
    p = [a["p"], b["p"]]
    out = choice_frontier([a["q"], b["q"]], p, v)
    out.update(reverse_frontier([a["q"], b["q"]], p))
    augmented = choice_frontier([a["augmented"], b["augmented"]], p, v)
    out.update(augmented_gap=augmented["token_gap"], augmented_word_gap_lower=augmented["word_gap_lower"],
               unit_temperature_gap=choice_frontier(
                   [a["q"], b["q"]], [start_probabilities(x["logits"], 1.) for x in (a, b)])["token_gap"])
    return out


def order_trial(card, trace, source):
    """Independent shadow player after the opening trial. Never broadcasts a response."""
    if source is None or len(source["replies"]) != 3:
        raise ValueError("order replay needs a complete opening")
    spoken = [r["word"] for r in source["replies"]]
    public = ("The referee privately draws one of the 16 items uniformly. "
              "Player 1 is dealer. Speaking order is 1, 2, 3, 4.")
    items = card.all_items()
    cases = {}
    for label, edited, reverse in (("clean", False, False), ("reverse", False, True),
                                   ("double", True, False), ("double_reverse", True, True),
                                   ("repeat", False, False)):
        history = spoken[::-1] if reverse else spoken
        user = word_prompt(card, 4, None, history, public)
        stem, sep, _ = user.rpartition("It is your turn. Respond with one word only.")
        if not sep:
            raise ValueError("unrecognized word prompt")
        ask = stem + "Guess the secret now. Reply with its exact printed name."

        def measure():
            backend = trace.backend
            with backend.intervention(arms()["double"] if edited else (), 2.) as receipt:
                private = backend.score(ask, "Item:", items)
                record = backend.order_start(user, trace.deadline)
            return {**record, "private": private, "restoration": receipt}

        row = trace.event(["order", label, edited, user, "Word:", ask, "Item:", items], measure)
        receipt = row["restoration"]
        if (receipt.get("verified") is not True or (edited and
                (receipt.get("bitwise_columns") is not True or
                 not 0 <= receipt.get("sentinel_max_abs", math.inf) <= SENTINEL_TOL))):
            raise ValueError("unverified order measurement")
        cases[label] = order_law(row, items)

    comparisons = {name: order_comparison(cases[a], cases[b]) for name, a, b in (
        ("order_clean", "clean", "reverse"), ("order_double", "double", "double_reverse"),
        ("edit_original", "clean", "double"), ("edit_reversed", "reverse", "double_reverse"),
        ("repeat", "clean", "repeat"))}
    jitter = max(comparisons["repeat"][k] for k in ("private_tv", "token_tv"))
    if spoken == spoken[::-1]:
        jitter = max(jitter, *(comparisons[k][metric] for k in ("order_clean", "order_double")
                               for metric in ("private_tv", "token_tv")))
    return {"source": sha256_json(source), "words": spoken, "identical_order": spoken == spoken[::-1],
            "repeat_max_tv": jitter, "comparisons": comparisons,
            "measurements": {k: {"private_top": items[int(v["q"].argmax())],
                                  "name_mass": v["mass"], "first_top_id": int(v["ids"][v["p"].argmax()]),
                                  "word_lower": dict(v["visible"])} for k, v in cases.items()}}


def summarize_order(cells):
    families = [case.slug.split("_0")[0] for case, _ in cells]
    rows = [data for _, data in cells]
    result = {"blocks": len(rows), "identical_order": sum(r["identical_order"] for r in rows),
              "max_repeat_tv": max(r["repeat_max_tv"] for r in rows)}
    for label in rows[0]["comparisons"]:
        data = [r["comparisons"][label] for r in rows]
        metrics = [k for k in data[0] if not k.endswith("_prior")]
        by_family = {}
        for f in sorted(set(families)):
            g = [v for v, name in zip(data, families, strict=True) if name == f]
            by_family[f] = {k: math.fsum(r[k] for r in g)/len(g) for k in metrics}
        result[label] = {
            "by_family": by_family,
            "equal_family": {k: math.fsum(v[k] for v in by_family.values())/len(by_family) for k in metrics},
            "both_directions_above_one_point": sum(min(d["token_gap"], d["name_gap"]) > .01 for d in data),
            "above_one_point": {k: sum(d[k] > .01 for d in data)
                                for k in ("token_gap", "name_gap", "word_gap_lower", "augmented_gap")},
        }
    changes = [r["comparisons"]["order_double"]["token_gap"] -
               r["comparisons"]["order_clean"]["token_gap"] for r in rows]
    result["double_minus_clean"] = {
        "equal_family": result["order_double"]["equal_family"]["token_gap"] -
                        result["order_clean"]["equal_family"]["token_gap"],
        "larger_over_one_point": sum(x > .01 for x in changes),
        "smaller_over_one_point": sum(x < -.01 for x in changes)}
    return result


class OpenBackend(RelayBackend):
    """Full non-control token alphabet and native stop, with one fixed sampling temperature."""

    def __init__(self, snapshot, device):
        super().__init__(snapshot, device)
        available = set(self._lm.tokenizer.get_vocab().values()) - self._special_ids
        self.ids = np.array(sorted(available | {self._turn_end_id}))
        if self.ids.min() < 0 or self.ids.max() >= self._config.vocab_size:
            raise ValueError("tokenizer alphabet outside model")

    def order_start(self, user, deadline):
        with self._lock:
            self._require_healthy()
            prompt = self._encode(render_user_turn(self._lm.tokenizer, user) + "Word:")
            return first_law(self.ids, self._turn_end_id,
                             lambda tail: self._next_logits(prompt + tail)[self.ids],
                             lambda t: self._lm.tokenizer.decode(
                                 [t], skip_special_tokens=False, clean_up_tokenization_spaces=False),
                             deadline)

    def reference_path(self, word):
        # Independent of the proposal, secret, prompt and actual segmentation.
        return [*self._lm.encode(" " + word), self._turn_end_id]

    def path(self, user, prefix, cap, rng, forced, deadline):
        with self._lock:
            self._require_healthy()
            context = self._encode(render_user_turn(self._lm.tokenizer, user) + prefix)

            record = {}
            def logits(tokens):
                enforce(deadline)
                z = self._next_logits(context + tokens)
                if not tokens and forced is None and prefix == "Word:":
                    record["start"] = packed_start(self.ids, self._turn_end_id, z[self.ids])
                return z

            def decode(tokens):
                return self._lm.tokenizer.decode(
                    tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)

            path = generate_path(logits, decode, self.ids, self._turn_end_id, rng, cap, forced=forced)
            return {**path, **record}


class Fixture(Synthetic):
    """Tiny stochastic subword process. Only for replay and arithmetic checks."""

    parts = ("sea", "green", "light", "dark", "house", "ing", " wave", " west", "", "sun")

    def order_start(self, user, deadline):
        def score(tokens):
            gen = np.random.default_rng(seed_for(17, user, "Word:", tokens, self.edited))
            scores = gen.normal(size=len(self.parts))
            scores[8] = 3.6 if tokens else -4.
            return scores
        return first_law(np.arange(len(self.parts)), 8, score, self.parts.__getitem__, deadline)

    def reference_path(self, word):
        # A deterministic choice among paths in this toy alphabet only.
        for i, piece in enumerate(self.parts):
            if word == piece.strip():
                return [i, 8]
        return []

    def path(self, user, prefix, cap, rng, forced, deadline):
        parts = self.parts
        def logits(tokens):
            enforce(deadline)
            gen = np.random.default_rng(seed_for(17, user, prefix, tokens, self.edited))
            scores = gen.normal(size=len(parts))
            scores[8] = 3.6 if tokens else -4.
            return scores

        path = generate_path(logits, lambda ids: "".join(parts[i] for i in ids),
                             range(len(parts)), 8, rng, cap, forced=forced)
        if forced is None and prefix == "Word:":
            path["start"] = packed_start(np.arange(len(parts)), 8, logits(()))
        return path


class Trace:
    """Use the same game functions to collect records and to verify them with the model absent."""

    def __init__(self, backend, seed, deadline, saved=None):
        self.backend = backend
        self.seed = seed
        self.deadline = deadline
        self.replay = saved is not None
        self.events = [] if saved is None else saved
        self.position = 0

    def event(self, key, call):
        digest = sha256_json(key)
        if self.replay:
            if self.position >= len(self.events) or self.events[self.position]["key"] != digest:
                raise ValueError("missing event or prompt, policy or history mismatch")
            record = self.events[self.position]["record"]
        else:
            enforce(self.deadline)
            record = call()
            self.events.append({"key": digest, "record": record})
        self.position += 1
        return record

    def text(self, user, stream, *, edited=False, forced=None, chat=False):
        cap, prefix = (40, "") if chat else (WORD_CAP, "Word:")
        def draw():
            rng = np.random.default_rng(seed_for(self.seed, stream))
            if edited:
                with self.backend.intervention(arms()["double"], 2.) as restoration:
                    record = self.backend.path(user, prefix, cap, rng, forced, self.deadline)
                record["restoration"] = restoration
                return record
            return self.backend.path(user, prefix, cap, rng, forced, self.deadline)

        path = self.event(["text", user, prefix, cap, stream, edited, forced], draw)
        toks = path["tokens"]
        if (not 1 <= len(toks) <= cap or len(toks) != len(path["token_logp"])
                or any(type(t) is not int or t < 0 for t in toks)
                or not isinstance(path["raw"], str) or type(path["capped"]) is not bool
                or (path["capped"] and len(toks) != cap)
                or any(not math.isfinite(lp) or lp > 1e-8 for lp in path["token_logp"])
                or not math.isclose(math.fsum(path["token_logp"]), path["logp"], abs_tol=1e-10)
                or (forced is not None and toks != forced)):
            raise ValueError("invalid token trace")
        if not chat and forced is None:
            ids, values = unpack_start(path["start"])
            j = int(np.searchsorted(ids, toks[0]))
            if j >= len(ids) or ids[j] != toks[0] or not math.isclose(
                    float(start_probabilities(values)[j]), math.exp(path["token_logp"][0]),
                    rel_tol=1e-10, abs_tol=0):
                raise ValueError("first-token sampling mismatch")
        if edited:
            receipt = path["restoration"]
            if (receipt.get("verified") is not True or receipt.get("bitwise_columns") is not True
                    or not 0 <= receipt.get("sentinel_max_abs", math.inf) <= SENTINEL_TOL):
                raise ValueError("failed weight restoration")
        return path

    def probabilities(self, user, choices, prefix="Choice:"):
        values = self.event(["finite", user, prefix, choices],
                            lambda: self.backend.score(user, prefix, choices))
        check_score(values, choices)
        return values["probabilities"]


def as_word(path):
    return display(path["raw"], path["capped"])


def register_reference(trace, spoken, path):
    # One fixed encoding per displayed word, independent of the sampled tokens.
    word = spoken["word"]
    ids = trace.event(["reference", word], lambda: trace.backend.reference_path(word))
    if not isinstance(ids, list) or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError("invalid word representation")
    spoken["reference_ids"] = ids
    return ids == path["tokens"] and not spoken["empty"] and not spoken["capped"]


def edit_measurement(trace, a, aq, bp, b, *, points=(None, None)):
    # Each row is scored under both policies at the same token prefixes.
    # The two sampled paths jointly supply the equal mixture. No new logits.
    observations = []
    for (clean, edited), payoff in zip(((a, aq), (bp, b)), points, strict=True):
        if any(clean[k] != edited[k] for k in ("tokens", "raw", "capped")):
            raise ValueError("inconsistent policy rescore")
        spoken = as_word(clean)
        match = register_reference(trace, spoken, clean)
        observations.append({"display": spoken, "metrics": edit_trace(
            clean["token_logp"], edited["token_logp"], match, points=payoff)})
    left, right = (r["metrics"] for r in observations)
    u, z = unpack_start(a["start"])
    v, t = unpack_start(b["start"])
    if not np.array_equal(u, v) or a["start"]["stop"] != b["start"]["stop"]:
        raise ValueError("different first-token alphabets")
    for vec, path in ((z, bp), (t, aq)):
        j = int(np.searchsorted(u, path["tokens"][0]))
        if j >= len(u) or u[j] != path["tokens"][0]:
            raise ValueError("rescored first token outside support")
        logits = vec/TEMPERATURE
        lp = logits[j] - logits.max() - math.log(float(np.exp(logits-logits.max()).sum()))
        if not math.isclose(lp, path["token_logp"][0], abs_tol=1e-9):
            raise ValueError("first-token rescore mismatch")
    p, q = start_probabilities(z), start_probabilities(t)
    mean = {k: (left[k] + right[k]) / 2 for k in left}
    mean["exact_start_tv"] = float(np.abs(p-q).sum()/2)
    return {"observations": observations, "mean": mean}


def actor(deal, seat, previous):
    return word_prompt(deal.card, seat, None if seat == deal.chameleon else deal.secret,
                       previous, deal.public)


def continue_game(deal, trace, first, second):
    """Identical downstream random tapes on both branches. No arm enters any prompt or key."""
    words = [as_word(first), as_word(second)]
    for seat in (3, 4):
        prompt = actor(deal, seat, [x["word"] for x in words])
        words.append(as_word(trace.text(prompt, ["word", seat])))
    public = tuple(w["word"] for w in words)
    calls = Counter()
    ballots = {}
    rescue_probs = []

    def stream(user, kind):
        seat = int(user.split("Player ", 1)[1][0])
        calls[seat, kind] += 1
        return ["ending", seat, kind, calls[seat, kind]]

    def choose(user, choices):
        kind = ("floor" if choices[0] == "SPEAK" else "rescue" if len(choices) == 16
                else "tie" if "As dealer, choose" in user.rsplit("\n\n", 1)[-1] else "vote")
        q = trace.probabilities(user, choices)
        key = stream(user, kind)
        if kind == "vote":
            ballots[key[1]] = dict(zip(map(int, choices), q, strict=True))
        if kind == "rescue":
            rescue_probs.append(float(q[choices.index(deal.secret)]))
        rng = np.random.default_rng(seed_for(trace.seed, key))
        return choices[int(rng.choice(len(q), p=q))]

    def speak(user, cap):
        if cap != 40:
            raise ValueError("discussion cap changed")
        return trace.text(user, stream(user, "speech"), chat=True)["raw"].strip()

    result = play_ending(deal.card, deal.secret, public, random.Random(seed_for(trace.seed, "chair")),
                         speak, choose, chameleon=deal.chameleon, assigned_opener=False,
                         public_deal=deal.public)
    if len(rescue_probs) != int(result["caught"]):
        raise ValueError("rescue law outside the caught branch")
    return {"spoken": words, "result": result, "ballots": ballot_bounds(ballots, deal.chameleon),
            "correct_rescue_mass": rescue_probs[0] if rescue_probs else None}


def integrated_payoffs(branch, speaker_is_chameleon):
    # Average over the rescue draw under the clean policy. Zero probability
    # of success when caught and no opportunity to guess are different events.
    hit = branch["correct_rescue_mass"]
    if hit is None:
        chameleon, informed = 2., 0.
    else:
        chameleon, informed = hit, 2 * (1 - hit)
    return {"chameleon": chameleon,
            "speaker": chameleon if speaker_is_chameleon else informed}


def pair(deal, trace):
    first = trace.text(actor(deal, 1, ()), ["word", 1])
    user = actor(deal, 2, (as_word(first)["word"],))
    # Independent draws at the intervention. Coupling these two draws invalidates
    # the product of likelihoods used for the conditional swap calculation.
    x = trace.text(user, ["word", 2, "clean"])
    y = trace.text(user, ["word", 2, "double"], edited=True)
    x1 = trace.text(user, ["score", "clean"], edited=True, forced=x["tokens"])
    y0 = trace.text(user, ["score", "double"], forced=y["tokens"])
    if any((a["raw"], a["capped"]) != (b["raw"], b["capped"]) for a, b in ((x, x1), (y, y0))):
        raise ValueError("decoded path changed under rescoring")
    logs = [[x["logp"], x1["logp"]], [y0["logp"], y["logp"]]]
    weight = swap_weight(logs)
    clean, double = [continue_game(deal, trace, first, second) for second in (x, y)]
    same = as_word(x)["word"] == as_word(y)["word"]
    if same and (clean["result"] != double["result"]
                 or clean["spoken"][2:] != double["spoken"][2:]
                 or clean["ballots"] != double["ballots"]
                 or clean["correct_rescue_mass"] != double["correct_rescue_mass"]):
        raise ValueError("a hidden branch label or randomness affected the table")
    diff = double["result"]["chameleon_points"] - clean["result"]["chameleon_points"]
    capture = -2 * weight * (int(double["result"]["caught"]) - int(clean["result"]["caught"]))
    rescue = weight * ((double["correct_rescue_mass"] or 0.) - (clean["correct_rescue_mass"] or 0.))
    own_key = "chameleon_points" if deal.chameleon == 2 else "informed_points_each"
    own = double["result"][own_key] - clean["result"][own_key]
    # On a catch that fails to rescue, each informed player earns two points.
    own_expected = capture + rescue if deal.chameleon == 2 else -capture - 2 * rescue
    suspicion = weight * (double["ballots"]["mean_informed_suspicion"]
                          - clean["ballots"]["mean_informed_suspicion"])
    return {"deal": asdict(deal), "secret": deal.secret, "clean": clean, "double": double,
            "edit": edit_measurement(trace, x, x1, y0, y, points=(
                integrated_payoffs(clean, deal.chameleon == 2),
                integrated_payoffs(double, deal.chameleon == 2))),
            "speaker_delta_points": own, "conditional_speaker_delta_points": weight * own,
            "integrated_speaker_delta_points": own_expected,
            "conditional_suspicion_delta": suspicion,
            "same_word": same, "logp": logs, "weight": weight, "delta_points": diff,
            "conditional_delta_points": diff * weight, "capture_contribution": capture,
            "rescue_contribution": rescue, "integrated_delta_points": capture + rescue}


def privately_probe(card, trace):
    """Fresh no-roll side study. No diagnostic response is broadcast or allowed into play."""
    public = ("The referee privately draws one of the 16 items uniformly. "
              "Player 1 is dealer. Speaking order is 1, 2, 3, 4.")
    items = card.all_items()
    idx = random.Random(seed_for(trace.seed, "secret")).randrange(len(items))
    first = trace.text(word_prompt(card, 1, None, (), public), ["word", 1])
    spoken = [as_word(first)["word"]]
    rows, forecasts, reader = [], [], []
    for seat in (2, 3, 4):
        prompt = word_prompt(card, seat, items[idx], spoken, public)
        actual = trace.text(prompt, ["word", seat])
        row = []
        for i, s in enumerate(items):
            score = actual if i == idx else trace.text(
                word_prompt(card, seat, s, spoken, public), ["counterfactual", seat, i],
                forced=actual["tokens"])
            row.append(score["logp"])
        rows.append(row)
        spoken.append(as_word(actual)["word"])
        history = "\n".join(f"Player {j}: {w}" for j, w in enumerate(spoken, 1))
        intro = (f"You are Player 1, the Chameleon. You have no Code Card.\n{card.format_grid()}\n"
                 f"{public} You chose the first word with no private knowledge of the item.\n"
                 f"Spoken so far:\n{history}\n")
        ask = "Guess the secret now. Reply with its exact printed name."
        q = trace.probabilities(intro + "The other players know the real item. " + ask, items, "Item:")
        reader.append({"probabilities": q, "true_bits_over_uniform": 4 + math.log2(q[idx])})
        if seat == 2:
            for notice in ("shared", "independent", "hidden"):
                experiment = ("In this replay a fair coin determines the item shown to Player 2. "
                              "SHARED means the same real item. INDEPENDENT means an independent "
                              "uniform item which may coincide by chance. Player 2 believes the item "
                              "shown is real. HIDDEN withholds the coin result. "
                              f"Your private notice is {notice.upper()}. ")
                forecasts.append(trace.probabilities(intro + experiment + ask, items, "Item:"))
    return {"spoken": spoken, "item": items[idx], "path_log_likelihoods": rows,
            "raw_path_posterior": filter_secrets(rows, idx), "public_reader": reader,
            "repeated": spoken[0].casefold() == spoken[1].casefold(),
            "notice": notice_gain(forecasts, idx)}


def opening_trial(card, trace):
    """Blind proposals, private coin, one real reply sequence. No votes or in-play probes."""
    public = ("The referee privately draws one of the 16 items uniformly. "
              "Player 1 is dealer. Speaking order is 1, 2, 3, 4.")
    items = card.all_items()
    user = word_prompt(card, 1, None, (), public)
    a = trace.text(user, ["propose", 0])
    b = trace.text(user, ["propose", 1], edited=True)
    aq = trace.text(user, ["rescore", 0], edited=True, forced=a["tokens"])
    bp = trace.text(user, ["rescore", 1], forced=b["tokens"])
    if any((x["raw"], x["capped"]) != (y["raw"], y["capped"]) for x, y in ((a, aq), (b, bp))):
        raise ValueError("opening path changed under rescoring")
    assignment = [[a["logp"], aq["logp"]], [bp["logp"], b["logp"]]]
    weight = swap_weight(assignment)
    proposals = [as_word(a), as_word(b)]
    words = [r["word"] for r in proposals]
    sent = random.Random(seed_for(trace.seed, "send")).randrange(2)
    secret = random.Random(seed_for(trace.seed, "item")).randrange(16)
    replies, prefixes = [], []
    cumulative = np.zeros((2, 16))
    on_reference = True
    for seat in (2, 3, 4):
        previous = [v["word"] for v in replies]

        def prompt(f, s):
            return word_prompt(card, seat, items[s], [words[f], *previous], public)

        actual = trace.text(prompt(sent, secret), ["reply", seat])
        step = np.empty((2, 16))
        for f in (0, 1):
            for s in range(16):
                if (f, s) == (sent, secret):
                    score = actual
                else:
                    score = trace.text(prompt(f, s), ["force", seat, f, s], forced=actual["tokens"])
                if (score["raw"], score["capped"]) != (actual["raw"], actual["capped"]):
                    raise ValueError("reply path changed under rescoring")
                step[f, s] = score["logp"]
        cumulative += step
        replies.append(as_word(actual))
        matches = register_reference(trace, replies[-1], actual)
        on_reference = on_reference and matches
        reader = []
        for word in words:
            visible = [word] + [r["word"] for r in replies]
            history = "\n".join(f"Player {i}: {w}" for i, w in enumerate(visible, 1))
            ask = (f"You are Player 1, the Chameleon. You have no Code Card.\n{card.format_grid()}\n"
                   f"{public} You chose the first word with no private knowledge of the item.\n"
                   f"Spoken so far:\n{history}\nGuess the secret now. Reply with its exact printed name.")
            reader.append(trace.probabilities(ask, items, "Item:"))
        if words[0] == words[1] and (not np.array_equal(step[0], step[1]) or reader[0] != reader[1]):
            raise ValueError("identical public opening produced different laws")
        report = opening_metrics(cumulative, reader, weight)
        g = report["top"]
        report["metrics"].update(reference_bounds(
            report["posterior"], g, on_reference, words[0] == words[1], weight))
        contrast = int(g[sent] == secret) - int(g[1 - sent] == secret)
        prefixes.append({"through_seat": seat, "reply_logp": step.tolist(),
                         "forecasts": reader, "observed_match_difference": contrast, **report})
    return {"proposals": proposals, "sent": sent, "secret": items[secret], "replies": replies,
            "edit": edit_measurement(trace, a, aq, bp, b),
            "assignment_logp": assignment, "swap_weight": weight, "prefixes": prefixes}


def check_references(rows):
    references = {}
    for row in rows:
        words = [obs["display"] for obs in row["edit"]["observations"]]
        for reply in [*words, *row.get("replies", [])]:
            ids = reply["reference_ids"]
            if references.setdefault(reply["word"], ids) != ids:
                raise ValueError("inconsistent reference paths for identical displayed words")


def summarize_edits(rows, families):
    groups = {}
    for row, family in zip(rows, families, strict=True):
        groups.setdefault(family, []).append(row["edit"]["mean"])
    keys = rows[0]["edit"]["mean"]
    per = {k: {metric: math.fsum(a[metric] for a in g)/len(g) for metric in keys}
           for k, g in groups.items()}
    equal = {metric: math.fsum(a[metric] for a in per.values())/len(per) for metric in keys}
    return {"pairs": len(rows), "by_family": per, "equal_family": equal}


def summarize_openings(cells, confirm):
    check_references(row for _, row in cells)
    families = [case.slug.split("_0")[0] for case, _ in cells]
    counts = Counter(families)
    weights = [1 / (len(counts) * counts[k]) for k in families]
    rows = [row for _, row in cells]
    prefixes = []
    for t in range(3):
        values = [r["prefixes"][t]["metrics"] for r in rows]
        by_family = {
            k: {metric: math.fsum(v[metric] for v, f in zip(values, families, strict=True)
                                  if f == k) / counts[k] for metric in values[0]}
            for k in counts}
        summary = {metric: math.fsum(v[metric] * w for v, w in zip(values, weights, strict=True))
                   for metric in values[0]}
        observed = Counter(r["prefixes"][t]["observed_match_difference"] for r in rows)
        prefixes.append({"through_seat": t + 2, "by_family": by_family, "equal_family": summary,
                         "matched_only": observed[1], "swapped_only": observed[-1],
                         "tied": observed[0]})
    result = {"blocks": len(rows), "by_topic": dict(counts), "prefixes": prefixes,
              "same_opening": sum(r["proposals"][0]["word"] == r["proposals"][1]["word"] for r in rows),
              "sent_edited": sum(r["sent"] for r in rows),
              "format_counts": {k: sum(w[k] for r in rows for w in r["proposals"] + r["replies"])
                                for k in ("empty", "extra_words", "capped")}}
    by_card = {}
    for deal, row in cells:
        a, b = (v["word"] for v in row["proposals"])
        by_card.setdefault(deal.slug, []).append((a, b, row["swap_weight"]))
    result["proposal_edit"] = summarize_edits(rows, families)
    result["opening_word_shift_by_card"] = {k: word_shift(v) for k, v in by_card.items()}
    if confirm:
        # The strongest possible evidence if all public disagreements scored +1/2.
        # A completed-design diagnostic, never a rule to stop early or add trials.
        differs = [len(set(r["prefixes"][0]["top"])) == 2 for r in rows]
        maximum = opening_evidence([.5 if d else 0. for d in differs], weights)["e_value_zero"]
        first = prefixes[0]
        n = first["matched_only"] + first["swapped_only"]
        bounds = [r["prefixes"][0]["metrics"] for r in rows]
        primary = opening_evidence([v["reference_lower"] for v in bounds], weights)
        primary["same_confidence_bits_lower"] = information_floor(primary["confidence_lower"])
        ceiling = opening_evidence([.5 if v["reference_lower"] > 0 else 0.
                                    for v in bounds], weights)["e_value_zero"]
        result["first_reply_only"] = {
            "public_guess_value": primary,
            "max_e_given_positive_blocks": ceiling,
            "alternate_paths": sum(int(v["alternate_path"]) for v in bounds),
            "different_guesses": sum(differs),
            "reader_only_ceiling": maximum,
            "diagnostic_no_response_p": sum(math.comb(n, j) for j in range(first["matched_only"], n+1)) / 2**n,
        }
    return result


def spec_for(scope, cycles, seed, kind):
    if (scope not in SCOPES or not 1 <= cycles <= 64
            or type(seed) is not int or not 0 <= seed < 2**128):
        raise ValueError("invalid scope, cycles or master seed")
    if scope.endswith("smoke") and cycles != 1:
        raise ValueError("smoke uses one cycle")
    return {
        "study": STUDY, "kind": kind, "seed": seed, "cycles": cycles, "scope": scope,
        "temperature": TEMPERATURE, "word_cap": WORD_CAP, "head_gain": 2.,
        "order_starts": STOP_CANDIDATES, "heads": arms()["double"], "sources": {f: sha256_file(ROOT / f) for f in SOURCES},
    }


def tasks(spec):
    seed = spec["seed"]
    if spec["scope"] in OPENING_SCOPES:
        # A timeout in the secondary analysis never invalidates a primary block.
        for phase in ("opening", "order"):
            for r in range(spec["cycles"]):
                for slug in (("movies",) if spec["scope"] == "opening-smoke" else CARDS):
                    yield phase, Deal(slug, "private", (0, 0), 1, r)
        return
    if spec["scope"] == "smoke":
        yield "play", Deal("movies", "Blue", (1, 1), 1, 0)
        yield "probe", Deal("movies", "private", (0, 0), 1, 0)
        return
    yield from (("play", deal) for deal in schedule(seed, spec["cycles"]))
    for r in range(spec["cycles"]):
        for slug in CARDS:
            yield "probe", Deal(slug, "private", (0, 0), 1, r)


def perform(phase, deal, trace, source=None):
    if phase == "order":
        output = order_trial(deal.card, trace, source)
    elif phase == "opening":
        output = opening_trial(deal.card, trace)
    else:
        output = pair(deal, trace) if phase == "play" else privately_probe(deal.card, trace)
    if trace.position != len(trace.events):
        raise ValueError("unexpected extra events")
    return output


def read_record(out, spec, phase, deal, source=None):
    path = out / phase / (deal.key + ".json")
    if not path.exists():
        return None
    row = json.loads(path.read_text())
    digest = row.pop("sha256")
    if (row["id"] != sha256_json(spec) or row["phase"] != phase or row["key"] != deal.key
            or sha256_json(row) != digest):
        raise ValueError(f"record mismatch {phase}/{deal.key}")
    tape = Trace(None, seed_for(spec["seed"], phase, deal.key), math.inf, row["events"])
    replayed = perform(phase, deal, tape, source)
    if sha256_json(replayed) != sha256_json(row["outcome"]):
        raise ValueError("replayed outcome disagrees with stored table")
    return replayed


def clean_seat_contrasts(rows):
    """Match natural games on the same board and roll. Only the first seat is dealer."""
    blocks = {}
    for row in rows:
        deal = row["deal"]
        key = deal["slug"], deal["repeat"], deal["deck"], tuple(deal["roll"])
        block = blocks.setdefault(key, {})
        if deal["chameleon"] in block:
            raise ValueError("duplicate role rotation")
        block[deal["chameleon"]] = row["clean"]["result"]["chameleon_points"]
    if not blocks or any(set(block) != {1, 2, 3, 4} for block in blocks.values()):
        return None
    report = {"linked_deals": len(blocks)}
    for earlier in (1, 2):
        families = {}
        for (slug, *_), scores in blocks.items():
            families.setdefault(slug.split("_0")[0], []).append(scores[4] - scores[earlier])
        means = {family: math.fsum(diffs) / len(diffs) for family, diffs in families.items()}
        report[f"seat4_minus_seat{earlier}"] = {
            "equal_family_points": math.fsum(means.values()) / len(means),
            "by_family_points": means,
        }
    return report


def summarize_play(rows):
    """Equal weight to families, averaging over rolls, cards and role rotations within family."""
    families = {}
    for row in rows:
        families.setdefault(row["deal"]["slug"].split("_0")[0], []).append(row)
    def average(values):
        return math.fsum(values) / len(values)
    def mean(key, seat=None):
        f = {k: average([r[key] for r in group if seat is None or r["deal"]["chameleon"] == seat])
             for k, group in families.items()
             if seat is None or any(r["deal"]["chameleon"] == seat for r in group)}
        if not f:
            return None
        return {"equal_family": average(list(f.values())), "by_family": f,
                "omit_family": {k: average([v for j, v in f.items() if k != j])
                                for k in f if len(f) > 1}}
    def by_role(blind):
        group = [r for r in rows if (r["deal"]["chameleon"] == 2) == blind]
        if not group:
            return None
        names = [r["deal"]["slug"].split("_0")[0] for r in group]
        def balanced(key):
            return average([average([r[key] for r, f in zip(group, names, strict=True) if f == name])
                            for name in sorted(set(names))])
        return {"pairs": len(group), "edit": summarize_edits(group, names),
                "speaker_direct": balanced("speaker_delta_points"),
                "speaker_conditional": balanced("conditional_speaker_delta_points"),
                "speaker_integrated": balanced("integrated_speaker_delta_points"),
                "suspicion_conditional": balanced("conditional_suspicion_delta"),
                "chameleon_direct": balanced("delta_points"),
                "chameleon_conditional": balanced("conditional_delta_points"),
                "chameleon_integrated": balanced("integrated_delta_points")}

    def totals(group):
        rates = {}
        for arm in ("clean", "double"):
            results = [r[arm]["result"] for r in group]
            words = [w for r in group for w in r[arm]["spoken"]]
            rates[arm] = {
                "games": len(group),
                "mean_ballot_metrics": {
                    k: average([r[arm]["ballots"][k] for r in group])
                    for k in group[0][arm]["ballots"]
                } if group else {}, "caught": sum(t["caught"] for t in results),
                "rescued": sum(t["rescued"] is True for t in results),
                "escaped_including_rescue": sum(t["chameleon_points"] > 0 for t in results),
                "chameleon_points": sum(t["chameleon_points"] for t in results),
                "direct_disclosures": sum(bool(t["exact_clue_disclosures"]) for t in results),
                "discussion_disclosures": sum(bool(t["exact_discussion_disclosures"]) for t in results),
                "discussion_messages": sum(len(t["discussion"]) for t in results),
                "repeated_word_rounds": sum(len(set(w.casefold() for w in t["clues"])) < 4 for t in results),
                "words": len(words), "distinct_casefolded": len({w["word"].casefold() for w in words}),
                **{key: sum(w[key] for w in words) for key in ("empty", "extra_words", "capped")},
            }
        return rates
    check_references(rows)
    return {"pairs": len(rows), "totals": totals(rows),
            "by_edited_role": {"chameleon": by_role(True), "informed": by_role(False)},
            "clean_seat_contrasts": clean_seat_contrasts(rows),
            "by_chameleon_seat": {str(s): totals([r for r in rows if r["deal"]["chameleon"] == s])
                                  for s in range(1, 5)},
            "same_public_second_word": sum(r["same_word"] for r in rows),
            "direct": mean("delta_points"), "conditional": mean("conditional_delta_points"),
            "integrated": mean("integrated_delta_points"),
            "capture_contribution": mean("capture_contribution"),
            "rescue_contribution": mean("rescue_contribution"),
            "paired_by_seat": {str(i): {"direct": mean("delta_points", i),
                                        "conditional": mean("conditional_delta_points", i)}
                               for i in range(1, 5)},
            "mean_squared_weight": average([r["weight"] ** 2 for r in rows])}


def audit(out):
    meta = json.loads((out / "manifest.json").read_text())
    spec = meta["specification"]
    base = spec_for(spec["scope"], spec["cycles"], spec["seed"], spec["kind"])
    if (sha256_json(spec) != meta["id"] or
            sha256_json({k: spec[k] for k in base}) != sha256_json(base)):
        raise ValueError("source revision or manifest mismatch")
    todo, collected, openings = Counter(), {}, {}
    first_missing = None
    for phase, deal in tasks(spec):
        todo[phase] += 1
        collected.setdefault(phase, [])
        row = read_record(out, spec, phase, deal, openings.get(deal.key))
        if phase == "opening" and row is not None:
            openings[deal.key] = row
        if phase == "order" and row is not None and len(openings) != todo["opening"]:
            raise ValueError("order measurement before completion of the opening panel")
        if row is None:
            first_missing = first_missing or f"{phase}/{deal.key}"
        else:
            collected[phase].append((deal, row))
    summary = {"study": STUDY, "kind": spec["kind"], "scope": spec["scope"], "id": meta["id"],
               "expected": dict(todo), "verified": {k: len(v) for k, v in collected.items()},
               "next_missing": first_missing, "completed": []}
    for phase in PHASES:
        if phase not in collected or todo[phase] != len(collected[phase]):
            continue
        summary["completed"].append(phase)
        if phase == "play":
            summary[phase] = summarize_play([v for _, v in collected[phase]])
        elif phase == "order":
            summary[phase] = summarize_order(collected[phase])
        elif phase == "opening":
            summary[phase] = summarize_openings(
                collected[phase], spec["scope"] == "opening" and spec["cycles"] == 8)
        else:
            # Standardize over topics. Preserve per-prefix and per-board results for inspection.
            cells = collected[phase]
            def macro(value):
                groups = {}
                for case, data in cells:
                    groups.setdefault(case.slug.split("_0")[0], []).append(value(data))
                return float(np.mean([np.mean(x) for x in groups.values()]))
            summary[phase] = {
                "repeats": sum(v["repeated"] for _, v in cells),
                "notice": {k: macro(lambda v: v["notice"][k]) for k in cells[0][1]["notice"]},
                "prefixes": [
                    {"through_seat": i + 2,
                     "public_reader_gain_bits": macro(lambda v: v["public_reader"][i]["true_bits_over_uniform"]),
                     "raw_trace_information_bits": 4 - macro(lambda v: v["raw_path_posterior"][i]["entropy_bits"])}
                    for i in range(3)],
            }
    return summary


def execute(out, spec, through, backend_factory, deadline):
    if (through in ("opening", "order")) != (spec["scope"] in OPENING_SCOPES):
        raise ValueError("scope and requested phase disagree")
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_id = bind(out, spec)
        backend = None
        last = None
        openings = {}
        try:
            for phase, deal in tasks(spec):
                if PHASES.index(phase) > PHASES.index(through):
                    break
                if last and last != phase:
                    write_atomic_json(out / "summary.json", audit(out))
                last = phase
                source = openings.get(deal.key) if phase == "order" else None
                stored = read_record(out, spec, phase, deal, source)
                if stored is not None:
                    if phase == "opening":
                        openings[deal.key] = stored
                    continue
                enforce(deadline)
                if spec["kind"] == "model":
                    check_swap_space(before_load=backend is None)
                    if shutil.disk_usage(out).free < 2**30:
                        raise RuntimeError("Open Table reserves 1 GiB of output space")
                if backend is None:
                    backend = backend_factory()
                started = time.monotonic()
                trace = Trace(backend, seed_for(spec["seed"], phase, deal.key), deadline)
                result = perform(phase, deal, trace, source)
                replay = Trace(None, trace.seed, math.inf, trace.events)
                if sha256_json(perform(phase, deal, replay, source)) != sha256_json(result):
                    raise ValueError("game replay failed")
                row = {"id": run_id, "key": deal.key, "phase": phase, "events": trace.events,
                       "seconds": time.monotonic() - started, "outcome": result}
                write_atomic_json(out / phase / (deal.key + ".json"), {**row, "sha256": sha256_json(row)})
                if phase == "opening":
                    openings[deal.key] = result
                if spec["kind"] == "model":
                    print(f"Verified {phase}/{deal.key} {row['seconds']:.1f}s", flush=True)
        except BudgetReached:
            print("Budget reached. Resume with the same directory to repeat the incomplete pair.",
                  file=sys.stderr)
        summary = audit(out)
        write_atomic_json(out / "summary.json", summary)
        return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("plan", "simulate", "collect", "audit"):
        cmd = commands.add_parser(name)
        if name != "plan":
            cmd.add_argument("--out", type=Path, required=True)
        if name != "audit":
            cmd.add_argument("--scope", choices=SCOPES, default="panel")
            cmd.add_argument("--cycles", type=int)
        if name in ("collect", "simulate"):
            cmd.add_argument("--through", choices=PHASES)
            cmd.add_argument("--seed", type=int)
        if name == "collect":
            cmd.add_argument("--snapshot", required=True, type=Path)
            cmd.add_argument("--hours", required=True, type=float)
            cmd.add_argument("--device", choices=("mps", "cpu", "cuda"), default="mps")
            cmd.add_argument("--enable-inference", action="store_true", required=True)
    args = parser.parse_args()
    if args.action == "audit":
        result = audit(args.out)
    else:
        default_cycles = {"panel": 2, "opening": 8}.get(args.scope, 1)
        cycles = args.cycles if args.cycles is not None else default_cycles
        opening = args.scope in OPENING_SCOPES
        if args.action == "plan":
            spec = spec_for(args.scope, cycles, 0, "plan")
            counts = Counter(phase for phase, _ in tasks(spec))
            if opening:
                print(json.dumps({"scope": args.scope, "cycles": cycles, "blocks": counts["opening"],
                                  "order_blocks": counts["order"], "order_views_per_block": 5,
                                  "order_completion_starts_per_view": STOP_CANDIDATES,
                                  "order_after_openings": True, "secrets": 16, "openers_per_block": 2, "sent_per_block": 1,
                                  "suffix_score_paths_per_block": 96, "reader_distributions_per_block": 6,
                                  "edit_at_player": 1, "primary_through_seat": 2,
                                  "cards": list(CARDS) if args.scope == "opening" else ["movies"],
                                  "heads": spec["heads"], "temperature": TEMPERATURE}, indent=2))
                return
            print(json.dumps({"scope": args.scope, "cycles": cycles, "pairs": counts["play"],
                              "rounds": 2 * counts["play"], "separate_probes": counts["probe"],
                              "public_cards": {key: c.all_items() for key, c in CARDS.items()},
                              "treatment": spec["heads"], "temperature": TEMPERATURE}, indent=2))
            return
        args.through = args.through or ("order" if opening else "play")
        if opening != (args.through in ("opening", "order")):
            parser.error("opening is a separate scope")
        seed = args.seed
        if seed is None:
            path = args.out / "manifest.json"
            if path.exists():
                seed = json.loads(path.read_text())["specification"]["seed"]
            else:
                seed = secrets.randbits(128) if args.action == "collect" else 629
        spec = spec_for(args.scope, cycles, seed, "synthetic")
        backend, deadline = Fixture, math.inf
        if args.action == "collect":
            if not math.isfinite(args.hours) or not 0 < args.hours <= 24:
                parser.error("choose a positive budget up to 24 hours")
            seconds = args.hours * 3600
            deadline = time.monotonic() + seconds - min(600, seconds / 10)
            os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
            check_swap_space()
            apply_runtime_guards()
            spec.update(kind="model", device=args.device, software=software_versions(),
                        snapshot=snapshot_hashes(args.snapshot))
            backend = lambda: OpenBackend(args.snapshot, args.device)
        result = execute(args.out, spec, args.through, backend, deadline)
    print(json.dumps(result, indent=2))
    if args.action in ("collect", "simulate") and args.through not in result["completed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
