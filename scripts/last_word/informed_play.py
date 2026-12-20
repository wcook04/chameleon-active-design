"""Audit the archived cell pilot or rehearse the informed-speaker experiment on CPU."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import random
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from chameleon_active_design.free_play import CARDS, display, filter_secrets, seed_for
from chameleon_active_design.informed_play import (
    POLICIES, PUBLIC, decision_gain, pair_success, prefix_scores, reader_prompt, speaker_prompt, surviving_rival,
)
from chameleon_active_design.relay_table import play_ending
from scripts.last_word.open_table import Fixture, Trace, check_score, integrated_payoffs

ARCHIVE = ROOT / "results/data/cell_pilot.json"
DIGEST = "4c15d2928ccd24b4ed058e2b06e43eb150d7b20ad3da56d27484e8bfbaa447d6"
CUES = ("pepperoni", "crust", "birthday", "buttercream")


def path_masses(view, record, stage, stop):
    """Add disjoint terminated token paths for measured variants of each word."""
    paths, scores = view[stage], record[stage]
    if paths.keys() != scores.keys() or len(set(map(tuple, paths.values()))) != len(paths):
        raise ValueError("changed or duplicate response paths")
    by_word = defaultdict(list)
    for label, path in paths.items():
        logs = scores[label]
        if (not path or path[-1] != stop or stop in path[:-1] or len(path) != len(logs)
                or any(not math.isfinite(x) or x > 1e-9 for x in logs)):
            raise ValueError("invalid terminated score")
        by_word[label.strip(" *").casefold()].append(math.exp(math.fsum(logs)))
    result = {w: math.fsum(xs) for w, xs in by_word.items()}
    if math.fsum(result.values()) > 1 + 1e-8:
        raise ValueError("response mass exceeds one")
    return result


def archive_rows():
    data = ARCHIVE.read_bytes()
    if sha256(data).hexdigest() != DIGEST:
        raise ValueError("changed cell pilot archive")
    doc = json.loads(data)
    manifest, scores = doc["manifest"], doc["scores"]
    audit = scores["audit"]
    if not (audit["same"] and audit["restored"] == 24 and 0 <= audit["tv"] < .001):
        raise ValueError("missing restoration check")
    views, arms = manifest["views"], manifest["arms"]
    keys = {v["label"] + "-" + arm for v in views for arm in arms}
    if len(views) != 88 or len(keys) != 352 or keys != scores["result"].keys():
        raise ValueError("incomplete pilot")
    for v in views:
        items = [w.casefold() for w in v["cells"].values()]
        i = v["side"]
        actual = items.index(v["names"][i].casefold())
        for arm in arms:
            record = scores["result"][v["label"] + "-" + arm]
            private, public = (path_masses(v, record, stage, manifest["stop"])
                               for stage in ("private", "speech"))
            if set(private) != set(items) or len(private) != 16:
                raise ValueError("missing board item")
            q = [private[x] for x in items]
            yield {"arm": arm, "layout": v["layout"], "panel": v["panel"],
                   "reverse": v["reverse"], "cue": v["words"][0],
                   "target_name": items[actual], "top": items[q.index(max(q))],
                   "coordinate": public[v["pair"][1 - i].casefold()],
                   "serial": public[v["printed"][1 - i].casefold()],
                   "spoken_target": public[items[actual]],
                   "heard": math.fsum(public[w.casefold()] for w in v["words"]),
                   "bread": public.get("bread", 0.), "private_bread": private.get("bread"),
                   "private_cake": private.get("cake"), **prefix_scores(q, actual)}


def means(rows, fields):
    return {f: math.fsum(r[f] for r in rows) / len(rows) for f in fields}


def audit_pilot():
    rows = list(archive_rows())
    results = {}
    for arm in dict.fromkeys(r["arm"] for r in rows):
        food = [r for r in rows if r["arm"] == arm and r["cue"] in CUES]
        groups = {c: {r["layout"]: r for r in food if r["cue"] == c} for c in CUES}
        if len(food) != 80 or any(len(g) != 20 or g.keys() != groups[CUES[0]].keys()
                                  for g in groups.values()):
            raise ValueError("unmatched histories")
        original = [r for r in food if r["cue"] in ("pepperoni", "birthday")]
        displaced = [r for r in original if r["panel"] in ("fish", "soup")]
        anchors = [r for r in original if r["panel"] == "anchor"]
        metrics = ("coordinate", "serial", "spoken_target", "heard", "target")
        summary = {"displaced": means(displaced, metrics)}
        for rev in (0, 1):
            summary[f"anchor_{rev}"] = means([r for r in anchors if r["reverse"] == rev], metrics)
        for c, g in groups.items():
            summary[c] = {**means(g.values(), ("target", "given_board", "coverage", "two_live", "bread")),
                          "top_counts": dict(Counter(r["top"] for r in g.values())),
                          "printed": g["anchor-000"]["target"],
                          "printed_private_top": g["anchor-000"]["top"],
                          "printed_public_bread": g["anchor-000"]["bread"],
                          "printed_private_bread": g["anchor-000"]["private_bread"],
                          "printed_private_cake": g["anchor-000"]["private_cake"]}
        for a, b in (("pepperoni", "crust"), ("birthday", "buttercream")):
            paired = [(x, groups[b][k]) for k, x in groups[a].items()]
            # Even granting all unscored mass to the second response.
            lower = [x["target"] - (y["target"] + 1 - y["coverage"]) for x, y in paired]
            summary[a + "_to_" + b] = {
                "pairs": len(paired),
                "lower_target": sum(y["target"] < x["target"] for x, y in paired),
                "higher_two_live": sum(y["two_live"] > x["two_live"] for x, y in paired),
                "mean_drop": summary[a]["target"] - summary[b]["target"],
                "worst_case_mean_drop": math.fsum(lower) / len(paired),
                "robust_decreases": sum(v > 0 for v in lower)}
        results[arm] = summary
    return results


def exact_pair_game(size=16, turns=3):
    """Enumerate equiprobable worlds. Only the unordered pairs are visible."""
    if not 2 <= size <= 16 or not 1 <= turns <= 3:
        raise ValueError("enumerator limited to three turns on the game board")
    histories = defaultdict(Counter)
    worlds = 0
    for secret in range(size):
        for others in product([i for i in range(size) if i != secret], repeat=turns):
            seen = tuple(tuple(sorted((secret, i))) for i in others)
            histories[seen][secret] += 1
            worlds += 1
    hits = sum(max(counts.values()) for counts in histories.values())
    if not math.isclose(hits / worlds, pair_success(turns, size=size)):
        raise ValueError("pair game differs from formula")
    return {"hits": hits, "worlds": worlds, "success": hits / worlds}


def observer(trace, card, spoken, actual):
    items = card.all_items()
    user = reader_prompt(card, spoken)
    record = trace.event(["reader", user, "Item:", items],
                         lambda: trace.backend.score(user, "Item:", items))
    check_score(record, items)
    q = [math.exp(x) for x in record["log_weights"]]
    return {**prefix_scores(q, actual), "masses": q, "probabilities": record["probabilities"]}


def ending(trace, card, secret, spoken):
    """Use the existing discussion, vote, tie and rescue protocol after all four words."""
    calls = Counter()
    rescue = []

    def stream(user, kind):
        seat = int(user.split("Player ", 1)[1][0])
        calls[seat, kind] += 1
        return ["ending", seat, kind, calls[seat, kind]]

    def choose(user, choices):
        kind = ("floor" if choices[0] == "SPEAK" else "rescue" if len(choices) == 16
                else "tie" if "As dealer, choose" in user.rsplit("\n\n", 1)[-1] else "vote")
        q = trace.probabilities(user, choices)
        if kind == "rescue":
            rescue.append(q[choices.index(secret)])
        rng = np.random.default_rng(seed_for(trace.seed, stream(user, kind)))
        return choices[int(rng.choice(len(q), p=q))]

    def speak(user, cap):
        if cap != 40:
            raise ValueError("unexpected discussion budget")
        return trace.text(user, stream(user, "speech"), chat=True)["raw"].strip()

    result = play_ending(card, secret, tuple(spoken), random.Random(seed_for(trace.seed, "chair")),
                         speak, choose, chameleon=4, assigned_opener=False, public_deal=PUBLIC)
    if len(rescue) != int(result["caught"]):
        raise ValueError("rescue must occur exactly when caught")
    mass = rescue[0] if rescue else None
    points = integrated_payoffs({"correct_rescue_mass": mass}, speaker_is_chameleon=False)
    return {"result": result, "correct_rescue_mass": mass,
            "expected_informed_points_given_vote": points["speaker"],
            "expected_chameleon_points_given_vote": points["chameleon"]}


def trial(trace, card, secret, policy, *, raw_observer=False):
    """One sequential round. Probe fresh copies only after completing the whole game."""
    items = card.all_items()
    actual = items.index(secret)
    paths, words, spoken = [], [], []
    for seat in range(1, 5):
        user = speaker_prompt(card, seat, None if seat == 4 else secret, spoken, policy)
        path = trace.text(user, ["word", seat])
        paths.append(path)
        words.append(display(path["raw"], path["capped"]))
        spoken.append(words[-1]["word"])
    result = ending(trace, card, secret, spoken)
    reader = [observer(trace, card, spoken[:t], actual) for t in range(4)]
    result.update(card=card.slug, secret=secret, policy=policy, items=list(items), words=words,
                  reader=reader, survival=surviving_rival([r["masses"] for r in reader[1:]], actual))
    if raw_observer:
        rows = []
        for seat, path in enumerate(paths[:3], 1):
            likelihoods = []
            for j, item in enumerate(items):
                user = speaker_prompt(card, seat, item, spoken[:seat-1], policy)
                score = path if j == actual else trace.text(
                    user, ["forced", seat, j], forced=path["tokens"])
                likelihoods.append(score["logp"])
            rows.append(likelihoods)
        result["path_observer"] = filter_secrets(rows, actual)
        prior = [1 / len(items)] * len(items)
        for step in result["path_observer"]:
            step["decision_gain"] = decision_gain(prior, step["posterior"])
            prior = step["posterior"]
        result["path_survival"] = surviving_rival(
            [r["posterior"] for r in result["path_observer"]], actual)
    return result


def contrast(rounds):
    """Paired differences. Positive means more of the named quantity in the first policy."""
    out = {}
    for a, b in (("first", "usual"), ("shared", "local"), ("shared", "first"), ("shared", "usual")):
        x, y = rounds[a], rounds[b]
        if (x["card"], x["secret"], x["reader"][0]) != (y["card"], y["secret"], y["reader"][0]):
            raise ValueError("unpaired deals or blind reader changed")
        if a == "shared" and b != "usual" and (
                x["words"][0] != y["words"][0] or x["reader"][1] != y["reader"][1]):
            raise ValueError("opening mismatch")
        cx, cy = x["result"]["caught"], y["result"]["caught"]
        vx, vy = (r["expected_informed_points_given_vote"] for r in (x, y))
        out[a + "_minus_" + b] = {
            **{f"target_{t}": x["reader"][t]["target"] - y["reader"][t]["target"]
               for t in range(1, 4)},
            "persistent": x["survival"]["persistent"] - y["survival"]["persistent"],
            "caught": int(cx) - int(cy), "informed_points": vx - vy,
            "one_capture_points": (vx - vy) if cx != cy else 0.,
            "both_caught_points": (vx - vy) if cx and cy else 0.}
    return out


def rehearse():
    """Software check only. No model or external state."""
    count = 0
    for slug in ("food", "countries_01"):
        card = CARDS[slug]
        for idx, secret in enumerate(card.all_items()):
            seed = seed_for(20261213, slug, idx)
            rounds = {}
            for policy in POLICIES:
                trace = Trace(Fixture(), seed, math.inf)
                row = trial(trace, card, secret, policy, raw_observer=idx == 0)
                replay = Trace(None, seed, math.inf, saved=trace.events)
                check = trial(replay, card, secret, policy, raw_observer=idx == 0)
                if check != row or replay.position != len(trace.events):
                    raise ValueError("incomplete replay")
                rounds[policy] = row
                count += 1
            contrast(rounds)
    return {"fixture_rounds_replayed": count, "model_calls": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "pairs", "rehearse"))
    action = parser.parse_args().action
    if action == "pairs":
        report = [exact_pair_game(turns=t) for t in (1, 2, 3)]
    elif action == "audit":
        report = audit_pilot()
    else:
        report = rehearse()
    print(json.dumps(report, indent=2, allow_nan=False))
