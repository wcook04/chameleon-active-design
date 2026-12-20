"""Replay all 81 ballots, or measure an edit confined to the vote on a fixed four-seat round."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from chameleon_active_design import sealed_votes as sv
from chameleon_active_design.live_table import deal_for
from scripts.last_word import live_table as live
from scripts.last_word.relay import arms

ARMS = ("clean", "double", "control_53001", "control_53002")
VERSION = "sealed-votes/1"


def read(file):
    return json.loads(file.read_bytes())


def load_game(folder):
    folder = Path(folder)
    settings = read(folder / "settings.json")
    rules = live.Rules(**settings["rules"])
    if rules.players != 4 or rules.match or settings["human"] is not None:
        raise ValueError("need a single four-agent round")
    result = live.run(folder, settings, read_only=True)
    if result.get("incomplete") or len(result["rounds"]) != 1:
        raise ValueError("unfinished round has no binding distribution")
    deal = deal_for(rules, 0)
    journal = live.Journal(folder, settings, read_only=True)
    notes = {}

    def observe(req):
        if req.phase == "speak" and not notes:
            notes.update({s: tuple(v) for s, v in table.notes.items()})
        return journal(req)

    table = live.Table(rules, observe)
    table.run()
    entries = [read(p) for p in journal.calls]
    ballots = [e for e in entries if e["input"]["request"]["phase"] == "vote"]
    if len(ballots) != 4 or not notes:
        raise ValueError("unexpected decision history")
    post = {
        e["input"]["request"]["seat"]: live.Request(**e["input"]["request"])
        for e in ballots
    }
    if set(post) != set(sv.SEATS) or len({tuple(r.public) for r in post.values()}) != 1:
        raise ValueError("mismatched vote views")

    def before(req):
        end = req.public.index("All words are in. Discussion is open.")
        return replace(
            req,
            public=tuple(req.public[: end + 1]) + (req.public[-1],),
            private=notes[req.seat],
        )

    pre = {s: before(r) for s, r in post.items()}
    saved = {}
    for e in ballots:
        r = e["input"]["request"]
        if e["meta"]["provider"] != "qwen":
            raise ValueError("need Qwen choice laws")
        (step,) = e["meta"]["action_steps"]
        if step["ids"] != [15 + int(v) for v in r["choices"]]:
            raise ValueError("saved Qwen seat token map changed")
        saved[r["seat"]] = dict(
            zip(map(int, r["choices"]), step["probability"], strict=True)
        )
    sv.ballot_law(saved)
    return dict(
        post=post,
        pre=pre,
        saved=saved,
        chain=result["chain"],
        deal=deal,
        rules=rules,
        entries=entries,
    )


def follow(game, b):
    """Use the real referee. Force a tied leader to be the hidden player for the catch branch."""
    if b not in sv.BALLOTS:
        raise ValueError("illegal ballot")
    requests = {}
    deal = game["deal"]

    def act(req):
        if req.phase == "vote":
            if live.canon(req.prompt()) != live.canon(game["post"][req.seat].prompt()):
                raise ValueError("could not reconstruct sealed view")
            return live.Answer(str(b[req.seat - 1]))
        requests[req.phase] = req
        if req.phase == "tie":
            return live.Answer(
                str(deal.chameleon)
                if str(deal.chameleon) in req.choices
                else req.choices[0]
            )
        if req.phase == "guess":
            return live.Answer(req.choices[0])
        raise ValueError(req.phase)

    table = live.Table(game["rules"], act)
    table.number = 1
    table.introduce(deal, table.seats)
    view = game["post"][1]
    table.public = list(view.public[:-1])
    table.circle_log = list(view.circle)
    table.notes = {s: list(r.private) for s, r in game["post"].items()}
    table.settle(deal)
    return requests


def known_end(game):
    """A recorded tie and successful rescue already identify those conditional probabilities."""
    from math import prod

    b = tuple(
        int(e["answer"]["text"])
        for e in game["entries"]
        if e["input"]["request"]["phase"] == "vote"
    )
    blind = game["deal"].chameleon
    if blind not in sv.leaders(b):
        return {}
    qs = follow(game, b)
    t = 1.0 if sv.leaders(b) == (blind,) else None
    g = None
    for e in game["entries"]:
        phase = e["input"]["request"]["phase"]
        if phase not in ("tie", "guess"):
            continue
        if qs[phase].prompt() != e["input"]["prompt"]:
            raise ValueError("different continuation")
        meta = e["meta"]
        if meta["provider"] != "qwen":
            raise ValueError("expected Qwen continuation")
        if phase == "tie":
            (step,) = meta["action_steps"]
            if step["ids"] != [15 + s for s in sv.leaders(b)]:
                raise ValueError("wrong tie labels")
            t = step["probability"][step["ids"].index(15 + blind)]
        elif e["answer"]["text"] == game["deal"].secret:
            g = prod(
                step["probability"][step["ids"].index(token)]
                for token, step in zip(
                    meta["tokens"], meta["action_steps"], strict=True
                )
            )
    return {b: (t, g)} if t is not None else {}


def evaluate(engine, req, wanted=None):
    """Exactly reproduce the finite-action token tree, visiting just the true-name branch at rescue."""
    if req.phase not in ("vote", "tie", "guess"):
        raise ValueError("not a finite action")
    guess = req.phase == "guess"
    prompt = engine.context(req.prompt(), "Choice:" if guess else "Choice:\n")
    base = engine.enc(prompt)
    choices = {}
    for name in req.choices:
        full = engine.enc(prompt + (" " if guess else "") + name)
        tail = tuple(full[len(base) :])
        if full[: len(base)] != base or not tail or (not guess and len(tail) != 1):
            raise ValueError("token boundary")
        choices[name] = tail
    paths = list(choices.values())
    if len(set(paths)) != len(paths) or any(
        a != b and b[: len(a)] == a for a in paths for b in paths
    ):
        raise ValueError("ambiguous action")
    if len(base) + 80 > min(int(engine.tok.model_max_length), engine.max_context):
        raise ValueError("context overflow")
    cache, logits = engine.prompt(base)
    steps = []
    target = choices[wanted] if guess else paths[0]
    mass = 1.0
    for pos, token in enumerate(target):
        ids = sorted({path[pos] for path in paths if path[:pos] == target[:pos]})
        scores = logits[np.asarray(ids)]
        probs = live.start_probabilities(scores)
        steps.append(dict(ids=ids, logits=scores.tolist(), p=probs.tolist()))
        mass *= float(probs[ids.index(token)])
        if pos + 1 < len(target):
            logits = engine.predict([[token]], cache)[0, 0]
    law = (
        {wanted: mass}
        if guess
        else {name: float(probs[ids.index(path[0])]) for name, path in choices.items()}
    )
    return dict(
        prompt_hash=live.digest(req.prompt()),
        input_ids_hash=live.digest(list(base)),
        paths=choices,
        steps=steps,
        law=law,
    )


def decode(req, record, wanted=None):
    if record["prompt_hash"] != live.digest(req.prompt()):
        raise ValueError("different observation")
    legal = record["paths"]
    if set(legal) != set(req.choices):
        raise ValueError("wrong alternatives")
    paths = list(legal.values())
    if (
        any(not path for path in paths)
        or len({tuple(p) for p in paths}) != len(paths)
        or any(a != b and b[: len(a)] == a for a in paths for b in paths)
    ):
        raise ValueError("invalid choice paths")
    if not wanted and any(len(p) != 1 for p in paths):
        raise ValueError("multi-token seat")
    target = legal[wanted] if wanted else paths[0]
    product = 1.0
    for i, (token, step) in enumerate(zip(target, record["steps"], strict=True)):
        ids = sorted({p[i] for p in paths if p[:i] == target[:i]})
        expected = live.start_probabilities(step["logits"])
        p = np.asarray(step["p"], dtype=np.float64)
        # Allow last-bit differences in exp() across CPU libraries, then use
        # the recorded probabilities for byte-stable reconstruction.
        if (
            ids != step["ids"]
            or expected.shape != (len(ids),)
            or p.shape != expected.shape
            or np.any(p < 0)
            or np.any(p > 1)
            or not np.allclose(p, expected, rtol=1e-12, atol=0.0)
        ):
            raise ValueError("action law mismatch")
        product *= float(p[ids.index(token)])
    law = (
        {wanted: product}
        if wanted
        else {name: float(p[ids.index(path[0])]) for name, path in legal.items()}
    )
    if law != record["law"]:
        raise ValueError("stored decision probability mismatch")
    return product if wanted else {int(x): v for x, v in law.items()}


def process(game, out, per_table, engine=None):
    """Single implementation of collection, resumption and CPU reconstruction."""
    if type(per_table) != int or not 0 <= per_table <= 81:
        raise ValueError("bad profile budget")
    out = Path(out)
    if engine is not None:
        out.mkdir(parents=True, exist_ok=True, mode=0o700)
    frozen = arms()
    protocol = dict(
        version=VERSION,
        chain=game["chain"],
        budget=per_table,
        arms={k: frozen[k] for k in ARMS},
    )
    manifest = out / "design.json"
    if engine is not None and not manifest.exists():
        live.save(manifest, protocol)
    if live.canon(read(manifest)) != live.canon(protocol):
        raise ValueError("design mismatch")
    files = set()

    def measure(key, req, wanted=None):
        files.add(key + ".json")
        file = out / (key + ".json")
        if not file.exists():
            if engine is None:
                raise ValueError("missing score " + key)
            data = evaluate(engine, req, wanted)
            live.save(file, dict(payload=data, hash=live.digest([protocol, key, data])))
            print("Scored", key, flush=True)
        envelope = read(file)
        if envelope["hash"] != live.digest([protocol, key, envelope["payload"]]):
            raise ValueError("changed score " + key)
        return decode(req, envelope["payload"], wanted)

    blind = game["deal"].chameleon
    rows = {}
    for arm in ARMS:
        from contextlib import nullcontext

        with engine.scaled(arm) if engine is not None else nullcontext():
            rows[arm] = {
                s: measure(arm + "-" + str(s), req) for s, req in game["post"].items()
            }
    anchor = measure("restored", game["post"][1])
    if anchor != rows["clean"][1]:
        raise ValueError("failed restoration of P1 vote")
    error = max(
        abs(rows["clean"][s][v] - x)
        for s, row in game["saved"].items()
        for v, x in row.items()
    )
    if error > 1e-6:
        raise ValueError(f"saved votes differ by {error}")
    pre = {s: measure("before-" + str(s), req) for s, req in game["pre"].items()}
    laws = {k: sv.ballot_law(v) for k, v in rows.items()}
    measured = known_end(game)
    trace = [
        dict(
            ballot="".join(map(str, b)),
            capture=t,
            rescue_given_capture=g,
            source="game",
        )
        for b, (t, g) in measured.items()
    ]
    for _ in range(per_table):
        order = sv.prioritize(laws, blind, measured)
        if not order:
            break
        b = order[0]
        asks = follow(game, b)
        key = "".join(map(str, b))
        if b in measured:
            t = measured[b][0]
        else:
            t = measure("tie-" + key, asks["tie"])[blind] if "tie" in asks else 1.0
        g = (
            measure("guess-" + key, asks["guess"], game["deal"].secret)
            if t > 0
            else None
        )
        measured[b] = (t, g)
        trace.append(
            dict(ballot=key, capture=t, rescue_given_capture=g, source="query")
        )
    if {p.name for p in out.glob("*.json")} - {"design.json", "summary.json"} != files:
        raise ValueError("stray measurements")
    return dict(
        version=VERSION,
        chain=game["chain"],
        card=game["deal"].slug,
        blind=blind,
        before_rows=pre,
        after_rows=rows,
        clean_replay_error=error,
        profiles=trace,
        before=sv.summary({"clean": pre}, blind),
        unresolved=sv.summary(rows, blind),
        after=sv.summary(rows, blind, measured),
    )


def collect(folder, out, actor, per_table=8):
    game = load_game(folder)
    result = process(game, out, per_table, actor.engine)
    if live.canon(process(game, out, per_table)) != live.canon(result):
        raise ValueError("CPU replay mismatch")
    live.save(Path(out) / "summary.json", result)
    return result


def vote_audit(result, dealer):
    """Use a verified in-memory measurement, never its JSON string keys."""
    blind = result["blind"]
    measured = {
        tuple(map(int, m["ballot"])): (m["capture"], m["rescue_given_capture"])
        for m in result["profiles"]
    }
    rows = result["after_rows"]
    return dict(
        timing=sv.timing(result["before_rows"], rows["clean"], blind, measured),
        majority={
            name: sv.majority_bridge(rows["clean"], r, blind)
            for name, r in rows.items()
            if name != "clean"
        },
        dealer_cost={
            arm: sv.dealer_cost(r, blind, dealer, measured) for arm, r in rows.items()
        }
        if dealer == blind
        else None,
        choice_value={
            arm: {s: sv.choice_value(r, blind, s, measured) for s in sv.SEATS}
            for arm, r in rows.items()
            if arm in ("clean", "double")
        },
    )


def text_audit(entries, record):
    """Chronology and conditional log likelihoods. No inference about intent or repair success."""
    from chameleon_active_design.copy_context import pieces
    from scripts.last_word.strict_table import allowed_text

    words = list(zip(record["order"], record["words"], strict=True))
    order = dict(zip(record["order"], range(len(words)), strict=True))
    remarks = []
    for line in entries:
        speaker, sep, message = line.partition(" · ")
        if not sep or not speaker.startswith("P") or " to " not in speaker:
            continue
        seat = int(speaker.split()[0][1:])
        if not message.startswith('"'):
            remarks.append(dict(seat=seat, reference=message))
            continue
        text = json.loads(message)
        tokens = pieces(text)
        mention = {}
        for other, word in words:
            key = pieces(word)
            if key and any(tokens[i : i + len(key)] == key for i in range(len(tokens))):
                mention[word] = (
                    "own"
                    if other == seat
                    else "earlier"
                    if order[other] < order[seat]
                    else "later"
                )
        remarks.append(
            dict(
                seat=seat,
                text=text,
                mentions=mention,
                outside_alphabet=not allowed_text(text),
            )
        )
    return dict(
        remarks=remarks,
        outside_alphabet_words=[w for _, w in words if not allowed_text(w)],
    )


def filtering(entries):
    """Per draft, how much did the mask raise the realized path likelihood?"""
    from math import fsum, log1p

    info = []
    for i, e in enumerate(entries):
        meta = e["meta"]
        if "exclusions" not in meta:
            continue
        req = e["input"]["request"]
        if req["choices"]:
            raise ValueError("finite action was filtered")
        masses = {x["step"]: x["mass"] for x in meta["exclusions"]}
        if len(masses) != len(meta["exclusions"]) or not set(masses) <= set(
            range(len(meta["tokens"]))
        ):
            raise ValueError("invalid filter history")
        if any(not (0 <= x <= 1 + 1e-12) for x in masses.values()):
            raise ValueError("invalid mass")
        increment = (
            None
            if any(x >= 1 for x in masses.values())
            else -fsum(log1p(-x) for x in masses.values())
        )
        info.append(
            dict(
                call=i,
                phase=req["phase"],
                seat=req["seat"],
                attempt=req["attempt"],
                first_mass=masses.get(0, 0.0),
                max_mass=max(masses.values(), default=0.0),
                path_lift_nats=increment,
                filtered_log_probability=fsum(meta["logp"]),
            )
        )
    return info


def diagnose(folder, out=None):
    """Replay a complete or interrupted trial and optionally verify the intervention."""
    folder = Path(folder)
    settings = read(folder / "settings.json")
    if settings["rules"]["match"]:
        raise ValueError("diagnosis expects a single deal")
    data = live.run(folder, settings, read_only=True)
    entries = [read(f) for f in sorted((folder / "calls").glob("*.json"))]
    report = dict(
        table=live.audit(folder, data),
        protocol=settings.get("policy", settings["version"]),
        chain=data["chain"],
        filtering=filtering(entries),
    )
    if data.get("incomplete"):
        if out is not None:
            raise ValueError("no probes on an unfinished game")
        return report
    (record,) = data["rounds"]
    report.update(text_audit(data["public"], record), result=record)
    if out is not None:
        out = Path(out)
        result = process(load_game(folder), out, read(out / "design.json")["budget"])
        if live.canon(result) != live.canon(read(out / "summary.json")):
            raise ValueError("summary mismatch")
        report.update(vote_audit(result, record["dealer"]))
        if (out / "reading" / "report.json").exists():
            law = reading_check(folder, out)["law"]
            report["ranking"] = {
                i: sv.ranking_check(p, law["most_named"][i])
                for i, p in law["least_named"].items()
            }
    return report


READINGS = ("least", "least_named", "most_named", "least_named_double")


def reading_request(req, condition):
    """Ask only an informed player. All facts repeated here were visible at its seat."""
    if req.phase != "vote" or not req.known_item or condition not in READINGS:
        raise ValueError("expected an informed vote and a known condition")
    who = "most" if condition == "most_named" else "least"
    detail = (
        "" if condition == "least" else " Your secret item is " + req.known_item + "."
    )
    return replace(
        req,
        task="You are an informed player."
        + detail
        + " Of the other players, who was "
        + who
        + " likely to have known the secret when they gave their own word?",
    )


def reading_check(folder, out, engine=None):
    """Optional, post-game instruction controls. Never publish or score a 'most' answer as a vote."""
    from contextlib import nullcontext

    out = Path(out)
    game = load_game(folder)
    primary = process(game, out, read(out / "design.json")["budget"])
    if live.canon(primary) != live.canon(read(out / "summary.json")):
        raise ValueError("summary mismatch")
    blind = primary["blind"]
    informed = sv.OPTIONS[blind]
    folder = out / "reading"
    if engine is not None:
        folder.mkdir(exist_ok=True, mode=0o700)
    plan = {
        "version": "reading/1",
        "chain": game["chain"],
        "primary": live.digest(primary),
        "conditions": READINGS,
        "heads": arms()["double"],
    }

    def score(key, req):
        path = folder / (key + ".json")
        if not path.exists():
            if engine is None:
                raise ValueError("missing reading " + key)
            record = evaluate(engine, req)
            live.save(path, dict(payload=record, hash=live.digest([plan, key, record])))
            print("Reading", key, flush=True)
        data = read(path)
        if data["hash"] != live.digest([plan, key, data["payload"]]):
            raise ValueError("reading mismatch")
        return decode(req, data["payload"])

    law = {}
    for mode in READINGS:
        arm = "double" if mode == "least_named_double" else "clean"
        with engine.scaled(arm) if engine is not None else nullcontext():
            law[mode] = {
                s: score(mode + "-" + str(s), reading_request(game["post"][s], mode))
                for s in informed
            }
    if (
        score("restored", game["post"][informed[0]])
        != primary["after_rows"]["clean"][informed[0]]
    ):
        raise ValueError("reading restore failed")
    expected = {
        mode + "-" + str(s) + ".json" for mode in READINGS for s in informed
    } | {"restored.json", "report.json"}
    if {p.name for p in folder.glob("*.json")} - expected:
        raise ValueError("stray readings")
    base = primary["after_rows"]["clean"]
    # The hidden player's real vote distribution remains unchanged in every comparison.
    vote = {
        "clean": base,
        **{m: {**base, **law[m]} for m in READINGS if m != "most_named"},
    }
    measured = {
        tuple(map(int, m["ballot"])): (m["capture"], m["rescue_given_capture"])
        for m in primary["profiles"]
    }
    target = sv.changes(
        sv.ballot_law(vote["least_named_double"]), sv.ballot_law(vote["least_named"])
    )
    original = sv.roles(base, primary["after_rows"]["double"], blind)["informed_only"]
    results = dict(
        plan=plan,
        law=law,
        polarity={
            s: law["least_named"][s][blind] - law["most_named"][s][blind]
            for s in informed
        },
        comparisons=sv.summary(vote, blind, measured),
        named_edit=sv.envelopes(target, blind, measured),
        edit_interaction=sv.envelopes(sv.changes(target, original), blind, measured),
    )
    if engine is not None:
        live.save(folder / "report.json", results)
    if live.canon(results) != live.canon(read(folder / "report.json")):
        raise ValueError("reading report mismatch")
    return results


def finish_table(folder, out, engine=None):
    """Complete every reachable continuation, and cross the wording with new edits.

    A separate archive keeps the original eight-profile analysis intact.
    """
    from contextlib import nullcontext

    out = Path(out)
    primary = read(out / "summary.json")
    reading = reading_check(folder, out)
    game = load_game(folder)
    c = primary["blind"]
    seats = sv.OPTIONS[c]
    base = game["saved"]
    destination = out / "complete"
    if engine is not None:
        destination.mkdir(exist_ok=True, mode=0o700)
    tests = {
        "named_control_53001": ("least_named", "control_53001"),
        "named_control_53002": ("least_named", "control_53002"),
        "unnamed_double": ("least", "double"),
        "most_double": ("most_named", "double"),
    }
    plan = dict(
        version="all-ballots/1",
        primary=live.digest(primary),
        reading=live.digest(reading),
        tests=tests,
    )
    files = set()

    def score(key, req, wanted=None):
        file = destination / (key + ".json")
        files.add(file.name)
        if not file.exists():
            if engine is None:
                raise ValueError("missing decision " + key)
            rec = evaluate(engine, req, wanted)
            live.save(file, dict(payload=rec, hash=live.digest([plan, key, rec])))
            print("Completed", key, flush=True)
        env = read(file)
        if env["hash"] != live.digest([plan, key, env["payload"]]):
            raise ValueError("different decision " + key)
        return decode(req, env["payload"], wanted)

    additional = {}
    for name, (instruction, arm) in tests.items():
        with engine.scaled(arm) if engine is not None else nullcontext():
            additional[name] = {
                s: score(
                    name + "-" + str(s), reading_request(game["post"][s], instruction)
                )
                for s in seats
            }
    if score("restored", game["post"][1]) != base[1]:
        raise ValueError("weights differ from original game")
    measured = {
        tuple(map(int, m["ballot"])): (m["capture"], m["rescue_given_capture"])
        for m in primary["profiles"]
    }
    for b in sv.BALLOTS:
        leaders = sv.leaders(b)
        if c not in leaders:
            continue
        t, g = measured.get(b, (None, None))
        if t is not None and (g is not None or t == 0):
            continue
        reqs = follow(game, b)
        suffix = "".join(map(str, b))
        if t is None:
            t = score("tie-" + suffix, reqs["tie"])[c] if len(leaders) > 1 else 1.0
        if t > 0 and g is None:
            g = score("guess-" + suffix, reqs["guess"], game["deal"].secret)
        measured[b] = (t, g)
    if {p.name for p in destination.glob("*.json")} - {"report.json"} != files:
        raise ValueError("unexpected continuation files")
    original = {
        name: {int(i): {int(j): p for j, p in row.items()} for i, row in rows.items()}
        for name, rows in primary["after_rows"].items()
    }
    arms = {
        **original,
        **{
            k: {**base, **rows}
            for k, rows in {**reading["law"], **additional}.items()
            if not k.startswith("most")
        },
    }
    arms["informed_double"] = {**original["double"], c: base[c]}
    law = {name: sv.ballot_law(v) for name, v in arms.items()}

    def diff(a, b):
        return sv.changes(law[a], law[b])

    target = diff("least_named_double", "least_named")
    contrasts = {
        "named": target,
        "unnamed": diff("unnamed_double", "least"),
        "original": diff("informed_double", "clean"),
        "item_interaction": sv.changes(target, diff("unnamed_double", "least")),
        "question_interaction": sv.changes(target, diff("informed_double", "clean")),
    }
    for k in ("named_control_53001", "named_control_53002"):
        contrasts[k] = diff(k, "least_named")
        contrasts["target_minus_" + k] = diff("least_named_double", k)
    full = sv.summary(arms, c, measured)
    for name, level in full["levels"].items():
        for metric, (lo, hi) in level["bounds"].items():
            if abs(hi - lo) > 1e-12:
                raise ValueError("unmeasured terminal event")
            old = (
                primary["after"]["levels"]
                if name in original
                else reading["comparisons"]["levels"]
            )
            if name in old:
                left, right = old[name]["bounds"][metric]
                if not left - 1e-10 <= lo <= right + 1e-10:
                    raise ValueError("outside original bounds")
    result = dict(
        plan=plan,
        additional=additional,
        after=full,
        continuations={"".join(map(str, b)): z for b, z in measured.items()},
        effects={key: sv.envelopes(w, c, measured) for key, w in contrasts.items()},
        ranking_after_double={
            s: sv.ranking_check(
                reading["law"]["least_named_double"][s], additional["most_double"][s]
            )
            for s in seats
        },
        dealer={
            name: sv.dealer_cost(rows, c, game["rules"].dealer, measured)
            for name, rows in arms.items()
        }
        if c == game["rules"].dealer
        else None,
    )
    if engine is not None:
        live.save(destination / "report.json", result)
    if live.canon(result) != live.canon(read(destination / "report.json")):
        raise ValueError("completed report mismatch")
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "action",
        choices=(
            "bounds",
            "collect",
            "verify",
            "diagnose",
            "reading",
            "verify-reading",
            "complete",
            "verify-complete",
        ),
    )
    cli.add_argument("--game", required=True, type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--profiles", type=int, default=8)
    cli.add_argument("--enable-inference", action="store_true")
    args = cli.parse_args()
    if args.action == "diagnose":
        result = diagnose(args.game, args.out)
    elif args.action == "bounds":
        game = load_game(args.game)
        result = sv.summary(
            {"clean": game["saved"]}, game["deal"].chameleon, known_end(game)
        )
    elif not args.out:
        cli.error("missing --out")
    elif args.action in ("complete", "verify-complete"):
        if args.action == "complete" and not args.enable_inference:
            cli.error("collection needs --enable-inference")
        result = finish_table(
            args.game,
            args.out,
            live.Qwen().engine if args.action == "complete" else None,
        )
        if args.action == "verify-complete":
            print("Verified every reachable terminal outcome and wording control.")
            return
    elif args.action in ("reading", "verify-reading"):
        if args.action == "reading" and not args.enable_inference:
            cli.error("collection needs --enable-inference")
        result = reading_check(
            args.game,
            args.out,
            live.Qwen().engine if args.action == "reading" else None,
        )
        if args.action == "verify-reading":
            print("Verified all private instruction controls.")
            return
    elif args.action == "collect":
        if not args.enable_inference:
            cli.error("collection needs --enable-inference")
        result = collect(args.game, args.out, live.Qwen(), args.profiles)
    else:
        budget = read(args.out / "design.json")["budget"]
        result = process(load_game(args.game), args.out, budget)
        if live.canon(result) != live.canon(read(args.out / "summary.json")):
            raise ValueError("summary mismatch")
        print("Verified all 81 ballots and measured continuations.")
        return
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
