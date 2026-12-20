"""Freeze and audit the Chameleon seat crossover. Inference is opt-in only."""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from chameleon_active_design import sealed_votes as sv
from chameleon_active_design import seat_crossover as sc
from chameleon_active_design.live_table import Request, quoted
from scripts.last_word import live_table as live
from scripts.last_word import sealed_votes as replay

ARCHIVE = ("food", "countries_02")
ARMS = replay.ARMS
VERSION = "seat-crossover/1"
# Missing in the old environment file. Pin the locally cached Qwen3-4B shards
# independently using the Hub download metadata at revision 1cfa9a720891.
SHARDS = {
    f"model-{i:05d}-of-00003.safetensors": digest
    for i, digest in enumerate(
        (
            "328a91d3122359d5547f9d79521205bc0a46e1f79a792dfe650e99fc2d651223",
            "6cd087b316306a68c562436b5492edbcf6e16c6dba3a1308279caa5a58e21ca5",
            "e4bf436957184f4eeb86a80e9db394503f1f56446b2e6b7edeac5b81470f4ca1",
        ),
        start=1,
    )
}


def logits(req, record):
    """Verify the archived tree, then key by seat, never by storage order."""
    replay.decode(req, record)
    (step,) = record["steps"]
    if record["paths"] != {v: [15 + int(v)] for v in req.choices}:
        raise ValueError("changed digit encoding")
    return {
        int(k): float(step["logits"][step["ids"].index(token)])
        for k, (token,) in record["paths"].items()
    }


def archive_data(folder):
    """Rebuild both completed tables, including all continuation and prompt hashes."""
    data = {}
    for card in ARCHIVE:
        source = folder / "english" / card
        saved = folder / "english-probes" / card
        report = replay.finish_table(source, saved)
        game = replay.load_game(source)
        m = replay.read(saved / "summary.json")
        c = m["blind"]
        observers = sv.OPTIONS[c]
        requests = {i: game["post"][i] for i in observers}

        def matrix(directory, condition, question, requests=requests, saved=saved):
            result = []
            for i, r in requests.items():
                req = replay.reading_request(r, question)
                if tuple(map(int, req.choices)) != sv.OPTIONS[i]:
                    raise ValueError("archive list no longer sorted")
                rec = replay.read(saved / directory / f"{condition}-{i}.json")[
                    "payload"
                ]
                row = logits(req, rec)
                result.append([row[j] for j in sv.OPTIONS[i]])
            return np.array(result)

        least = matrix("reading", "least_named", "least_named")
        most = matrix("reading", "most_named", "most_named")
        edited = matrix("reading", "least_named_double", "least_named")
        opposite = matrix("complete", "most_double", "most_named")
        y = opposite - most
        y -= y.mean(axis=1, keepdims=True)
        X = np.array([[np.eye(4)[j - 1] for j in sv.OPTIONS[i]] for i in observers])
        X -= X.mean(axis=1, keepdims=True)
        offsets = np.linalg.lstsq(X.reshape(9, 4), y.ravel(), rcond=None)[0]
        data[card] = {
            "c": c,
            "observers": observers,
            "requests": requests,
            "chain": game["chain"],
            "least": least,
            "most": most,
            "edited": edited,
            "opposite": opposite,
            "slot": y.mean(axis=0),
            "digit": offsets,
            "projected": X @ offsets,
            "blind": {int(j): v for j, v in m["after_rows"]["clean"][str(c)].items()},
            "cont": {tuple(map(int, k)): v for k, v in report["continuations"].items()},
        }
    return data


def retrospective(data):
    out = {}
    for name, a in data.items():
        (other,) = (n for n in data if n != name)

        def estimate(z, a=a):
            rows = {
                i: dict(
                    zip(
                        sv.OPTIONS[i],
                        map(float, sc.start_probabilities(row)),
                        strict=True,
                    )
                )
                for i, row in zip(a["observers"], z, strict=True)
            }
            rows[a["c"]] = a["blind"]
            h = sv.summary({"clean": rows}, a["c"], a["cont"])["levels"]["clean"]
            lo, hi = h["bounds"]["catch"]
            if abs(lo - hi) > 1e-12:
                raise ValueError("unfinished ballot profiles")
            return {"capture": lo, "informed": h["votes"]["mean_informed"]}

        l = a["least"]
        out[name] = {
            "chain": a["chain"],
            "slot": a["slot"].tolist(),
            "digit": a["digit"].tolist(),
            "clean": estimate(l),
            "own_slot": estimate(l + a["slot"]),
            "other_slot": estimate(l + data[other]["slot"]),
            "own_digit": estimate(l + a["projected"]),
            "double": estimate(a["edited"]),
        }
    f = data["food"]

    def contrast(z, i, k, r):
        def margin(seat):
            digits = sv.OPTIONS[seat]
            row = z[f["observers"].index(seat)]
            return row[digits.index(1)] - row[digits.index(r)]

        if any(sv.OPTIONS[i].index(j) != sv.OPTIONS[k].index(j) for j in (1, r)):
            raise ValueError("unmatched display slots")
        return float(margin(i) - margin(k))

    g = [
        {
            "voters": [i, k],
            "r": r,
            "question": x,
            "clean": contrast(f[x], i, k, r),
            "double": contrast(f[y], i, k, r),
        }
        for i, k, r, x, y in [
            (2, 3, 4, "least", "edited"),
            (3, 4, 2, "least", "edited"),
            (2, 3, 4, "most", "opposite"),
        ]
    ]
    slope = sum(d["double"] for d in g[:2]) / sum(d["clean"] for d in g[:2])
    errors = [d["double"] - slope * d["clean"] for d in g[:2]]
    if errors[0] * errors[1] > 0 or min(d["clean"] for d in g[:2]) <= 0 or slope < 0:
        raise ValueError("recheck minimax calculation")
    out["food"].update(
        contrasts=g, minimax_gain=slope, minimax_error=max(map(abs, errors))
    )
    return out


def panel():
    """The scoring key never enters the model prompt."""
    for scene in sc.SCENES:
        for index, (identity, display) in enumerate(sc.LAYOUTS):
            prefix = f"{scene.card}-{index}"
            for j, (s, w, q) in enumerate(sc.CELLS):
                req, key = sc.trial(scene, identity, display, s, w, q)
                r = replay.reading_request(
                    req, "least_named" if q == 1 else "most_named"
                )
                yield f"{prefix}-vote{j}", "observer", r, key
            req, key = sc.trial(scene, identity, display, -1, 1, 1)
            for j, (seat, word) in enumerate([req.circle[0], req.circle[-1]]):
                task = f"Who gave the exact word {quoted(word)}? Use the public record."
                yield (
                    f"{prefix}-lookup{j}",
                    "lookup",
                    replace(req, task=task),
                    {
                        "card": scene.card,
                        "identity": identity,
                        "display": display,
                        "answer": seat,
                    },
                )


def plan(archive):
    rows = {}

    def add(name, panel, req, key):
        if name in rows or set(map(int, req.choices)) != set(sv.OPTIONS[req.seat]):
            raise ValueError("duplicate ID or illegal vote")
        rows[name] = {
            "panel": panel,
            "request": asdict(req),
            "prompt": req.prompt(),
            "key": key,
        }

    for name, kind, r, key in panel():
        add(name, kind, r, key)
    for card, a in archive.items():
        for i, req in a["requests"].items():
            for q, d in product(sc.SIGNS, repeat=2):
                r = replay.reading_request(
                    req, "least_named" if q == 1 else "most_named"
                )
                if d < 0:
                    r = replace(r, choices=tuple(reversed(r.choices)))
                add(
                    f"anchor-{card}-{i}-{q}-{d}",
                    "anchor",
                    r,
                    {"card": card, "voter": i, "q": q, "display": d, "blind": a["c"]},
                )
    heads = replay.arms()
    return {
        "version": VERSION,
        "model": "Qwen3-4B BF16",
        "temperature": sc.TEMPERATURE,
        "prefix": "Choice:\n",
        "arms": {a: heads[a] for a in ARMS},
        "chains": {k: v["chain"] for k, v in archive.items()},
        "rows": rows,
    }


def anchors(archive, observed):
    """Use all three informed observers, preserving the same clean outsider and judge."""
    result = {}
    for name, a in archive.items():
        c = a["c"]
        levels = {}
        for arm in ARMS:
            by_display = {}
            for d in sc.SIGNS:
                rows = {c: a["blind"]}
                for i in a["observers"]:
                    z = observed[name, i, 1, d, arm]
                    rows[i] = dict(
                        zip(
                            sv.OPTIONS[i],
                            map(
                                float,
                                sc.start_probabilities([z[j] for j in sv.OPTIONS[i]]),
                            ),
                            strict=True,
                        )
                    )
                lo, hi = sv.summary({"clean": rows}, c, a["cont"])["levels"]["clean"][
                    "bounds"
                ]["catch"]
                if abs(lo - hi) > 1e-12:
                    raise ValueError("incomplete archive")
                by_display["original" if d == 1 else "reversed"] = lo
            for q, question in [(1, "least"), (-1, "most")]:

                def gap(i, d, name=name, q=q, arm=arm):
                    v = observed[name, i, q, d, arm]
                    j, k = sv.OPTIONS[i][::2]
                    return (v[j] - v[k]) / sc.TEMPERATURE

                by_display["slot_" + question] = float(
                    np.mean([(gap(i, 1) - gap(i, -1)) / 2 for i in a["observers"]])
                )
            levels[arm] = by_display
        result[name] = {}
        for arm, v in levels.items():
            delta = {k: x - levels["clean"][k] for k, x in v.items()}
            result[name][arm] = {
                "level": v,
                "delta": delta,
                "average_gain": (delta["original"] + delta["reversed"]) / 2,
                "order_interaction": (delta["original"] - delta["reversed"]) / 2,
            }
    return result


def analyse(design, archive, scores):
    """All arms or no summary. Each response is a seat-keyed raw logit vector."""
    panels = {}
    lookups = {}
    observed = {}
    checks = []
    for arm in ARMS:
        grouped = defaultdict(dict)
        retrieval = []
        if set(scores[arm]) != set(design["rows"]):
            raise ValueError("incomplete or extra rows")
        for name, row in design["rows"].items():
            key = row["key"]
            v = scores[arm][name]
            if set(v) != set(map(int, row["request"]["choices"])) or not all(
                np.isfinite(x) for x in v.values()
            ):
                raise ValueError("malformed logits")
            if row["panel"] == "lookup":
                answer = key["answer"]
                retrieval.append(
                    {
                        "name": name,
                        "answer": answer,
                        "correct": bool(
                            v[answer] > max(x for j, x in v.items() if j != answer)
                        ),
                    }
                )
            elif row["panel"] == "anchor":
                card, i, q, d = (key[k] for k in ("card", "voter", "q", "display"))
                observed[card, i, q, d, arm] = v
                if d == 1 and arm in ("clean", "double"):
                    a = archive[card]
                    matrix = a[
                        ("least" if q == 1 else "most")
                        if arm == "clean"
                        else ("edited" if q == 1 else "opposite")
                    ]
                    expected = matrix[a["observers"].index(i)]
                    checks.append(
                        {
                            "name": name,
                            "arm": arm,
                            "max_error": float(
                                max(
                                    abs(v[j] - x)
                                    for j, x in zip(
                                        sv.OPTIONS[i], expected, strict=True
                                    )
                                )
                            ),
                        }
                    )
            else:
                tag = f"{key['card']}:{key['identity']}:{key['display']}"
                grouped[tag][key["s"], key["w"], key["q"]] = [
                    v[key[k]] for k in ("left", "right", "third")
                ]
        panels[arm] = {k: sc.block(v) for k, v in grouped.items()}
        hits = {
            str(i): sum(x["correct"] for x in retrieval if x["answer"] == i)
            for i in (1, 4)
        }
        lookups[arm] = {
            "hits": hits,
            "passed": min(hits.values()) >= 11,
            "rows": retrieval,
        }
    if len(checks) != 24 or any(len(blocks) != 12 for blocks in panels.values()):
        raise ValueError("expected both old games and three complete cards")
    per_card = {
        s.card: sc.comparison(
            {
                a: {k: v for k, v in blocks.items() if k.startswith(s.card + ":")}
                for a, blocks in panels.items()
            }
        )
        for s in sc.SCENES
    }
    # The card being scored cannot tune its own confidence correction.
    for card, report in per_card.items():
        training = sc.comparison(
            {
                a: {k: v for k, v in blocks.items() if not k.startswith(card + ":")}
                for a, blocks in panels.items()
            }
        )
        for a, line in report.items():
            gain = training[a]["fit"]["gain"]
            line["gain_other_cards"] = gain
            line["D_residual"] = (
                None
                if gain is None
                else line["mean"]["D"] - gain * report["clean"]["mean"]["D"]
            )
    pooled = sc.comparison(panels)
    position = {}
    for arm, blocks in panels.items():
        # Equal weights in the 2x2 layout, averaging over the two word assignments.
        terms = defaultdict(list)
        for tag, b in blocks.items():
            _, identity, display = tag.split(":")
            for r, t in zip(b["pairs"], panels["clean"][tag]["pairs"], strict=True):
                if r["q"] == 1:
                    shift = r["mid"] - t["mid"]
                    for k, multiplier in (
                        ("early", 1),
                        ("P1", int(identity)),
                        ("first_slot", int(display)),
                        ("interaction", int(display) * int(identity)),
                    ):
                        terms[k].append(multiplier * shift)
        position[arm] = {k: float(np.mean(v)) for k, v in terms.items()}
    calibrated = all(v["passed"] for v in lookups.values()) and all(
        x["max_error"] == 0 for x in checks
    )
    delta = pooled["double"]["delta"]
    promising = (
        calibrated
        and all(row["double"]["delta"]["D"] > 0 for row in per_card.values())
        and all(delta[k] > 0 for k in ("H_least", "H_most", "B"))
        and all(pooled["double"]["mean"][k] > 0 for k in ("H_least", "H_most"))
        and all(delta["D"] > pooled[a]["delta"]["D"] for a in ARMS[2:])
        and pooled["double"]["mean"]["B"] > 0.5
    )
    return {
        "calibrated": calibrated,
        "advance_to_replication": promising,
        "lookup": lookups,
        "archived_checks": checks,
        "anchors": anchors(archive, observed),
        "position": position,
        "overall": pooled,
        "per_card": per_card,
        "blocks": panels,
    }


def decisions(design, dest, engine=None, expected_tokens=None):
    """Checkpoint each decision. Read-only replay refuses any missing or changed cell."""
    from contextlib import nullcontext

    key = live.digest(design)
    records = dest / "decisions"
    if engine is not None:
        records.mkdir(exist_ok=True)
    names = sorted(
        design["rows"],
        key=lambda n: (
            ("lookup", "anchor", "observer").index(design["rows"][n]["panel"]),
            n,
        ),
    )
    expected = set()
    scores = {}
    token_hashes = {}
    for arm in ARMS:
        scores[arm] = {}
        with engine.scaled(arm) if engine is not None else nullcontext():
            for name in names:
                row = design["rows"][name]
                req = Request(**row["request"])
                if row["prompt"] != req.prompt():
                    raise ValueError("request rendering changed")
                file = records / f"{arm}_{name}.json"
                expected.add(file.name)
                if engine is not None and not file.exists():
                    record = replay.evaluate(engine, req)
                    live.save(
                        file,
                        {
                            "record": record,
                            "digest": live.digest([key, arm, name, record]),
                        },
                    )
                data = replay.read(file)
                rec = data["record"]
                if data["digest"] != live.digest([key, arm, name, rec]):
                    raise ValueError("decision binding mismatch")
                if (
                    token_hashes.setdefault(name, rec["input_ids_hash"])
                    != rec["input_ids_hash"]
                ):
                    raise ValueError("input tokens differ across arms")
                if (
                    expected_tokens is not None
                    and expected_tokens[name]["input_ids_hash"] != rec["input_ids_hash"]
                ):
                    raise ValueError("tokenizer preflight mismatch " + name)
                scores[arm][name] = logits(req, rec)
        # Check restoration with the same clean request after each arm.
        req = Request(**design["rows"][names[0]]["request"])
        clean = replay.read(records / f"clean_{names[0]}.json")["record"]
        sentinel = records / f"restored_{arm}.json"
        expected.add(sentinel.name)
        if engine is not None:
            restored = replay.evaluate(engine, req)
            if live.canon(restored) != live.canon(clean):
                raise ValueError("clean sentinel failed after " + arm)
            live.save(sentinel, restored)
            print("Checked", arm, len(names), flush=True)
        freeze(sentinel, clean, False)
    if {f.name for f in records.glob("*.json")} != expected:
        raise ValueError("extra decision files")
    return scores


def freeze(path, body, create):
    if create and not path.exists():
        live.save(path, body)
    if live.canon(replay.read(path)) != live.canon(body):
        raise ValueError(f"stale or changed file {path}")


def tokenizer_check(design, archive, model):
    from transformers import AutoTokenizer

    from scripts.last_word.v3_common import render_user_turn, sha256_file

    for name, meta in design["environment"]["model_files"].items():
        if (
            not name.endswith(".safetensors")
            and sha256_file(model / name) != meta["sha256"]
        ):
            raise ValueError("tokenizer input mismatch " + name)
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)

    def enc(x):
        return tok.encode(x, add_special_tokens=False)

    maximum = min(
        tok.model_max_length,
        replay.read(model / "config.json")["max_position_embeddings"],
    )
    records = {}
    lengths = defaultdict(set)
    matches = 0
    for name, row in design["rows"].items():
        key = row["key"]
        ctx = render_user_turn(tok, row["prompt"]) + design["prefix"]
        ids = enc(ctx)
        if len(ids) + 80 > maximum or any(
            enc(ctx + c) != ids + [15 + int(c)] for c in row["request"]["choices"]
        ):
            raise ValueError("answer boundary or overflow " + name)
        if row["panel"] == "anchor" and key["display"] == 1:
            file = f"{'least' if key['q'] == 1 else 'most'}_named-{key['voter']}.json"
            previous = replay.read(
                archive / "english-probes" / key["card"] / "reading" / file
            )
            if live.digest(ids) != previous["payload"]["input_ids_hash"]:
                raise ValueError("changed archive input " + name)
            matches += 1
        if row["panel"] == "observer":
            prefixes = [
                len(enc(ctx.split(f'P{i} said "', 1)[0]))
                for i, _ in row["request"]["circle"]
            ]
            lengths[key["card"]].add((*prefixes, len(ids)))
        records[name] = {"tokens": len(ids), "input_ids_hash": live.digest(ids)}
    if matches != 12 or len(lengths) != 3 or any(len(v) != 1 for v in lengths.values()):
        raise ValueError("unpaired prompt lengths or missing reference")
    if len({x["input_ids_hash"] for x in records.values()}) != 144:
        raise ValueError("missing or duplicated observations")
    return {
        "plan": live.digest(design),
        "requests": records,
        "prior_matches": matches,
        "observer_positions": {k: next(iter(v)) for k, v in lengths.items()},
    }


def main():
    import os

    from scripts.last_word.v3_common import sha256_file

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "action", choices=("freeze", "verify", "preflight", "collect", "audit")
    )
    cli.add_argument("--archive", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--enable-inference", action="store_true")
    args = cli.parse_args()
    collect = args.action == "collect"
    if collect != args.enable_inference:
        cli.error("only collect requires and accepts --enable-inference")
    dest = args.out.resolve()
    archive = args.archive.resolve()
    if dest.is_relative_to(archive):
        cli.error("keep output separate from the source archive")
    creating = args.action == "freeze"
    if creating:
        dest.mkdir(parents=True, exist_ok=True)
    data = archive_data(archive)
    design = plan(data)
    design["environment"] = replay.read(archive / "environment.json")
    design["protocol_sha256"] = sha256_file(ROOT / "docs/last-word/seat-crossover.md")
    manifest = design["environment"]["model_files"]
    for shard, digest in SHARDS.items():
        if manifest[shard]["sha256"] not in (None, digest):
            raise ValueError("wrong Qwen revision")
        manifest[shard]["sha256"] = digest
    sources = [
        Path(__file__),
        Path(sc.__file__),
        Path(sv.__file__),
        Path(live.__file__),
        Path(replay.__file__),
        ROOT / "scripts/last_word" / "apple_backend.py",
        ROOT / "scripts/last_word" / "v3_common.py",
        ROOT / "scripts/last_word" / "open_table.py",
        ROOT / "scripts/last_word" / "relay.py",
        *(
            ROOT / "src/chameleon_active_design" / f"{s}.py"
            for s in ("live_table", "free_play", "full_chameleon_game", "copy_context")
        ),
    ]
    design["source"] = {
        str(f.resolve().relative_to(ROOT)): sha256_file(f) for f in sources
    }
    freeze(dest / "plan.json", design, creating)
    retrospective_file = dest / "retrospective.json"
    if creating and not retrospective_file.exists():
        live.save(retrospective_file, retrospective(data))

    # Small differences in linear algebra across NumPy versions are harmless.
    def same(x, y):
        if type(x) is dict:
            return x.keys() == y.keys() and all(same(v, y[k]) for k, v in x.items())
        if type(x) is list:
            return len(x) == len(y) and all(
                same(u, v) for u, v in zip(x, y, strict=True)
            )
        if isinstance(x, float):
            return abs(x - y) < 1e-12
        return x == y

    if not same(retrospective(data), replay.read(retrospective_file)):
        raise ValueError("retrospective mismatch")
    print(
        "Plan",
        live.digest(design),
        len(design["rows"]),
        "requests ×",
        len(ARMS),
        "arms",
    )
    if creating or args.action == "verify":
        return
    tokenpath = dest / "tokenizer.json"
    if args.action == "preflight" or collect:
        preflight = tokenizer_check(design, archive, Path(os.environ["QWEN4"]))
        freeze(tokenpath, preflight, True)
        if args.action == "preflight":
            print("Token positions", preflight["observer_positions"])
            return
    token_info = replay.read(tokenpath)
    if token_info["plan"] != live.digest(design):
        raise ValueError("preflight belongs to a different plan")
    engine = None
    if collect:
        import fcntl
        import platform
        from importlib.metadata import version

        lock = (dest / "collect.lock").open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        env = design["environment"]
        if platform.python_version() != env["python"] or any(
            version(k) != v for k, v in env["packages"].items()
        ):
            raise ValueError("match archived runtime before collecting")
        model = Path(os.environ["QWEN4"])
        if {p.name for p in model.glob("model-*.safetensors")} != set(SHARDS):
            raise ValueError("unexpected checkpoint shards")
        for f, meta in env["model_files"].items():
            if sha256_file(model / f) != meta["sha256"]:
                raise ValueError("checkpoint mismatch " + f)
        engine = live.Qwen().engine
    scores = decisions(design, dest, engine, token_info["requests"])
    report = dict(plan=live.digest(design), **analyse(design, data, scores))
    freeze(dest / "results.json", report, collect)
    print(
        "Verified full panel. Advance to replication:", report["advance_to_replication"]
    )


if __name__ == "__main__":
    main()
