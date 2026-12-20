"""Pack and verify the sampled clues from the two crossed speaker pilots."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from scripts.last_word import copy_context as c  # noqa: E402
from chameleon_active_design.copy_context import pieces  # noqa: E402
from chameleon_active_design.free_play import display  # noqa: E402

ARCHIVE = ROOT / "results/data/speaker_draws.json"
PILOTS = ("copy-context-v1", "copy-context-v2-fresh")


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def compact(folder, study):
    raw = (folder / "plan.json").read_bytes()
    lock = json.loads((folder / "lock.json").read_bytes())
    require(
        hashlib.sha256(raw).hexdigest() == lock["hashes"]["plan.json"],
        "Source plan changed",
    )
    plan = json.loads(raw)
    require(plan["study"] == study, "Wrong study")
    digest = c.sha256_json(plan)
    records = []
    for label, d, s, h, arm in c.rows():
        path = folder / "raw" / f"{label}.json"
        raw = path.read_bytes()
        rec = json.loads(raw)
        require(rec["design"] == digest and rec["heads"] == plan["heads"][arm], label)
        if study == PILOTS[1]:
            c.verify_trace(rec, d, s, h)
        # Retain the observed paths, not full-vocabulary root vectors or the
        # separate batched tree. Never mix their conditional probabilities.
        nodes = {tuple(prefix): dict(probs) for prefix, probs in rec["tree"]["nodes"]}
        for event in rec["events"]:
            token_path = event["record"]
            del token_path["start"]
            tokens = token_path["tokens"]
            event["batched_probability"] = [
                nodes.get(tuple(tokens[:i]), {}).get(t) for i, t in enumerate(tokens)
            ]
        records.append(
            dict(
                label=rec["label"],
                sha256=hashlib.sha256(raw).hexdigest(),
                events=rec["events"],
                review=rec["review"],
            )
        )
    games = []
    if study == PILOTS[1]:
        for d in c.DESIGNS:
            raw = (folder / "raw" / f"{d.card}-game.json").read_bytes()
            game = json.loads(raw)
            c.verify_game(game, d)
            games.append(
                dict(
                    card=d.card,
                    sha256=hashlib.sha256(raw).hexdigest(),
                    review=game["review"],
                    result=game["outcome"]["result"],
                )
            )
    return dict(
        plan=plan,
        original_plan_sha256=lock["hashes"]["plan.json"],
        records=records,
        games=games,
    )


def replay_draw(case, j, seen, gaps, count, design, history):
    def draw(i):
        event = next(seen, None)
        key = [
            "text",
            case["prompt"],
            "Word:",
            c.WORD_CAP,
            ["reply", j, i],
            False,
            None,
        ]
        require(
            event is not None and event["key"] == c.sha256_json(key),
            f"Wrong prompt or retry {case['label']}",
        )
        path = event["record"]
        require(
            0 < len(path["tokens"]) <= c.WORD_CAP
            and math.isclose(
                math.fsum(path["token_logp"]), path["logp"], abs_tol=1e-10
            ),
            "Invalid token path",
        )
        for _, logp, other in zip(
            path["tokens"],
            path["token_logp"],
            event["batched_probability"],
            strict=True,
        ):
            require(
                math.isfinite(logp) and logp <= 1e-8, "Invalid generation probability"
            )
            if other is not None:
                require(0 <= other <= 1, "Invalid batch probability")
                gaps.append(abs(math.exp(logp) - other))
        if i == 0:
            word = display(path["raw"], path["capped"])["word"]
            count["draws"] += 1
            if word.casefold() in pieces(case["secret"]):
                count["secret"] += 1
                count[design.card] += 1
            count["repeat"] += c.repeated(word, [case["previous"]])
        return path

    return c.public_action(c.CARDS[design.card], draw, history=history)


def audit(data):
    require(set(data) == set(PILOTS), "Both pilot versions are required")
    summary = {}
    current = json.loads(json.dumps(c.design()))
    for study in PILOTS:
        fresh = study == PILOTS[1]
        archive = data[study]
        plan = archive["plan"]
        require(
            plan["study"] == study and (not fresh or plan == current),
            "Prompt design mismatch",
        )
        for k in ("heads", "seed", "attempts", "draws", "cap"):
            require(plan[k] == current[k], f"Changed {k}")
        counts = {arm: Counter() for arm in c.SETTINGS}
        gaps = []
        for (label, d, s, h, arm), case, rec in zip(
            c.rows(), plan["cases"], archive["records"], strict=True
        ):
            opening = d.openings[h]
            require(
                case["label"] == label == rec["label"]
                and case["secret"] == d.secrets[s]
                and case["previous"] == opening,
                "Mismatched speaker row",
            )
            history = (opening,) if fresh else ()
            seen = iter(rec["events"])
            count = counts[arm]
            for j, review in zip(range(c.DRAWS), rec["review"], strict=True):
                shown, checks = replay_draw(case, j, seen, gaps, count, d, history)
                require(
                    review == dict(stream=["reply", j], checks=checks, shown=shown),
                    "Public clue drift",
                )
                count["passed"] += shown == "[pass]"
                count["board"] += checks[0] == "board"
                count["public_echo"] += c.repeated(shown, [opening])
            require(next(seen, None) is None, "Unused attempts")
        summary[study] = counts
        summary[study + "_batch_check"] = dict(
            shared_edges=len(gaps), max_gap=max(gaps)
        )
        games = archive["games"]
        require(
            [g["card"] for g in games]
            == ([d.card for d in c.DESIGNS] if fresh else []),
            "Game coverage",
        )
        if fresh:
            totals = Counter()
            for g in games:
                result = g["result"]
                c.validate_circle(c.CARDS[g["card"]], result["clues"])
                require(
                    [r["shown"] for r in g["review"][:4]] == result["clues"],
                    "Game clues",
                )
                for r, msg in zip(g["review"][4:], result["discussion"], strict=True):
                    checks = r["checks"]
                    require(
                        r["shown"] == msg["text"]
                        and bool(msg["text"]) == (checks[-1] == "ok")
                        and "ok" not in checks[:-1]
                        and 1 <= len(checks) <= c.TRIES,
                        "Discussion gate",
                    )
                    totals.update(checks)
                    totals["turns"] += 1
            summary["discussion"] = totals
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, nargs=2, metavar=("ORIGINAL", "FRESH"))
    parser.add_argument("--out", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    if args.pack:
        data = {s: compact(f, s) for s, f in zip(PILOTS, args.pack, strict=True)}
        audit(data)
        with args.out.open("x", encoding="utf-8") as dest:
            json.dump(data, dest, indent=2, ensure_ascii=False, allow_nan=False)
            dest.write("\n")
    print(json.dumps(audit(json.loads(args.out.read_bytes())), indent=2))


if __name__ == "__main__":
    main()
