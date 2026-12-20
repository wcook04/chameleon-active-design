"""Replay archived votes, print the deal manifest, or rehearse with scripted actors. CPU only."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from chameleon_active_design import role_gap as rg  # noqa: E402
from chameleon_active_design.live_table import Answer  # noqa: E402
from scripts.last_word.head_interactions import read_data  # noqa: E402
from scripts.last_word.live_table import digest, model_view  # noqa: E402
from scripts.last_word.relay import arms  # noqa: E402
from scripts.last_word.strict_table import policy_request  # noqa: E402


def manifest():
    saved = arms()
    for name in ["clean", "double", "control_53001", "control_53002"]:
        if sorted(saved[name]) != sorted(rg.ARMS[name]):
            raise ValueError("Head manifest mismatch")
    return dict(
        version="third-turn-v1",
        pairs=rg.schedule(),
        arms=rg.ARMS,
        replicas=2,
        blind_turns=[3, 4],
        gain=2,
        intervention="third blind clue only",
    )


def play(row, world, blind_turn, replica, arm, actor):
    """One controller trajectory with an injected stateless actor(req, seed, arm)."""
    rules = rg.rules(row, world, blind_turn)
    counts = Counter()
    history = []

    def choose(req):
        key = (req.seat, req.phase)
        counts[key] += 1
        seed, active = rg.action_key(rules, req, replica, counts[key], arm)
        view = policy_request(req, english=True, reminder=True)
        answer = actor(view, seed, active)
        history.append((req, seed, active, answer))
        return answer

    result = rg.PairedTable(rules, choose).run()["rounds"][0]
    return result, history


def fixture(req, seed, arm):
    """Synthetic words and discussion to test prompt isolation, never empirical data."""
    if req.phase in ("plan", "clue"):
        text = ("Velvet", "Lilac", "Marble", "Copper")[req.seat - 1]
        if req.known_item and seed % 2:
            text = ("Breeze", "Pebble", "Linen", "Cobalt")[req.seat - 1]
        if arm != "clean":
            text = "Ember"
        elif req.known_item is None and req.phase == "clue":
            text = "Slate"
    elif req.phase == "speak":
        text = (
            "P2, what made you think of that?"
            if req.seat == 1 and not any("what made you" in line for line in req.public)
            else "READY"
        )
    elif req.phase == "reply":
        text = "I imagined a familiar texture." if req.attempt == 1 else "YIELD"
    elif req.phase == "note":
        text = "Think about the first speaker."
    else:
        text = req.choices[0]
    return Answer(text)


def rehearsal(rows):
    total = 0
    routes = Counter()
    for row in rows:
        hidden = set()
        for world in range(2):
            incoming = set()
            first_two = set()
            seeds = [set(), set()]
            for turn, arm in ((4, "clean"), (3, "clean"), (3, "double")):
                for replica in (0, 1):
                    game, history = play(row, world, turn, replica, arm, fixture)
                    order = game["order"]
                    if len(set(game["words"])) != 4 or game["replies"] < 1:
                        raise ValueError("Fixture failed to reach a real reply")
                    first_two.add(
                        digest(
                            [
                                (asdict(r), seed, active, asdict(answer))
                                for r, seed, active, answer in history
                                if r.seat in order[:2] and r.phase in ("plan", "clue")
                            ]
                        )
                    )
                    for req, seed, active, _ in history:
                        if (
                            " deck · yellow " in req.prompt()
                            or "Your code card resolves to" in req.prompt()
                            or (active != "clean")
                            != (
                                arm == "double"
                                and req.seat == order[2]
                                and req.phase == "clue"
                            )
                        ):
                            raise ValueError("Presentation or intervention leak")
                        if (
                            req.phase == "clue"
                            and req.seat == order[2]
                            and req.attempt == 1
                        ):
                            incoming.add((req.public, req.circle))
                            seeds[replica].add(seed)
                            if (req.known_item is None) != (turn == 3):
                                raise ValueError("Role assignment error")
                            if turn == 3:
                                shadow = policy_request(
                                    rg.hidden_proposal(req), english=True, reminder=True
                                )
                                hidden.add(digest(model_view(shadow)))
                    total += 1
                    routes[game["route"]] += 1
            if (
                len(first_two) != 1
                or len(incoming) != 1
                or [len(x) for x in seeds] != [1, 1]
                or seeds[0] == seeds[1]
            ):
                raise ValueError("Prefix or replica mismatch")
        # The fixture's blind plan is identical in both worlds. A live check must
        # explicitly hold that plan fixed before checking equality of hidden inputs.
        if len(hidden) != 1:
            raise ValueError("Hidden rendering differs for the same blind plan")
    return dict(
        source="scripted mechanics only",
        rounds=total,
        routes=dict(routes),
        pairs=len(rows),
    )


def audit_plans(root):
    """Read only the two original role-reminder journals. No artificial replies."""
    output = {}
    for slug in ("countries_02", "food"):
        folder = Path(root) / slug
        settings = json.loads((folder / "settings.json").read_bytes())
        result = json.loads((folder / "result.json").read_bytes())
        if (
            settings["policy"] != "role-note/1"
            or settings["rules"]["first_card"] != slug
        ):
            raise ValueError("Unexpected rules")
        chain = digest(settings)
        calls = sorted((folder / "calls").glob("*.json"))
        if len(calls) != result["calls"]:
            raise ValueError("Incomplete journal")
        first = []
        for n, path in enumerate(calls):
            entry = json.loads(path.read_bytes())
            header, answer = entry["input"], entry["answer"]
            if (
                path.name != f"{n:05d}.json"
                or chain != header["previous"]
                or entry["hash"] != digest([header, answer, entry["meta"]])
            ):
                raise ValueError("Changed action or history")
            chain = entry["hash"]
            if n < 8:
                req = header["request"]
                if (
                    req["phase"] != ("plan" if n < 4 else "clue")
                    or req["attempt"] != 1
                    or answer["capped"]
                ):
                    raise ValueError("Expected eight unrepaired actions")
                first.append((req["seat"], answer["text"].strip()))
        (game,) = result["rounds"]
        if (
            chain != result["chain"]
            or [k for k, w in first] != game["order"] * 2
            or [w for k, w in first[4:]] != game["words"]
        ):
            raise ValueError("Journal vs settlement mismatch")
        deal = rg.deal_for(rg.Rules(**settings["rules"]), 0)
        if deal.slug != slug or deal.chameleon != game["deal"]["chameleon"]:
            raise ValueError("Role mismatch")
        output[slug] = dict(
            chain=chain,
            calls=len(calls),
            records=rg.plan_record(
                deal.card, dict(first[:4]), first[4:], deal.chameleon
            ),
        )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("votes", "manifest", "rehearse", "plans"), default="votes"
    )
    parser.add_argument(
        "--role-root", type=Path, help="Path to archived 20261214-ballots/role"
    )
    args = parser.parse_args()
    if args.mode == "plans":
        if args.role_root is None:
            parser.error("--mode plans requires --role-root")
        result = audit_plans(args.role_root)
    elif args.mode == "votes":
        result = rg.ballot_audit(read_data())
    else:
        data = manifest()
        result = dict(
            digest=digest(data),
            data=data if args.mode == "manifest" else rehearsal(data["pairs"]),
        )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
