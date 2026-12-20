"""Run or replay a seat-isolated table. Model imports require --enable-inference."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from chameleon_active_design.free_play import (  # noqa: E402
    CARDS,
    seed_for,
    start_probabilities,
)
from chameleon_active_design.live_table import (  # noqa: E402
    VERSION,
    ADAPTIVE_VERSION,
    ADAPTIVE_RULES,
    clue_error,
    deal_for,
    Answer,
    Incomplete,
    Request,
    Rules,
    Table,
)


def canon(obj):
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False
    )


def digest(data):
    return hashlib.sha256(canon(data).encode()).hexdigest()


def save(file, data):
    tmp = file.with_suffix(".part")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, file)


def submitted_field(chunk, finished=False):
    """The decoder prefills the opening JSON quote. Only the closing quote submits."""
    try:
        value, _ = json.JSONDecoder().raw_decode('"' + chunk)
    except json.JSONDecodeError:
        return "" if finished else None
    # Unpaired surrogate escapes and special tokens cannot enter a journal or prompt.
    if any(0xD800 <= ord(c) <= 0xDFFF for c in value):
        return ""
    return value


def form_prefix(req, field):
    """Mirror the acting seat's visible card or own word, never the referee's deal."""
    if not field:
        return "Choice:"
    visible = {}
    if field == "word":
        if req.circle:
            visible["already_used"] = [word for _, word in req.circle]
        if req.known_item is not None and not req.adaptive:
            visible["private_secret"] = req.known_item
    else:
        visible["speaker"] = f"P{req.seat}"
        visible["my_word"] = dict(req.circle).get(req.seat)
        if req.target is not None:
            visible["reply_to"] = f"P{req.target}"
    visible[field] = ""
    return json.dumps(visible, ensure_ascii=False)[:-2]


def model_view(req):
    """The exact text and answer prefix. This is replayable without model weights."""
    field = {
        "plan": "word",
        "clue": "word",
        "note": "note",
        "speak": "message",
        "reply": "message",
    }.get(req.phase)
    prefix = form_prefix(req, field)
    body = req.prompt()
    if field:
        body += f'\nFill just the "{field}" string of the JSON form. Close the quote to submit. No Markdown or explanation outside the form.'
    if req.choices and req.phase != "guess":
        prefix += "\n"
    return body, prefix, field


class Qwen:
    def __init__(self):
        from scripts.last_word.open_table import check_swap_space

        check_swap_space()
        from scripts.last_word.apple_backend import Engine

        self.engine = Engine()
        self.engine.max_context = json.loads(
            (Path(os.environ["QWEN4"]) / "config.json").read_text()
        )["max_position_embeddings"]

    def __call__(self, req, seed):
        from scripts.last_word.apple_backend import guard

        engine = self.engine
        rng = np.random.default_rng(seed)
        word = req.phase in ("plan", "clue")
        body, prefix, field = model_view(req)
        base = engine.enc(engine.context(body, prefix))
        if len(base) + 80 > min(int(engine.tok.model_max_length), engine.max_context):
            raise ValueError("Seat history exceeds model capacity")
        legal = {}
        for option in req.choices:
            suffix = " " + option if req.phase == "guess" else option
            full = engine.enc(engine.context(body, prefix) + suffix)
            if req.phase != "guess" and len(full) != len(base) + 1:
                raise ValueError("multi-token action code")
            if full[: len(base)] != base or len(full) == len(base):
                raise ValueError("invalid action boundary")
            legal[full[len(base) :]] = option
        if len(legal) != len(req.choices) or any(
            a != b and a == b[: len(a)] for a in legal for b in legal
        ):
            raise ValueError("ambiguous action codes")
        cache, z = engine.prompt(base)
        tokens = []
        logp = []
        steps = []
        restriction = getattr(self, "restriction", None)
        charset = getattr(self, "charset", None) if not legal else None
        exclusions = []

        def decode(ids):
            return engine.tok.decode(
                ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
            )

        limit = max(map(len, legal)) if legal else 16 if word else 72
        emitted = None
        for _ in range(limit):
            guard()
            if legal:
                eligible = np.array(
                    sorted(
                        {
                            k[len(tokens)]
                            for k in legal
                            if k[: len(tokens)] == tuple(tokens)
                        }
                    )
                )
            else:
                eligible = engine.ids
                if restriction is not None or charset is not None:
                    forbidden = (
                        restriction(req, tuple(tokens), decode)
                        if restriction is not None
                        else ()
                    )
                    if forbidden or charset is not None:
                        keep = ~np.isin(eligible, list(forbidden))
                        if charset is not None:
                            keep &= charset[0]
                            if not (eligible[keep] == engine.stop).any():
                                raise ValueError("end of turn is required")
                        if not keep.any() or engine.stop in forbidden:
                            raise ValueError("unsafe restriction")
                        mass = float(start_probabilities(z[eligible])[~keep].sum())
                        exclusions.append(
                            dict(step=len(tokens), mass=mass, ids=sorted(forbidden))
                        )
                        eligible = eligible[keep]

            p = start_probabilities(z[eligible])
            j = int(rng.choice(len(eligible), p=p))
            token = int(eligible[j])
            if legal:
                steps.append(dict(ids=eligible.tolist(), probability=p.tolist()))
            tokens.append(token)
            logp.append(float(np.log(p[j])))
            if legal:
                emitted = legal.get(tuple(tokens))
            else:
                end = token == engine.stop
                emitted = submitted_field(decode(tokens[:-1] if end else tokens), end)
            if emitted is not None:
                break
            z = engine.predict([[token]], cache)[0, 0]
        raw = decode(tokens[:-1] if tokens and tokens[-1] == engine.stop else tokens)
        return Answer(raw if emitted is None else emitted, emitted is None), dict(
            provider="qwen",
            body=body,
            prefix=prefix,
            input_ids_hash=digest(list(base)),
            tokens=tokens,
            logp=logp,
            action_steps=steps,
            raw=raw,
            field=field,
            **(
                {"exclusions": exclusions}
                if restriction is not None or charset is not None
                else {}
            ),
            **({"charset_hash": charset[1]} if charset is not None else {}),
        )


class Rehearsal:
    """An explicit scripted fixture for exercising the interface. No model behaviour."""

    def __call__(self, req, seed):
        s = req.seat
        if req.phase in ("plan", "clue"):
            text = (
                ("Roast", "Coop", "Dinner", "Feather")
                if req.attempt == 1
                else ("Baste", "Farmyard", "Meal", "Wing")
            )[s - 1]
        elif req.phase == "note":
            text = "The third word is broad. Check the defence."
        elif req.phase == "speak":
            text = (
                "P3, dinner could fit most of this card. What made you choose it?"
                if s == 2
                and not (
                    req.adaptive
                    and any("What made you choose it?" in line for line in req.public)
                )
                else "READY"
            )
        elif req.phase == "reply":
            text = (
                (
                    "I pictured a hot family meal.",
                    "I pictured where it came from.",
                    "I was thinking of the centrepiece of a Sunday meal.",
                    "I meant what it was covered in.",
                )[s - 1]
                if req.attempt == 1
                else "YIELD"
            )
        elif req.phase == "guess":
            text = "Chicken"
        elif req.phase in ("preview", "reference"):
            text = "2"
        elif req.phase == "tie":
            text = req.choices[0]
        else:
            text = "3" if s != 3 else "2"
        return Answer(text), dict(provider="fixture")


def render_view(req, console):
    """Adapt Rich's inspector grid and titled panels. All player text is literal."""
    from rich.panel import Panel
    from rich.table import Table as Grid
    from rich.text import Text

    active = max(i for i, item in enumerate(req.public) if item.startswith("ROUND "))
    header, board, score, rules, *transcript = req.public[active:]
    title, *rows = board.splitlines()
    grid = Grid.grid(padding=(0, 1), expand=True)
    for _ in range(4):
        grid.add_column(ratio=1)
    for row in rows:
        grid.add_row(*(Text(cell.strip()) for cell in row.split(" | ")))
    console.print(Text(header, style="bold"))
    console.print(Panel(grid, title=Text(title), border_style="cyan"))
    console.print(Text(score, style="bold"))
    if req.phase == "plan" or (req.adaptive and req.phase == "clue"):
        console.print(Text(rules))
    if transcript:
        console.print(
            Panel(
                Text("\n".join(transcript)),
                title="Heard by everyone",
                border_style="cyan",
            )
        )
    private = [line for line in req.private if line.startswith(f"R{req.round_no} · ")]
    console.print(
        Panel(
            Text("\n".join(private)),
            title=f"Only P{req.seat} sees this",
            border_style="yellow",
        )
    )
    console.print(
        Text(f"{req.phase.upper()}  ·  attempt {req.attempt}", style="bold green")
    )
    console.print(Text(req.task))
    if req.choices:
        console.print(Text("  /  ".join(req.choices), style="bold"))


def seat_console():
    try:
        from rich.console import Console
    except ImportError as exc:
        raise SystemExit(
            "Install the optional table extra for interactive play."
        ) from exc
    return Console(highlight=False, markup=False, emoji=False)


def inspect_seat(req, console, recorded=None):
    from rich.prompt import Prompt
    from rich.text import Text

    render_view(req, console)
    console.print(Text("/history  ·  /notes  ·  /rules  ·  /prompt", style="dim"))
    if recorded is not None:
        console.print(Text("Recorded response  ·  " + recorded, style="bold"))
    while True:
        label = (
            f"P{req.seat}" if recorded is None else "Enter to continue or q to close"
        )
        text = Prompt.ask(label, console=console).strip()
        if text == "/history":
            console.print(Text("\n".join(req.public)))
        elif text == "/notes":
            console.print(Text("\n".join(req.private)))
        elif text == "/rules":
            console.print(
                Text(
                    next(
                        line
                        for line in reversed(req.public)
                        if line.startswith("One Chameleon.")
                    )
                )
            )
        elif text == "/prompt":
            console.print(Text(req.prompt()))
        else:
            return text


def human(req, seed):
    text = inspect_seat(req, seat_console())
    if req.choices:
        text = next((x for x in req.choices if text.casefold() == x.casefold()), text)
    return Answer(text), dict(provider="human")


def review(folder, seat, step):
    console = seat_console() if step else None
    for file in sorted((folder / "calls").glob("*.json")):
        entry = json.loads(file.read_bytes())
        fields = entry["input"]["request"]
        if fields["seat"] != seat:
            continue
        answer = entry["answer"]["text"]
        if entry["answer"]["capped"]:
            answer += "  [limit reached, kept private]"
        if step:
            if (
                inspect_seat(Request(**fields), console, recorded=answer).casefold()
                == "q"
            ):
                break
        else:
            print(entry["input"]["prompt"], "\n→", answer)


def config(rules, backend, human_seat):
    payload = asdict(rules)
    if not rules.adaptive:
        # The settings digest is the first link in each historical journal.
        del payload["adaptive"]
    return dict(
        version=ADAPTIVE_VERSION if rules.adaptive else VERSION,
        rules=payload,
        backend=backend,
        human=human_seat,
    )


class Journal:
    """Cache only individual actions. Reconstruct and compare all observations on replay."""

    def __init__(self, folder, settings, actor=None, read_only=False):
        self.folder = folder
        self.read_only = read_only
        self.settings = settings
        self.index = 0
        self.actor = actor
        self.counts = {}
        self.chain = digest(settings)
        self.calls = sorted((folder / "calls").glob("*.json"))
        if [p.name for p in self.calls] != [
            f"{i:05d}.json" for i in range(len(self.calls))
        ]:
            raise ValueError("missing action in journal")

    def __call__(self, req):
        idx = self.index
        self.index += 1
        key = (req.round_no, req.seat, req.phase)
        pos = self.counts.get(key, 0)
        self.counts[key] = pos + 1
        seed = seed_for(self.settings["rules"]["seed"], "action", *key, pos)
        header = dict(
            previous=self.chain, request=asdict(req), prompt=req.prompt(), seed=seed
        )
        if idx < len(self.calls):
            entry = json.loads(self.calls[idx].read_bytes())
            if canon(header) != canon(entry["input"]) or entry["hash"] != digest(
                [header, entry["answer"], entry["meta"]]
            ):
                raise ValueError(f"input, history or action changed at {idx}")
            ans = Answer(**entry["answer"])
        else:
            if self.read_only:
                raise ValueError(f"missing action {idx}")
            policy = human if self.settings["human"] == req.seat else self.actor
            ans, meta = policy(req, seed)
            entry = dict(
                input=header,
                answer=asdict(ans),
                meta=meta,
                hash=digest([header, asdict(ans), meta]),
            )
            save(self.folder / "calls" / f"{idx:05d}.json", entry)
            if self.settings["human"] is None:
                print(
                    f"Saved {idx + 1} · round {req.round_no} · P{req.seat} · {req.phase} · attempt {req.attempt}",
                    flush=True,
                )
        self.chain = entry["hash"]
        return ans


def run(folder, settings, actor=None, *, read_only=False):
    rules = Rules(**settings["rules"])
    if settings["version"] != (ADAPTIVE_VERSION if rules.adaptive else VERSION):
        raise ValueError("wrong protocol")
    journal = Journal(folder, settings, actor, read_only)
    # The human sees each accepted public event as it happens. Never show a bot's
    # pending turn, private corrections or a sealed ballot while waiting.
    announce = None
    if settings["human"] is not None and not read_only:
        console = seat_console()

        def announce(line):
            # A human Chameleon has no preparation call. Show the deal before
            # the first word, without exposing any other seat's private card.
            if rules.adaptive:
                console.print(line, markup=False, highlight=False)
                if line == ADAPTIVE_RULES:
                    deal = deal_for(rules, 0)
                    role = (
                        "You are the Chameleon."
                        if settings["human"] == deal.chameleon
                        else f"You are informed. Your secret is {deal.secret}."
                    )
                    console.print(
                        f"Private · P{settings['human']} · {role}",
                        markup=False,
                        highlight=False,
                    )
                return
            if not line.startswith(
                ("ROUND ", "Topic Card:", "Scores ", "One Chameleon.")
            ):
                console.print(line, markup=False, highlight=False)

    table = Table(rules, journal, on_public=announce)
    try:
        data = table.run()
    except Incomplete as e:
        data = dict(
            incomplete=str(e),
            public=table.public,
            repairs=table.repairs,
            rounds=table.rounds,
        )
    if journal.index < len(journal.calls):
        raise ValueError("unused actions")
    data.update(calls=journal.index, chain=journal.chain)
    transcript = "\n".join(data["public"]) + "\n"
    if read_only:
        if transcript != (folder / "table.txt").read_text():
            raise ValueError("public transcript differs from the verified journal")
        if canon(data) != canon(json.loads((folder / "result.json").read_bytes())):
            raise ValueError("replay disagrees with saved result")
    else:
        (folder / "table.txt").write_text(transcript)
        save(folder / "result.json", data)
    return data


def begin(folder, settings, actor):
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    (folder / "calls").mkdir(mode=0o700)
    save(folder / "settings.json", settings)
    result = run(folder, settings, actor)
    run(folder, settings, read_only=True)
    return result


def audit(folder, data):
    """Check observable delivery. No inference about comprehension or motives."""
    from collections import Counter, defaultdict

    rounds = defaultdict(list)
    reused = Counter()
    delivered = defaultdict(Counter)
    round_no = 0
    for line in data["public"]:
        if line.startswith("ROUND "):
            round_no += 1
        elif (
            line.startswith("P")
            and " to " in line
            and line.partition(" ")[2].startswith("to ")
        ):
            delivered[round_no][line.partition(" ")[0]] += 1
    for path in sorted((folder / "calls").glob("*.json")):
        entry = json.loads(path.read_bytes())
        req = entry["input"]["request"]
        rounds[req["round_no"]].append((req, entry["answer"]))
        if "reused_from" in entry["meta"]:
            reused[req["round_no"]] += 1
    reports = []
    for n, calls in sorted(rounds.items()):
        finished = n <= len(data["rounds"])
        row = data["rounds"][n - 1] if finished else None
        repairs = [r for r in data["repairs"] if r["round"] == n]
        ballots = [r for r, _ in calls if r["phase"] == "vote"]
        complete = bool(row) and {r["seat"] for r in ballots} == set(row["order"])
        frozen = len({tuple(r["public"]) for r in ballots}) == 1 if ballots else None
        # A retry can update the author's private notes but never another seat's view.
        prior = []
        private = {}
        for req, _ in calls:
            history = req["public"]
            notes = req["private"]
            old = private.get(req["seat"], [])
            if (
                history[: len(prior)] != prior
                or notes[: len(old)] != old
                or data["public"][: len(history)] != history
            ):
                raise ValueError("A seat lost public or private history")
            prior = history
            private[req["seat"]] = notes
        if finished:
            # Prior rounds have their own reveals. Only inspect this ballot window.
            history = ballots[0]["public"] if ballots else []
            if not history or not history[-1].startswith("Discussion closed."):
                raise ValueError("votes were not taken at discussion close")
        if finished and row["remarks"] != sum(delivered[n].values()):
            raise ValueError("delivered message count disagrees with transcript")
        if finished and not (complete and frozen):
            raise ValueError("missing ballot or unequal public histories")
        reports.append(
            dict(
                round=n,
                status="complete" if finished else "incomplete",
                attempts=len(calls),
                capped=sum(a["capped"] for _, a in calls),
                rejected_by_phase=dict(Counter(r["phase"] for r in repairs)),
                discussion="closed" if row else "unsettled",
                discussion_stop=row["discussion_stop"] if row else None,
                public_messages=sum(delivered[n].values()),
                messages_by_seat=dict(delivered[n]),
                reused_decisions=reused[n],
                reply_opportunities=sum(
                    req["phase"] == "reply" and req["attempt"] == 1 for req, _ in calls
                ),
                immediate_answers=row["replies"] if row else None,
                confirmed_references=sum(r.get("confirmed", False) for r in repairs),
                newly_worded_messages=sum(delivered[n].values())
                - sum(r.get("confirmed", False) for r in repairs),
                previews=sum("approved" in r for r in repairs),
                approved_previews=sum(r.get("approved", False) for r in repairs),
                explicit_ready=sum(
                    r["phase"] == "speak"
                    and a["text"].strip().upper() == "READY"
                    and not a["capped"]
                    for r, a in calls
                ),
                explicit_yield=sum(
                    r["phase"] == "reply"
                    and a["text"].strip().upper() == "YIELD"
                    and not a["capped"]
                    for r, a in calls
                ),
                voters=len({r["seat"] for r in ballots}),
                same_public_ballot_view=frozen,
                retained_history=True,
            )
        )
        if calls and ADAPTIVE_RULES in calls[0][0]["public"]:
            reports[-1].update(audit_sequence(calls, row))
    version = ADAPTIVE_VERSION if ADAPTIVE_RULES in data["public"] else VERSION
    return dict(version=version, rounds=reports, stopped=data.get("incomplete"))


def audit_sequence(calls, row):
    """Validate every actor's actual prefix, including rejected attempts."""
    if not calls:
        raise ValueError("Missing adaptive round")
    initial = calls[0][0]["public"][:4]
    if len(initial) != 4 or initial[3] != ADAPTIVE_RULES:
        raise ValueError("Missing shared rule card")
    planned = []
    drafts = {}
    heard = []
    seats = []
    for req, answer in calls:
        phase = req["phase"]
        if req["public"][:4] != initial:
            raise ValueError("The shared rule card or board changed")
        if phase == "plan":
            if (
                seats
                or req["known_item"] is None
                or req["public"] != initial
                or req["circle"]
            ):
                raise ValueError("Invalid private preparation")
            if req["attempt"] == 1:
                planned.append(req["seat"])
            drafts[req["seat"]] = answer["text"].strip()
        elif phase == "clue":
            if req["attempt"] == 1:
                seats.append(req["seat"])
                heard.append(len(req["circle"]))
            if len(req["circle"]) != len(seats) - 1 or req["seat"] != seats[-1]:
                raise ValueError("Invalid turn history")
            lines = [
                f"P{k} said {json.dumps(w, ensure_ascii=False)}."
                for k, w in req["circle"]
            ]
            if req["public"][4:] != lines:
                raise ValueError("Extra event inside circle")
        elif len(seats) != 4:
            raise ValueError("Discussion before fourth word")
        if row:
            n = len(req["circle"])
            expected = [
                list(x) for x in zip(row["order"][:n], row["words"][:n], strict=True)
            ]
            if req["circle"] != expected or (phase not in ("plan", "clue") and n != 4):
                raise ValueError("Seat received an incorrect word or speaker")
    if row and (
        seats != row["order"]
        or planned != [k for k in seats if k != row["deal"]["chameleon"]]
    ):
        raise ValueError("Incorrect speaking or preparation order")
    choices = []
    if row:
        card = CARDS[row["deal"]["slug"]]
        for t, (seat, word) in enumerate(zip(seats, row["words"], strict=True)):
            if seat == row["deal"]["chameleon"]:
                status = "no_draft"
            else:
                draft = drafts[seat]
                if clue_error(card, draft, ()):
                    raise ValueError("Invalid recorded draft")
                if clue_error(card, draft, row["words"][:t]):
                    status = "unavailable"
                elif draft.casefold() == word.casefold():
                    status = "kept"
                else:
                    status = "changed_while_available"
            choices.append(dict(seat=seat, turn=t + 1, status=status))
    return dict(
        preparation_outcomes=choices,
        informed_preparations=len(planned),
        words_heard_before_each_turn=heard,
        shared_rules=True,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("demo", "play", "resume", "replay"))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--human", type=int)
    cli.add_argument("--players", type=int, default=4)
    cli.add_argument("--dealer", type=int, default=1)
    cli.add_argument("--seed", type=int)
    cli.add_argument("--card", choices=tuple(CARDS))
    cli.add_argument("--sweeps", type=int, default=2)
    cli.add_argument("--match", action="store_true")
    cli.add_argument(
        "--protocol",
        choices=("adaptive", "legacy"),
        help="New four-player single rounds default to adaptive. Replay reads the saved rules.",
    )
    cli.add_argument(
        "--strict",
        action="store_true",
        help="Only allow private retries, no preview edits",
    )
    cli.add_argument(
        "--seat-view",
        type=int,
        help="Inspect the private record of one seat after play",
    )
    cli.add_argument(
        "--step",
        action="store_true",
        help="Inspect decisions one at a time during seat replay",
    )
    cli.add_argument(
        "--audit",
        action="store_true",
        help="Report delivery, rejected attempts and ballot checks as JSON during replay",
    )
    cli.add_argument("--enable-inference", action="store_true")
    args = cli.parse_args()
    out = args.out
    if args.protocol and args.action in ("resume", "replay"):
        cli.error("resume and replay use the saved protocol")
    adaptive = args.protocol == "adaptive" or (
        args.protocol is None and args.players == 4 and not args.match
    )
    if (
        adaptive
        and args.action in ("demo", "play")
        and (args.players != 4 or args.match or args.sweeps != 2)
    ):
        cli.error(
            "adaptive requires four seats, one round and two discussion passes. Use --protocol legacy for custom play."
        )
    if args.audit and (args.action != "replay" or args.seat_view is not None):
        cli.error("use --audit with replay only, separately from --seat-view")
    if args.step and (args.action != "replay" or args.seat_view is None):
        cli.error("--step needs replay --seat-view N")
    if args.seat_view is not None and args.action != "replay":
        cli.error("--seat-view is available after play only")
    if args.human is not None:
        if args.action not in ("demo", "play") or not 1 <= args.human <= (
            4 if args.action == "demo" else args.players
        ):
            cli.error("Choose an existing human seat for a new demo or game")
        seat_console()
    if args.action == "demo":
        if out.exists():
            cli.error("choose a new directory")
        if adaptive:
            rules = Rules.adaptive_round(
                42,
                first_card="food",
                first_roll=(3, 6),
                first_blind=3,
                dealer=args.dealer,
            )
        else:
            rules = Rules(
                42, first_card="food", first_roll=(3, 6), first_blind=3, sweeps=1
            )
        if args.strict:
            from dataclasses import replace

            rules = replace(rules, offer_preview=False)
        print("Scripted Food rehearsal. The other seats follow a fixed example.")
        data = begin(out, config(rules, "fixture", args.human), Rehearsal())
    elif args.action == "replay":
        data = run(
            out, json.loads((out / "settings.json").read_bytes()), read_only=True
        )
        if args.audit:
            print(json.dumps(audit(out, data), indent=2))
            if "incomplete" in data:
                raise SystemExit(2)
            return
        if args.seat_view is not None:
            settings = json.loads((out / "settings.json").read_bytes())
            if not 1 <= args.seat_view <= settings["rules"]["players"]:
                cli.error("Seat outside table")
            review(out, args.seat_view, args.step)
    else:
        if not args.enable_inference:
            cli.error("Live play needs --enable-inference and QWEN4")
        if args.action == "resume":
            if (out / "result.json").exists():
                cli.error("Finished. Use replay.")
            settings = json.loads((out / "settings.json").read_bytes())
            if settings["backend"] != "qwen":
                cli.error("expected a Qwen journal")
            data = run(out, settings, Qwen())
            run(out, settings, read_only=True)
        else:
            rules = Rules(
                args.seed if args.seed is not None else secrets.randbits(64),
                args.players,
                args.dealer,
                args.card,
                sweeps=args.sweeps,
                match=args.match,
                offer_preview=not args.strict and not adaptive,
                adaptive=adaptive,
            )
            if args.human is not None and not 1 <= args.human <= args.players:
                cli.error("unknown human seat")
            if out.exists():
                cli.error("choose a new directory")
            data = begin(out, config(rules, "qwen", args.human), Qwen())
    if (
        args.action == "replay"
        or (args.human is None and args.action != "resume")
        or (args.action == "resume" and settings["human"] is None)
    ):
        print("\n".join(data["public"]))
    if "incomplete" in data:
        print("Incomplete.", data["incomplete"])
        raise SystemExit(2)
    print(f"{data['calls']} decisions replayed · {len(data['repairs'])} repairs")
    if data["winners"]:
        print("Winners", data["winners"])


if __name__ == "__main__":
    main()
