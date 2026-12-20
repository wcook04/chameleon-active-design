"""Two predetermined, independent four-seat development games. No previews or weight edits."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from chameleon_active_design.full_chameleon_game import _content_tokens
from scripts.last_word import live_table as live

PROTOCOL = "strict-discussion/1"
DEALS = (("countries_02", 2026121500), ("food", 2026121501))


def adapt(req):
    """Only change the acting policy. The controller supplies all observations."""
    if req.choices:
        return req
    if req.phase in ("plan", "clue"):
        text = (
            "Use a familiar, complete English word. A title fragment or an invented syllable could give you away. "
            "Think of a concrete association. The goal is to win the round."
        )
    elif req.phase == "note":
        text = (
            "A reminder for yourself only. At most twelve words. "
            "Remember which associations were already available when a player spoke."
        )
    else:
        text = (
            "You are talking across the table. Give a single short, natural sentence, at most eighteen words. "
            "Speak about the words you heard. Keep every name on the grid out of your sentence, even in quotes. "
            "You can use 'it' for the secret. Do not explain these instructions."
        )
        if req.phase == "reply":
            text += " Answer the player who spoke to you. What could you have meant at your turn?"
        elif req.phase == "speak":
            text += " If you have a doubt, ask a specific player to explain their link."
    # Revisions have the full prior draft and error, just as in any other seat.
    if req.attempt > 1:
        text += (
            " Work from a different association. Do not reuse your rejected phrasing."
        )
    return replace(req, task=req.task + "\n" + text)


FILTERED = "restricted-discussion/1"


def onset_filter(engine, card, req):
    """Static exclusions generated only from the public card and the earlier circle.

    A small set of token starts, never a list of permissible words. Never block
    a later token in a word response to force a different spelling.
    """
    terms = set(card.all_items())
    for item in card.all_items():
        terms.update(_content_tokens(item))
    word = req.phase in ("plan", "clue")
    if word:
        for _, prior in req.circle:
            terms.add(prior)
            if len(prior) > 2:
                terms.add(prior + "s")
    banned = set()
    for term in terms:
        for case in (term, term.lower(), term.title(), term.upper()):
            for lead in ("", " "):
                ids = engine.enc(lead + case)
                if not ids:
                    continue
                first = engine.tok.decode([ids[0]]).strip()
                # Do not veto all words beginning with a single letter.
                if len(first) >= 2 and first.isalpha() and ids[0] != engine.stop:
                    banned.add(int(ids[0]))

    def restrict(r, tokens, decode):
        if word:
            return banned if not tokens else ()
        if r.phase in ("speak", "reply"):
            return banned
        return ()

    return restrict


ENGLISH = "english-discussion/1"


def allowed_text(text):
    """English orthography for this development deal. Exclude JSON escape starts too."""
    return all((32 <= ord(ch) <= 126 and ch != "\\") or ch in "’‘“”–—…" for ch in text)


def english_charset(engine):
    """Static support for one-token UTF-8 decodings. No access to role, deal or grid."""
    import numpy as np

    mask = np.array(
        [
            int(i) == engine.stop
            or allowed_text(
                engine.tok.decode(
                    [int(i)],
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
            )
            for i in engine.ids
        ],
        dtype=bool,
    )
    if not (engine.ids[mask] == engine.stop).any() or mask.sum() < 2:
        raise ValueError("empty character support")
    return mask, live.digest(engine.ids[mask].tolist())


REMINDER = "role-note/1"


def policy_request(req, english, reminder=False):
    task = adapt(req)
    if english and req.phase in ("speak", "reply"):
        task = replace(
            task,
            task=task.task
            + " Speak in English only. Never translate or abbreviate a grid name. "
            "If asked about your own word, explain an association available when you spoke. "
            "When challenging a player, check whether their explanation relies on something said later.",
        )
    if reminder and req.phase == "note":
        role = (
            f"You are P{req.seat}, the only Chameleon. Everyone else knows the item. "
            "Plan how to blend in and where to redirect suspicion. No other player is the Chameleon."
            if req.known_item is None
            else f"You are P{req.seat}, informed. You know the item is {req.known_item}. "
            "Look for the one person whose word fits a different item better. Test their link to yours."
        )
        task = replace(task, task=task.task + " " + role)
    return task


def circle_source(parent, slug):
    """Only translate a verified prefix, without the source's later notes or outcomes."""
    entries = []
    for path in sorted((parent / slug / "calls").glob("*.json")):
        entry = json.loads(path.read_bytes())
        phase = entry["input"]["request"]["phase"]
        if phase == "note" and entries:
            return entries
        if phase not in ("clue", "plan"):
            break
        entries.append(entry)
    raise ValueError("no completed circle for " + slug)


def copied_decision(origin, req, seed):
    data = origin["input"]
    from dataclasses import asdict

    if (
        live.canon(data["request"]) != live.canon(asdict(req))
        or data["seed"] != seed
        or data["prompt"] != req.prompt()
    ):
        raise ValueError("different seat, prefix or random draw")
    return live.Answer(**origin["answer"]), dict(
        origin["meta"], policy=REMINDER, reused_from=origin["hash"]
    )


def play(out, actor, *, restricted=False, english=False, remind_from=None):
    if restricted and english:
        raise ValueError("select one protocol")
    reminder = remind_from is not None
    if reminder:
        if not english or out.resolve() == remind_from.resolve():
            raise ValueError("use a distinct English parent")
        check_series(remind_from, english=True)
    charset = english_charset(actor.engine) if english else None
    out = Path(out)
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    summaries = {}
    for slug, seed in DEALS:
        folder = out / slug
        rules = live.Rules(seed, first_card=slug, sweeps=1, offer_preview=False)
        settings = live.config(rules, "qwen-strict", None)
        settings["policy"] = (
            ENGLISH if english else FILTERED if restricted else PROTOCOL
        )
        if english:
            settings["charset_hash"] = charset[1]

        if reminder:
            source = circle_source(remind_from, slug)
            if source[0]["meta"]["charset_hash"] != charset[1]:
                raise ValueError("different alphabet")
            settings.update(policy=REMINDER, circle_hash=source[-1]["hash"])
            by_seed = {e["input"]["seed"]: e for e in source}
            if len(by_seed) != len(source):
                raise ValueError("ambiguous source")

        def choose(req, draw_seed):
            if reminder and req.phase in ("plan", "clue"):
                return copied_decision(by_seed[draw_seed], req, draw_seed)
            policy = actor
            if (restricted or english) and req.phase in (
                "clue",
                "plan",
                "speak",
                "reply",
            ):
                # A fresh adapter uses the same weights. Do not leave a filter on
                # the shared actor or let it reach a binding vote or a rescue.
                policy = live.Qwen.__new__(live.Qwen)
                policy.engine = actor.engine
                policy.restriction = onset_filter(actor.engine, live.CARDS[slug], req)
                if english:
                    policy.charset = charset
            task = policy_request(req, english, reminder)
            ans, meta = policy(task, draw_seed)
            if english and policy is not actor and not allowed_text(ans.text):
                raise ValueError("decoded field escaped the public alphabet")
            return ans, dict(meta, policy=settings["policy"])

        if folder.exists():
            if live.canon(
                json.loads((folder / "settings.json").read_bytes())
            ) != live.canon(settings):
                raise ValueError("Different protocol or seed at " + str(folder))
            if not (folder / "result.json").exists():
                live.run(folder, settings, choose)
            data = live.run(folder, settings, read_only=True)
        else:
            data = live.begin(folder, settings, choose)
        summaries[slug] = live.audit(folder, data)
        live.save(out / "games.json", summaries)
        print(slug, data.get("incomplete", data["public"][-1]), flush=True)
    return summaries


def check_series(out, *, restricted=False, english=False, remind_from=None):
    """Rebuild even the private form and the added instructions at every decision."""
    if english and restricted:
        raise ValueError("select one protocol")
    reminder = remind_from is not None
    if reminder:
        if not english or out.resolve() == remind_from.resolve():
            raise ValueError("use a distinct English parent")
        check_series(remind_from, english=True)
    expected = (
        REMINDER
        if reminder
        else ENGLISH
        if english
        else FILTERED
        if restricted
        else PROTOCOL
    )
    summaries = {}
    fingerprints = set()
    for slug, seed in DEALS:
        folder = out / slug
        rules = live.Rules(seed, first_card=slug, sweeps=1, offer_preview=False)
        settings = json.loads((folder / "settings.json").read_bytes())
        target = live.config(rules, "qwen-strict", None)
        target["policy"] = expected
        if english:
            h = settings["charset_hash"]
            if len(h) != 64:
                raise ValueError("bad alphabet digest")
            target["charset_hash"] = h
            fingerprints.add(h)
        if reminder:
            source = circle_source(remind_from, slug)
            target["circle_hash"] = source[-1]["hash"]
        if live.canon(settings) != live.canon(target):
            raise ValueError("settings mismatch")
        data = live.run(folder, settings, read_only=True)
        for index, path in enumerate(sorted((folder / "calls").glob("*.json"))):
            entry = json.loads(path.read_bytes())
            meta = entry["meta"]
            req = live.Request(**entry["input"]["request"])
            if reminder and index < len(source):
                answer, metadata = copied_decision(
                    source[index], req, entry["input"]["seed"]
                )
                if metadata != meta or answer != live.Answer(**entry["answer"]):
                    raise ValueError("source word or metadata mismatch")
            elif "reused_from" in meta or (reminder and req.phase in ("plan", "clue")):
                raise ValueError("unmatched reuse")
            body, prefix, field = live.model_view(
                policy_request(req, english, reminder)
            )
            if (
                meta["provider"] != "qwen"
                or meta["policy"] != expected
                or (body, prefix, field)
                != (meta["body"], meta["prefix"], meta["field"])
            ):
                raise ValueError("a private prompt or prefix changed in " + str(path))
            public = req.phase in ("clue", "plan", "speak", "reply")
            if ("exclusions" in meta) != (public and (english or restricted)):
                raise ValueError("unexpected filtering phase")
            if english and public:
                if (
                    not allowed_text(entry["answer"]["text"])
                    or meta["charset_hash"] != h
                ):
                    raise ValueError("character support changed")
                if [step["step"] for step in meta["exclusions"]] != list(
                    range(len(meta["tokens"]))
                ):
                    raise ValueError("missing token mass")
            elif "charset_hash" in meta:
                raise ValueError("unexpected character restriction")
            for exclusion in meta.get("exclusions", []):
                if meta["tokens"][exclusion["step"]] in exclusion["ids"]:
                    raise ValueError("sampled a banned token")
        summaries[slug] = live.audit(folder, data)
    if len(fingerprints) > 1:
        raise ValueError("different character sets across games")
    if live.canon(summaries) != live.canon(
        json.loads((out / "games.json").read_bytes())
    ):
        raise ValueError("trial audit mismatch")
    return summaries


def measure(out, probes, summaries, *, actor=None, profiles=8, reading=False):
    """Close the two games first. Never score an interrupted game."""
    from scripts.last_word import sealed_votes as analysis

    if probes.resolve() == out.resolve():
        raise ValueError("use a separate probe directory")
    finished = []
    for slug, _ in DEALS:
        target = probes / slug
        if summaries[slug]["stopped"]:
            if target.exists():
                raise ValueError("unexpected scores on a stopped game")
            continue
        if actor is not None:
            analysis.collect(out / slug, target, actor, profiles)
        if analysis.read(target / "design.json")["budget"] != profiles:
            raise ValueError("profile count changed")
        analysis.diagnose(out / slug, target)
        finished.append(slug)
    if reading:
        for slug in finished:
            if actor is not None:
                analysis.reading_check(out / slug, probes / slug, actor.engine)
            analysis.reading_check(out / slug, probes / slug)
    return finished


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--enable-inference", action="store_true")
    action.add_argument(
        "--verify-series", action="store_true", help="Reconstruct a saved series on CPU"
    )
    p.add_argument(
        "--measure", type=Path, help="Separate directory for post-game measurements"
    )
    p.add_argument(
        "--profiles", type=int, default=8, choices=range(82), metavar="0..81"
    )
    p.add_argument(
        "--reading", action="store_true", help="Include private question checks"
    )
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--english",
        action="store_true",
        help="Restrict public token starts and use an English character set",
    )
    group.add_argument(
        "--restricted",
        action="store_true",
        help="Exclude selected public token starts before sampling",
    )
    p.add_argument(
        "--remind-from",
        type=Path,
        help="Replay the circle of an English series and change only the private reminder task",
    )
    args = p.parse_args()
    if args.remind_from is not None and (
        not args.english or args.remind_from.resolve() == args.out.resolve()
    ):
        p.error("--remind-from requires --english and distinct source and destination")
    if args.reading and not args.measure:
        p.error("--reading requires --measure")
    if args.measure and args.measure.resolve() == args.out.resolve():
        p.error("keep measurements separate")
    actor = live.Qwen() if args.enable_inference else None
    if actor is not None:
        play(
            args.out,
            actor,
            restricted=args.restricted,
            english=args.english,
            remind_from=args.remind_from,
        )
    results = check_series(
        args.out,
        restricted=args.restricted,
        english=args.english,
        remind_from=args.remind_from,
    )
    if args.measure:
        done = measure(
            args.out,
            args.measure,
            results,
            actor=actor,
            profiles=args.profiles,
            reading=args.reading,
        )
        print("Verified measurements on", len(done), "complete rounds.")
    stopped = sum(bool(r["stopped"]) for r in results.values())
    print("Verified", len(results), "journals including", stopped, "referee stops.")
    if actor is not None and stopped:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
