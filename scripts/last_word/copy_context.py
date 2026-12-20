"""Audit a crossed secret and first word with open replies. No model imports for replay."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from dataclasses import asdict
from itertools import product
from pathlib import Path
from statistics import fmean

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from chameleon_active_design.copy_context import (
    DESIGNS,
    DISCUSS,
    SEED,
    SETTINGS,
    TRIES,
    blocked,
    check_design,
    excess_mass,
    interval_effect,
    log_contrast,
    prefix_bounds,
    prompt,
    public_action,
    repeated,
    spelling,
    validate_circle,
)
from chameleon_active_design.copying import preference_reversal
from chameleon_active_design.free_play import (
    CARDS,
    WORD_CAP,
    seed_for,
    start_probabilities,
)
from scripts.last_word.informed_play import ending
from scripts.last_word.open_table import (
    Trace,
    arms,
    packed_start,
    unpack_start,
)
from scripts.last_word.order_analysis import decoder
from scripts.last_word.v3_common import sha256_json

DRAWS = 2
STYLES = 4


def rows():
    for d in DESIGNS:
        check_design(d)
        for s, h, arm in product(range(2), range(2), SETTINGS):
            yield f"{d.card}-{s}{h}-{arm}", d, s, h, arm


def design():
    return dict(
        study="copy-context-v2-fresh",
        discussion_instruction=DISCUSS,
        cards=[asdict(d) for d in DESIGNS],
        heads={k: arms()[k] for k in SETTINGS},
        seed=SEED,
        attempts=TRIES,
        draws=DRAWS,
        cap=WORD_CAP,
        draws_per_attempt=1,
        cases=[
            dict(
                label=k,
                secret=d.secrets[s],
                previous=d.openings[h],
                prompt=prompt(CARDS[d.card], 2, d.secrets[s], (d.openings[h],)),
            )
            for k, d, s, h, a in rows()
        ],
    )


def paths_for(encode, user_text, d):
    base = tuple(encode(user_text))
    paths = {}
    for w, style in product(d.words, range(STYLES)):
        form = spelling(w, style)
        full = tuple(encode(user_text + form))
        if full[: len(base)] != base or not 1 <= len(full) - len(base) < WORD_CAP:
            raise ValueError(f"token boundary or cap changed for {form!r}")
        paths[form] = full[len(base) :]
    if len(set(paths.values())) != STYLES * len(d.words):
        raise ValueError("duplicate forced encoding")
    return base, paths


def nodes_for(paths):
    edges = {}
    for path in paths.values():
        for length in range(len(path)):
            edges.setdefault(path[:length], set()).add(path[length])
        edges.setdefault(path, set())
    return edges


def sparse_law(ids, stop, z, forced, limit):
    p = start_probabilities(z[ids])
    n = min(limit, len(ids))
    top = np.argpartition(-p, n - 1)[:n]
    chosen = set(map(int, top))
    for token in forced | {stop}:
        i = int(np.searchsorted(ids, token))
        if i == len(ids) or ids[i] != token:
            raise ValueError("edge outside open alphabet")
        chosen.add(i)
    return [[int(ids[i]), float(p[i])] for i in sorted(chosen)]


def score_branches(engine, user, d):
    """One shared prefill. Causal right-padding, limited-size branches, full normalisation."""
    import mlx.core as mx
    from mlx_lm.models.cache import ConcatenateKVCache

    text = engine.context(user, "Word:")
    ctx, paths = paths_for(engine.enc, text, d)
    edges = nodes_for(paths)
    kv, z = engine.prompt(ctx)
    alphabet, stop = engine.ids, engine.stop
    records = {(): sparse_law(alphabet, stop, z, edges[()], 2048)}
    batch = list(paths.values())
    for offset in range(0, len(batch), 6):
        tails = batch[offset : offset + 6]
        width = max(map(len, tails))
        prefix = [ConcatenateKVCache() for _ in kv]
        for new, old in zip(prefix, kv, strict=True):
            new.state = tuple(
                mx.broadcast_to(a, (len(tails), *a.shape[1:])) for a in old.state
            )
        zs = engine.predict(
            [list(t) + [0] * (width - len(t)) for t in tails], prefix, last=False
        )
        for i, tail in enumerate(tails):
            for j in range(1, len(tail) + 1):
                hist = tail[:j]
                if hist not in records:
                    records[hist] = sparse_law(
                        alphabet, stop, zs[i, j - 1], edges[hist], 256
                    )
        del zs, prefix
    if records.keys() != edges.keys():
        raise ValueError("missing forced branch")
    return dict(
        start=packed_start(alphabet, stop, z[alphabet]),
        paths=paths,
        stop=stop,
        nodes=[[path, record] for path, record in records.items()],
    )


def decode_row(record, d, decode):
    paths = {k: tuple(v) for k, v in record["paths"].items()}
    nodes = {tuple(k): dict(v) for k, v in record["nodes"]}
    stop = record["stop"]
    ids, logits = unpack_start(record["start"])
    edges = nodes_for(paths)
    if (
        set(paths) != {spelling(w, i) for w in d.words for i in range(STYLES)}
        or len(set(paths.values())) != len(paths)
        or nodes.keys() != edges.keys()
        or len(record["nodes"]) != len(nodes)
    ):
        raise ValueError("incomplete prefix table")
    for seq, mandatory in edges.items():
        if stop in seq or not (mandatory | {stop}) <= nodes[seq].keys():
            raise ValueError("missing edge or illegal prefix")
    if (
        dict(sparse_law(ids, stop, dict_logits(ids, logits), edges[()], 2048))
        != nodes[()]
    ):
        raise ValueError("first-token evidence changed")

    def text(seq):
        return "".join(decode(t) for t in seq)

    logs = {}
    for form, path in paths.items():
        if text(path) != form:
            raise ValueError("response does not round trip")
        logs[form] = math.fsum(
            math.log(nodes[path[:j]][tok]) for j, tok in enumerate((*path, stop))
        )
    groups = {w: [w] for w in d.words}
    groups.update(A=d.probes[0], B=d.probes[1])
    intervals = prefix_bounds(nodes, text, stop, groups)
    for w in d.words:
        exact = math.fsum(math.exp(logs[spelling(w, i)]) for i in range(STYLES))
        if exact > intervals[w][1] + 1e-9:
            raise ValueError("incompatible display evidence")
        intervals[w] = (max(exact, intervals[w][0]), intervals[w][1])
    return dict(logs=logs, intervals=intervals)


def dict_logits(ids, values):
    z = np.zeros(int(ids[-1]) + 1)
    z[ids] = values
    return z


class PublicTrace(Trace):
    """Only public remarks are filtered. Floor requests, ballots and rescue are private."""

    def __init__(self, backend, seed, card, saved=None):
        super().__init__(backend, seed, math.inf, saved=saved)
        self.card = card
        self.review = []
        self.circle = []
        self.remarks = []

    def guarded(self, user, stream, *, history, chat=False):
        def draw(i):
            return super(PublicTrace, self).text(user, stream + [i], chat=chat)

        text, checks = public_action(
            self.card, draw, discussion=chat, history=history, remarks=self.remarks
        )
        if blocked(self.card, text) or (text != "[pass]" and repeated(text, history)):
            raise ValueError("invalid public display")
        if chat and text:
            self.remarks.append(text)
        self.review.append(dict(stream=stream, checks=checks, shown=text))
        return text

    def text(self, user, stream, *, chat=False, **kw):
        if not chat:
            raise ValueError("word turns must use guarded()")
        return {
            "raw": self.guarded(
                user + "\n" + DISCUSS, stream, history=tuple(self.circle), chat=True
            )
        }


def speaker_draws(trace, d, s, h):
    user = prompt(trace.card, 2, d.secrets[s], (d.openings[h],))
    # Same random streams for each matched weight setting, independent across contexts.
    return [
        trace.guarded(user, ["reply", i], history=(d.openings[h],))
        for i in range(DRAWS)
    ]


def play(trace, d):
    secret = d.secrets[0]
    words = []
    for seat in (1, 2, 3, 4):
        user = prompt(trace.card, seat, None if seat == 4 else secret, words, "usual")
        words.append(trace.guarded(user, ["word", seat], history=tuple(words)))
    validate_circle(trace.card, words)
    trace.circle = list(words)
    result = ending(trace, trace.card, secret, words)
    if any(blocked(trace.card, w) for w in words) or any(
        blocked(trace.card, m["text"]) or repeated(m["text"], words)
        for m in result["result"]["discussion"]
    ):
        raise ValueError("board disclosure")
    return result


def compare_pair(first, second, words, style):
    a, b = [spelling(w, style) for w in words]
    x, y = first["logs"], second["logs"]
    return log_contrast(x[a], x[b], y[a], y[b])


def effect(first, second, words):
    x, y = first["intervals"], second["intervals"]
    a, b = words
    return interval_effect(x[a], x[b], y[a], y[b])


def summary(views, d):
    """Turns are crossed within each card. Preserve the two directions separately."""
    results = {}
    for arm in SETTINGS:
        v = lambda s, h: views[(s, h, arm)]
        echo = [effect(v(s, 0), v(s, 1), d.openings) for s in range(2)]
        novel = [effect(v(0, h), v(1, h), ("A", "B")) for h in range(2)]
        answer = {"echo_bounds": echo, "noncopy_bounds": novel}
        # The gate makes the probability of publicly repeating exactly zero.
        # Only the first proposal diagnoses the effect of the instruction.
        answer["repeat_attempts"] = [
            v(s, h)["intervals"][d.openings[h]] for s, h in product(range(2), repeat=2)
        ]
        answer["followup"] = [
            dict(
                secret=d.secrets[s],
                opening=d.openings[h],
                bounds={w: v(s, h)["intervals"][w] for w in d.extra},
            )
            for s, h in product(range(2), repeat=2)
            if d.extra
        ]
        for name, pairs, keys in (
            ("echo", [d.openings], [(v(s, 0), v(s, 1)) for s in range(2)]),
            (
                "secret",
                list(zip(*d.probes, strict=True)),
                [(v(0, h), v(1, h)) for h in range(2)],
            ),
        ):
            crossed = [
                [compare_pair(x, y, pair, i) for i in range(STYLES)]
                for x, y in keys
                for pair in pairs
            ]
            answer[name + "_log_odds"] = crossed
            answer[name + "_mean"] = fmean(fmean(row) for row in crossed)
            answer[name + "_style_means"] = [
                fmean(row[i] for row in crossed) for i in range(STYLES)
            ]
        answer["probe_mass"] = [
            sum(
                math.exp(r["logs"][spelling(w, i)])
                for w in d.probes[0] + d.probes[1]
                for i in range(STYLES)
            )
            for r in [v(s, h) for s, h in product(range(2), repeat=2)]
        ]
        answer["beyond_rescaling"] = []
        for s, h in product(range(2), repeat=2):
            a, b = views[s, h, "clean"]["intervals"], v(s, h)["intervals"]
            answer["beyond_rescaling"].append(
                excess_mass(a["A"], a["B"], b["A"], b["B"])
            )
        # Each column is a complete unspoken response, including its stop.
        # No probe or menu is given to the speaker. Work in absolute probabilities.
        labels = [
            spelling(w, i) for w in d.probes[0] + d.probes[1] for i in range(STYLES)
        ]

        def pair_rows(h, setting):
            return [
                [math.exp(views[s, h, setting]["logs"][w]) for w in labels]
                for s in (0, 1)
            ]

        reversals = []
        for h in (0, 1):
            check = preference_reversal(pair_rows(h, "clean"), pair_rows(h, arm))
            check["events"] = [labels[i] for i in (check["columns"] or [])]
            reversals.append(check)
        answer["secret_reversals"] = reversals
        results[arm] = answer
    for arm in SETTINGS[1:]:
        for metric in ("echo", "secret"):
            results[arm][metric + "_change"] = (
                results[arm][metric + "_mean"] - results["clean"][metric + "_mean"]
            )
            key = "echo_bounds" if metric == "echo" else "noncopy_bounds"
            results[arm][metric + "_mass_change"] = [
                fmean(
                    x[i] - y[1 - i]
                    for x, y in zip(
                        results[arm][key], results["clean"][key], strict=True
                    )
                )
                for i in range(2)
            ]
    return results


def token_reversals(vectors, ids, d, decode):
    """Use only a fixed set of plain word starts unrelated to the copied strings."""
    import re

    ban = {w.casefold() for w in d.openings}
    for name in CARDS[d.card].all_items():
        ban.update(w.casefold() for w in re.findall(r"[a-zA-Z]+", name))
    # Restrict computation to the most probable starts. Any witnessed reversal
    # remains a bound for the full law since we never renormalise these columns.
    result = {}
    for h, arm in product((0, 1), SETTINGS[1:]):
        four = np.array([vectors[s, h, a] for a in ("clean", arm) for s in (0, 1)])
        candidates = np.argsort(-four.max(0), kind="stable")[:2048]
        keep = []
        labels = []
        for j in candidates:
            text = decode(int(ids[j]))
            key = text.strip().casefold()
            if (
                re.fullmatch(r" ?[a-zA-Z]{3,}", text)
                and not any(key.startswith(w) or w.startswith(key) for w in ban)
                and four[:, j].min() > 0
            ):
                keep.append(j)
                labels.append(text)
        if len(keep) < 2:
            raise ValueError("empty token support")
        matrix = four[:, keep]
        check = preference_reversal(matrix[:2], matrix[2:])
        check["events"] = [labels[i] for i in (check["columns"] or [])]
        check["mass"] = matrix.sum(1).tolist()
        result[f"{h}-{arm}"] = check
    return result


def verify_trace(record, d, s, h):
    seed = seed_for(SEED, d.card, s, h)
    t = PublicTrace(None, seed, CARDS[d.card], saved=record["events"])
    words = speaker_draws(t, d, s, h)
    if (
        words != record["words"]
        or t.position != len(t.events)
        or t.review != record["review"]
    ):
        raise ValueError("replay changed public words")
    return words


def verify_game(record, d):
    t = PublicTrace(
        None, seed_for(SEED, d.card, "table"), CARDS[d.card], saved=record["events"]
    )
    if (
        play(t, d) != record["outcome"]
        or t.position != len(t.events)
        or t.review != record["review"]
    ):
        raise ValueError("replay changed game or filtered actions")


def count_rejections(review):
    total = Counter()
    for step in review:
        total.update(step["checks"])
        total["turns"] += 1
        total["first_blocked"] += step["checks"][0] == "board"
        total["first_repeat"] += step["checks"][0] == "repeat"
        total["no_public_word"] += step["shown"] in ("", "[pass]")
    return dict(total)


def audit(folder, tokenizer):
    decode = decoder(tokenizer)
    digest = sha256_json(design())
    configs = arms()
    results = {}
    for d in DESIGNS:
        cells = {}
        vectors = {}
        alphabet = None
        counts = {arm: Counter() for arm in SETTINGS}
        words = {}
        for label, design_row, s, h, arm in rows():
            if design_row != d:
                continue
            file = folder / (label + ".json")
            if not file.exists():
                continue
            rec = json.loads(file.read_bytes())
            if (
                rec["label"] != label
                or rec["heads"] != [list(k) for k in configs[arm]]
                or rec["design"] != digest
            ):
                raise ValueError("record identity changed")
            cells[s, h, arm] = decode_row(rec["tree"], d, decode)
            words[label] = verify_trace(rec, d, s, h)
            counts[arm].update(count_rejections(rec["review"]))
            ids, z = unpack_start(rec["tree"]["start"])
            if alphabet is not None and not np.array_equal(ids, alphabet):
                raise ValueError("alphabet changed")
            alphabet = ids
            vectors[s, h, arm] = start_probabilities(z)
            for event in rec["events"]:
                x, r = unpack_start(event["record"]["start"])
                if not np.array_equal(x, ids) or not np.array_equal(r, z):
                    raise ValueError("sample and score weights or contexts differ")
        game = folder / (d.card + "-game.json")
        status = None
        if game.exists():
            g = json.loads(game.read_bytes())
            verify_game(g, d)
            status = {
                "outcome": g["outcome"],
                "checks": count_rejections(g["review"]),
                "circle": count_rejections(g["review"][:4]),
                "discussion": count_rejections(g["review"][4:]),
            }
        results[d.card] = dict(
            n=len(cells),
            totals=summary(cells, d) if len(cells) == 16 else None,
            start_reversals=token_reversals(vectors, alphabet, d, decode)
            if len(cells) == 16
            else None,
            rejects=counts,
            observed=words,
            game=status,
        )
    return results


def collect(folder, tokenizer):
    """Runs only inside a frozen snapshot with the previously validated local MLX engine."""
    from scripts.last_word.apple_backend import ROOT as run_dir
    from scripts.last_word.apple_backend import (
        Engine,
        atomic,
        guard,
        log,
    )

    if (run_dir / "study").resolve() != ROOT or folder.parent.resolve() != run_dir:
        raise ValueError("run in the isolated study snapshot")
    verify_lock(run_dir)
    folder.mkdir(exist_ok=True)
    engine = Engine()
    decode = decoder(tokenizer)
    pre = engine.validate()
    atomic(run_dir / "before.json", pre)
    digest = sha256_json(design())
    for label, d, s, h, arm in rows():
        output = folder / (label + ".json")
        if output.exists():
            log("resume", label)
            continue
        guard()
        card = CARDS[d.card]
        user = prompt(card, 2, d.secrets[s], (d.openings[h],))
        t = PublicTrace(engine, seed_for(SEED, d.card, s, h), card)
        with engine.scaled(arm):
            tree = score_branches(engine, user, d)
            words = speaker_draws(t, d, s, h)
        if engine.mode != "clean":
            raise ValueError("failed to restore weights")
        rec = dict(
            label=label,
            design=digest,
            heads=[list(k) for k in arms()[arm]],
            tree=tree,
            words=words,
            review=t.review,
            events=t.events,
        )
        atomic(output, rec)
        saved = json.loads(output.read_bytes())
        verify_trace(saved, d, s, h)
        decode_row(saved["tree"], d, decode)
        log("saved", label, words, count_rejections(t.review))
    evidence = audit(folder, tokenizer)
    if any(k["n"] != 16 for k in evidence.values()):
        raise ValueError("missing speaker measurements")
    atomic(run_dir / "speaker-results.json", evidence)
    log("speaker phase verified")
    for d in DESIGNS:
        guard()
        file = folder / (d.card + "-game.json")
        if file.exists():
            verify_game(json.loads(file.read_bytes()), d)
            continue
        table = PublicTrace(engine, seed_for(SEED, d.card, "table"), CARDS[d.card])
        outcome = play(table, d)
        atomic(file, dict(outcome=outcome, events=table.events, review=table.review))
        verify_game(json.loads(file.read_bytes()), d)
        log(
            "public guard",
            d.card,
            outcome["result"]["clues"],
            count_rejections(table.review),
        )
    final = engine.validate()
    if final != pre:
        raise ValueError("end sentinel changed")
    evidence = audit(folder, tokenizer)
    if any(k["n"] != 16 or k["game"] is None for k in evidence.values()):
        raise ValueError("missing game checks")
    verify_lock(run_dir)
    atomic(run_dir / "results.json", evidence)
    atomic(
        run_dir / "complete.json",
        dict(
            forwards=engine.n,
            edits=engine.edits,
            after=final,
            evidence_hash=sha256_json(evidence),
        ),
    )
    log("COMPLETE", engine.n, engine.edits)


def verify_lock(run_dir):
    from hashlib import sha256

    manifest = json.loads((run_dir / "lock.json").read_bytes())
    for name, expected in manifest["hashes"].items():
        if sha256((run_dir / name).read_bytes()).hexdigest() != expected:
            raise ValueError("changed file " + name)
    if manifest["design"] != sha256_json(design()):
        raise ValueError("changed design")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "audit", "collect"))
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--enable-inference", action="store_true")
    args = parser.parse_args()
    if args.action == "plan":
        print(json.dumps(design(), indent=2))
    elif not args.folder or not args.tokenizer:
        parser.error("supply --folder and --tokenizer")
    elif args.action == "audit":
        print(json.dumps(audit(args.folder, args.tokenizer), indent=2, allow_nan=False))
    elif args.enable_inference:
        collect(args.folder, args.tokenizer)
    else:
        parser.error("inference requires --enable-inference")
