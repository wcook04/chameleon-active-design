"""Read-only analysis of the locally frozen five-card CPU diagnostic.

Usage: python scripts/last_word/cross_card.py BUNDLE [--out NEW_DIRECTORY]
Give the directory containing raw/, tokenizer.json, cross.py and frozen.sha256.
No model is loaded. Requires NumPy and the tokenizers package.
"""

from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from dataclasses import replace
from functools import lru_cache

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from chameleon_active_design.copying import (
    copy_distance,
    factorial,
    noncopy_certificate,
    token_certificate,
    preference_reversal,
)
from chameleon_active_design.free_play import (
    LEXEME,
    CARDS,
    start_probabilities,
    word_prompt,
)
from chameleon_active_design.order_evidence import evidence_law
from scripts.last_word import open_table as game
from scripts.last_word.order_analysis import TOKENIZER

MODES = ("visible", "swapped", "covered", "avoid")
ARMS = ("clean", "double", "grid", "rest", "control0", "control1", "zero")
SPECS = (
    ("food", "Pizza", "Cake", "pepperoni", "birthday", "slice", "party"),
    ("movies", "Titanic", "Avatar", "iceberg", "Pandora", "Cameron", "blockbuster"),
    ("countries_01", "Japan", "Egypt", "Tokyo", "Cairo", "history", "travel"),
    ("musicals", "Cats", "Hamilton", "feline", "duel", "Broadway", "ensemble"),
    ("fairy_tales", "Cinderella", "Aladdin", "slipper", "lamp", "magic", "palace"),
    ("countries_02", "Kenya", "Iceland", "Nairobi", "Reykjavik", "plains", "holiday"),
)
IDS_SHA = "c0e36a614a02578501be02769493cc826386c2cae5a02584349d387e3c27ba9b"
STOP = 151645
PUBLIC = (
    "The referee privately draws one of the 16 items uniformly. "
    "Player 1 is dealer. Speaking order is 1, 2, 3, 4."
)


def require(test, reason):
    if not test:
        raise ValueError(reason)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def mean(rows):
    return math.fsum(rows) / len(rows)


def expected(j, mode, side):
    slug, a, b, ca, cb, w1, w2 = SPECS[j]
    original = CARDS[slug]
    mapping = (
        {a: b, b: a}
        if mode == "swapped"
        else {a: "[covered]", b: "[covered]"}
        if mode == "covered"
        else {}
    )
    card = replace(
        original, grid=tuple(tuple(mapping.get(x, x) for x in r) for r in original.grid)
    )
    words = [[ca, cb][side], w1, w2]
    request = word_prompt(card, 4, None, words, PUBLIC)
    stem, tail = request.split("It is your turn.")
    if mode == "avoid":
        request = (
            stem
            + "Do not say any item printed on the Topic Card. It is your turn."
            + tail
        )

    def wrap(text):
        return (
            "<|im_start|>user\n"
            + text
            + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )

    name = stem + "Guess the secret now. Reply with its exact printed name."
    guess = wrap(name) + "Item:" if mode in ["visible", "swapped"] else None
    return dict(
        label=f"{j}-{mode}-{side}",
        side=side,
        mode=mode,
        words=words,
        slug=slug,
        items=list(original.all_items()),
        pair=[a, b],
        public=wrap(request) + "Word:",
        guess=guess,
    ), card


def check_context(v, j, mode, side, tok):
    want, card = expected(j, mode, side)
    require(all(v[k] == x for k, x in want.items()), "unexpected prompt")
    enc = tok.encode(v["public"], add_special_tokens=False)
    marks = set()
    for coord, name in card.coord_to_item().items():
        start = v["public"].index(coord + ": ") + 4
        marks.update(
            i
            for i, (a, b) in enumerate(enc.offsets)
            if a < start + len(name) and b > start
        )
    require(sorted(marks) == v["marked"], "item source mask")
    forms = {" " + x for w in v["items"] if " " not in w for x in (w, w.lower())}
    forms.update(" **" + x + "**" for w in v["pair"] for x in (w, w.lower()))
    for stage, strings in [
        ("speech", forms),
        ("private", {" " + w for w in v["items"]} if v["guess"] else set()),
    ]:
        require(set(v[stage]) == strings, "candidate paths")
        require(
            len(set(map(tuple, v[stage].values()))) == len(strings), "repeated path"
        )
        context = v["public" if stage == "speech" else "guess"]
        if not context:
            continue
        pre = tok.encode(context, add_special_tokens=False).ids
        for text, path in v[stage].items():
            require(
                path[-1] == STOP
                and STOP not in path[:-1]
                and tok.encode(
                    context + text + "<|im_end|>", add_special_tokens=False
                ).ids
                == pre + path
                and tok.decode(path[:-1], skip_special_tokens=False) == text,
                "invalid path spelling",
            )


def validate(root):
    from tokenizers import Tokenizer

    raw = root / "raw"
    frozen = {
        line.split()[1]: line.split()[0]
        for line in (root / "frozen.sha256").read_text().splitlines()
    }
    require(
        set(frozen) == {"cross.py", "plan.md", "tokenizer.json"}
        and frozen["tokenizer.json"] == TOKENIZER
        and all(digest(root / name) == x for name, x in frozen.items()),
        "snapshot digest",
    )
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    require(digest(raw / "ids.npy") == IDS_SHA, "token support mismatch")
    ids = np.load(raw / "ids.npy")
    m = read(raw / "manifest.json")
    data = read(raw / "scores.json")
    require(
        m["temperature"] == 0.9 and m["stop"] == STOP and set(m["arms"]) == set(ARMS),
        "policy",
    )
    target = [list(x) for x in game.arms()["double"]]
    for arm, heads in m["arms"].items():
        if arm.startswith("control"):
            ix = int(arm[-1])
            filename = (
                ROOT
                / "results/day_run/records/part_a/boost_controls_19"
                / f"ctrl_{ix:02d}_seed{53001 + ix}.json"
            )
            require(
                heads == read(filename)["payload"]["heads"]
                and sorted(h[0] for h in heads) == sorted(h[0] for h in target)
                and not any(h in target for h in heads),
                "control intervention",
            )
        else:
            require(heads == ([] if arm == "clean" else target), "target intervention")
    a = data["audit"]
    require(
        a["checks"] == 2 * 21 * len({h[0] for h in target})
        and a["partition_max"] < 0.001
        and a["same"]
        and a["tv"] < 0.001,
        "failed inference diagnostics",
    )
    todo = [(j, mode, side) for j in range(5) for mode in MODES for side in range(2)]
    todo.append((5, "visible", 0))
    for v, ix in zip(m["views"], todo, strict=True):
        check_context(v, *ix, tok)
    paths = {v["label"] + "-" + g for v in m["views"] for g in ARMS}
    require(
        set(data["result"]) == paths
        and {f.stem for f in raw.glob("*.npy")} == paths | {"0-visible-0-ref", "ids"},
        "score inventory",
    )

    def starts(k):
        z = np.load(raw / (k + ".npy"))
        require(z.shape == (151936,) and np.isfinite(z).all(), "invalid start scores")
        return start_probabilities(z[ids])

    tv = float(abs(starts("0-visible-0-clean") - starts("0-visible-0-ref")).sum() / 2.0)
    require(abs(tv - a["tv"]) < 1e-10, "unreproduced reference")
    return m, data, tok, ids, starts


def observe(v, slot, prob, ids):
    paths = {}
    for branch in ["speech", "private"]:
        require(v[branch].keys() == slot[branch].keys(), "path record mismatch")
        trace = {}
        totals = {}
        for word, tokens in v[branch].items():
            logs = slot[branch][word]
            prefix = ()
            for token, lp in zip(tokens, logs, strict=True):
                require(math.isfinite(lp) and lp <= 1e-8, "invalid log probability")
                if branch == "speech" and not prefix:
                    ix = np.searchsorted(ids, token)
                    require(
                        ids[ix] == token and abs(math.log(prob[ix]) - lp) < 1e-9,
                        "start likelihood mismatch",
                    )
                edges = trace.setdefault(prefix, {})
                require(
                    abs(edges.get(token, lp) - lp) < 1e-11, "inconsistent shared tokens"
                )
                edges[token] = lp
                prefix += (token,)
            totals[word] = math.exp(math.fsum(logs))
        require(
            all(
                math.fsum(math.exp(x) for x in e.values()) <= 1.0 + 1e-9
                for e in trace.values()
            )
            and math.fsum(totals.values()) <= 1.0 + 1e-9,
            "inconsistent event mass",
        )
        paths[branch] = totals
    speech = paths["speech"]
    names = v["items"]
    private = [paths["private"][" " + x] for x in names] if v["guess"] else None

    def law(forms):
        return [math.fsum(speech[f] for f in forms(w)) for w in v["pair"]]

    printed = law(lambda w: [" " + w])
    plain = law(lambda w: [" " + w, " " + w.lower()])
    exact = law(
        lambda w: (
            [" " + x for x in (w, w.lower())]
            + [" **" + x + "**" for x in (w, w.lower())]
        )
    )
    j = v["side"]
    matched = v["pair"][j]
    wrong = v["pair"][1 - j]
    other = math.fsum(
        speech[" " + x]
        for w in names
        if w not in v["pair"] and " " not in w
        for x in [w, w.lower()]
    )
    require(min(exact) > 0 and min(printed) > 0, "underflow on event")
    return dict(
        exact=exact,
        plain=plain,
        printed=printed,
        hit=exact[j],
        foil=exact[1 - j],
        separation=exact[j] - exact[1 - j],
        other_plain=other,
        printed_separation=printed[j] - printed[1 - j],
        plain_separation=plain[j] - plain[1 - j],
        log_ratio=math.log(exact[j] / exact[1 - j]),
        printed_log_ratio=math.log(printed[j] / printed[1 - j]),
        private=private,
        private_hit=private[names.index(matched)] if private else None,
        private_foil=private[names.index(wrong)] if private else None,
        top=names[int(np.argmax(private))] if private else None,
        canonical=math.fsum(private) if private else None,
    )


def summarize(rows):
    keys = [
        "hit",
        "foil",
        "separation",
        "other_plain",
        "plain_separation",
        "printed_separation",
        "log_ratio",
        "printed_log_ratio",
        "private_hit",
        "private_foil",
        "canonical",
    ]
    return {k: mean([r[k] for r in rows]) for k in keys if rows[0][k] is not None}


def trace_copy(base, changed, include_private):
    a = [v["exact"] for v in base]
    b = [v["exact"] for v in changed]
    result = {"copy": copy_distance(a, b)}
    if include_private:
        qs = [(x["private"], y["private"]) for x, y in zip(base, changed)]
        result["private_copy"] = copy_distance(a, b, qs)
        result["private_tv_upper"] = [
            1.0 - math.fsum(min(x, y) for x, y in zip(p, q)) for p, q in qs
        ]
        result["private_only"] = result["private_copy"]["box"]
        result["private_only_floor"] = [
            max(
                max(l - v, v - u, 0.0)
                for (l, u), v in zip(box, [*target, 1 - sum(target)])
            )
            for box, target in zip(result["private_only"], b)
        ]
    return result


def source_effects(stats):
    """Pass source interventions by name, independent of collection order."""
    return {
        key: factorial(
            clean=base,
            grid=stats["grid"][key],
            rest=stats["rest"][key],
            double=stats["double"][key],
        )
        for key, base in stats["clean"].items()
    }


def evaluate(root):
    m, data, tok, ids, starts = validate(root)

    @lru_cache(maxsize=None)
    def decode(t):
        return tok.decode([int(t)], skip_special_tokens=False)

    # Restrict this particular temperature diagnostic to unambiguous
    # single English-looking tokens. No filtering applies to the sampler.
    lexical = re.compile(r" [A-Za-z]{3,}")
    tokens = [
        (i, decode(t).strip().lower())
        for i, t in enumerate(ids)
        if lexical.fullmatch(decode(t))
    ]
    rows = {}
    checks = {}
    paired = {}
    reversals = {}

    @lru_cache(maxsize=16)
    def retain(terms):
        prefixes = {t[:i] for t in terms for i in range(1,len(t)+1)}
        def fresh(w):
            return w not in prefixes and all(w[:i] not in terms for i in range(1,len(w)+1))
        return np.array([i for i,w in tokens if fresh(w)])
    for v in m["views"]:
        label = v["label"]
        broad = CARDS[v["slug"]].topic + " country movie musical tale covered"
        blocked = set(
            LEXEME.findall(" ".join([broad, *v["items"], *v["words"]]).casefold())
        )

        cut = retain(frozenset(blocked))
        base = starts(label+"-clean")
        base_atoms = evidence_law(ids,base,STOP,decode,limit=2048)
        if not v["side"]:
            paired = {}
        for arm in ARMS:
            key = label + "-" + arm
            p = base if arm=="clean" else starts(key)
            rows[key] = observe(v, data["result"][key], p, ids)
            if arm not in ("clean", "double", "control0", "control1"):
                continue
            # Retain lexical token identities shared across the two histories,
            # excluding possible copies of either earlier word list.
            if not v["side"]:
                paired[arm] = (cut, p[cut])
            elif arm != "clean":
                pool = paired["clean"][0]
                cols = np.intersect1d(pool, cut, assume_unique=True)
                ix = np.searchsorted(pool, cols)
                before = np.array([paired["clean"][1][ix], base[cols]])
                after = np.array([paired[arm][1][ix], p[cols]])
                # Restrict the witness search only. This cannot strengthen the guarantee.
                peak = after.max(0)
                keep = np.argsort(-peak,kind="stable")[:256]
                keep = keep[peak[keep]>=1e-6]
                z = preference_reversal(before[:, keep], after[:, keep])
                if z["columns"] is not None:
                    z["ids"] = [int(ids[cols[keep][j]]) for j in z["columns"]]
                    z["text"] = [decode(t) for t in z["ids"]]
                reversals[label.rsplit("-", 1)[0] + "-" + arm] = z
            if arm == "clean":
                continue
            atoms = evidence_law(ids, p, STOP, decode, limit=2048)
            private = None
            if v["guess"]:
                private = (rows[label + "-clean"]["private"], rows[key]["private"])
            ev = noncopy_certificate(base_atoms, atoms, blocked, private)
            tc = token_certificate(base[cut], p[cut])

            def detail(i):
                idx = cut[i]
                return dict(
                    id=int(ids[idx]),
                    text=decode(ids[idx]),
                    clean=float(base[idx]),
                    edited=float(p[idx]),
                )

            # Keep a short, reproducible witness and the full list of index pairs.
            pairs = tc.pop("violations")
            tc["top"] = [[detail(i), detail(j)] for d, i, j in pairs[:5]]
            tc["pairs"] = [[int(ids[cut[i]]), int(ids[cut[j]])] for d, i, j in pairs]
            checks[key] = dict(tokens=tc, words=ev)
    contrast = []
    for j, (slug, *_) in enumerate(SPECS[:5]):
        for mode in MODES:
            panel = {g: [rows[f"{j}-{mode}-{k}-{g}"] for k in [0, 1]] for g in ARMS}
            stats = {g: summarize(part) for g, part in panel.items()}
            changes = source_effects(stats)
            distances = {
                g: trace_copy(
                    panel["clean"], panel[g], bool(panel["clean"][0]["private"])
                )
                for g in ["double", "control0", "control1", "grid", "rest", "zero"]
            }
            contrast.append(
                dict(
                    card=slug,
                    mode=mode,
                    stats=stats,
                    changes=changes,
                    distances=distances,
                )
            )
    return dict(
        audit=data["audit"],
        raw_sha256=digest(root / "raw" / "scores.json"),
        contrasts=contrast,
        rows=rows,
        noncopy=checks,
        reversals=reversals,
    )


def flatten(result):
    flat = []
    for i, c in enumerate(result["contrasts"]):
        j = i // 4
        for g, d in c["distances"].items():
            stats = c["stats"]
            row = {
                "card": c["card"],
                "mode": c["mode"],
                "arm": g,
                **stats[g],
                **{"delta_" + k: v - stats["clean"][k] for k, v in stats[g].items()},
            }
            for field in ("copy", "private_copy"):
                if field in d:
                    row[field + "_lower"] = d[field]["lower"]
                    row[field + "_upper"] = d[field]["upper"]
            if "private_only_floor" in d:
                row["private_only_floor"] = mean(d["private_only_floor"])
                row["private_tv_upper"] = mean(d["private_tv_upper"])
            if g in ("double", "control0", "control1"):
                row["reversal_lower"] = result["reversals"][f"{j}-{c['mode']}-{g}"][
                    "lower"
                ]
                checks = [
                    result["noncopy"][f"{j}-{c['mode']}-{side}-{g}"] for side in [0, 1]
                ]
                for level, fields in [
                    ("words", ["direct", "via_name", "addition", "via_name_addition"]),
                    ("tokens", ["scaling_floor", "monotone_floor"]),
                ]:
                    for field in fields:
                        if field in checks[0][level]:
                            row[level + "_" + field] = mean(
                                [v[level][field] for v in checks]
                            )
            flat.append(row)
    return flat


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bundle", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    result = evaluate(args.bundle)
    flat = flatten(result)
    if args.out:
        args.out.mkdir(exist_ok=False, parents=True)
        (args.out / "analysis.json").write_text(
            json.dumps(result, indent=1, allow_nan=False) + "\n"
        )
        with (args.out / "effects.csv").open("w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=list(dict.fromkeys(k for v in flat for k in v))
            )
            writer.writeheader()
            writer.writerows(flat)
    for mode in MODES:
        focus = [r for r in flat if r["mode"] == mode and r["arm"] == "double"]
        delta = [r["delta_separation"] for r in focus]
        print(
            f"{mode:10s} mean change {100 * mean(delta):+8.3f} points, individual cards",
            " ".join(f"{100 * x:+.3f}" for x in delta),
        )


if __name__ == "__main__":
    main()
