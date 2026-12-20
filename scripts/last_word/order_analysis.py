"""Offline prefix evidence for a complete Open Table replay or the small CPU pilot.

No model weights are used. The only external file is the pinned tokenizer.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from chameleon_active_design.order_evidence import (
    comparisons,
    evidence_law,
    prefix_bound,
    witness,
)
from chameleon_active_design.free_play import start_probabilities, TEMPERATURE
from scripts.last_word import open_table as game
from chameleon_active_design.order_evidence import adverse_comparison, order_interaction
from chameleon_active_design.free_play import LEXEME

TOKENIZER = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"


def decoder(path):
    if path is None or hashlib.sha256(path.read_bytes()).hexdigest() != TOKENIZER:
        raise ValueError("Supply tokenizer.json from the pilot Qwen3-4B snapshot")
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(path))

    @lru_cache(maxsize=50000)
    def decode(t):
        return tok.decode([int(t)], skip_special_tokens=False)

    return decode


def view(ids, stop, logits, private, log_mass, decode, ends=None, limit=2048):
    p = start_probabilities(logits)
    q = np.array(private, dtype=float)
    if log_mass > 1e-8 or not math.isfinite(log_mass):
        raise ValueError("Invalid canonical name mass")
    mass = min(math.exp(log_mass), 1.0)
    atoms = evidence_law(ids, p, stop, decode, ends, limit)
    return dict(q=q, p=p, full=np.r_[q * mass, 1 - mass], mass=mass, atoms=atoms)


def contrast(a, b):
    q, p = ([a[k], b[k]] for k in ("q", "p"))
    u, v = a["atoms"], b["atoms"]
    row = comparisons(q, p, u, v)
    row["outside_category_lower"] = prefix_bound([a["full"], b["full"]], u, v)[
        "word_gap_prefix"
    ]
    row["name_mass"] = [a["mass"], b["mass"]]
    row["example_rule"] = (
        witness(u, v, row["prefix_prior"]) if row["word_gap_prefix"] > 1e-10 else []
    )
    return row


def compare_panel(folder, tokenizer):
    """Reconstruct the existing records with the v6 audit before scoring them."""
    summary = game.audit(folder)
    if "order" not in summary["completed"]:
        raise ValueError("Only a complete order replay can be analyzed")
    spec = json.loads((folder / "manifest.json").read_text())["specification"]
    if spec["kind"] == "synthetic":
        decode = game.Fixture.parts.__getitem__
    else:
        if spec["snapshot"]["tokenizer.json"] != TOKENIZER:
            raise ValueError("unexpected tokenizer in replay")
        decode = decoder(tokenizer)
    rows = []
    for phase, deal in game.tasks(spec):
        if phase != "order":
            continue
        record = json.loads((folder / "order" / f"{deal.key}.json").read_text())
        sets = []
        for event in record["events"]:
            e = event["record"]
            ids, z = game.unpack_start(e["start"])
            ends = {x["token"]: x["end_probability"] for x in e["children"]}
            if any(decode(x["token"]) != x["text"] for x in e["children"]):
                raise ValueError("saved start spelling disagrees with tokenizer")
            q = e["private"]
            sets.append(
                view(
                    ids,
                    e["start"]["stop"],
                    z,
                    q["probabilities"],
                    q["log_mass"],
                    decode,
                    ends,
                )
            )
        extra = {
            "countries_01": "country",
            "countries_02": "country",
            "movies": "movie",
            "musicals": "musical",
            "fairy_tales": "tale",
        }
        context = [
            deal.card.topic,
            extra.get(deal.slug, ""),
            *deal.card.all_items(),
            *record["outcome"]["words"],
        ]
        forbidden = set(LEXEME.findall(" ".join(context).casefold()))
        for tag, i, j in [
            ("order_clean", 0, 1),
            ("order_double", 2, 3),
            ("repeat", 0, 4),
        ]:
            row = contrast(sets[i], sets[j])
            row.update(adverse_comparison(sets[i], sets[j], forbidden))
            if tag == "order_clean":
                row["edit_order_interaction"] = order_interaction(
                    sets[:2], sets[2:4], forbidden
                )
                row["items"] = list(deal.card.all_items())
            old = record["outcome"]["comparisons"][tag]
            if (
                abs(row["token_gap"] - old["token_gap"]) > 1e-9
                or row["word_gap_prefix"] + 1e-9 < old["word_gap_lower"]
            ):
                raise ValueError(
                    "prefix bound must retain every measured complete path"
                )
            rows.append(
                dict(
                    block=deal.key,
                    family=deal.slug.split("_0")[0],
                    setting=tag,
                    stop_only=old["word_gap_lower"],
                    **row,
                )
            )
    fields = [
        "stop_only",
        "word_gap_prefix",
        "word_tv_prefix",
        "prefix_min_mass",
        "two_draw_gap_lower",
        "outside_category_lower",
        "uniform_temperature_lower",
        "robust_word_gap",
        "initial_accuracy_floor",
        "private_accuracy_ceiling",
        "private_ten_ceiling",
        "initial_excess_over_ten",
    ]
    totals = {}
    for setting in ["order_clean", "order_double", "repeat"]:
        data = [r for r in rows if r["setting"] == setting]
        by = {}
        for f in sorted(set(r["family"] for r in data)):
            part = [r for r in data if r["family"] == f]
            by[f] = {k: math.fsum(r[k] for r in part) / len(part) for k in fields}
        totals[setting] = {
            "by_family": by,
            "equal_family": {
                k: math.fsum(r[k] for r in by.values()) / len(by) for k in fields
            },
        }
    return dict(
        source=summary["kind"],
        blocks=summary["verified"]["order"],
        totals=totals,
        rows=rows,
    )


def pilot(folder, tokenizer, limit=2048):
    decode = decoder(tokenizer)
    d = json.loads((folder / "measurement.json").read_text())
    if (
        d["temperature"] != TEMPERATURE
        or d["stop"] != 151645
        or d["heads"] != [list(z) for z in game.arms()["double"]]
        or d["validation"]["tv"] >= 0.001
        or not d["validation"]["argmax_equal"]
    ):
        raise ValueError("unexpected intervention, reference drift, or policy mismatch")
    if (
        hashlib.sha256((folder / "ids.npy").read_bytes()).hexdigest()
        != "c0e36a614a02578501be02769493cc826386c2cae5a02584349d387e3c27ba9b"
    ):
        raise ValueError("token ID file differs from the pilot")
    ids = np.load(folder / "ids.npy", allow_pickle=False)
    if not (
        ids.ndim == 1
        and ids.size == 151656
        and np.all(np.diff(ids) > 0)
        and ids[0] == 0
        and ids[-1] < 151936
    ):
        raise ValueError("unexpected legal vocabulary")
    rows = []
    if (
        len(d["views"]) != 6
        or d["settings"] != [1, 2, 0]
        or len(d["result"]) != 18
        or [v["label"] for v in d["views"]]
        != ["5-1-0", "5-1-1", "1-0-0", "1-0-1", "0-0-0", "0-0-1"]
    ):
        raise ValueError(
            "pilot requires all three paired histories and all three weight settings"
        )
    for a, b in zip(d["views"][::2], d["views"][1::2], strict=True):
        if a["words"] != b["words"][::-1] or a["items"] != b["items"]:
            raise ValueError("unmatched views")
        cases = {}
        for g in d["settings"]:
            group = []
            for v in (a, b):
                name = v["label"] + "-" + str(g)
                slot = d["result"][name]
                z = np.load(folder / f"{name}.npy", allow_pickle=False)[ids]
                if (
                    len(slot["private_logp"]) != 16
                    or len(v["paths"]) != 16
                    or any(
                        len(pt) != len(lp) or pt[-1] != d["stop"] or max(lp) > 1e-8
                        for pt, lp in zip(v["paths"], slot["private_logp"])
                    )
                ):
                    raise ValueError("incomplete private response")
                logs = np.array([math.fsum(p) for p in slot["private_logp"]])
                log_mass = float(np.logaddexp.reduce(logs))
                if not math.isclose(
                    log_mass, slot["log_mass"], abs_tol=1e-10
                ) or not np.allclose(
                    np.exp(logs - log_mass), slot["private_probs"], atol=1e-12
                ):
                    raise ValueError("private path error")
                u = view(
                    ids,
                    d["stop"],
                    z,
                    slot["private_probs"],
                    log_mass,
                    decode,
                    limit=limit,
                )
                for t, s, p in slot["top"]:
                    if (
                        decode(t) != s
                        or abs(u["p"][np.searchsorted(ids, t)] - p) > 1e-9
                    ):
                        raise ValueError(
                            "stored start disagrees with logit or tokenizer"
                        )
                group.append(u)
            cases[g] = group
            row = contrast(*group)
            row.update(
                case=a["label"].rsplit("-", 1)[0],
                words=a["words"],
                gain=g,
                name_top=[a["items"][int(u["q"].argmax())] for u in group],
                top_probability=[float(u["q"].max()) for u in group],
                start_top=[decode(ids[int(u["p"].argmax())]) for u in group],
            )
            rows.append(row)
        for g in d["settings"]:
            if g == 1:
                continue
            for i in range(2):
                rows.append(
                    dict(
                        case=a["label"].rsplit("-", 1)[0],
                        gain=g,
                        order=i,
                        **contrast(cases[1][i], cases[g][i]),
                    )
                )
    return dict(
        source="exploratory CPU float32, authored histories",
        rows=rows,
        tokenizer=TOKENIZER,
        validation=d["validation"],
        limit=limit,
    )


def archive():
    """Exercise the same comparison on the day-run response formats."""
    from scripts.last_word.day_results import (
        ARMS,
        DEFAULT,
        analyze,
        order_comparison,
        probs,
    )

    analyze(DEFAULT)
    original = order_comparison()
    out = {}

    def vector(d):
        return np.array([d[k] for k in sorted(d)])

    for arm in ARMS:
        rows = []
        pairs = original[arm]["random_layout"]["pairs"]
        for i in range(12):
            folder = DEFAULT / "records" / "part_a" / arm
            payload = json.loads((folder / f"pair_{i:02d}.json").read_text())["payload"]
            for side in range(2):
                a, b = [
                    payload["histories"][f"side{side}_" + h] for h in ("early", "late")
                ]
                q = [vector(h["direct"]["probs_16"]) for h in (a, b)]
                p = [
                    np.mean(
                        [
                            vector(probs(m["logits_by_cell"]))
                            for m in h["remapped"]["maps"]
                        ],
                        0,
                    )
                    for h in (a, b)
                ]
                # Terminal codes are disjoint cell events. There is no unknown completion.
                result = comparisons(
                    q, p, *[{str(j) + "|": t for j, t in enumerate(v)} for v in p]
                )
                old = pairs[2 * i + side]["hidden_cell_gap"]
                if abs(result["word_gap_prefix"] - old) > 1e-9:
                    raise ValueError(
                        "cell comparison disagrees with archived calculation"
                    )
                rows.append(
                    dict(index=i, side=side, target=a["intended_item"], **result)
                )
        out[arm] = {
            "pairs": rows,
            "above_one_point": {
                k: sum(d[k] > 0.01 for d in rows)
                for k in (
                    "token_gap",
                    "two_draw_gap_lower",
                    "uniform_temperature_lower",
                )
            },
        }
    return {"source": "decoded answer letters, uniform hidden layout", "arms": out}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", action="store_true")
    source.add_argument("--pilot", type=Path)
    source.add_argument("--run", type=Path)
    ap.add_argument(
        "--tokenizer",
        type=Path,
        help="tokenizer.json, used for model observations except the archive",
    )
    a = ap.parse_args()
    if a.archive:
        out = archive()
    elif a.pilot:
        out = pilot(a.pilot, a.tokenizer)
    else:
        out = compare_panel(a.run, a.tokenizer)
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
