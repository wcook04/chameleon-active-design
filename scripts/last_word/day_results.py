"""Recount the interrupted December run. All inputs are saved, no inference is used."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import io
from itertools import combinations
import json
import math
from pathlib import Path
from statistics import mean, median
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts.last_word.audit import family_mean, probs, rounded, tv
from scripts.last_word.check_day_choices import ARMS, _exact, audit_day, check_pair, require
from scripts.last_word.run_v3_part_a import _fit_kl_single_multiplier, _kl_div
from scripts.last_word.v3_common import (
    PAIRS, family_of_card, load_archived_head_config, load_verified_record,
    record_key, sha256_file, sha256_json,
)

DEFAULT = ROOT / "results" / "day_run"
PARTIAL = "xor_specific_0x"
FAMILIES = sorted({family_of_card(p.card) for p in PAIRS})
BASE, BOOST, ZERO = ARMS


def macro(rows, field):
    return family_mean((r["family"], r[field]) for r in rows)


def close(a, b):
    require(math.isclose(a, b, abs_tol=1e-8), f"inconsistent measurements {a} vs {b}")


def raw_hash(folder):
    paths = [folder / "manifest.json", folder / "part_a_timing_projection.json"]
    paths.extend(sorted((folder / "records").rglob("*.json")))
    return sha256_json({p.relative_to(folder).as_posix(): sha256_file(p) for p in paths})


def controls(folder, info):
    config = load_archived_head_config()
    freeze = info["head_config"]
    archive = json.loads((ROOT / "results/data/head_circuit_parameters_qwen3_4b.json").read_text())
    candidates = sorted(archive["verified_candidate_heads"], key=lambda h: -h["train_mean_dC"])
    require(len(candidates) == 42 and archive["n_clean_c1_dirs_train"] == 6, "discovery split")
    require([[h["layer"], h["head"]] for h in candidates[:8]] == freeze["top_xor_heads"],
            "head selection inconsistent with discovery scores")
    for k in ("top_xor_heads", "xor_specific_heads", "naming_specific_heads"):
        require([list(x) for x in config[k]] == freeze[k], f"changed heads for {k}")
    out = []
    for i, ref in enumerate(config["boost_controls_19"]):
        seed = ref["seed"]
        require(seed == freeze["boost_control_seeds"][i], "control order")
        path = folder / "records" / "part_a" / "boost_controls_19" / f"ctrl_{i:02d}_seed{seed}.json"
        key = record_key(info["manifest_hash"], info["qwen_snapshot"]["snapshot_hash"],
                         f"boost_ctrl_{seed}", "direct_2str_48", i, seed=seed)
        rec = load_verified_record(path, key)
        require(rec is not None, f"missing or invalid control {seed}")
        c = rec["payload"]
        require(c["seed"] == seed and c["heads"] == ref["heads"] and c["gain_applied"] == 2
                and c["ctrl_idx"] == i, "control edit mismatch")
        ratios = list(c["layer_norm_ratios"].values())
        require(len(ratios) == 7 and all(x > 0 for x in ratios), "missing layer norms")
        for j, (r, pair) in enumerate(zip(c["pairs"], PAIRS, strict=True)):
            require(r["pair_idx"] == j and r["card"] == pair.card
                    and r["family"] == family_of_card(pair.card), "control design mismatch")
            for order in ("early", "late"):
                z = r["L_by_history"]
                close((z[f"side0_{order}"] - z[f"side1_{order}"]) / 2, r["D_" + order])
            close((r["D_early"] + r["D_late"]) / 2, r["D_mean"])
        close(macro(c["pairs"], "D_mean"), c["D_equal_family"])
        wins = sum((1 - 2 * side) * r["L_by_history"][f"side{side}_{o}"] > 0
                   for r in c["pairs"] for side in (0, 1) for o in ("early", "late"))
        out.append(dict(seed=seed, D=c["D_equal_family"], paired=wins, ratios=ratios,
                        omit={f: macro([r for r in c["pairs"] if r["family"] != f], "D_mean")
                              for f in FAMILIES}))
    return out


def scaling(examples):
    """Fit on four topics, evaluate on the fifth. Each topic has unit total weight."""
    folds = {}
    for held in FAMILIES:
        train = [e for e in examples if e[0] != held]
        test = [e for e in examples if e[0] == held]
        counts = Counter(e[0] for e in train)
        fit = _fit_kl_single_multiplier([e[1] for e in train], [e[2] for e in train],
                                        [1 / counts[e[0]] for e in train])
        a = fit["a"]
        folds[held] = dict(**fit, KL=mean(_kl_div(p, z, a) for _, z, p, *_ in test),
                           residual_D=mean(le - a * lc for _, _, _, lc, le in test))
    return folds


def choice(h, other):
    d = h["direct"]
    target = h["intended_item"]
    z = d["raw_log_p_16"]
    p = probs(z)
    for k in z:
        close(p[k], d["probs_16"][k])
    best = max(z, key=z.get)
    require(best == d["decision"]["cell_order_top"], "direct winner mismatch")
    wrong = max((k for k in z if k != target), key=z.get)
    raw = d["greedy"]
    text = _exact(raw["raw_text"])
    hit = not raw["truncated"] and text == _exact(target)
    return dict(top=best, hit=best == target, tie=d["decision"]["n_tied_top"] > 1,
                greedy=raw["raw_text"].strip(), exact=hit, truncated=raw["truncated"],
                off_board=text not in {_exact(x) for x in z}, agree=_exact(best) == text,
                rival_margin=z[target] - z[other], best_other=wrong, margin=z[target] - z[wrong],
                rank=1 + sum(v > z[target] for v in z.values()), p=p[target],
                nll=-math.log(p[target]), off_pair=1 - p[target] - p[other],
                no_grid=(1 - 2 * h["side"]) * h["no_grid"]["L_a_minus_b"],
                item_tokens=d["token_lens_16"][target])


def labels(h):
    maps = h["remapped"]["maps"]
    votes, dist = [], []
    for m in maps:
        z = m["logits_by_cell"]
        p = probs(z)
        t = h["intended_cell"]
        close(p[t], m["p_intended"])
        winner = max(z, key=z.get)
        require(winner == m["decoded_top_cell"], "decoded winner mismatch")
        ties = [k for k in z if z[winner] - z[k] <= 1e-9]
        votes.append(dict(cell=winner, hit=winner == t, tied=len(ties) > 1,
                          credit=(t in ties) / len(ties), loss=-math.log(p[t]),
                          mass=m["legal_mass_ap"]))
        dist.append(p)
    agree = sum(a["cell"] == b["cell"] for a, b in combinations(votes, 2))
    return votes, agree, dist


def summarize_arm(arm, payloads, clean, details):
    rows, tag_rows, examples, pairs, clues, priors = [], [], [], [], [], []
    copies = Counter()
    for i, data in enumerate(payloads):
        family = family_of_card(PAIRS[i].card)
        require(family == data["family"], "wrong family")
        items = data["items"]
        hist = data["histories"]
        nc = data["controls"]["no_clue"]["raw_log_p_16"]
        priors.append(dict(pair=i, top=max(nc, key=nc.get), L=nc[items[0]] - nc[items[1]]))
        for s, t in enumerate(items):
            cc = data["controls"]["copy_check"][f"side{s}"]
            copies["board"] += max(cc["raw_log_p_16"], key=cc["raw_log_p_16"].get) == t
            copies["text"] += not cc["greedy"]["truncated"] and _exact(cc["greedy"]["raw_text"]) == _exact(t)
        for order in ("early", "late"):
            ds = []
            for s, t in enumerate(items):
                key = f"side{s}_{order}"
                h, c = hist[key], clean[i]["histories"][key]
                require(h["side"] == s and h["order"] == order, "wrong order")
                row = dict(pair=i, family=family, order=order, side=s, target=t, rival=items[1-s],
                           clues=" / ".join(h["clues"]), **choice(h, items[1-s]))
                votes, agree, dist = labels(h)
                ds.append(dist)
                row["map_agreements"] = agree
                row["map_TV"] = mean(tv(a, b) for a, b in combinations(dist, 2))
                for j, v in enumerate(votes):
                    tag_rows.append(dict(family=family, pair=i, side=s, order=order, layout=j, **v))
                zc, pe = c["direct"]["raw_log_p_16"], h["direct"]["probs_16"]
                lc = zc[t] - zc[items[1-s]]
                examples.append((family, np.array(list(zc.values())), np.array([pe[k] for k in zc]),
                                 lc, row["rival_margin"]))
                for mode, clue in h["clues_gen"].items():
                    clues.append(dict(mode=mode, **clue))
                rows.append(row)
            distance = mean(tv(a, b) for a, b in zip(*ds, strict=True))
            for r in rows[-2:]:
                r["cue_TV"] = distance
        pair = [r for r in details if r["branch"] == "direct" and r["pair"] == i]
        pairs.append(dict(pair=i, family=family, items=items, D=mean(r["shift"] for r in pair),
                          early=pair[0]["shift"], late=pair[1]["shift"],
                          loss=mean(r["target_loss"] for r in pair),
                          hits=sum(r["hit"] for r in rows[-4:]), text=sum(r["exact"] for r in rows[-4:])))
    groups = {}
    for name, subset in ([(f, [r for r in rows if r["family"] == f]) for f in FAMILIES] +
                         [(o, [r for r in rows if r["order"] == o]) for o in ("early", "late")] +
                         [("all", rows)]):
        if not subset:
            continue
        groups[name] = dict(n=len(subset), D=macro(subset, "rival_margin"), nll=macro(subset, "nll"),
                            no_grid=macro(subset, "no_grid"), off_pair=macro(subset, "off_pair"),
                            rank=macro(subset, "rank"), paired=sum(r["rival_margin"] > 0 for r in subset),
                            **{k: sum(r[k] for r in subset) for k in
                               ("hit", "tie", "exact", "truncated", "off_board", "agree")})
    tags = dict(hits=sum(r["hit"] for r in tag_rows), ties=sum(r["tied"] for r in tag_rows),
                credit=macro(tag_rows, "credit"), nll=macro(tag_rows, "loss"),
                legal_mass=macro(tag_rows, "mass"), agreement=sum(r["map_agreements"] for r in rows),
                map_TV=macro(rows, "map_TV"), cue_TV=macro(rows, "cue_TV"))
    generated = {m: {k: sum(c[k] for c in clues if c["mode"] == m)
                     for k in ("legal", "repeated_prior_clue", "disclosed_secret", "board_item_leak", "truncated")}
                 for m in ("greedy", "seed_1701", "seed_2903")}
    full = arm != PARTIAL
    if full:
        close(groups["all"]["D"], macro(pairs, "D"))
    return (dict(groups=groups, tags=tags, clues=generated, priors=priors, copies=dict(copies),
                 pairs=pairs, scaling=scaling(examples) if full and arm != BASE else {}), rows, tag_rows)


def transitions(before, after, field):
    return dict(Counter(f"{int(a[field])}_to_{int(b[field])}" for a, b in zip(before, after, strict=True)))


def analyze(folder):
    info = json.loads((folder / "manifest.json").read_text())
    model = info["qwen_snapshot"]
    require(sha256_json({"name": model["checkpoint_name"], "hashes": model["file_hashes"]})[:16]
            == model["snapshot_hash"], "snapshot metadata hash mismatch")
    for name, digest in info["source_hashes"].items():
        require(sha256_file(ROOT / name) == digest, f"source changed since collection: {name}")
    audit = audit_day(folder)
    matched = controls(folder, info)
    results, cases, tags = {}, {}, {}
    clean = []  # BASE is loaded before the partial arm.
    for arm in (*ARMS, PARTIAL):
        paths = sorted((folder / "records" / "part_a" / arm).glob("pair_*.json"))
        require(len(paths) == (5 if arm == PARTIAL else 12), f"unexpected coverage: {arm}")
        payloads, detail = [], []
        for i, path in enumerate(paths):
            key = record_key(info["manifest_hash"], info["qwen_snapshot"]["snapshot_hash"], arm, "full_pair", i)
            rec = load_verified_record(path, key)
            require(rec and rec["arm"] == arm and rec["pair_idx"] == i, f"invalid record: {path}")
            payloads.append(rec["payload"])
            if arm == PARTIAL:
                detail.extend(check_pair(i, payloads[-1], clean[i]["controls"]["no_clue"]["raw_log_p_16"]))
        if arm == BASE:
            clean = payloads
        a, rows, lab = summarize_arm(arm, payloads, clean, detail or audit["pairs"][arm])
        if arm != PARTIAL:
            for branch, group in [("direct", a["groups"]["all"]), ("all_maps", a["tags"])]:
                expected = audit["summary"][branch][arm]["mean"]
                close(group["nll"], expected["target_loss"])
            close(a["groups"]["all"]["D"], audit["summary"]["direct"][arm]["mean"]["shift"])
            close(a["tags"]["credit"], audit["summary"]["all_maps"][arm]["mean"]["board_credit"])
        results[arm], cases[arm], tags[arm] = a, rows, lab
    for arm in (BOOST, ZERO, PARTIAL):
        a, rows = results[arm], cases[arm]
        before = cases[BASE][:len(rows)]
        a["transitions"] = transitions(before, rows, "hit")
        a["tag_transitions"] = transitions(tags[BASE][:len(tags[arm])], tags[arm], "hit")
        for label, orig, edit, field in [("direct", before, rows, "nll"),
                                        ("letters", tags[BASE][:len(tags[arm])], tags[arm], "loss")]:
            # Additive contributions to the overall change. Keep zeroes outside each stratum.
            a[label + "_loss_change"] = {
                f"{i}_to_{j}": family_mean(
                    (c["family"], (e[field] - c[field]) if (c["hit"], e["hit"]) == (i, j) else 0)
                    for c, e in zip(orig, edit, strict=True))
                for i in range(2) for j in range(2)}
        a["pair_flips"] = sum((c["rival_margin"] > 0) != (e["rival_margin"] > 0)
                              for c, e in zip(before, rows, strict=True))
        a["changed"] = [dict(before=c, after=e) for c, e in zip(before, rows, strict=True) if c["top"] != e["top"]]
        a["rank_moves"] = {k: sum(f(c["rank"], e["rank"]) for c, e in zip(before, rows, strict=True))
                           for k, f in [("better", int.__gt__), ("worse", int.__lt__), ("same", int.__eq__)]}
    for name, rows in cases.items():
        a = results[name]
        a["rank_counts"] = dict(Counter(r["rank"] for r in rows))
        a["correct_both"] = sum(all(r["hit"] for r in rows[i:i+2]) for i in range(0, len(rows), 2))
        a["no_clue_side_A"] = sum(p["L"] > 0 for p in a["priors"])
    results[BOOST]["runner_up"] = [dict(before=c, after=e) for c, e in
                                   zip(cases[BASE], cases[BOOST], strict=True) if c["rank"] == 2]
    comparisons = {}
    for f in ["all", *FAMILIES]:
        def score(arm, f=f):
            subset = [p for p in results[arm]["pairs"] if p["family"] != f]
            return macro(subset, "D")
        ctrl = [c["D"] if f == "all" else c["omit"][f] for c in matched]
        comparisons[f] = dict(delta=score(BOOST) - score(BASE),
                              rank=1 + sum(d >= score(BOOST) for d in ctrl),
                              max_control_delta=max(ctrl) - score(BASE),
                              min_control_delta=min(ctrl) - score(BASE))
    out = dict(raw_sha256=raw_hash(folder), manifest_hash=info["manifest_hash"],
               arms=results, matched=matched, exclude=comparisons, measures=audit["summary"])
    return rounded(out), cases


def paired_outcomes(rows):
    """Count both sides at fixed roll and order, keeping the two tests distinct."""
    pairs = {}
    for r in rows:
        key = r["pair"], r["order"]
        sides = pairs.setdefault(key, {})
        require(r["side"] not in sides, "duplicate clue history")
        sides[r["side"]] = r
    result = {}
    for name, win in (("rival", lambda r: r["rival_margin"] > 0),
                      ("board", lambda r: r["hit"])):
        counts = Counter()
        for sides in pairs.values():
            require(set(sides) == {0, 1}, "incomplete clue pair")
            a, b = sides[0], sides[1]
            require((a["target"], a["rival"]) == (b["rival"], b["target"]),
                    "clue pair targets do not exchange")
            counts[int(win(a)) + int(win(b))] += 1
        hits = sum(win(r) for r in rows)
        require(hits == len(pairs) + counts[2] - counts[0], "paired hit count")
        result[name] = dict(both=counts[2], one=counts[1], neither=counts[0], hits=hits)
    # The exchanged target is the rival, so its loss is nll + rival_margin.
    # Random allocation averages two *losses*, not two probabilities.
    loss = macro(rows, "nll")
    swapped = family_mean((r["family"], r["nll"] + r["rival_margin"]) for r in rows)
    result["loss"] = dict(actual=loss, exchanged=swapped, random=(loss + swapped) / 2,
                          advantage=swapped - loss)
    return result


def render_cases(cases):
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    metrics = ["top", "greedy", "hit", "rival_margin", "best_other", "margin", "rank", "p", "nll", "no_grid"]
    meta = ["pair", "family", "order", "side", "clues", "target", "rival", "item_tokens"]
    writer.writerow(meta + [f"{a}_{m}" for a in ARMS for m in metrics])
    for triple in zip(*(cases[arm] for arm in ARMS), strict=True):
        require(all([r[k] for k in meta] == [triple[0][k] for k in meta] for r in triple), "unaligned histories")
        writer.writerow([triple[0][k] for k in meta] + [rounded(r[m]) for r in triple for m in metrics])
    return out.getvalue()


def render_rivals(folder):
    """All target-versus-other comparisons, including unchanged and wrong answers."""
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["pair", "history", "target", "competitor", "designated", "clean_margin",
                     "doubled_margin", "pair_change", "board_change"])
    for i, pair in enumerate(PAIRS):
        records = [json.loads((folder / "records" / "part_a" / arm / f"pair_{i:02d}.json").read_bytes())
                   ["payload"]["histories"] for arm in (BASE, BOOST)]
        for key in sorted(records[0]):
            a, b = [h[key]["direct"]["raw_log_p_16"] for h in records]
            t = records[0][key]["intended_item"]
            require(t in pair.items and a.keys() == b.keys() and len(a) == 16, "rival panel")
            before, after = max(a, key=a.get), max(b, key=b.get)
            board_change = ("fixed" if after == t else "broken") if before != after and t in (before, after) else (
                "wrong_to_wrong" if before != after else "unchanged")
            for name in sorted(set(a) - {t}):
                x, y = a[t] - a[name], b[t] - b[name]
                require(x != 0 and y != 0, "Tied comparisons need an explicit tie category")
                change = "gained" if x < 0 < y else "lost" if y < 0 < x else "unchanged"
                writer.writerow([i, key, t, name, name in pair.items, rounded(x), rounded(y), change, board_change])
    return out.getvalue()


def score_information(scores):
    """A hypothetical draw from each saved 16-way vector, with a fair arm prior.

    All information is conditional on the authored history. The stored winner
    was deterministic. Nothing here estimates the open speaker's word law.
    """
    def term(x, y):
        if not x:
            return 0.
        return .5 * x * math.log2(2 * x / (x + y))

    def js(x, y):
        return math.fsum(term(a,b) + term(b,a) for a,b in zip(x,y,strict=True))

    rows = []
    for key, (family, target, p) in sorted(scores[BASE].items()):
        new_family, new_target, q = scores[BOOST][key]
        require((family, target) == (new_family,new_target) and p.keys() == q.keys()
                and len(p) == 16, "inconsistent private-name scores")
        for law in (p, q):
            require(all(math.isfinite(x) and x >= 0. for x in law.values()), "invalid score vector")
            close(math.fsum(law.values()), 1.)
        full = js(list(p.values()), [q[w] for w in p])
        binary = js([p[target], 1-p[target]], [q[target], 1-q[target]])
        distance = tv(p, q)
        delta = q[target] - p[target]
        require(full + 1e-12 >= binary and distance + 1e-12 >= abs(delta),
                "invalid information contraction")
        def describe(law):
            winner = max(law, key=law.get)
            return dict(winner=winner, top_mass=law[winner], target_mass=law[target],
                        target_rank=1 + sum(a > law[target] for a in law.values()))
        rows.append(dict(pair=key[0], history=key[1], family=family, target=target,
                         original=describe(p), doubled=describe(q),
                         same_winner=max(p, key=p.get)==max(q, key=q.get),
                         score_tv=distance, target_delta=delta, absolute_target_delta=abs(delta),
                         name_bits=full, correctness_bits=binary, within_error_bits=full-binary))

    def summary(group):
        fields = ("score_tv", "target_delta", "absolute_target_delta",
                  "name_bits", "correctness_bits", "within_error_bits")
        if not group:
            return {"n": 0}
        return dict(n=len(group), target_gains=sum(x["target_delta"] > 0 for x in group),
                    median_target_delta=median(x["target_delta"] for x in group),
                    gains_at_least_one_pp=sum(x["target_delta"] >= .01 for x in group),
                    losses_at_least_one_pp=sum(x["target_delta"] <= -.01 for x in group),
                    tv_at_least_tenth=sum(x["score_tv"] >= .10 for x in group),
                    mean={k: mean(x[k] for x in group) for k in fields},
                    equal_family={k: macro(group, k) for k in fields})
    return {"all": summary(rows), "unchanged": summary([x for x in rows if x["same_winner"]]),
            "changed": summary([x for x in rows if not x["same_winner"]]), "rows": rows}


def open_word_comparison(folder=DEFAULT):
    """Post-hoc diagnostics for open play. Uses no outcomes from the new protocol."""
    from chameleon_active_design.free_play import display
    from scripts.last_word.audit import analyze_games

    words, encodings, scores = {}, {}, {a: {} for a in (BASE, BOOST)}
    modes = ("greedy", "seed_1701", "seed_2903")
    for arm in ARMS:
        records = {}
        for file in sorted((folder / "records" / "part_a" / arm).glob("pair_*.json")):
            row = json.loads(file.read_text())
            for name, h in row["payload"]["histories"].items():
                key = row["pair_idx"], name
                require(key not in records, "duplicate history")
                if arm in scores:
                    scores[arm][key] = (row["payload"]["family"], h["intended_item"],
                                        h["direct"]["probs_16"])
                replies = [h["clues_gen"][m] for m in modes]
                for r in replies:
                    word = display(r["raw_text"], r["truncated"])["word"]
                    encodings.setdefault(word, set()).add(tuple(r["token_ids"]))
                records[key] = (h["clues"], h["intended_item"], h["direct"]["decision"], replies)
        require(len(records) == 48, "incomplete day settings")
        words[arm] = records

    day = Counter()
    transitions = []
    for key, (clues, item, base, original) in sorted(words[BASE].items()):
        for arm in ARMS:
            h, target, _, replies = words[arm][key]
            require((h, target) == (clues, item), "unpaired stimulus")
            for r in replies:
                visible = display(r["raw_text"], r["truncated"])["word"]
                day["responses"] += 1
                day["space_word_stop"] += int(r["hit_turn_end"] and r["raw_text"] == " " + visible)
                day["one_content_token"] += int(len(r["token_ids"]) == 1)
        _, _, edited, doubled = words[BOOST][key]
        before, after = [[r["raw_text"] for r in a] for a in (original, doubled)]
        changed = base["cell_order_top"] != edited["cell_order_top"]
        day[f"name_{int(changed)}_any_word_{int(before != after)}"] += 1
        if changed:
            transitions.append(dict(pair=key[0], history=key[1], target=item,
                                    before=base["cell_order_top"], after=edited["cell_order_top"],
                                    corrected=edited["cell_order_hit"] and not base["cell_order_hit"],
                                    words_before=before, words_after=after))
        _, x, y = before
        _, a, b = after
        day["within_original"] += int(x == y)
        day["within_doubled"] += int(a == b)
        day["cross_opposite_seed"] += int(x == b) + int(y == a)
        day["cross_same_seed"] += int(x == a) + int(y == b)
    day["distinct_words"] = len(encodings)
    day["multiple_observed_encodings"] = sum(len(x) > 1 for x in encodings.values())
    day["crossed_sum"] = day["within_original"] + day["within_doubled"] - day["cross_opposite_seed"]

    pilot = json.loads((folder.parent / "last_word" / "games.json").read_text())
    analyze_games(pilot)
    paired, totals = {}, {}
    for deal in pilot["deals"]:
        for row in deal["rounds"]:
            a, b = row["revote_full"], row["revote_names_only"]
            group = paired.setdefault(f"full_{int(a['caught'])}_names_{int(b['caught'])}", Counter())
            group["rows"] += 1
            group["full_minus_names_points"] += a["cham_pts"] - b["cham_pts"]
            for name, r in (("full", a), ("names", b)):
                t = totals.setdefault(name, Counter())
                t["catches"] += int(r["caught"])
                t["scoring_rescues"] += int(r["caught"] and r["rescued"])
                t["unscored_correct"] += int(not r["caught"] and r["rescued"])
                t["points"] += r["cham_pts"]
                t[f"seat{row['chameleon_seat']}"] += r["cham_pts"]
                require(r["cham_pts"] == (int(r["rescued"]) if r["caught"] else 2), "scoring mismatch")
    return {"day": dict(day), "changed_names": transitions,
            "private_score_information": score_information(scores),
            "paired_verdicts": paired, "pilot_totals": totals}


def order_comparison(folder=DEFAULT):
    """Can the same randomized name-to-label rule reproduce both orders?

    Historical labels serve as a software and measurement check only. There
    are four label layouts per order pair, not four independent histories.
    """
    from chameleon_active_design.free_play import choice_frontier
    result = {}
    for arm in ARMS:
        rows, pooled = [], []
        for index in range(12):
            path = folder/"records"/"part_a"/arm/f"pair_{index:02d}.json"
            payload = json.loads(path.read_text())["payload"]
            for s in (0, 1):
                a, b = [payload["histories"][f"side{s}_{o}"] for o in ("early", "late")]
                require(a["clues"] == b["clues"][::-1], "mismatched order pair")
                q = [x["direct"]["probs_16"] for x in (a, b)]
                require(q[0].keys() == q[1].keys(), "different names")
                private = [[v[k] for k in sorted(v)] for v in q]
                layout_cells = []
                for j, (x, y) in enumerate(zip(a["remapped"]["maps"], b["remapped"]["maps"], strict=True)):
                    require(x["layout_idx"] == y["layout_idx"] == j, "different label layout")
                    # The same label is an output under either order. Use the
                    # actual 16 letter logits, independently of cell ordering.
                    r = [probs(v["logits_by_letter"]) for v in (x, y)]
                    require(len(r[0]) == 16 and r[0].keys() == r[1].keys(), "invalid letters")
                    labels = [[v[k] for k in sorted(v)] for v in r]
                    cells = [probs(v["logits_by_cell"]) for v in (x, y)]
                    for v, decoded in zip((x, y), cells, strict=True):
                        require(len(decoded) == 16 and set(decoded) == {f"{c}{n}" for c in "ABCD" for n in range(1, 5)},
                                "different cell sets")
                        require(tv(decoded, v["probs_by_cell"]) < 1e-9, "inconsistent cell probabilities")
                    layout_cells.append([[v[k] for k in sorted(v)] for v in cells])
                    measures = choice_frontier(private, labels)
                    reverse = choice_frontier(labels, private)
                    rows.append({"index": index, "target": a["intended_item"], "layout": j,
                                 "family": payload["family"], "name_tv": measures["private_tv"],
                                 "letter_tv": measures["token_tv"], "letter_gap": measures["token_gap"],
                                 "prior": measures["token_prior"], "reverse_gap": reverse["token_gap"]})
                # Draw a layout uniformly, independently of the order. Decode
                # the response to a board cell before hiding the layout.
                require(len(layout_cells) == 4, "missing label layout")
                joint = np.array(layout_cells).transpose(1, 0, 2) / 4
                row = {"index": index, "side": s, "target": a["intended_item"], "family": payload["family"]}
                for key, channel in (("observed", joint.reshape(2, -1)), ("hidden", joint.sum(axis=1))):
                    row[key + "_cell_gap"] = choice_frontier(private, channel)["token_gap"]
                    row[key + "_name_gap"] = choice_frontier(channel, private)["token_gap"]
                require(row["hidden_cell_gap"] <= row["observed_cell_gap"] + 1e-10 and
                        row["hidden_name_gap"] + 1e-10 >= row["observed_name_gap"],
                        "hiding the layout cannot improve the cell experiment")
                pooled.append(row)
        require(len(rows) == 96 and len(pooled) == 24, "missing order comparisons")
        result[arm] = {"rows": rows, "mean_equal_family": {
            k: macro(rows, k) for k in ("name_tv", "letter_tv", "letter_gap", "reverse_gap")},
            "letter_above_one_point": sum(v["letter_gap"] > .01 for v in rows),
            "missed_by_equal_prior": sum(v["letter_gap"] > .01 and v["letter_tv"] <= v["name_tv"]
                                         for v in rows),
            "both_directions_above_one_point": sum(min(v["letter_gap"], v["reverse_gap"]) > .01
                                                    for v in rows)}
        result[arm]["random_layout"] = {"pairs": pooled}
        for key in ("observed", "hidden"):
            cell, name = key + "_cell_gap", key + "_name_gap"
            result[arm]["random_layout"][key] = {
                "cell_above_one_point": sum(v[cell] > .01 for v in pooled),
                "name_above_one_point": sum(v[name] > .01 for v in pooled),
                "both_above_one_point": sum(min(v[cell], v[name]) > .01 for v in pooled),
                "mean_equal_family": {metric: macro(pooled, metric) for metric in (cell, name)}}
    return result



def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true", help="Verify outputs without writing")
    cli.add_argument("--compare-run", type=Path, help="Also compare original raw file hashes")
    cli.add_argument("--open-words", action="store_true",
                     help="Read-only comparison of archived public words, names and outcomes")
    cli.add_argument("--order-check", action="store_true",
                     help="Read-only comparison of printed and remapped name distributions")
    cli.add_argument("--paired", action="store_true",
                     help="Count successes on both, one or neither side of each clue pair")
    args = cli.parse_args()
    result, cases = analyze(DEFAULT)
    if args.compare_run:
        require(raw_hash(args.compare_run) == result["raw_sha256"], "original raw files differ")
    outputs = {"summary.json": json.dumps(result, indent=2, allow_nan=False) + "\n",
               "choices.csv": render_cases(cases), "rivals.csv": render_rivals(DEFAULT)}
    for name, body in outputs.items():
        path = DEFAULT / name
        if args.check or args.open_words or args.order_check or args.paired:
            require(path.read_text() == body, f"stale {path}")
        else:
            path.write_text(body)
    if args.paired:
        print(json.dumps({arm: paired_outcomes(cases[arm]) for arm in ARMS}, indent=2))
        return
    if args.order_check:
        print(json.dumps(order_comparison(), indent=2, allow_nan=False))
        return
    if args.open_words:
        print(json.dumps(open_word_comparison(), indent=2, allow_nan=False))
        return
    print("Verified 36 main records, 19 matched edits and 5 partial records.")
    for arm in ARMS:
        g = result["arms"][arm]["groups"]["all"]
        print(f"{arm}: {g['hit']}/48 printed choices, {g['paired']}/48 paired, D={g['D']:.3f}, loss={g['nll']:.3f}")
    print("Directional rank:", result["exclude"]["all"]["rank"], "of 20")


if __name__ == "__main__":
    main()
