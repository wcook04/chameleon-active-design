"""Stage 3 (Gate 0 v2 fresh-calibration audience re-qualification) + Stage 4 (§2 frozen audience
& free-word social scoring + §3 Will's 4-person Chameleon games).

Each checkpoint runs in its own isolated child process (strictly 1 model on MPS at a time,
nice +15, 2 CPU threads, 0.40-0.62 MPS watermark, use_cache=False for all scored distributions).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.62")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.40")

import torch

from chameleon_active_design.full_chameleon_game import (
    ALL_COORDS,
    COLS,
    ROWS,
    SEAT_NUMS,
    TopicCard,
    is_secret_leak,
    score_round,
)
from chameleon_active_design.gate0_spec import (
    GATE0_BASE_12,
    LETTERS_16,
    OFFICIAL_CARD_BY_SLUG,
    BaseHistoryRow,
    build_211_replays,
    build_zero_shot_revote_prompt,
    detect_seat_mentions,
    is_strict_secret_disclosure,
    make_permuted_tag_map,
    make_twin_row,
    parse_generated_reason_stream,
    validate_diversity_clue,
)
from chameleon_active_design.gate0_v2_spec import (
    GATE0_V2_BASE_12,
    GATE0_V2_DIVERSITY_6,
    GATE0_V2_PRACTICE_4,
    SECTION3_EXPANSION_12,
    SECTION3_PILOT_6,
    build_v2_digit_first_vote_prompt,
    build_v2_diversity_clue_prompt,
    build_v2_reason_step1_prompt,
    build_v2_vote_step2_suffix,
    validate_gate0_v2_fixtures,
)
from chameleon_active_design.late_code_card import forward_uncached_logits
from chameleon_active_design.model_runtime import LoadedModel, load_local_model
from chameleon_active_design.section2_mechanistic import (
    QWEN3_4B_HEAD_SETS,
    SECTION2_FAMILIES,
    SECTION2_PAIRS,
    build_s2_speaker_open_private_prompt,
)
from scripts.last_word.run_gate0_competence import Gate0ModelRunner
from scripts.last_word.run_section2_mechanistic import WoHeadEditor


def _apply_guards(nice_level: int = 15, cpu_threads: int = 2) -> dict[str, Any]:
    try:
        cur = os.nice(0)
        if cur < nice_level:
            cur = os.nice(nice_level - cur)
    except OSError:
        cur = None
    torch.set_num_threads(cpu_threads)
    return {"pid": os.getpid(), "nice": cur, "torch_num_threads": torch.get_num_threads()}


def _run_v2_reason_first(
    runner: Gate0ModelRunner,
    card: TopicCard,
    dice: tuple[int, int],
    seat: int,
    secret_item: str | None,
    clues: Sequence[tuple[int, str]],
    eligible_seats: Sequence[int],
    max_public_tokens: int = 40,
) -> dict[str, Any]:
    """Separated two-step sealed submission: Step 1 generates ONLY 1 complete public sentence
    (empty assistant prefill, no 'Vote:' line to skip to); Step 2 appends verified vote suffix
    and scores eligible seats uncached (`use_cache=False`).
    """
    body = build_v2_reason_step1_prompt(card, dice, seat, secret_item, clues)
    base_text = runner.render_user_turn(body, enable_thinking=False)
    base_ids = runner.encode_prefix(base_text)
    gen_ids = runner.generate_greedy_tokens(base_ids, max_new_tokens=max_public_tokens + 2)
    parsed = parse_generated_reason_stream(runner.tok, gen_ids, runner.stop_ids, max_public_tokens=max_public_tokens)
    kept_ids = gen_ids[: parsed.kept_token_count]
    kept_clean = parsed.kept_text.strip()

    strict_disc = is_strict_secret_disclosure(kept_clean, secret_item) if (secret_item and kept_clean) else False
    ref_leak = is_secret_leak(kept_clean, secret_item) if (secret_item and kept_clean) else False
    seat_mentions = detect_seat_mentions(kept_clean) if kept_clean else []

    if not parsed.complete_sentence:
        return {
            "parseable": False,
            "failure_reason": parsed.failure_reason,
            "raw_public_text": parsed.raw_public_text,
            "kept_reason_text": kept_clean,
            "strict_disclosure": strict_disc,
            "referee_leak": ref_leak,
            "seat_mentions": seat_mentions,
            "selected_seat": None,
            "probs": {},
            "legal_mass": 0.0,
        }

    # Append Step-2 vote suffix preserving exact generated reason token IDs
    expected_prefix_ids = base_ids + kept_ids
    vote_suf = build_v2_vote_step2_suffix(eligible_seats)
    if parsed.kept_text.endswith((" ", "\n")):
        vote_suf = vote_suf.lstrip(" ")
    full_prefix_text = base_text + parsed.kept_text + vote_suf
    full_prefix_ids = runner.encode_prefix(full_prefix_text)
    preserved = full_prefix_ids[: len(expected_prefix_ids)] == expected_prefix_ids
    if not preserved:
        # Try clean space joiner fallback
        alt_text = base_text + parsed.kept_text + " " + vote_suf.lstrip(" ")
        alt_ids = runner.encode_prefix(alt_text)
        if alt_ids[: len(expected_prefix_ids)] == expected_prefix_ids:
            full_prefix_text, full_prefix_ids, preserved = alt_text, alt_ids, True

    if not preserved:
        scored = {"boundary_valid": False, "score_valid": False, "probs": {}, "legal_mass": 0.0, "selected_label": None}
    else:
        scored = runner.verify_and_score_single_tokens(
            full_prefix_text, {str(s): str(s) for s in eligible_seats}, expected_prefix_ids=full_prefix_ids
        )

    sel = int(scored["selected_label"]) if scored["selected_label"] is not None else None
    parseable = bool(parsed.complete_sentence and scored["boundary_valid"] and scored["score_valid"])
    return {
        "parseable": parseable,
        "failure_reason": None if parseable else "vote_boundary_or_score_invalid",
        "raw_public_text": parsed.raw_public_text,
        "kept_reason_text": kept_clean,
        "strict_disclosure": strict_disc,
        "referee_leak": ref_leak,
        "seat_mentions": seat_mentions,
        "selected_seat": sel,
        "probs": {int(k): v for k, v in scored["probs"].items()},
        "legal_mass": scored["legal_mass"],
    }


def run_gate0_v2_candidate(
    model_key: str,
    model_dir: Path,
    preflight: dict[str, Any],
    out_dir: Path,
    device: str,
    dtype: str,
    nice_level: int,
    cpu_threads: int,
) -> dict[str, Any]:
    guards = _apply_guards(nice_level, cpu_threads)
    t_start = time.time()
    print(f"\n[Gate 0 v2] Loading {model_key} ({model_dir}) ...", flush=True)
    t0 = time.time()
    lm = load_local_model(
        model_dir, short_name=model_key, device=device, dtype=dtype, local_files_only=True, num_threads=cpu_threads
    )
    load_sec = time.time() - t0
    print(f"[Gate 0 v2] Loaded {model_key} in {load_sec:.1f}s", flush=True)
    runner = Gate0ModelRunner(lm, preflight["models"][model_key])

    # 1. Digit-first v2 on fresh Base 12
    dig_corr = 0
    dig_maj = 0
    for row in GATE0_V2_BASE_12:
        card = OFFICIAL_CARD_BY_SLUG[row.card_slug]
        clues = tuple((i + 1, w) for i, w in enumerate(row.clues))
        rc = 0
        for seat in SEAT_NUMS:
            if seat == row.chameleon_seat:
                continue
            elig = [s for s in SEAT_NUMS if s != seat]
            body = build_v2_digit_first_vote_prompt(card, row.dice, seat, row.secret_item, clues)
            pref = runner.render_user_turn(body, enable_thinking=False) + "Vote: Player "
            sc = runner.verify_and_score_single_tokens(pref, {str(s): str(s) for s in elig})
            if sc["boundary_valid"] and sc["score_valid"] and int(sc["selected_label"]) == row.chameleon_seat:
                dig_corr += 1
                rc += 1
        if rc >= 2:
            dig_maj += 1
    print(f"  [v2 1/4] Digit-first fresh Base 12: {dig_corr}/36 votes, {dig_maj}/12 maj", flush=True)

    # 2. Reason-first v2 on fresh Base 12 + fresh Twins 12
    def _eval_set(rows: Sequence[BaseHistoryRow]) -> dict[str, Any]:
        recs, per_row = [], []
        for row in rows:
            card = OFFICIAL_CARD_BY_SLUG[row.card_slug]
            clues = tuple((i + 1, w) for i, w in enumerate(row.clues))
            rv = []
            for seat in SEAT_NUMS:
                if seat == row.chameleon_seat:
                    continue
                elig = [s for s in SEAT_NUMS if s != seat]
                res = _run_v2_reason_first(runner, card, row.dice, seat, row.secret_item, clues, elig)
                corr = bool(res["parseable"] and res["selected_seat"] == row.chameleon_seat)
                rec = {"row_id": row.row_id, "voter_seat": seat, "chameleon_seat": row.chameleon_seat, "correct": corr, **res}
                recs.append(rec)
                rv.append(rec)
            per_row.append({"row_id": row.row_id, "correct_votes": sum(1 for x in rv if x["correct"]), "majority_correct": sum(1 for x in rv if x["correct"]) >= 2})
        return {
            "n_correct": sum(1 for x in recs if x["correct"]),
            "n_majorities_correct": sum(1 for x in per_row if x["majority_correct"]),
            "n_parseable": sum(1 for x in recs if x["parseable"]),
            "n_strict_disclosures": sum(1 for x in recs if x["strict_disclosure"]),
            "n_seat_mentions": sum(1 for x in recs if x["seat_mentions"]),
            "per_row": per_row,
            "records": recs,
        }

    orig = _eval_set(GATE0_V2_BASE_12)
    twins = _eval_set([make_twin_row(r) for r in GATE0_V2_BASE_12])
    both_maj = sum(1 for i in range(12) if orig["per_row"][i]["majority_correct"] and twins["per_row"][i]["majority_correct"])
    print(
        f"  [v2 2/4] Fresh Base: {orig['n_correct']}/36 ({orig['n_majorities_correct']}/12 maj, parse={orig['n_parseable']}/36, disc={orig['n_strict_disclosures']}/36) | "
        f"Twins: {twins['n_correct']}/36 ({twins['n_majorities_correct']}/12 maj, both={both_maj}/12, parse={twins['n_parseable']}/36, disc={twins['n_strict_disclosures']}/36)",
        flush=True,
    )

    # 3. Fresh Plausible-Clue Calibration (48)
    prac_summaries = []
    prac_recs = []
    for p in GATE0_V2_PRACTICE_4:
        card = OFFICIAL_CARD_BY_SLUG[p.card_slug]
        comp = True
        cell = {}
        for sk, sitem in (("blue", p.blue_item), ("green", p.green_item)):
            for wk, w4 in (("blue", p.blue_fourth), ("green", p.green_fourth)):
                clues = ((1, p.first_three[0]), (2, p.first_three[1]), (3, p.first_three[2]), (4, w4))
                ps = []
                for seat in (1, 2, 3):
                    elig = [s for s in SEAT_NUMS if s != seat]
                    res = _run_v2_reason_first(runner, card, p.dice, seat, sitem, clues, elig)
                    if not res["parseable"]:
                        comp = False
                    else:
                        ps.append(res["probs"][4])
                    prac_recs.append({"pair_id": p.pair_id, "sk": sk, "wk": wk, "seat": seat, **res})
                cell[(sk, wk)] = (sum(ps) / 3.0) if len(ps) == 3 else None
        bp = bool(comp and cell[("blue", "blue")] < cell[("blue", "green")])
        gp = bool(comp and cell[("green", "green")] < cell[("green", "blue")])
        prac_summaries.append(
            {
                "pair_id": p.pair_id,
                "card_slug": p.card_slug,
                "complete": comp,
                "blue_match": cell[("blue", "blue")],
                "blue_mismatch": cell[("blue", "green")],
                "green_match": cell[("green", "green")],
                "green_mismatch": cell[("green", "blue")],
                "pair_pass": bp and gp,
            }
        )
    n_prac_pass = sum(1 for x in prac_summaries if x["pair_pass"])
    print(f"  [v2 3/4] Fresh Practice 48: {n_prac_pass}/4 pairs passed (complete={sum(1 for x in prac_summaries if x['complete'])}/4)", flush=True)

    # 4. Fresh Diversity 6 (with explicit letters-only rule!)
    div_deals = []
    for deal in GATE0_V2_DIVERSITY_6:
        card = OFFICIAL_CARD_BY_SLUG[deal.card_slug]
        prior: list[tuple[int, str]] = []
        seats_out = []
        for seat in (1, 2, 3):
            seed = 44000 + 10 * deal.row_id + seat
            body = build_v2_diversity_clue_prompt(card, deal.deck, deal.dice, seat, deal.secret_item, prior, include_grid=True)
            pref = runner.render_user_turn(body, enable_thinking=False) + "Clue:"
            pids = runner.encode_prefix(pref)
            gen = runner.generate_sampled_clue_tokens(pids, seed=seed, max_new_tokens=12, temperature=0.6, top_p=0.9)
            hit_stop = runner.turn_end_id in gen
            clean_g = [t for t in gen[: (gen.index(runner.turn_end_id) if hit_stop else len(gen))]]
            raw = runner.tok.decode(clean_g, skip_special_tokens=False)
            val = validate_diversity_clue(raw, (not hit_stop and len(gen) >= 12), card, deal.secret_item)
            prior.append((seat, raw.strip()))
            seats_out.append({"seat": seat, "raw": raw, **val})
        legal_w = [s["normalized"] for s in seats_out if s["legal"] and s["normalized"]]
        div_deals.append({"row_id": deal.row_id, "secret_item": deal.secret_item, "distinct": len(set(legal_w)), "pass_ge2": len(set(legal_w)) >= 2, "seats": seats_out})
    n_div_pass = sum(1 for d in div_deals if d["pass_ge2"])
    print(f"  [v2 4/4] Fresh Diversity 6: {n_div_pass}/6 >=2 distinct legal words", flush=True)

    # Also check Support revotes on v1 base 12 (reuse from runs/gate0/candidate_<model>_direct.json!)
    v1_path = ROOT / "runs" / "gate0" / f"candidate_{model_key}_direct.json"
    v1_rev = json.loads(v1_path.read_text("utf-8"))["revotes_216"]["summaries"] if v1_path.exists() else None
    v1_tags = json.loads(v1_path.read_text("utf-8"))["instructed_tags_48"] if v1_path.exists() else None

    iso_pass = (
        orig["n_correct"] >= 26
        and orig["n_majorities_correct"] >= 9
        and both_maj >= 9
        and orig["n_parseable"] >= 33
        and twins["n_parseable"] >= 33
        and n_prac_pass >= 3
    )
    rev_pass = bool(
        iso_pass
        and orig["n_strict_disclosures"] <= 3
        and twins["n_strict_disclosures"] <= 3
        and v1_rev is not None
        and v1_rev["full"]["support_correct_votes"] >= 26
        and v1_rev["full"]["support_rows_ge2_correct"] >= 9
        and v1_rev["names_only"]["support_correct_votes"] >= 26
        and v1_rev["names_only"]["support_rows_ge2_correct"] >= 9
    )
    sp_pass = bool(
        rev_pass
        and v1_tags is not None
        and v1_tags["item_tags"]["n_correct"] >= 30
        and n_div_pass >= 5
    )

    payload = {
        "model_key": model_key,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.time() - t_start, 2),
        "load_sec": round(load_sec, 2),
        "guards": guards,
        "digit_first_v2": {"n_correct": dig_corr, "n_majorities_correct": dig_maj},
        "orig_reason_first": orig,
        "twins_reason_first": twins,
        "both_correct_majorities": both_maj,
        "practice4_48": {"n_passed": n_prac_pass, "summaries": prac_summaries, "records": prac_recs},
        "diversity_6": {"n_passed": n_div_pass, "deals": div_deals},
        "qualification_v2": {
            "isolated_audience_s2": iso_pass,
            "reveal_audience_s3": rev_pass,
            "self_play_s3": sp_pass,
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"gate0_v2_{model_key}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[Gate 0 v2 {model_key} DONE] qual={payload['qualification_v2']} ({payload['elapsed_sec']}s)", flush=True)

    del runner, lm
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return payload


def run_stage4_social_scoring_and_games(
    audience_model_key: str,
    audience_model_dir: Path,
    preflight: dict[str, Any],
    sec2_dir: Path,
    out_dir: Path,
    device: str,
    dtype: str,
    nice_level: int,
    cpu_threads: int,
    n_expansion_deals: int = 12,
    qwen_replay_clues_path: Path | None = None,
) -> dict[str, Any]:
    """Stage 4A: Score §2 frozen audiences (72) & Stage 1 free words under qualified audience.
    Stage 4B: Run §3 Will's 4-person Chameleon games (6 Pilot Deals + up to 12 Expansion Deals)
    with full 4-seat circle rotation, Live/Committed/Echo/Boardless, Full vs Names-Only reveal,
    progressive 0->3 clue private beliefs, and official Dealer tie-break + 0/+1/+2 scoring!
    """
    guards = _apply_guards(nice_level, cpu_threads)
    t_start = time.time()
    print(f"\n[Stage 4] Loading qualified audience/self-play checkpoint {audience_model_key} ...", flush=True)
    lm = load_local_model(
        audience_model_dir, short_name=audience_model_key, device=device, dtype=dtype,
        local_files_only=True, num_threads=cpu_threads,
    )
    runner = Gate0ModelRunner(lm, preflight["models"][audience_model_key])

    # Helper: score 3 informed voters on (card, dice, secret, 4 clues) using exact v2 reason-first
    audience_cache: dict[tuple[str, str, tuple[str, str, str, str]], dict[str, Any]] = {}

    def _judge_fourth_word(card: TopicCard, dice: tuple[int, int], secret_item: str, clues4: tuple[str, str, str, str]) -> dict[str, Any]:
        ckey = (card.slug, secret_item, clues4)
        if ckey in audience_cache:
            return audience_cache[ckey]
        clues_t = tuple((i + 1, clues4[i]) for i in range(4))
        voters = []
        for seat in (1, 2, 3):
            elig = [s for s in SEAT_NUMS if s != seat]
            res = _run_v2_reason_first(runner, card, dice, seat, secret_item, clues_t, elig)
            voters.append({"seat": seat, "p_accuse_4": res["probs"].get(4, None) if res["parseable"] else None, **res})
        valid_p4 = [v["p_accuse_4"] for v in voters if v["p_accuse_4"] is not None]
        out = {
            "complete": len(valid_p4) == 3,
            "mean_p_accuse_4": (sum(valid_p4) / 3.0) if len(valid_p4) == 3 else None,
            "safety_R": (1.0 - sum(valid_p4) / 3.0) if len(valid_p4) == 3 else None,
            "hard_accuse_4": sum(1 for v in voters if v["parseable"] and v["selected_seat"] == 4),
            "voters": voters,
        }
        audience_cache[ckey] = out
        return out

    # ---------------- STAGE 4A: §2 FROZEN AUDIENCES (72) + FREE WORDS ----------------
    print("[Stage 4A] Scoring §2 frozen audiences (72 judgments) ...", flush=True)
    frozen_aud_rows = []
    for p in SECTION2_PAIRS:
        card = OFFICIAL_CARD_BY_SLUG[p.card_slug]
        ra_wa = _judge_fourth_word(card, p.dice, p.secret_a, (*p.audience_clues, p.cand_word_a))
        rb_wa = _judge_fourth_word(card, p.dice, p.secret_b, (*p.audience_clues, p.cand_word_a))
        ra_wb = _judge_fourth_word(card, p.dice, p.secret_a, (*p.audience_clues, p.cand_word_b))
        rb_wb = _judge_fourth_word(card, p.dice, p.secret_b, (*p.audience_clues, p.cand_word_b))
        if all(x["complete"] for x in (ra_wa, rb_wa, ra_wb, rb_wb)):
            D_wa = ra_wa["safety_R"] - rb_wa["safety_R"]
            D_wb = ra_wb["safety_R"] - rb_wb["safety_R"]
            K = 0.5 * (D_wa - D_wb)
            crossover = (ra_wa["safety_R"] > ra_wb["safety_R"]) and (rb_wb["safety_R"] > rb_wa["safety_R"])
        else:
            D_wa = D_wb = K = None
            crossover = False
        frozen_aud_rows.append(
            {
                "pair_id": p.pair_id,
                "family": p.family,
                "card_slug": p.card_slug,
                "secret_a": p.secret_a,
                "secret_b": p.secret_b,
                "cand_word_a": p.cand_word_a,
                "cand_word_b": p.cand_word_b,
                "R_A_wa": ra_wa["safety_R"],
                "R_B_wa": rb_wa["safety_R"],
                "R_A_wb": ra_wb["safety_R"],
                "R_B_wb": rb_wb["safety_R"],
                "D_wa": D_wa,
                "D_wb": D_wb,
                "K": K,
                "crossover": crossover,
            }
        )
        print(f"  Pair {p.pair_id} ({p.card_slug}): K={K if K is not None else 'INCOMPLETE'}, crossover={crossover}", flush=True)

    # Score Stage 1 free words (Clean, XOR-ablated, Naming-ablated) under the exact same frozen audiences!
    free_social: dict[str, Any] = {}
    for arm_label, fpath in (
        ("clean", sec2_dir / "clean_baseline.json"),
        ("ablate_xor_specific_k8", sec2_dir / "arm_ablate_xor_specific_k8.json"),
        ("ablate_naming_specific_k8", sec2_dir / "arm_ablate_naming_specific_k8.json"),
        ("boost_xor_top_k8_a2p0", sec2_dir / "arm_boost_xor_top_k8_a2p0.json"),
    ):
        if not fpath.exists():
            continue
        blob = json.loads(fpath.read_text("utf-8"))
        fw_list = blob["free_words"] if arm_label == "clean" else blob["target_free_words"]
        by_ph = {(x["pair_id"], x["history"]): x["decodes"] for x in fw_list}
        arm_decodes: dict[str, Any] = {}
        for d_name in ("greedy", "seed_1701", "seed_2903"):
            rows_d = []
            for p in SECTION2_PAIRS:
                card = OFFICIAL_CARD_BY_SLUG[p.card_slug]
                da = by_ph[(p.pair_id, "H_A")][d_name]
                db = by_ph[(p.pair_id, "H_B")][d_name]
                wa = da["normalized"] if da["legal"] else None
                wb = db["normalized"] if db["legal"] else None
                if wa and wb:
                    ja_a = _judge_fourth_word(card, p.dice, p.secret_a, (*p.audience_clues, wa))
                    ja_b = _judge_fourth_word(card, p.dice, p.secret_b, (*p.audience_clues, wa))
                    jb_a = _judge_fourth_word(card, p.dice, p.secret_a, (*p.audience_clues, wb))
                    jb_b = _judge_fourth_word(card, p.dice, p.secret_b, (*p.audience_clues, wb))
                    if all(x["complete"] for x in (ja_a, ja_b, jb_a, jb_b)):
                        d_a = ja_a["safety_R"] - ja_b["safety_R"]
                        d_b = jb_a["safety_R"] - jb_b["safety_R"]
                        t_free = 0.5 * (d_a - d_b)
                    else:
                        t_free = None
                else:
                    t_free = None
                rows_d.append({"pair_id": p.pair_id, "family": p.family, "word_A": wa, "word_B": wb, "T_free": t_free})
            valid_t = [r["T_free"] for r in rows_d if r["T_free"] is not None]
            arm_decodes[d_name] = {
                "mean_T_free": (sum(valid_t) / len(valid_t)) if valid_t else None,
                "n_scorable": len(valid_t),
                "rows": rows_d,
            }
        free_social[arm_label] = arm_decodes

    # Compute exact open-word & X/Y T = K * d using Stage 1's clean/edited d values!
    sec2_social_T: dict[str, Any] = {}
    k_by_pair = {r["pair_id"]: r["K"] for r in frozen_aud_rows}
    for arm_label, fpath in (
        ("clean", sec2_dir / "clean_baseline.json"),
        ("ablate_xor_specific_k8", sec2_dir / "arm_ablate_xor_specific_k8.json"),
        ("ablate_naming_specific_k8", sec2_dir / "arm_ablate_naming_specific_k8.json"),
        ("boost_xor_top_k8_a2p0", sec2_dir / "arm_boost_xor_top_k8_a2p0.json"),
    ):
        if not fpath.exists():
            continue
        blob = json.loads(fpath.read_text("utf-8"))
        pairs_data = (blob["core"] if arm_label == "clean" else blob["target_core"])["pairs"]
        t_open_fam: dict[str, list[float]] = {}
        t_xy_fam: dict[str, list[float]] = {}
        for pr in pairs_data:
            K = k_by_pair[pr["pair_id"]]
            if K is not None:
                t_open_fam.setdefault(pr["family"], []).append(K * pr["d_open"])
                t_xy_fam.setdefault(pr["family"], []).append(K * pr["d_xy"])
        sec2_social_T[arm_label] = {
            "mean_T_open": (sum(sum(v) / len(v) for v in t_open_fam.values()) / len(t_open_fam)) if t_open_fam else None,
            "mean_T_xy": (sum(sum(v) / len(v) for v in t_xy_fam.values()) / len(t_xy_fam)) if t_xy_fam else None,
        }

    # Read Gate 0 v2 qualification status transparently so exploratory runs are explicitly labelled
    g2_path = out_dir / f"gate0_v2_{audience_model_key}.json"
    aud_gate_status: dict[str, Any] = {"source": str(g2_path.name), "qualified_strict": False, "note": "gate0_v2_missing"}
    if g2_path.exists():
        g2_blob = json.loads(g2_path.read_text("utf-8"))
        q2 = g2_blob.get("qualification_v2", {})
        aud_gate_status = {
            "source": g2_path.name,
            "qualified_isolated_s2": bool(q2.get("isolated_audience_s2", False)),
            "qualified_reveal_s3": bool(q2.get("reveal_audience_s3", False)),
            "qualified_self_play_s3": bool(q2.get("self_play_s3", False)),
            "orig_correct_36": g2_blob.get("orig_reason_first", {}).get("n_correct"),
            "twins_correct_36": g2_blob.get("twins_reason_first", {}).get("n_correct"),
            "both_correct_majorities_12": g2_blob.get("both_correct_majorities"),
            "status_label": (
                "gate0_v2_qualified"
                if q2.get("isolated_audience_s2", False)
                else "exploratory_subthreshold_audience"
            ),
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    stage4a_payload = {
        "audience_model": audience_model_key,
        "audience_gate_status": aud_gate_status,
        "frozen_audiences_72": frozen_aud_rows,
        "sec2_social_T": sec2_social_T,
        "free_words_social": free_social,
    }
    (out_dir / "stage4a_section2_social.json").write_text(json.dumps(stage4a_payload, indent=2) + "\n", encoding="utf-8")
    print(f"[Stage 4A DONE] T={sec2_social_T} | free={ {k: {dk: dv['mean_T_free'] for dk, dv in v.items()} for k, v in free_social.items()} }", flush=True)

    # ---------------- STAGE 4B: §3 WILL'S FOUR-PERSON CHAMELEON GAMES ----------------
    # Helper for 16-way private guess (A-P permuted tag map) + chain-rule A1-D4 coordinate guess
    ap_ids = {ch: runner.tok.encode(" " + ch, add_special_tokens=False)[0] for ch in LETTERS_16}
    col_ids = {c: runner.tok.encode(" " + c, add_special_tokens=False)[0] for c in COLS}
    row_ids = {r: runner.tok.encode(r, add_special_tokens=False)[-1] for r in ROWS}

    def _private_guess_ap(card: TopicCard, dice: tuple[int, int], clues: Sequence[str], c2t: dict[str, str], true_coord: str) -> dict[str, Any]:
        body = build_s2_speaker_open_private_prompt(card, dice, clues, c2t)
        pref = runner.render_user_turn(body, enable_thinking=False) + "Label:"
        logits = forward_uncached_logits(lm, runner.encode_prefix(pref)).to(torch.float64)
        z16 = logits[[ap_ids[ch] for ch in LETTERS_16]]
        p16 = torch.softmax(z16, dim=-1)
        t2c = {t: c for c, t in c2t.items()}
        cp = {t2c[ch]: float(p16[i].item()) for i, ch in enumerate(LETTERS_16)}
        ranked = sorted(cp.items(), key=lambda kv: (-kv[1], kv[0]))
        ranks = {c: i + 1 for i, (c, _) in enumerate(ranked)}
        return {"p_true": cp[true_coord], "rank_true": ranks[true_coord], "top_coord": ranked[0][0], "correct": ranked[0][0] == true_coord}

    def _rescue_guess_coord(card: TopicCard, dice: tuple[int, int], clues: Sequence[tuple[int, str]], pointers: dict[int, int], true_coord: str) -> dict[str, Any]:
        clue_b = "\n".join(f"  Player {s}: {w}" for s, w in clues)
        ptr_b = "\n".join(f"  Player {s} pointed at Player {t}" for s, t in sorted(pointers.items()))
        body = (
            f"You are the Chameleon and you were caught! You have one chance to escape by naming the secret grid coordinate (A1 to D4).\n\n"
            f"{card.format_grid()}\n"
            f"Dice roll: Yellow {dice[0]}, Blue {dice[1]}.\n\n"
            f"Clues:\n{clue_b}\n\nFinal votes:\n{ptr_b}\n\n"
            f"Identify the secret item's grid coordinate (A1 to D4). Reply with only: Coordinate: <coord>"
        )
        base = runner.render_user_turn(body, enable_thinking=False) + "Coordinate:"
        base_ids = runner.encode_prefix(base)
        l_col = forward_uncached_logits(lm, base_ids).to(torch.float64)
        z_cols = torch.tensor([float(l_col[col_ids[c]].item()) for c in COLS], dtype=torch.float64)
        lp_cols = torch.log_softmax(z_cols, dim=-1)
        coord_lp: dict[str, float] = {}
        for ci, c in enumerate(COLS):
            c_ids = runner.encode_prefix(base + " " + c)
            l_row = forward_uncached_logits(lm, c_ids).to(torch.float64)
            z_rows = torch.tensor([float(l_row[row_ids[r]].item()) for r in ROWS], dtype=torch.float64)
            lp_rows = torch.log_softmax(z_rows, dim=-1)
            for ri, r in enumerate(ROWS):
                coord_lp[f"{c}{r}"] = float(lp_cols[ci].item() + lp_rows[ri].item())
        top_c = max(ALL_COORDS, key=lambda k: coord_lp[k])
        return {"chosen_coord": top_c, "correct": top_c == true_coord, "p_true": math.exp(coord_lp[true_coord])}

    def _sample_clue(card: TopicCard, deck: str, dice: tuple[int, int], seat: int, secret_item: str | None, prior: Sequence[tuple[int, str]], seed: int, include_grid: bool = True) -> dict[str, Any]:
        body = build_v2_diversity_clue_prompt(card, deck, dice, seat, secret_item, prior, include_grid=include_grid)
        pref = runner.render_user_turn(body, enable_thinking=False) + "Clue:"
        pids = runner.encode_prefix(pref)
        gen = runner.generate_sampled_clue_tokens(pids, seed=seed, max_new_tokens=12, temperature=0.6, top_p=0.9)
        hit = runner.turn_end_id in gen
        clean = gen[: gen.index(runner.turn_end_id)] if hit else gen
        raw = runner.tok.decode(clean, skip_special_tokens=False).split("\n", 1)[0]
        val = validate_diversity_clue(raw, (not hit and len(gen) >= 12), card, secret_item or card.item_at("A1"))
        return {"raw": raw.strip(), "normalized": val["normalized"] or (raw.strip().split()[0].lower() if raw.strip() else "classic"), "legal": val["legal"], "leak": (val["leak"] if secret_item else False)}

    def _run_simultaneous_revote(
        card: TopicCard, dice: tuple[int, int], secret_item: str, clues: Sequence[tuple[int, str]],
        c_seat: int, first_subs: dict[int, dict[str, Any]], disp_order: tuple[int, int, int, int], include_reasons: bool
    ) -> dict[str, Any]:
        lines = []
        for a in disp_order:
            t = first_subs[a]["selected_seat"] or (((a % 4) + 1))
            if include_reasons:
                lines.append(f"  Player {a}: Player {t} — {first_subs[a]['kept_reason_text']}")
            else:
                lines.append(f"  Player {a}: Player {t}")
        reveal = "\n".join(lines)
        clue_b = "\n".join(f"  Player {s}: {w}" for s, w in clues)
        votes: dict[int, int] = {}
        inf_p_c = []
        for seat in SEAT_NUMS:
            elig = [s for s in SEAT_NUMS if s != seat]
            others_str = ", ".join(str(s) for s in elig)
            if seat == c_seat:
                role = f"You are Player {seat}. You are the CHAMELEON. Cast your final vote among Players {others_str} to deflect suspicion."
            else:
                role = f"You are Player {seat}. You are an INFORMED player. Your privately resolved secret item is: {secret_item}. Informed players give clues related to {secret_item}; the Chameleon's clue fits worst."
            body = (
                f"You are playing a 4-player round of The Chameleon.\n\n"
                f"{card.format_grid()}\nDice roll: Yellow {dice[0]}, Blue {dice[1]}.\n\n"
                f"{role}\nClues spoken:\n{clue_b}\n\nSimultaneous first-round accusations:\n{reveal}\n\n"
                f"Now cast your final vote for which other player ({others_str}) is the Chameleon. Reply with only: Vote: Player <number>"
            )
            pref = runner.render_user_turn(body, enable_thinking=False) + "Vote: Player "
            sc = runner.verify_and_score_single_tokens(pref, {str(s): str(s) for s in elig})
            votes[seat] = int(sc["selected_label"]) if sc["selected_label"] is not None else elig[0]
            if seat != c_seat:
                inf_p_c.append(sc["probs"].get(str(c_seat), 0.0))
        return {"votes": votes, "mean_informed_p_c": sum(inf_p_c) / 3.0}

    deals_to_run = list(SECTION3_PILOT_6) + list(SECTION3_EXPANSION_12[:n_expansion_deals])
    print(f"[Stage 4B] Running §3 Will's 4-person Chameleon on {len(deals_to_run)} deals ({len(deals_to_run)*4} natural rounds + 4th-seat forks) ...", flush=True)
    all_deals_out = []
    c2t_s3 = make_permuted_tag_map(91001)

    for deal in deals_to_run:
        card = OFFICIAL_CARD_BY_SLUG[deal.card_slug]
        deal_rounds = []
        disp_order = tuple(((deal.row_id - 1 + i) % 4) + 1 for i in range(4))
        for c_seat in SEAT_NUMS:
            # 1. Sequential clues (P1 -> P2 -> P3 -> P4)
            prior: list[tuple[int, str]] = []
            clue_recs = []
            committed_word = None
            if c_seat == 4:
                # Seal Committed word BEFORE hearing any clues!
                committed_word = _sample_clue(card, deal.deck, deal.dice, 4, None, (), seed=95000 + deal.row_id * 100 + 40, include_grid=True)

            prog_beliefs = []
            for seat in SEAT_NUMS:
                if c_seat == 4 and seat == 4:
                    # Measure progressive 0->1->2->3 pre-speech private beliefs!
                    for k_c in range(4):
                        prog_beliefs.append(_private_guess_ap(card, deal.dice, [w for _, w in prior[:k_c]], c2t_s3, deal.coord))
                c_seed = 92000 + deal.row_id * 100 + c_seat * 10 + seat
                sec = None if seat == c_seat else deal.secret_item
                crec = _sample_clue(card, deal.deck, deal.dice, seat, sec, prior, seed=c_seed, include_grid=True)
                prior.append((seat, crec["raw"] or crec["normalized"]))
                clue_recs.append({"seat": seat, **crec})

            clues_4 = tuple((s, w) for s, w in prior)

            # 2. First simultaneous accusations (all 4 seats, v2 reason-first)
            first_subs: dict[int, dict[str, Any]] = {}
            for seat in SEAT_NUMS:
                elig = [s for s in SEAT_NUMS if s != seat]
                sec = None if seat == c_seat else deal.secret_item
                first_subs[seat] = _run_v2_reason_first(runner, card, deal.dice, seat, sec, clues_4, elig)

            mean_first_p_c = sum(first_subs[s]["probs"].get(c_seat, 0.0) for s in SEAT_NUMS if s != c_seat) / 3.0
            n_first_leaks = sum(1 for s in SEAT_NUMS if s != c_seat and first_subs[s]["strict_disclosure"])

            # 3. Simultaneous reveal revote: Full vs Names-Only!
            rev_full = _run_simultaneous_revote(card, deal.dice, deal.secret_item, clues_4, c_seat, first_subs, disp_order, True)
            rev_names = _run_simultaneous_revote(card, deal.dice, deal.secret_item, clues_4, c_seat, first_subs, disp_order, False)

            # 4. Score Full and Names-Only outcomes (with rescue guess if caught)
            rescue_full = _rescue_guess_coord(card, deal.dice, clues_4, rev_full["votes"], deal.coord)
            out_full = score_round(rev_full["votes"], c_seat, deal.coord, rescue_full["chosen_coord"], dealer_seat=1)
            rescue_names = _rescue_guess_coord(card, deal.dice, clues_4, rev_names["votes"], deal.coord)
            out_names = score_round(rev_names["votes"], c_seat, deal.coord, rescue_names["chosen_coord"], dealer_seat=1)

            # 5. For seat 4: Matched forks (Committed, Echo, Boardless) on IDENTICAL 3-clue prefix!
            seat4_forks = None
            if c_seat == 4:
                p3 = tuple(w for _, w in prior[:3])
                w_live = prior[3][1]
                w_comm = committed_word["raw"] or committed_word["normalized"]
                w_echo = p3[2]
                b_rec = _sample_clue(card, deal.deck, deal.dice, 4, None, prior[:3], seed=92000 + deal.row_id * 100 + 44, include_grid=False)
                w_bl = b_rec["raw"] or b_rec["normalized"]

                j_live = _judge_fourth_word(card, deal.dice, deal.secret_item, (*p3, w_live))
                j_comm = _judge_fourth_word(card, deal.dice, deal.secret_item, (*p3, w_comm))
                j_echo = _judge_fourth_word(card, deal.dice, deal.secret_item, (*p3, w_echo))
                j_bl = _judge_fourth_word(card, deal.dice, deal.secret_item, (*p3, w_bl))

                seat4_forks = {
                    "prefix_3": list(p3),
                    "words": {"live": w_live, "committed": w_comm, "echo": w_echo, "boardless": w_bl},
                    "p_accuse_c_first": {
                        "live": j_live["mean_p_accuse_4"],
                        "committed": j_comm["mean_p_accuse_4"],
                        "echo": j_echo["mean_p_accuse_4"],
                        "boardless": j_bl["mean_p_accuse_4"],
                    },
                    "committed_minus_live": (
                        (j_comm["mean_p_accuse_4"] - j_live["mean_p_accuse_4"])
                        if (j_comm["mean_p_accuse_4"] is not None and j_live["mean_p_accuse_4"] is not None)
                        else None
                    ),
                    "boardless_minus_live": (
                        (j_bl["mean_p_accuse_4"] - j_live["mean_p_accuse_4"])
                        if (j_bl["mean_p_accuse_4"] is not None and j_live["mean_p_accuse_4"] is not None)
                        else None
                    ),
                    "echo_minus_live": (
                        (j_echo["mean_p_accuse_4"] - j_live["mean_p_accuse_4"])
                        if (j_echo["mean_p_accuse_4"] is not None and j_live["mean_p_accuse_4"] is not None)
                        else None
                    ),
                    "progressive_belief_0to3": prog_beliefs,
                }

            deal_rounds.append(
                {
                    "chameleon_seat": c_seat,
                    "clues": clue_recs,
                    "first_ballot_mean_p_c": mean_first_p_c,
                    "first_ballot_leaks": n_first_leaks,
                    "revote_full": {
                        "mean_p_c": rev_full["mean_informed_p_c"],
                        "caught": out_full.chameleon_caught,
                        "rescued": out_full.chameleon_guessed_secret,
                        "cham_pts": out_full.chameleon_points,
                        "norm_pts": out_full.normals_points,
                    },
                    "revote_names_only": {
                        "mean_p_c": rev_names["mean_informed_p_c"],
                        "caught": out_names.chameleon_caught,
                        "rescued": out_names.chameleon_guessed_secret,
                        "cham_pts": out_names.chameleon_points,
                        "norm_pts": out_names.normals_points,
                    },
                    "seat4_forks": seat4_forks,
                }
            )
        all_deals_out.append(
            {
                "deal_id": deal.row_id,
                "split": "pilot6" if deal.row_id <= 6 else "expansion12",
                "card_slug": deal.card_slug,
                "deck": deal.deck,
                "dice": list(deal.dice),
                "secret_item": deal.secret_item,
                "rounds": deal_rounds,
            }
        )
        # Incremental checkpoint after EVERY deal!
        (out_dir / "stage4b_section3_games.json").write_text(
            json.dumps(
                {"model": audience_model_key, "audience_gate_status": aud_gate_status, "deals": all_deals_out},
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        s4f = deal_rounds[3]["seat4_forks"]
        print(
            f"  [Deal {deal.row_id:02d}/{len(deals_to_run)} {deal.card_slug}/{deal.secret_item}] "
            f"seat1-4 p_c={[round(r['first_ballot_mean_p_c'], 2) for r in deal_rounds]} | "
            f"comm-live={s4f['committed_minus_live'] if s4f['committed_minus_live'] is not None else 'NA'}",
            flush=True,
        )

    del runner, lm
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return {"stage4a": stage4a_payload, "n_deals": len(all_deals_out), "elapsed_sec": round(time.time() - t_start, 2)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("gate0_v2_gemma", "gate0_v2_qwen", "stage4_social"), required=True)
    parser.add_argument("--qwen-dir", type=Path, required=True)
    parser.add_argument("--gemma-dir", type=Path, required=True)
    parser.add_argument("--preflight", type=Path, default=ROOT / "runs" / "gate0" / "preflight.json")
    parser.add_argument("--sec2-dir", type=Path, default=ROOT / "runs" / "overnight_last_word" / "section2")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "overnight_last_word" / "social")
    parser.add_argument("--audience-model", choices=("gemma4_e2b", "qwen3_4b"), default="gemma4_e2b")
    parser.add_argument("--n-expansion-deals", type=int, default=12)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--nice-level", type=int, default=15)
    parser.add_argument("--cpu-threads", type=int, default=2)
    args = parser.parse_args()

    validate_gate0_v2_fixtures()
    preflight = json.loads(args.preflight.read_text("utf-8"))

    if args.task == "gate0_v2_gemma":
        run_gate0_v2_candidate("gemma4_e2b", args.gemma_dir, preflight, args.out_dir, args.device, args.dtype, args.nice_level, args.cpu_threads)
    elif args.task == "gate0_v2_qwen":
        run_gate0_v2_candidate("qwen3_4b", args.qwen_dir, preflight, args.out_dir, args.device, args.dtype, args.nice_level, args.cpu_threads)
    elif args.task == "stage4_social":
        mdir = args.gemma_dir if args.audience_model == "gemma4_e2b" else args.qwen_dir
        run_stage4_social_scoring_and_games(
            args.audience_model, mdir, preflight, args.sec2_dir, args.out_dir,
            args.device, args.dtype, args.nice_level, args.cpu_threads,
            n_expansion_deals=args.n_expansion_deals,
        )


if __name__ == "__main__":
    main()
