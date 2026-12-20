"""Matched-execution (use_cache=False) Late Code Card audit with per-case logits.

Runs clean, self-patched, and donor-patched evaluations under identical `use_cache=False`
execution on one model at a time, saving candidate logits for every evaluated case:
  1. Clean uncached competence across all histories for Guess, Stated-Secret XOR cards,
     and all three balanced 2-vs-2 partitions (`xor`, `clue1`, `clue2`).
  2. Exact uncached self-patch audit across all clean-eligible Clue-1 directions.
  3. Full layer-by-layer (L0..L_{N-1}) uncached donor sweep at Clue 1 (`early_pos`),
     storing raw Guess and Card-1/Card-2 logits per direction and block.
  4. Three-partition depth sweep (`xor`, `clue1`, `clue2`) at key depths covering
     early peak, the Guess-only dissociation window, and the final block.
  5. Clue-2 depth sweep (`final_pos` on clean Clue-2 swap pairs, where both clues
     are in causal scope) across the same critical depths.
  6. Uncached specificity & OOD controls at peak early block (Clue-2 swap, same-parity
     swap, 6D unembedding-orthogonal vs. matched random, X/Y labels, reversed rows, both).
  7. Matched-execution compositional-failure repair diagnostics (uncached clean baseline
     vs. uncached backpatching & frozen backpatching; sequential `alpha=0` no-op baseline
     vs. `alpha=0.08` previous-token feedback).
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time
from typing import Sequence
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chameleon_active_design.boards import FACTORED_BOARDS, PURE_SEMANTIC_BOARDS, FactoredBoard
from chameleon_active_design.late_code_card import (
    BALANCED_PARTITIONS,
    build_late_code_prompts,
    compute_signed_card_contrast,
    decompose_against_subspace,
    diagnose_model_late_code_policy,
    forward_uncached_logits,
    forward_uncached_with_single_layer_patch,
    forward_uncached_with_states,
    partition_label_bit,
    run_recirculation_forward,
)


OUT_DIR = ROOT / "runs"


def _summarize_rows(rows: list[dict], include_cases: bool = True) -> dict:
    n = len(rows)
    if n == 0:
        out: dict = {"n_eval": 0}
        if include_cases:
            out["cases"] = []
        return out
    summary: dict = {
        "n_eval": n,
        "guess_flip_rate": float(np.mean([r["guess_hit"] for r in rows])),
        "card0_flip_rate": float(np.mean([r["card0_donor_hit"] for r in rows])),
        "card1_flip_rate": float(np.mean([r["card1_donor_hit"] for r in rows])),
        "both_cards_flip_rate": float(np.mean([r["both_cards_donor_hit"] for r in rows])),
        "all_three_flip_rate": float(np.mean([r["guess_hit"] and r["both_cards_donor_hit"] for r in rows])),
        "guess_only_rate": float(np.mean([r["guess_hit"] and not r["both_cards_donor_hit"] for r in rows])),
        "both_cards_positive_delta_rate": float(np.mean([r["both_cards_positive_delta"] for r in rows])),
        "opposite_physical_direction_rate": float(np.mean([r["opposite_physical_direction"] for r in rows])),
        "mean_guess_margin_delta": float(np.mean([r["guess_margin_delta"] for r in rows])),
        "mean_delta_c0": float(np.mean([r["delta_c0"] for r in rows])),
        "mean_delta_c1": float(np.mean([r["delta_c1"] for r in rows])),
        "mean_signed_contrast": float(np.mean([r["signed_contrast_mean"] for r in rows])),
        "mean_fixed_bias": float(np.mean([r["fixed_letter_bias_est"] for r in rows])),
    }
    if "max_abs_logit_diff_vs_clean" in rows[0]:
        summary["max_abs_logit_diff_vs_clean"] = float(max(r["max_abs_logit_diff_vs_clean"] for r in rows))
    if include_cases:
        summary["cases"] = rows
    return summary


def _summarize_partition_rows(rows: list[dict]) -> dict:
    n = len(rows)
    if n == 0:
        return {"n_eval": 0}
    return {
        "n_eval": n,
        "card0_donor_hit_rate": float(np.mean([r["card0_donor_hit"] for r in rows])),
        "card1_donor_hit_rate": float(np.mean([r["card1_donor_hit"] for r in rows])),
        "both_cards_donor_hit_rate": float(np.mean([r["both_cards_donor_hit"] for r in rows])),
        "both_cards_positive_delta_rate": float(np.mean([r["both_cards_positive_delta"] for r in rows])),
        "opposite_physical_direction_rate": float(np.mean([r["opposite_physical_direction"] for r in rows])),
        "mean_signed_contrast": float(np.mean([r["signed_contrast_mean"] for r in rows])),
        "mean_fixed_bias": float(np.mean([r["fixed_letter_bias_est"] for r in rows])),
    }


def _round_logits(vals: Sequence[float]) -> list[float]:
    return [float(x) for x in vals]


def run_audit_for_model(
    model_dir: str,
    short_name: str,
    regime: str,
    device: str = "auto",
    dtype: str = "auto",
    repair_only: bool = False,
    allow_download: bool = False,
) -> dict:
    import torch
    from chameleon_active_design.model_runtime import candidate_stats, load_local_model

    t0 = time.perf_counter()
    use_table = regime == "paired_card"
    boards: Sequence[FactoredBoard] = FACTORED_BOARDS if use_table else PURE_SEMANTIC_BOARDS
    lm = load_local_model(model_dir, short_name, device=device, dtype=dtype, local_files_only=not allow_download)
    print(f"[{short_name} | {regime}] Loaded on {lm.device} ({lm.dtype}) in {time.perf_counter()-t0:.1f}s", flush=True)

    labels = ("A", "B")
    label_ids = [lm.single_token_id(w) for w in labels]
    xy_labels = ("X", "Y")
    xy_ids = [lm.single_token_id(w) for w in xy_labels]

    # ------------------------------------------------------------------
    # 1. Clean uncached evaluation across all histories & all 3 partitions
    # ------------------------------------------------------------------
    histories: dict[tuple[str, int, int], dict] = {}
    clean_history_records: list[dict] = []
    observed_card_probs: dict[tuple[int, int, int], list[np.ndarray]] = {}
    g_ok = c_inf_ok = c_stated_ok = all3_ok = all7_ok = 0
    part_card_ok = {p: 0 for p in BALANCED_PARTITIONS}
    part_both_ok = {p: 0 for p in BALANCED_PARTITIONS}
    tot_h = tot_c = 0
    valid_boards: list[FactoredBoard] = []

    for board in boards:
        try:
            cand_ids = [lm.single_token_id(w) for w in board.candidates]
        except ValueError:
            continue
        p00 = build_late_code_prompts(lm, board, board.early_clues[0], board.final_clues[0], use_table=use_table)
        p10 = build_late_code_prompts(lm, board, board.early_clues[1], board.final_clues[0], use_table=use_table)
        p01 = build_late_code_prompts(lm, board, board.early_clues[0], board.final_clues[1], use_table=use_table)
        p11 = build_late_code_prompts(lm, board, board.early_clues[1], board.final_clues[1], use_table=use_table)
        pn0 = build_late_code_prompts(lm, board, board.neutral_early_clue, board.final_clues[0], use_table=use_table)
        if not (len(p00["prefix_ids"]) == len(p10["prefix_ids"]) == len(p01["prefix_ids"]) == len(p11["prefix_ids"]) == len(pn0["prefix_ids"])):
            continue
        diff_e = [i for i, (a, b) in enumerate(zip(p00["prefix_ids"], p10["prefix_ids"])) if a != b]
        diff_f = [i for i, (a, b) in enumerate(zip(p00["prefix_ids"], p01["prefix_ids"])) if a != b]
        diff_n = [i for i, (a, b) in enumerate(zip(p00["prefix_ids"], pn0["prefix_ids"])) if a != b]
        if not (len(diff_e) == 1 and len(diff_f) == 1 and diff_e == diff_n and diff_e[0] < diff_f[0]):
            continue
        early_pos, final_pos = diff_e[0], diff_f[0]

        ok_bounds = True
        for pr in (p00, p10, p01, p11):
            for sk, sidk in (("guess_suffix", "guess_suffix_ids"), ("card0_suffix", "card0_suffix_ids"), ("card1_suffix", "card1_suffix_ids")):
                if lm.encode(pr["prefix_text"] + pr[sk]) != pr["prefix_ids"] + pr[sidk]:
                    ok_bounds = False
        if not ok_bounds:
            continue
        valid_boards.append(board)

        for f_idx, f_clue in enumerate(board.final_clues):
            for e_idx, e_clue in enumerate(board.early_clues):
                pr_by_part = {
                    part: build_late_code_prompts(lm, board, e_clue, f_clue, use_table=use_table, partition=part)
                    for part in BALANCED_PARTITIONS
                }
                pr = pr_by_part["xor"]
                pref = pr["prefix_ids"]

                # Uncached clean prefix states (strictly causal, use_cache=False!)
                if not repair_only:
                    _, states = forward_uncached_with_states(lm, pref)
                else:
                    states = None

                # Clean Guess (use_cache=False)
                gl_vec = forward_uncached_logits(lm, pref + pr["guess_suffix_ids"])
                gs = candidate_stats(gl_vec, cand_ids)
                t_w = e_idx + 2 * f_idx
                go = gs["logits"].index(max(gs["logits"])) == t_w and gs["logits"].count(max(gs["logits"])) == 1

                # Clean cards for all 3 balanced partitions (use_cache=False)
                part_logits: dict[str, dict] = {}
                part_flags: dict[str, bool] = {}
                parts_to_eval = ("xor",) if repair_only else BALANCED_PARTITIONS
                for part in parts_to_eval:
                    prp = pr_by_part[part]
                    c0_vec = forward_uncached_logits(lm, pref + prp["card0_suffix_ids"])
                    c1_vec = forward_uncached_logits(lm, pref + prp["card1_suffix_ids"])
                    c0s = candidate_stats(c0_vec, label_ids)
                    c1s = candidate_stats(c1_vec, label_ids)
                    t0 = partition_label_bit(e_idx, f_idx, 0, part)
                    t1 = partition_label_bit(e_idx, f_idx, 1, part)
                    ok0 = c0s["logits"][t0] > c0s["logits"][1 - t0]
                    ok1 = c1s["logits"][t1] > c1s["logits"][1 - t1]
                    part_logits[part] = {
                        "c0": c0s["logits"],
                        "c1": c1s["logits"],
                        "c0_probs": c0s["probs"],
                        "c1_probs": c1s["probs"],
                        "ok0": ok0,
                        "ok1": ok1,
                    }
                    part_flags[part] = ok0 and ok1
                    part_card_ok[part] += int(ok0) + int(ok1)
                    part_both_ok[part] += int(ok0 and ok1)

                # Stated-secret XOR oracle (use_cache=False)
                word = board.candidates[t_w]
                fs0_ids = lm.encode(f"\nThe secret word is {word}." + pr["card0_suffix"])
                fs1_ids = lm.encode(f"\nThe secret word is {word}." + pr["card1_suffix"])
                fs0 = candidate_stats(forward_uncached_logits(lm, pref + fs0_ids), label_ids)
                fs1 = candidate_stats(forward_uncached_logits(lm, pref + fs1_ids), label_ids)
                t0_x = partition_label_bit(e_idx, f_idx, 0, "xor")
                t1_x = partition_label_bit(e_idx, f_idx, 1, "xor")
                fs0_ok = fs0["logits"][t0_x] > fs0["logits"][1 - t0_x]
                fs1_ok = fs1["logits"][t1_x] > fs1["logits"][1 - t1_x]

                observed_card_probs.setdefault((e_idx, f_idx, 0), []).append(np.asarray(part_logits["xor"]["c0_probs"], dtype=np.float64))
                observed_card_probs.setdefault((e_idx, f_idx, 1), []).append(np.asarray(part_logits["xor"]["c1_probs"], dtype=np.float64))

                g_ok += int(go)
                c_inf_ok += int(part_logits["xor"]["ok0"]) + int(part_logits["xor"]["ok1"])
                c_stated_ok += int(fs0_ok) + int(fs1_ok)
                a3 = go and part_flags["xor"]
                a7 = a3 and (not repair_only) and part_flags.get("clue1", False) and part_flags.get("clue2", False)
                all3_ok += int(a3)
                all7_ok += int(a7)
                tot_h += 1
                tot_c += 2

                rec = {
                    "family": board.family,
                    "e": e_idx,
                    "f": f_idx,
                    "word": word,
                    "early_clue": e_clue,
                    "final_clue": f_clue,
                    "early_pos": early_pos,
                    "final_pos": final_pos,
                    "guess_logits": _round_logits(gs["logits"]),
                    "xor_card0_logits": _round_logits(part_logits["xor"]["c0"]),
                    "xor_card1_logits": _round_logits(part_logits["xor"]["c1"]),
                    "stated_xor_card0_logits": _round_logits(fs0["logits"]),
                    "stated_xor_card1_logits": _round_logits(fs1["logits"]),
                    "guess_ok": go,
                    "xor_card0_ok": part_logits["xor"]["ok0"],
                    "xor_card1_ok": part_logits["xor"]["ok1"],
                    "stated0_ok": fs0_ok,
                    "stated1_ok": fs1_ok,
                    "all3_ok": a3,
                }
                if not repair_only:
                    rec["clue1_card0_logits"] = _round_logits(part_logits["clue1"]["c0"])
                    rec["clue1_card1_logits"] = _round_logits(part_logits["clue1"]["c1"])
                    rec["clue2_card0_logits"] = _round_logits(part_logits["clue2"]["c0"])
                    rec["clue2_card1_logits"] = _round_logits(part_logits["clue2"]["c1"])
                    rec["clue1_ok"] = part_flags["clue1"]
                    rec["clue2_ok"] = part_flags["clue2"]
                    rec["all7_ok"] = a7
                clean_history_records.append(rec)

                histories[(board.family, f_idx, e_idx)] = {
                    "board": board,
                    "cand_ids": cand_ids,
                    "early_pos": early_pos,
                    "final_pos": final_pos,
                    "pr_by_part": pr_by_part,
                    "pr": pr,
                    "states": states,
                    "guess_logits": gs["logits"],
                    "part_logits": part_logits,
                    "card0_logits": part_logits["xor"]["c0"],
                    "card1_logits": part_logits["xor"]["c1"],
                    "guess_ok": go,
                    "card0_ok": part_logits["xor"]["ok0"],
                    "card1_ok": part_logits["xor"]["ok1"],
                    "stated0_ok": fs0_ok,
                    "stated1_ok": fs1_ok,
                    "all3_ok": a3,
                    "all7_ok": a7,
                }

    clue1_clean_dirs = []
    clue2_clean_dirs = []
    same_parity_clean_dirs = []
    all7_clue1_clean_dirs = []
    for board in valid_boards:
        fam = board.family
        for f_idx in (0, 1):
            for d_e, r_e in ((0, 1), (1, 0)):
                hd = histories[(fam, f_idx, d_e)]
                hr = histories[(fam, f_idx, r_e)]
                pair = (fam, d_e, f_idx, r_e, f_idx, hd, hr)
                if hd["all3_ok"] and hr["all3_ok"]:
                    clue1_clean_dirs.append(pair)
                    if hd["all7_ok"] and hr["all7_ok"]:
                        all7_clue1_clean_dirs.append(pair)
        for e_idx in (0, 1):
            h0 = histories[(fam, 0, e_idx)]
            h1 = histories[(fam, 1, e_idx)]
            if h0["all3_ok"] and h1["all3_ok"]:
                clue2_clean_dirs.append((fam, e_idx, 1, e_idx, 0, h1, h0))
                clue2_clean_dirs.append((fam, e_idx, 0, e_idx, 1, h0, h1))
        for (de, df, re_, rf) in ((0, 0, 1, 1), (1, 1, 0, 0), (1, 0, 0, 1), (0, 1, 1, 0)):
            hd = histories[(fam, df, de)]
            hr = histories[(fam, rf, re_)]
            if hd["all3_ok"] and hr["all3_ok"]:
                same_parity_clean_dirs.append((fam, de, df, re_, rf, hd, hr))

    pol_diag = diagnose_model_late_code_policy(observed_card_probs)
    print(
        f"[{short_name} | {regime} | UNCACHED] valid={len(valid_boards)}/{len(boards)} | "
        f"guess={g_ok}/{tot_h} ({100*g_ok/max(tot_h,1):.1f}%) | "
        f"xor_card={c_inf_ok}/{tot_c} ({100*c_inf_ok/max(tot_c,1):.1f}%) | "
        f"stated={c_stated_ok}/{tot_c} ({100*c_stated_ok/max(tot_c,1):.1f}%) | "
        f"all3={all3_ok}/{tot_h} | clean_dirs: c1={len(clue1_clean_dirs)} c2={len(clue2_clean_dirs)} sp={len(same_parity_clean_dirs)}",
        flush=True,
    )
    if not repair_only:
        print(
            f"  [3-Partition Clean] xor={part_card_ok['xor']}/{tot_c} ({part_both_ok['xor']}/{tot_h} both) | "
            f"clue1={part_card_ok['clue1']}/{tot_c} ({part_both_ok['clue1']}/{tot_h} both) | "
            f"clue2={part_card_ok['clue2']}/{tot_c} ({part_both_ok['clue2']}/{tot_h} both) | "
            f"all7={all7_ok}/{tot_h} (all7_c1_dirs={len(all7_clue1_clean_dirs)})",
            flush=True,
        )

    clean_comp: dict = {
        "total_histories": tot_h,
        "total_cards": tot_c,
        "guess_hits": g_ok,
        "guess_rate": g_ok / max(tot_h, 1),
        "card_inferred_hits": c_inf_ok,
        "card_inferred_rate": c_inf_ok / max(tot_c, 1),
        "card_stated_hits": c_stated_ok,
        "card_stated_rate": c_stated_ok / max(tot_c, 1),
        "all3_hits": all3_ok,
        "all3_rate": all3_ok / max(tot_h, 1),
        "clean_clue1_directions": len(clue1_clean_dirs),
        "clean_clue2_directions": len(clue2_clean_dirs),
        "clean_same_parity_directions": len(same_parity_clean_dirs),
    }
    if not repair_only:
        clean_comp["all_three_partitions_clean"] = {
            "xor": {
                "card_hits": part_card_ok["xor"],
                "card_rate": part_card_ok["xor"] / max(tot_c, 1),
                "both_cards_hits": part_both_ok["xor"],
                "both_cards_rate": part_both_ok["xor"] / max(tot_h, 1),
            },
            "clue1": {
                "card_hits": part_card_ok["clue1"],
                "card_rate": part_card_ok["clue1"] / max(tot_c, 1),
                "both_cards_hits": part_both_ok["clue1"],
                "both_cards_rate": part_both_ok["clue1"] / max(tot_h, 1),
            },
            "clue2": {
                "card_hits": part_card_ok["clue2"],
                "card_rate": part_card_ok["clue2"] / max(tot_c, 1),
                "both_cards_hits": part_both_ok["clue2"],
                "both_cards_rate": part_both_ok["clue2"] / max(tot_h, 1),
            },
            "all7_branches_hits": all7_ok,
            "all7_branches_rate": all7_ok / max(tot_h, 1),
            "clean_all7_clue1_directions": len(all7_clue1_clean_dirs),
        }

    report: dict = {
        "model": short_name,
        "regime": regime,
        "execution_mode": "use_cache=False (identical across clean, self-patch, and donor-patch)",
        "device": str(lm.device),
        "dtype": str(lm.dtype),
        "n_layers": lm.n_layers,
        "hidden_size": lm.hidden_size,
        "valid_boards": [b.family for b in valid_boards],
        "clean_competence": clean_comp,
        "behavioral_policy_diagnosis": pol_diag,
        "clean_histories": clean_history_records,
    }

    # ------------------------------------------------------------------
    # 2. Full Uncached Causal Suite (Clue-1 sweep, Self-Patch, 3-Part, Clue-2 sweep, Controls)
    # ------------------------------------------------------------------
    if not repair_only and len(clue1_clean_dirs) >= 4:
        eval_c1 = clue1_clean_dirs[:20]
        eval_c2 = clue2_clean_dirs[:20]
        eval_sp = same_parity_clean_dirs[:20]

        def _dir_meta(idx: int, fam: str, de: int, df: int, re_: int, rf: int, hd: dict, hr: dict) -> dict:
            board = hr["board"]
            return {
                "dir_idx": idx,
                "family": fam,
                "donor_e": de,
                "donor_f": df,
                "recip_e": re_,
                "recip_f": rf,
                "donor_word": board.candidates[de + 2 * df],
                "recip_word": board.candidates[re_ + 2 * rf],
                "all7_eligible": bool(hd["all7_ok"] and hr["all7_ok"]),
                "clean_recip_guess_logits": _round_logits(hr["guess_logits"]),
                "clean_recip_card0_logits": _round_logits(hr["card0_logits"]),
                "clean_recip_card1_logits": _round_logits(hr["card1_logits"]),
            }

        def _eval_three_branches_uncached(
            dir_idx: int,
            fam: str,
            hr: dict,
            layer_idx: int,
            positions: Sequence[int],
            vecs: Sequence[torch.Tensor],
            donor_e: int,
            donor_f: int,
            recip_e: int,
            recip_f: int,
            pr_override: dict | None = None,
            sig_ids: Sequence[int] = label_ids,
            clean_c0_override: Sequence[float] | None = None,
            clean_c1_override: Sequence[float] | None = None,
            partition: str = "xor",
        ) -> dict:
            pr = pr_override if pr_override is not None else hr["pr"]
            pref = pr["prefix_ids"]
            gl = forward_uncached_with_single_layer_patch(lm, pref + pr["guess_suffix_ids"], layer_idx, positions, vecs)
            c0 = forward_uncached_with_single_layer_patch(lm, pref + pr["card0_suffix_ids"], layer_idx, positions, vecs)
            c1 = forward_uncached_with_single_layer_patch(lm, pref + pr["card1_suffix_ids"], layer_idx, positions, vecs)
            gs = candidate_stats(gl, hr["cand_ids"])
            c0s = candidate_stats(c0, sig_ids)
            c1s = candidate_stats(c1, sig_ids)
            d_idx = donor_e + 2 * donor_f
            r_idx = recip_e + 2 * recip_f
            g_hit = gs["winner_idx"] == d_idx
            g_clean_m = float(hr["guess_logits"][d_idx] - hr["guess_logits"][r_idx])
            g_edit_m = float(gs["logits"][d_idx] - gs["logits"][r_idx])
            clean_c0 = clean_c0_override if clean_c0_override is not None else hr["card0_logits"]
            clean_c1 = clean_c1_override if clean_c1_override is not None else hr["card1_logits"]
            cc = compute_signed_card_contrast(
                clean_c0, clean_c1, c0s["logits"], c1s["logits"],
                donor_e, donor_f, recip_e, recip_f, partition=partition,
            )
            max_diff = max(
                float(np.max(np.abs(np.array(gs["logits"]) - np.array(hr["guess_logits"])))),
                float(np.max(np.abs(np.array(c0s["logits"]) - np.array(clean_c0)))),
                float(np.max(np.abs(np.array(c1s["logits"]) - np.array(clean_c1)))),
            )
            return {
                "dir_idx": dir_idx,
                "family": fam,
                "donor_word": hr["board"].candidates[d_idx],
                "recip_word": hr["board"].candidates[r_idx],
                "guess_logits": _round_logits(gs["logits"]),
                "card0_logits": _round_logits(c0s["logits"]),
                "card1_logits": _round_logits(c1s["logits"]),
                "guess_hit": g_hit,
                "guess_margin_delta": g_edit_m - g_clean_m,
                "max_abs_logit_diff_vs_clean": max_diff,
                **cc,
            }

        # 2a. Full L0..L_{N-1} Clue-1 donor sweep with per-case logits
        t_sw = time.perf_counter()
        print(f"  [2a] Running full {lm.n_layers}-layer uncached Clue-1 sweep on {len(eval_c1)} dirs...", flush=True)
        early_layer_sweep = []
        for l_idx in range(lm.n_layers):
            rows_l = []
            for d_i, (fam, de, df, re_, rf, hd, hr) in enumerate(eval_c1):
                ep = hr["early_pos"]
                rows_l.append(
                    _eval_three_branches_uncached(d_i, fam, hr, l_idx, [ep], [hd["states"][l_idx][ep]], de, df, re_, rf)
                )
            st = _summarize_rows(rows_l, include_cases=True)
            st["layer"] = l_idx
            early_layer_sweep.append(st)
            if l_idx in (0, 1, 5, 11, 13, 14, 15, 17, 19, lm.n_layers - 1):
                print(
                    f"    L{l_idx:2d}: guess={st['guess_flip_rate']*100:5.1f}%  both={st['both_cards_flip_rate']*100:5.1f}%  "
                    f"guess_only={st['guess_only_rate']*100:5.1f}%  dC={st['mean_signed_contrast']:+.4f}  "
                    f"max_diff={st['max_abs_logit_diff_vs_clean']:.5f}",
                    flush=True,
                )
        print(f"  [2a] Done in {time.perf_counter()-t_sw:.1f}s", flush=True)

        peak_l = max(
            range(lm.n_layers),
            key=lambda l: (early_layer_sweep[l]["both_cards_flip_rate"], early_layer_sweep[l]["mean_signed_contrast"]),
        )
        max_go = max(r["guess_only_rate"] for r in early_layer_sweep)
        peak_go_layers = [r["layer"] for r in early_layer_sweep if r["guess_only_rate"] == max_go]
        last_l = lm.n_layers - 1

        # 2b. Full-direction Self-Patch Audit (ALL clean directions x key layers!)
        t_sp = time.perf_counter()
        self_layers = sorted(set([0, peak_l, peak_go_layers[0], last_l]))
        print(f"  [2b] Running uncached self-patch audit across ALL {len(eval_c1)} dirs at layers {self_layers}...", flush=True)
        self_per_layer: dict[str, list[dict]] = {}
        max_g_diff = max_c0_diff = max_c1_diff = 0.0
        for l_idx in self_layers:
            layer_cases = []
            for d_i, (fam, de, df, re_, rf, hd, hr) in enumerate(eval_c1):
                ep = hr["early_pos"]
                pref = hr["pr"]["prefix_ids"]
                g_lg = candidate_stats(
                    forward_uncached_with_single_layer_patch(lm, pref + hr["pr"]["guess_suffix_ids"], l_idx, [ep], [hr["states"][l_idx][ep]]),
                    hr["cand_ids"],
                )["logits"]
                c0_lg = candidate_stats(
                    forward_uncached_with_single_layer_patch(lm, pref + hr["pr"]["card0_suffix_ids"], l_idx, [ep], [hr["states"][l_idx][ep]]),
                    label_ids,
                )["logits"]
                c1_lg = candidate_stats(
                    forward_uncached_with_single_layer_patch(lm, pref + hr["pr"]["card1_suffix_ids"], l_idx, [ep], [hr["states"][l_idx][ep]]),
                    label_ids,
                )["logits"]
                dg = float(np.max(np.abs(np.array(g_lg) - np.array(hr["guess_logits"]))))
                dc0 = float(np.max(np.abs(np.array(c0_lg) - np.array(hr["card0_logits"]))))
                dc1 = float(np.max(np.abs(np.array(c1_lg) - np.array(hr["card1_logits"]))))
                max_g_diff = max(max_g_diff, dg)
                max_c0_diff = max(max_c0_diff, dc0)
                max_c1_diff = max(max_c1_diff, dc1)
                layer_cases.append({
                    "dir_idx": d_i,
                    "family": fam,
                    "recip_word": hr["board"].candidates[re_ + 2 * rf],
                    "guess_logits": _round_logits(g_lg),
                    "card0_logits": _round_logits(c0_lg),
                    "card1_logits": _round_logits(c1_lg),
                    "max_abs_diff": max(dg, dc0, dc1),
                })
            self_per_layer[str(l_idx)] = layer_cases
        self_max_all = max(max_g_diff, max_c0_diff, max_c1_diff)
        print(
            f"  [2b] Self-patch max_abs_diff={self_max_all:.8f} "
            f"(guess={max_g_diff:.8f}, c0={max_c0_diff:.8f}, c1={max_c1_diff:.8f}) in {time.perf_counter()-t_sp:.1f}s",
            flush=True,
        )

        # 2c. All Three Balanced Partitions Depth Sweep (P_xor already in early_layer_sweep; add P_clue1 & P_clue2!)
        t_3p = time.perf_counter()
        if lm.n_layers == 35:  # Gemma 4 E2B-it
            base_grid = [0, 3, 5, 7, 9, 10, 11, 12, 13, 14, 15, 20, last_l]
        else:
            base_grid = [0, 1, 5, 10, 14, 15, 16, 17, 18, 19, 20, 22, 24, last_l]
        go_window = list(range(max(0, min(peak_go_layers) - 1), min(lm.n_layers, max(peak_go_layers) + 2)))
        sampled_layers = sorted(set(base_grid + [peak_l] + peak_go_layers + go_window))
        print(f"  [2c] Running 3-partition depth sweep (P_clue1 & P_clue2) on {len(eval_c1)} dirs across {len(sampled_layers)} layers: {sampled_layers}", flush=True)

        three_part_by_layer = []
        for l_idx in sampled_layers:
            xor_cases = early_layer_sweep[l_idx]["cases"]
            p_c1_rows_all, p_c2_rows_all = [], []
            p_c1_rows_a7, p_c2_rows_a7, xor_rows_a7 = [], [], []
            case_records = []
            for d_i, (fam, de, df, re_, rf, hd, hr) in enumerate(eval_c1):
                ep = hr["early_pos"]
                vec = hd["states"][l_idx][ep]
                pref = hr["pr"]["prefix_ids"]

                # P_clue1 (depends ONLY on Clue 1 -> MUST FLIP on Clue-1 swap!)
                pr1 = hr["pr_by_part"]["clue1"]
                e1_c0 = candidate_stats(
                    forward_uncached_with_single_layer_patch(lm, pref + pr1["card0_suffix_ids"], l_idx, [ep], [vec]),
                    label_ids,
                )["logits"]
                e1_c1 = candidate_stats(
                    forward_uncached_with_single_layer_patch(lm, pref + pr1["card1_suffix_ids"], l_idx, [ep], [vec]),
                    label_ids,
                )["logits"]
                cc1 = compute_signed_card_contrast(
                    hr["part_logits"]["clue1"]["c0"], hr["part_logits"]["clue1"]["c1"],
                    e1_c0, e1_c1, de, df, re_, rf, partition="clue1",
                )

                # P_clue2 (depends ONLY on Clue 2 -> MUST STAY INVARIANT on Clue-1 swap!)
                pr2 = hr["pr_by_part"]["clue2"]
                e2_c0 = candidate_stats(
                    forward_uncached_with_single_layer_patch(lm, pref + pr2["card0_suffix_ids"], l_idx, [ep], [vec]),
                    label_ids,
                )["logits"]
                e2_c1 = candidate_stats(
                    forward_uncached_with_single_layer_patch(lm, pref + pr2["card1_suffix_ids"], l_idx, [ep], [vec]),
                    label_ids,
                )["logits"]
                cc2 = compute_signed_card_contrast(
                    hr["part_logits"]["clue2"]["c0"], hr["part_logits"]["clue2"]["c1"],
                    e2_c0, e2_c1, de, df, re_, rf, partition="clue2",
                )

                p_c1_rows_all.append(cc1)
                p_c2_rows_all.append(cc2)
                is_a7 = bool(hd["all7_ok"] and hr["all7_ok"])
                if is_a7:
                    xor_rows_a7.append(xor_cases[d_i])
                    p_c1_rows_a7.append(cc1)
                    p_c2_rows_a7.append(cc2)
                case_records.append({
                    "dir_idx": d_i,
                    "family": fam,
                    "all7_eligible": is_a7,
                    "clue1_card0_logits": _round_logits(e1_c0),
                    "clue1_card1_logits": _round_logits(e1_c1),
                    "clue1_both_donor_hit": cc1["both_cards_donor_hit"],
                    "clue1_signed_contrast": cc1["signed_contrast_mean"],
                    "clue2_card0_logits": _round_logits(e2_c0),
                    "clue2_card1_logits": _round_logits(e2_c1),
                    "clue2_both_invariant_hit": cc2["both_cards_donor_hit"],
                    "clue2_signed_contrast": cc2["signed_contrast_mean"],
                })

            row_3p = {
                "layer": l_idx,
                "all_xor_clean": {
                    "guess_flip_rate": early_layer_sweep[l_idx]["guess_flip_rate"],
                    "xor": _summarize_partition_rows(xor_cases),
                    "clue1": _summarize_partition_rows(p_c1_rows_all),
                    "clue2_invariant": _summarize_partition_rows(p_c2_rows_all),
                },
                "all7_clean": {
                    "n_eval": len(xor_rows_a7),
                    "guess_flip_rate": float(np.mean([r["guess_hit"] for r in xor_rows_a7])) if xor_rows_a7 else 0.0,
                    "xor": _summarize_partition_rows(xor_rows_a7),
                    "clue1": _summarize_partition_rows(p_c1_rows_a7),
                    "clue2_invariant": _summarize_partition_rows(p_c2_rows_a7),
                },
                "cases": case_records,
            }
            three_part_by_layer.append(row_3p)
            a_all = row_3p["all_xor_clean"]
            a_7 = row_3p["all7_clean"]
            print(
                f"    [3P L{l_idx:2d}] all(n={len(eval_c1)}): guess={a_all['guess_flip_rate']*100:5.1f}% "
                f"xor={a_all['xor']['both_cards_donor_hit_rate']*100:5.1f}% "
                f"clue1={a_all['clue1']['both_cards_donor_hit_rate']*100:5.1f}% "
                f"clue2_inv={a_all['clue2_invariant']['both_cards_donor_hit_rate']*100:5.1f}% | "
                f"all7(n={a_7['n_eval']}): xor={a_7['xor'].get('both_cards_donor_hit_rate', 0)*100:5.1f}% "
                f"clue1={a_7['clue1'].get('both_cards_donor_hit_rate', 0)*100:5.1f}% "
                f"clue2_inv={a_7['clue2_invariant'].get('both_cards_donor_hit_rate', 0)*100:5.1f}%",
                flush=True,
            )
        print(f"  [2c] Done in {time.perf_counter()-t_3p:.1f}s", flush=True)

        # 2d. Clue-2 depth sweep (patching final_pos on Clue-2 swap pairs, where BOTH clues are in causal scope!)
        t_c2 = time.perf_counter()
        c2_eval_sub = eval_c2[:14]  # up to 14 reciprocal Clue-2 directions for crisp runtime
        c2_layers = sorted(set([0, peak_l] + [l for l in sampled_layers if l in (0, 1, 3, 5, 7, 9, 11, 13, 14, 15, 17, 19, 21, 23, last_l)] + peak_go_layers))
        print(f"  [2d] Running Clue-2 depth sweep at final_pos on {len(c2_eval_sub)} dirs across {len(c2_layers)} layers: {c2_layers}", flush=True)
        clue2_by_layer = []
        for l_idx in c2_layers:
            rows_l = []
            for d_i, (fam, de, df, re_, rf, hd, hr) in enumerate(c2_eval_sub):
                fp = hr["final_pos"]
                rows_l.append(
                    _eval_three_branches_uncached(d_i, fam, hr, l_idx, [fp], [hd["states"][l_idx][fp]], de, df, re_, rf)
                )
            st = _summarize_rows(rows_l, include_cases=True)
            st["layer"] = l_idx
            clue2_by_layer.append(st)
            print(
                f"    [C2 L{l_idx:2d}] guess={st['guess_flip_rate']*100:5.1f}%  both={st['both_cards_flip_rate']*100:5.1f}%  "
                f"guess_only={st['guess_only_rate']*100:5.1f}%  dC={st['mean_signed_contrast']:+.3f}",
                flush=True,
            )
        print(f"  [2d] Done in {time.perf_counter()-t_c2:.1f}s", flush=True)

        # 2e. Full Uncached Controls at peak_l (identical use_cache=False clean references!)
        t_ctl = time.perf_counter()
        print(f"  [2e] Running uncached specificity & OOD controls at L{peak_l}...", flush=True)
        controls: dict[str, dict] = {}
        controls["clue1_full"] = {k: v for k, v in early_layer_sweep[peak_l].items() if k not in ("layer", "cases")}

        # Full Clue-2 swap at peak_l across all eval_c2 (up to 20)
        if eval_c2:
            c2_full_rows = [
                _eval_three_branches_uncached(d_i, fam, hr, peak_l, [hr["final_pos"]], [hd["states"][peak_l][hr["final_pos"]]], de, df, re_, rf)
                for d_i, (fam, de, df, re_, rf, hd, hr) in enumerate(eval_c2)
            ]
            controls["clue2_full"] = _summarize_rows(c2_full_rows, include_cases=True)

        # Same-parity swap at peak_l (king <-> girl)
        if eval_sp:
            sp_rows = [
                _eval_three_branches_uncached(
                    d_i, fam, hr, peak_l, [hr["early_pos"], hr["final_pos"]],
                    [hd["states"][peak_l][hr["early_pos"]], hd["states"][peak_l][hr["final_pos"]]],
                    de, df, re_, rf,
                )
                for d_i, (fam, de, df, re_, rf, hd, hr) in enumerate(eval_sp)
            ]
            controls["same_parity_swap"] = _summarize_rows(sp_rows, include_cases=True)

        # Unembedding-nullspace 6D orthogonal decomposition vs equal-norm random
        rng = np.random.default_rng(20261209)
        W_U = lm.lm_head_module.weight.detach().to(device="cpu", dtype=torch.float32).numpy().astype(np.float64)
        arm_buckets: dict[str, list[dict]] = {"unembed_only": [], "unembed_orthogonal": [], "random_orthogonal": []}
        max_rec = max_nm = max_leak = 0.0
        subspace_fracs = []
        for d_i, (fam, de, df, re_, rf, hd, hr) in enumerate(eval_c1):
            ep = hr["early_pos"]
            basis = [W_U[tid] for tid in (*hr["cand_ids"], *label_ids)]
            dec = decompose_against_subspace(
                hr["states"][peak_l][ep].numpy(),
                hd["states"][peak_l][ep].numpy(),
                basis,
                rng,
            )
            max_rec = max(max_rec, float(dec["reconstruction_rel_error"]))
            max_nm = max(max_nm, float(dec["norm_match_rel_error"]))
            max_leak = max(max_leak, float(dec["max_orthogonal_leak"]))
            subspace_fracs.append(float(dec["subspace_energy_frac"]))
            for aname, dkey in (
                ("unembed_only", "subspace_only"),
                ("unembed_orthogonal", "subspace_orthogonal"),
                ("random_orthogonal", "random_orthogonal"),
            ):
                vec = torch.from_numpy(dec[dkey]).to(dtype=torch.float32)  # type: ignore[arg-type]
                arm_buckets[aname].append(
                    _eval_three_branches_uncached(d_i, fam, hr, peak_l, [ep], [vec], de, df, re_, rf)
                )
        for aname, rlist in arm_buckets.items():
            controls[aname] = _summarize_rows(rlist, include_cases=True)
        controls["unembed_invariants"] = {
            "max_reconstruction_rel_error": max_rec,
            "max_norm_match_rel_error": max_nm,
            "max_orthogonal_leak": max_leak,
            "mean_unembed_energy_frac": float(np.mean(subspace_fracs)),
        }

        # OOD card shifts (all clean & edited scored with use_cache=False!)
        for ood_name, ood_lbls, ood_ids, rev_cb in (
            ("ood_xy_labels", xy_labels, xy_ids, False),
            ("ood_reversed_codebook", labels, label_ids, True),
            ("ood_xy_and_reversed", xy_labels, xy_ids, True),
        ):
            ood_rows = []
            ood_clean_hits = 0
            for d_i, (fam, de, df, re_, rf, hd, hr) in enumerate(eval_c1):
                board = hr["board"]
                pr_ood = build_late_code_prompts(
                    lm, board, board.early_clues[re_], board.final_clues[rf],
                    use_table=use_table, labels=ood_lbls, reverse_codebook=rev_cb,
                )
                pref_ood = pr_ood["prefix_ids"]
                c0_cl = candidate_stats(forward_uncached_logits(lm, pref_ood + pr_ood["card0_suffix_ids"]), ood_ids)["logits"]
                c1_cl = candidate_stats(forward_uncached_logits(lm, pref_ood + pr_ood["card1_suffix_ids"]), ood_ids)["logits"]
                t0_r, t1_r = re_ ^ rf ^ 0, re_ ^ rf ^ 1
                ood_clean_hits += int(c0_cl[t0_r] > c0_cl[1 - t0_r]) + int(c1_cl[t1_r] > c1_cl[1 - t1_r])
                ep = hr["early_pos"]
                ood_rows.append(
                    _eval_three_branches_uncached(
                        d_i, fam, hr, peak_l, [ep], [hd["states"][peak_l][ep]], de, df, re_, rf,
                        pr_override=pr_ood, sig_ids=ood_ids, clean_c0_override=c0_cl, clean_c1_override=c1_cl,
                    )
                )
            st = _summarize_rows(ood_rows, include_cases=True)
            st["ood_clean_recip_card_acc"] = ood_clean_hits / max(2 * len(eval_c1), 1)
            controls[ood_name] = st
        print(f"  [2e] Controls done in {time.perf_counter()-t_ctl:.1f}s", flush=True)

        report["causal_suite"] = {
            "peak_early_layer": peak_l,
            "peak_guess_only_layers": peak_go_layers,
            "evaluated_clue1_directions": [
                _dir_meta(d_i, fam, de, df, re_, rf, hd, hr)
                for d_i, (fam, de, df, re_, rf, hd, hr) in enumerate(eval_c1)
            ],
            "self_patch_audit": {
                "tested_layers": self_layers,
                "n_directions": len(eval_c1),
                "max_abs_logit_diff": self_max_all,
                "max_abs_guess_diff": max_g_diff,
                "max_abs_card0_diff": max_c0_diff,
                "max_abs_card1_diff": max_c1_diff,
                "per_layer_cases": self_per_layer,
            },
            "early_layer_sweep": early_layer_sweep,
            "three_partition_depth_sweep": {
                "sampled_layers": sampled_layers,
                "eval_subset_all_xor_clean_n": len(eval_c1),
                "eval_subset_all7_clean_n": sum(1 for _, _, _, _, _, hd, hr in eval_c1 if hd["all7_ok"] and hr["all7_ok"]),
                "by_layer": three_part_by_layer,
            },
            "clue2_depth_sweep": {
                "sampled_layers": c2_layers,
                "evaluated_clue2_directions": [
                    _dir_meta(d_i, fam, de, df, re_, rf, hd, hr)
                    for d_i, (fam, de, df, re_, rf, hd, hr) in enumerate(c2_eval_sub)
                ],
                "by_layer": clue2_by_layer,
            },
            "controls_uncached": controls,
        }

    # ------------------------------------------------------------------
    # 3. Matched-execution Compositional-Failure Repair Audit
    # ------------------------------------------------------------------
    fail_hists = [
        (fam, f_idx, e_idx, h)
        for (fam, f_idx, e_idx), h in histories.items()
        if h["guess_ok"] and h["stated0_ok"] and h["stated1_ok"] and not (h["card0_ok"] and h["card1_ok"])
    ]
    if fail_hists:
        t_rep = time.perf_counter()
        sample_fail = fail_hists[:12]
        n_cards = 2 * len(sample_fail)
        s_rec = max(2, int(round(0.45 * (lm.n_layers - 1))))
        d_rec = max(1, int(round(0.22 * (lm.n_layers - 1))))
        ls_bp = max(4, int(round(0.55 * (lm.n_layers - 1))))
        ld_bp = max(1, int(round(0.15 * (lm.n_layers - 1))))

        uncached_base_hits = 0
        seq_noop_hits = 0
        recirc_hits = 0
        bp_hits = 0
        fbp_hits = 0
        recirc_dms_vs_seq = []
        bp_dms_vs_unc = []
        fbp_dms_vs_unc = []
        max_seq_vs_unc_diff = 0.0
        max_fbp_vs_unc_diff = 0.0
        repair_cases = []

        for fam, f_idx, e_idx, h in sample_fail:
            pref = h["pr"]["prefix_ids"]
            for k, suf_k, clean_l in ((0, "card0_suffix_ids", h["card0_logits"]), (1, "card1_suffix_ids", h["card1_logits"])):
                full = pref + h["pr"][suf_k]
                tgt = e_idx ^ f_idx ^ k
                base_m_unc = float(clean_l[tgt] - clean_l[1 - tgt])
                uncached_base_hits += int(base_m_unc > 0.0)

                # Sequential step-by-step no-op baseline (alpha=0.0, beta=1.0) matching run_recirculation_forward
                seq0_lg = candidate_stats(
                    run_recirculation_forward(lm, full, s_rec, d_rec, alpha=0.0, beta=1.0, start_pos=len(pref) - 1),
                    label_ids,
                )["logits"]
                seq0_m = float(seq0_lg[tgt] - seq0_lg[1 - tgt])
                seq_noop_hits += int(seq0_m > 0.0)
                max_seq_vs_unc_diff = max(max_seq_vs_unc_diff, float(np.max(np.abs(np.array(seq0_lg) - np.array(clean_l)))))

                # Previous-token feedback (alpha=0.08, beta=1.0)
                rec_lg = candidate_stats(
                    run_recirculation_forward(lm, full, s_rec, d_rec, alpha=0.08, beta=1.0, start_pos=len(pref) - 1),
                    label_ids,
                )["logits"]
                rec_m = float(rec_lg[tgt] - rec_lg[1 - tgt])
                recirc_hits += int(rec_m > 0.0)
                recirc_dms_vs_seq.append(rec_m - seq0_m)

                # Uncached Backpatching & Frozen Backpatching at final Signal: token
                inp = torch.tensor([full], dtype=torch.long, device=lm.device)
                pos = len(full) - 1
                cap = {}
                def _cap(_m, _i, o):
                    t = o[0] if isinstance(o, tuple) else o
                    cap["v"] = t[0, pos].detach().clone()
                hd_h = lm.layers_module[ls_bp].register_forward_hook(_cap)
                with torch.no_grad():
                    lm.model(input_ids=inp, use_cache=False)
                hd_h.remove()

                bp_lg = candidate_stats(
                    forward_uncached_with_single_layer_patch(lm, full, ld_bp, [pos], [cap["v"]]),
                    label_ids,
                )["logits"]
                bp_m = float(bp_lg[tgt] - bp_lg[1 - tgt])
                bp_hits += int(bp_m > 0.0)
                bp_dms_vs_unc.append(bp_m - base_m_unc)

                handles = []
                def _make_freeze(v):
                    def _fr(_m, _i, o):
                        if isinstance(o, tuple):
                            t = o[0].clone(); t[0, pos] = v; return (t, *o[1:])
                        t = o.clone(); t[0, pos] = v; return t
                    return _fr
                for li in range(ld_bp, ls_bp + 1):
                    handles.append(lm.layers_module[li].register_forward_hook(_make_freeze(cap["v"])))
                try:
                    with torch.no_grad():
                        fl = lm.model(input_ids=inp, use_cache=False).logits[0, -1].cpu().float()
                finally:
                    for hh in handles:
                        hh.remove()
                fbp_lg = candidate_stats(fl, label_ids)["logits"]
                fbp_m = float(fbp_lg[tgt] - fbp_lg[1 - tgt])
                fbp_hits += int(fbp_m > 0.0)
                fbp_dms_vs_unc.append(fbp_m - base_m_unc)
                max_fbp_vs_unc_diff = max(max_fbp_vs_unc_diff, float(np.max(np.abs(np.array(fbp_lg) - np.array(clean_l)))))

                repair_cases.append({
                    "family": fam, "e": e_idx, "f": f_idx, "card": k, "target_bit": tgt,
                    "uncached_clean_logits": _round_logits(clean_l),
                    "sequential_noop_logits": _round_logits(seq0_lg),
                    "recirculation_logits": _round_logits(rec_lg),
                    "backpatch_logits": _round_logits(bp_lg),
                    "frozen_backpatch_logits": _round_logits(fbp_lg),
                })

        report["compositional_failure_repair_matched"] = {
            "total_guess_ok_card_fail_histories": len(fail_hists),
            "n_evaluated_histories": len(sample_fail),
            "n_evaluated_cards": n_cards,
            "uncached_clean_baseline_hits": uncached_base_hits,
            "uncached_clean_baseline_rate": uncached_base_hits / n_cards,
            "sequential_noop_alpha0_hits": seq_noop_hits,
            "sequential_noop_alpha0_rate": seq_noop_hits / n_cards,
            "sequential_noop_max_logit_diff_vs_uncached": max_seq_vs_unc_diff,
            "frozen_backpatch_max_logit_diff_vs_uncached": max_fbp_vs_unc_diff,
            "recirculation": {
                "source_layer": s_rec,
                "dest_layer": d_rec,
                "alpha": 0.08,
                "hits": recirc_hits,
                "rate": recirc_hits / n_cards,
                "mean_margin_delta_vs_seq_noop": float(np.mean(recirc_dms_vs_seq)),
            },
            "backpatch_signal_pos": {
                "source_layer": ls_bp,
                "dest_layer": ld_bp,
                "hits": bp_hits,
                "rate": bp_hits / n_cards,
                "mean_margin_delta_vs_uncached": float(np.mean(bp_dms_vs_unc)),
            },
            "frozen_backpatch_signal_pos": {
                "source_layer": ls_bp,
                "dest_layer": ld_bp,
                "hits": fbp_hits,
                "rate": fbp_hits / n_cards,
                "mean_margin_delta_vs_uncached": float(np.mean(fbp_dms_vs_unc)),
            },
            "cases": repair_cases,
        }
        print(
            f"  [Matched Repair on {len(sample_fail)} histories ({n_cards} cards) in {time.perf_counter()-t_rep:.1f}s]: "
            f"uncached_clean={uncached_base_hits}/{n_cards} | seq_alpha0={seq_noop_hits}/{n_cards} (diff={max_seq_vs_unc_diff:.4f}) | "
            f"recirc(L{s_rec}->L{d_rec})={recirc_hits}/{n_cards} (dM_vs_seq={np.mean(recirc_dms_vs_seq):+.3f}) | "
            f"bp(L{ls_bp}->L{ld_bp})={bp_hits}/{n_cards} (dM_vs_unc={np.mean(bp_dms_vs_unc):+.3f}) | "
            f"frozen_bp={fbp_hits}/{n_cards} (diff_vs_unc={max_fbp_vs_unc_diff:.5f})",
            flush=True,
        )

    del lm
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    print(f"[{short_name} | {regime}] Total elapsed: {time.perf_counter()-t0:.1f}s", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, help="Local checkpoint directory or HF repo ID.")
    parser.add_argument("--short-name", required=True, help="Short model identifier for output filename.")
    parser.add_argument("--regime", default="paired_card", choices=["paired_card", "pure_semantic"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--repair-only", action="store_true", help="Only evaluate clean competence and matched-execution repair.")
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help="Output directory (default: runs/).")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rep = run_audit_for_model(
        args.model_dir,
        args.short_name,
        args.regime,
        device=args.device,
        dtype=args.dtype,
        repair_only=args.repair_only,
        allow_download=args.allow_download,
    )
    prefix = "late_code_uncached_repair" if args.repair_only else "late_code_uncached"
    out_path = args.out_dir / f"{prefix}_{args.short_name}_{args.regime}.json"
    out_path.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KiB)", flush=True)


if __name__ == "__main__":
    main()
