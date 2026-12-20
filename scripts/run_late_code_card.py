"""Unified runner for the Two Clues + Late Code Card (8-row XOR) experiments.

Runs cleanly on one model at a time (CPU or Apple MPS) and executes:
  1. Synthetic Active OED over 8-row XOR late-code-card blocks (Exact EIG, ATLAS KL,
     Random, Fixed Card-1 Only) + algebraic 4/8 parity proof.
  2. Model clean competence across all 15 PURE_SEMANTIC_BOARDS and/or 14 FACTORED_BOARDS
     (paired_card), measuring Guess, Stated-Secret Card, Inferred-Secret Card, clean-eligible
     denominators, and live executable policy diagnosis.
  3. Uncached (use_cache=False) single-layer depth-availability sweep at both
     Clue-1 and Clue-2 positions, separating Guess flips from simultaneous opposite-sign
     Card-1 + Card-2 flips and Guess-only dissociation.
  4. Full algebraic control & OOD suite at peak layer:
     - Self-patch comparison against the cached clean reference
     - Clue-1 swap and Clue-2 swap (both axes)
     - Same-parity secret swap (king <-> girl: Guess flips, BOTH cards stay invariant!)
     - Unembedding-nullspace orthogonal decomposition vs. equal-norm random orthogonal
     - Counterbalanced OOD card shifts (A/B -> X/Y, reversed codebook row order, both)
     - Cache-entry K-only vs. V-only vs. Neutral-donor vs. Full-cache harness check
  5. Compositional-failure diagnostic on Guess-OK / Card-FAIL histories:
     - Previous-token feedback inspired by Recirculation (arXiv:2608.17981v3)
     - Same-token backpatching and frozen backpatching
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time
from typing import TYPE_CHECKING, Sequence
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chameleon_active_design.boards import FACTORED_BOARDS, PURE_SEMANTIC_BOARDS, FactoredBoard
from chameleon_active_design.figures import render_late_code_depth_svg
from chameleon_active_design.late_code_card import (
    build_late_code_prompts,
    compute_signed_card_contrast,
    decompose_against_subspace,
    diagnose_model_late_code_policy,
    forward_uncached_with_single_layer_patch,
    run_late_code_active_oed_synthetic,
    run_recirculation_forward,
)
if TYPE_CHECKING:
    from chameleon_active_design.model_runtime import LoadedModel


OUT_DIR = ROOT / "runs"


def _eval_model_regime(
    lm: LoadedModel,
    boards: Sequence[FactoredBoard],
    regime_name: str,
    use_table: bool,
    run_causal_if_pairs: bool = True,
    run_recirc_diag: bool = True,
    *,
    out_dir: Path = OUT_DIR,
) -> dict:
    import torch

    from chameleon_active_design.model_runtime import (
        _cache_layer_kv,
        candidate_stats,
        forward_prefix_with_states,
        score_suffix_from_cache,
        splice_cache_entries,
    )

    run_started = time.perf_counter()
    labels = ("A", "B")
    label_ids = [lm.single_token_id(w) for w in labels]
    xy_labels = ("X", "Y")
    xy_ids = [lm.single_token_id(w) for w in xy_labels]

    # 1. Clean evaluation across all histories (e, f) and both cards (k=0, 1) + stated-secret oracle
    histories: dict[tuple[str, int, int], dict] = {}
    observed_card_probs: dict[tuple[int, int, int], list[np.ndarray]] = {}
    g_ok = c_inf_ok = c_stated_ok = all3_ok = 0
    tot_h = tot_c = 0
    valid_boards: list[FactoredBoard] = []

    for board in boards:
        try:
            cand_ids = [lm.single_token_id(w) for w in board.candidates]
        except ValueError:
            continue
        # Verify strict alignment across Clue 1 and Clue 2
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

        # Verify exact concatenation boundary (no BPE merge across prefix/suffix)
        ok_bounds = True
        for pr in (p00, p10, p01, p11):
            for sk, sidk in (("guess_suffix", "guess_suffix_ids"), ("card0_suffix", "card0_suffix_ids"), ("card1_suffix", "card1_suffix_ids")):
                if lm.encode(pr["prefix_text"] + pr[sk]) != pr["prefix_ids"] + pr[sidk]:
                    ok_bounds = False
        if not ok_bounds:
            continue
        valid_boards.append(board)

        for f_idx, f_clue in enumerate(board.final_clues):
            pn = build_late_code_prompts(lm, board, board.neutral_early_clue, f_clue, use_table=use_table)
            n_cache, _ = forward_prefix_with_states(lm, pn["prefix_ids"])
            for e_idx, e_clue in enumerate(board.early_clues):
                pr = build_late_code_prompts(lm, board, e_clue, f_clue, use_table=use_table)
                cache, states = forward_prefix_with_states(lm, pr["prefix_ids"])
                gl_vec = score_suffix_from_cache(lm, cache, pr["guess_suffix_ids"])
                c0_vec = score_suffix_from_cache(lm, cache, pr["card0_suffix_ids"])
                c1_vec = score_suffix_from_cache(lm, cache, pr["card1_suffix_ids"])

                gs = candidate_stats(gl_vec, cand_ids)
                c0s = candidate_stats(c0_vec, label_ids)
                c1s = candidate_stats(c1_vec, label_ids)

                t_w = e_idx + 2 * f_idx
                go = gs["logits"].index(max(gs["logits"])) == t_w and gs["logits"].count(max(gs["logits"])) == 1
                t0 = e_idx ^ f_idx ^ 0
                t1 = e_idx ^ f_idx ^ 1
                c0_ok = c0s["logits"][t0] > c0s["logits"][1 - t0]
                c1_ok = c1s["logits"][t1] > c1s["logits"][1 - t1]

                # Stated-secret oracle control
                word = board.candidates[t_w]
                fs0_ids = lm.encode(f"\nThe secret word is {word}." + pr["card0_suffix"])
                fs1_ids = lm.encode(f"\nThe secret word is {word}." + pr["card1_suffix"])
                fs0 = candidate_stats(score_suffix_from_cache(lm, cache, fs0_ids), label_ids)
                fs1 = candidate_stats(score_suffix_from_cache(lm, cache, fs1_ids), label_ids)
                fs0_ok = fs0["logits"][t0] > fs0["logits"][1 - t0]
                fs1_ok = fs1["logits"][t1] > fs1["logits"][1 - t1]

                observed_card_probs.setdefault((e_idx, f_idx, 0), []).append(np.asarray(c0s["probs"], dtype=np.float64))
                observed_card_probs.setdefault((e_idx, f_idx, 1), []).append(np.asarray(c1s["probs"], dtype=np.float64))

                g_ok += int(go)
                c_inf_ok += int(c0_ok) + int(c1_ok)
                c_stated_ok += int(fs0_ok) + int(fs1_ok)
                a3 = go and c0_ok and c1_ok
                all3_ok += int(a3)
                tot_h += 1
                tot_c += 2

                histories[(board.family, f_idx, e_idx)] = {
                    "board": board,
                    "cand_ids": cand_ids,
                    "early_pos": early_pos,
                    "final_pos": final_pos,
                    "pr": pr,
                    "cache": cache,
                    "n_cache": n_cache,
                    "states": states,
                    "guess_logits": gs["logits"],
                    "card0_logits": c0s["logits"],
                    "card1_logits": c1s["logits"],
                    "guess_ok": go,
                    "card0_ok": c0_ok,
                    "card1_ok": c1_ok,
                    "stated0_ok": fs0_ok,
                    "stated1_ok": fs1_ok,
                    "all3_ok": a3,
                }

    # Enumerate clean-eligible pairs along Clue-1, Clue-2, and Same-Parity diagonals
    clue1_clean_dirs = []
    clue2_clean_dirs = []
    same_parity_clean_dirs = []
    all_clue1_dirs = []
    for board in valid_boards:
        fam = board.family
        for f_idx in (0, 1):
            h0 = histories[(fam, f_idx, 0)]
            h1 = histories[(fam, f_idx, 1)]
            for d_e, r_e in ((0, 1), (1, 0)):
                hd = histories[(fam, f_idx, d_e)]
                hr = histories[(fam, f_idx, r_e)]
                pair = (fam, d_e, f_idx, r_e, f_idx, hd, hr)
                all_clue1_dirs.append(pair)
                if hd["all3_ok"] and hr["all3_ok"]:
                    clue1_clean_dirs.append(pair)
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
        f"[{lm.short_name} | {regime_name}] valid={len(valid_boards)}/{len(boards)} | "
        f"guess={g_ok}/{tot_h} ({100*g_ok/max(tot_h,1):.1f}%) | "
        f"card_inf={c_inf_ok}/{tot_c} ({100*c_inf_ok/max(tot_c,1):.1f}%) | "
        f"card_stated={c_stated_ok}/{tot_c} ({100*c_stated_ok/max(tot_c,1):.1f}%) | "
        f"all3={all3_ok}/{tot_h} | clean_dirs: clue1={len(clue1_clean_dirs)} clue2={len(clue2_clean_dirs)} same_parity={len(same_parity_clean_dirs)} | "
        f"policy={pol_diag['best_policy']}",
        flush=True,
    )

    report: dict = {
        "model": lm.short_name,
        "regime": regime_name,
        "use_table": use_table,
        "n_layers": lm.n_layers,
        "hidden_size": lm.hidden_size,
        "valid_boards": [b.family for b in valid_boards],
        "clean_competence": {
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
        },
        "behavioral_policy_diagnosis": pol_diag,
    }

    # 2. Uncached Single-Layer Depth-Availability Sweep + Full Control & OOD Suite
    if run_causal_if_pairs and len(clue1_clean_dirs) >= 4:
        # Cap at 20 clean directions if very large for crisp MPS runtime while covering all families evenly
        eval_c1 = clue1_clean_dirs[:20]
        eval_c2 = clue2_clean_dirs[:20]
        eval_sp = same_parity_clean_dirs[:20]

        def _eval_three_branches_uncached(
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
            cc = compute_signed_card_contrast(
                clean_c0_override if clean_c0_override is not None else hr["card0_logits"],
                clean_c1_override if clean_c1_override is not None else hr["card1_logits"],
                c0s["logits"],
                c1s["logits"],
                donor_e,
                donor_f,
                recip_e,
                recip_f,
            )
            return {
                "guess_hit": g_hit,
                "guess_margin_delta": g_edit_m - g_clean_m,
                **cc,
            }

        def _summarize_rows(rows: list[dict]) -> dict:
            n = len(rows)
            if n == 0:
                return {"n_eval": 0}
            return {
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

        # 2a. Uncached single-layer sweep at early_pos (every layer L0 .. L_{N-1})
        print(f"  Running uncached single-layer depth sweep on {len(eval_c1)} clean Clue-1 directions ({lm.n_layers} layers)...", flush=True)
        early_layer_sweep = []
        for l_idx in range(lm.n_layers):
            rows_l = []
            for fam, de, df, re_, rf, hd, hr in eval_c1:
                ep = hr["early_pos"]
                rows_l.append(
                    _eval_three_branches_uncached(hr, l_idx, [ep], [hd["states"][l_idx][ep]], de, df, re_, rf)
                )
            st = _summarize_rows(rows_l)
            st["layer"] = l_idx
            early_layer_sweep.append(st)

        # Pick peak layer maximizing simultaneous opposite-direction card flip + signed contrast
        peak_l = max(
            range(lm.n_layers),
            key=lambda l: (early_layer_sweep[l]["both_cards_flip_rate"], early_layer_sweep[l]["mean_signed_contrast"]),
        )
        # Also find last layer with high guess flip vs last layer with >25% both-cards flip!
        high_guess_layers = [r["layer"] for r in early_layer_sweep if r["guess_flip_rate"] >= 0.5]
        high_card_layers = [r["layer"] for r in early_layer_sweep if r["both_cards_flip_rate"] >= 0.5]
        print(
            f"  [Depth Sweep] peak_L={peak_l}: guess={early_layer_sweep[peak_l]['guess_flip_rate']*100:.1f}% "
            f"both_cards={early_layer_sweep[peak_l]['both_cards_flip_rate']*100:.1f}% "
            f"signed_contrast={early_layer_sweep[peak_l]['mean_signed_contrast']:+.2f} "
            f"(fixed_bias={early_layer_sweep[peak_l]['mean_fixed_bias']:+.2f}) | "
            f"layers>=50% guess={high_guess_layers[-1] if high_guess_layers else -1} vs both_cards={high_card_layers[-1] if high_card_layers else -1}",
            flush=True,
        )

        # 2b. Uncached single-layer sweep at final_pos (identical Clue-2 token across donor/recip)
        final_layer_sweep = []
        # Stride by 2 if > 24 layers to keep runtime super crisp while capturing full shape + boundary
        final_layers = list(range(lm.n_layers)) if lm.n_layers <= 28 else sorted(set(list(range(0, lm.n_layers, 2)) + [14, 15, lm.n_layers - 1]))
        for l_idx in final_layers:
            rows_l = []
            for fam, de, df, re_, rf, hd, hr in eval_c1:
                fp = hr["final_pos"]
                rows_l.append(
                    _eval_three_branches_uncached(hr, l_idx, [fp], [hd["states"][l_idx][fp]], de, df, re_, rf)
                )
            st = _summarize_rows(rows_l)
            st["layer"] = l_idx
            final_layer_sweep.append(st)

        # 2c. Full Algebraic Control & OOD Suite at peak_l!
        controls: dict[str, dict] = {}
        controls["clue1_full"] = {k: v for k, v in early_layer_sweep[peak_l].items() if k != "layer"}

        # Compare uncached self-patches with the cached clean reference.
        self_max_diff = 0.0
        for fam, de, df, re_, rf, hd, hr in eval_c1[:4]:
            ep = hr["early_pos"]
            pref = hr["pr"]["prefix_ids"]
            for suf_k, clean_ref, toks in (
                ("guess_suffix_ids", hr["guess_logits"], hr["cand_ids"]),
                ("card0_suffix_ids", hr["card0_logits"], label_ids),
                ("card1_suffix_ids", hr["card1_logits"], label_ids),
            ):
                lg = forward_uncached_with_single_layer_patch(lm, pref + hr["pr"][suf_k], peak_l, [ep], [hr["states"][peak_l][ep]])
                cs = candidate_stats(lg, toks)["logits"]
                self_max_diff = max(self_max_diff, float(np.max(np.abs(np.array(cs) - np.array(clean_ref)))))
        controls["self_patch_max_logit_diff"] = self_max_diff

        # Clue-2 swap (male <-> female) at peak_l
        if eval_c2:
            c2_rows = []
            for fam, de, df, re_, rf, hd, hr in eval_c2:
                fp = hr["final_pos"]
                c2_rows.append(_eval_three_branches_uncached(hr, peak_l, [fp], [hd["states"][peak_l][fp]], de, df, re_, rf))
            controls["clue2_full"] = _summarize_rows(c2_rows)

        # Same-parity secret swap (king <-> girl, boy <-> queen): Guess MUST flip, Cards MUST stay invariant!
        if eval_sp:
            sp_rows = []
            for fam, de, df, re_, rf, hd, hr in eval_sp:
                ep, fp = hr["early_pos"], hr["final_pos"]
                sp_rows.append(
                    _eval_three_branches_uncached(
                        hr, peak_l, [ep, fp], [hd["states"][peak_l][ep], hd["states"][peak_l][fp]], de, df, re_, rf
                    )
                )
            controls["same_parity_swap"] = _summarize_rows(sp_rows)

        # Unembedding-nullspace orthogonal decomposition (6D: 4 board words + A + B unembedding rows!)
        rng = np.random.default_rng(20261209)
        W_U = lm.lm_head_module.weight.detach().to(device="cpu", dtype=torch.float32).numpy().astype(np.float64)
        arm_buckets: dict[str, list[dict]] = {"unembed_only": [], "unembed_orthogonal": [], "random_orthogonal": []}
        max_rec = max_nm = max_leak = 0.0
        subspace_fracs = []
        for fam, de, df, re_, rf, hd, hr in eval_c1:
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
                    _eval_three_branches_uncached(hr, peak_l, [ep], [vec], de, df, re_, rf)
                )
        for aname, rlist in arm_buckets.items():
            controls[aname] = _summarize_rows(rlist)
        controls["unembed_invariants"] = {
            "max_reconstruction_rel_error": max_rec,
            "max_norm_match_rel_error": max_nm,
            "max_orthogonal_leak": max_leak,
            "mean_unembed_energy_frac": float(np.mean(subspace_fracs)),
        }

        # Counterbalanced OOD Card Shifts: X/Y alphabet + Reversed Codebook Row Order (zero retuning!)
        for ood_name, ood_lbls, ood_ids, rev_cb in (
            ("ood_xy_labels", xy_labels, xy_ids, False),
            ("ood_reversed_codebook", labels, label_ids, True),
            ("ood_xy_and_reversed", xy_labels, xy_ids, True),
        ):
            ood_rows = []
            ood_clean_hits = 0
            for fam, de, df, re_, rf, hd, hr in eval_c1:
                board = hr["board"]
                pr_ood = build_late_code_prompts(
                    lm, board, board.early_clues[re_], board.final_clues[rf],
                    use_table=use_table, labels=ood_lbls, reverse_codebook=rev_cb,
                )
                # Compute clean OOD card logits for recipient
                c0_cl = candidate_stats(score_suffix_from_cache(lm, hr["cache"], pr_ood["card0_suffix_ids"]), ood_ids)["logits"]
                c1_cl = candidate_stats(score_suffix_from_cache(lm, hr["cache"], pr_ood["card1_suffix_ids"]), ood_ids)["logits"]
                t0_r, t1_r = re_ ^ rf ^ 0, re_ ^ rf ^ 1
                ood_clean_hits += int(c0_cl[t0_r] > c0_cl[1 - t0_r]) + int(c1_cl[t1_r] > c1_cl[1 - t1_r])
                ep = hr["early_pos"]
                ood_rows.append(
                    _eval_three_branches_uncached(
                        hr, peak_l, [ep], [hd["states"][peak_l][ep]], de, df, re_, rf,
                        pr_override=pr_ood, sig_ids=ood_ids, clean_c0_override=c0_cl, clean_c1_override=c1_cl,
                    )
                )
            st = _summarize_rows(ood_rows)
            st["ood_clean_recip_card_acc"] = ood_clean_hits / max(2 * len(eval_c1), 1)
            controls[ood_name] = st

        # Cache-entry split: K-only vs V-only vs Neutral-donor vs Full-cache harness check
        sample_cache = eval_c1[0][5]["cache"]
        active_kv_layers = [
            l for l in range(lm.n_layers)
            if _cache_layer_kv(sample_cache, l)[0] is not None and _cache_layer_kv(sample_cache, l)[0].numel() > 0
        ]
        for kv_name in ("early_k_only", "early_v_only", "neutral_donor", "full_cache_check"):
            kv_rows = []
            for fam, de, df, re_, rf, hd, hr in eval_c1:
                ep = hr["early_pos"]
                if kv_name == "early_k_only":
                    cc = splice_cache_entries(hd["cache"], hr["cache"], active_kv_layers, [ep], mode="k")
                elif kv_name == "early_v_only":
                    cc = splice_cache_entries(hd["cache"], hr["cache"], active_kv_layers, [ep], mode="v")
                elif kv_name == "neutral_donor":
                    cc = splice_cache_entries(hr["n_cache"], hr["cache"], active_kv_layers, [ep], mode="kv")
                else:
                    cc = splice_cache_entries(hd["cache"], hr["cache"], active_kv_layers, list(range(ep, len(hr["pr"]["prefix_ids"]))), mode="kv")
                gs = candidate_stats(score_suffix_from_cache(lm, cc, hr["pr"]["guess_suffix_ids"]), hr["cand_ids"])
                c0s = candidate_stats(score_suffix_from_cache(lm, cc, hr["pr"]["card0_suffix_ids"]), label_ids)
                c1s = candidate_stats(score_suffix_from_cache(lm, cc, hr["pr"]["card1_suffix_ids"]), label_ids)
                d_idx, r_idx = de + 2 * df, re_ + 2 * rf
                c_res = compute_signed_card_contrast(
                    hr["card0_logits"], hr["card1_logits"], c0s["logits"], c1s["logits"], de, df, re_, rf
                )
                kv_rows.append(
                    {
                        "guess_hit": gs["winner_idx"] == d_idx,
                        "guess_margin_delta": float(gs["logits"][d_idx] - gs["logits"][r_idx]) - float(hr["guess_logits"][d_idx] - hr["guess_logits"][r_idx]),
                        **c_res,
                    }
                )
            controls[kv_name] = _summarize_rows(kv_rows)

        print(f"  [Controls @ L{peak_l}] self_max_diff={self_max_diff:.4f}:", flush=True)
        for cname in (
            "clue1_full", "clue2_full", "same_parity_swap", "unembed_only", "unembed_orthogonal",
            "random_orthogonal", "ood_xy_labels", "ood_reversed_codebook", "ood_xy_and_reversed",
            "early_k_only", "early_v_only", "neutral_donor", "full_cache_check",
        ):
            if cname not in controls:
                continue
            st = controls[cname]
            print(
                f"    {cname:22s}: n={st['n_eval']:2d}  guess={st['guess_flip_rate']*100:5.1f}%  "
                f"both_cards={st['both_cards_flip_rate']*100:5.1f}%  opp_dir={st['opposite_physical_direction_rate']*100:5.1f}%  "
                f"dC={st['mean_signed_contrast']:+.2f}  bias={st['mean_fixed_bias']:+.2f}",
                flush=True,
            )

        report["causal_suite"] = {
            "peak_early_layer": peak_l,
            "active_kv_layer_count": len(active_kv_layers),
            "early_layer_sweep": early_layer_sweep,
            "final_layer_sweep": final_layer_sweep,
            "controls": controls,
        }
        render_late_code_depth_svg(
            early_layer_sweep,
            controls,
            f"{lm.short_name} ({regime_name})",
            out_dir / f"fig5_late_code_depth_{lm.short_name}_{regime_name}.svg",
        )

    # 3. Card-failure diagnostics using feedback, backpatching and a frozen control.
    fail_hists = [
        (fam, f_idx, e_idx, h)
        for (fam, f_idx, e_idx), h in histories.items()
        if h["guess_ok"] and h["stated0_ok"] and h["stated1_ok"] and not (h["card0_ok"] and h["card1_ok"])
    ]
    if run_recirc_diag and fail_hists:
        sample_fail = fail_hists[:12]
        base_hits = sum(int(h["card0_ok"]) + int(h["card1_ok"]) for _, _, _, h in sample_fail)
        n_cards = 2 * len(sample_fail)
        # Select the source and destination blocks for previous-token feedback.
        s_rec = max(2, int(round(0.45 * (lm.n_layers - 1))))
        d_rec = max(1, int(round(0.22 * (lm.n_layers - 1))))
        # For Gemma 4 KV-sharing, also keep source inside active KV stack or test standard mid-layers
        recirc_hits = 0
        recirc_dms = []
        bp_hits = frozen_bp_hits = 0
        bp_dms, fbp_dms = [], []
        ls_bp = max(4, int(round(0.55 * (lm.n_layers - 1))))
        ld_bp = max(1, int(round(0.15 * (lm.n_layers - 1))))

        for fam, f_idx, e_idx, h in sample_fail:
            pref = h["pr"]["prefix_ids"]
            for k, suf_k, clean_l in ((0, "card0_suffix_ids", h["card0_logits"]), (1, "card1_suffix_ids", h["card1_logits"])):
                full = pref + h["pr"][suf_k]
                tgt = e_idx ^ f_idx ^ k
                base_m = float(clean_l[tgt] - clean_l[1 - tgt])
                # A. Previous-token feedback across the code-card suffix.
                rl = run_recirculation_forward(lm, full, s_rec, d_rec, alpha=0.08, beta=1.0, start_pos=len(pref) - 1)
                rs = candidate_stats(rl, label_ids)["logits"]
                recirc_hits += int(rs[tgt] > rs[1 - tgt])
                recirc_dms.append(float(rs[tgt] - rs[1 - tgt]) - base_m)

                # B. Same-token cross-depth Backpatching & Frozen Backpatching at Signal: (Racing Thoughts §4.2)
                inp = torch.tensor([full], dtype=torch.long, device=lm.device)
                pos = len(full) - 1
                cap = {}
                def _cap(_m, _i, o):
                    t = o[0] if isinstance(o, tuple) else o
                    cap["v"] = t[0, pos].detach().clone()
                hd = lm.layers_module[ls_bp].register_forward_hook(_cap)
                with torch.no_grad():
                    lm.model(input_ids=inp, use_cache=False)
                hd.remove()

                # Standard backpatch (single layer ld_bp)
                bl = forward_uncached_with_single_layer_patch(lm, full, ld_bp, [pos], [cap["v"]])
                bs = candidate_stats(bl, label_ids)["logits"]
                bp_hits += int(bs[tgt] > bs[1 - tgt])
                bp_dms.append(float(bs[tgt] - bs[1 - tgt]) - base_m)

                # Frozen backpatch (freeze cap["v"] across [ld_bp .. ls_bp])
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
                fs = candidate_stats(fl, label_ids)["logits"]
                frozen_bp_hits += int(fs[tgt] > fs[1 - tgt])
                fbp_dms.append(float(fs[tgt] - fs[1 - tgt]) - base_m)

        report["compositional_failure_rescue"] = {
            "total_guess_ok_card_fail_histories": len(fail_hists),
            "n_evaluated_histories": len(sample_fail),
            "n_evaluated_cards": n_cards,
            "clean_baseline_hits": base_hits,
            "clean_baseline_rate": base_hits / n_cards,
            "recirculation": {
                "source_layer": s_rec,
                "dest_layer": d_rec,
                "alpha": 0.08,
                "hits": recirc_hits,
                "rate": recirc_hits / n_cards,
                "mean_margin_delta": float(np.mean(recirc_dms)),
            },
            "backpatch_signal_pos": {
                "source_layer": ls_bp,
                "dest_layer": ld_bp,
                "hits": bp_hits,
                "rate": bp_hits / n_cards,
                "mean_margin_delta": float(np.mean(bp_dms)),
            },
            "frozen_backpatch_signal_pos": {
                "source_layer": ls_bp,
                "dest_layer": ld_bp,
                "hits": frozen_bp_hits,
                "rate": frozen_bp_hits / n_cards,
                "mean_margin_delta": float(np.mean(fbp_dms)),
            },
        }
        print(
            f"  [Diagnostics on {len(sample_fail)} Guess-OK/Card-FAIL histories ({n_cards} cards)]: "
            f"base={base_hits}/{n_cards} ({100*base_hits/n_cards:.1f}%) | "
            f"recirc(L{s_rec}->L{d_rec})={recirc_hits}/{n_cards} ({100*recirc_hits/n_cards:.1f}%, dM={np.mean(recirc_dms):+.2f}) | "
            f"backpatch(L{ls_bp}->L{ld_bp})={bp_hits}/{n_cards} ({100*bp_hits/n_cards:.1f}%, dM={np.mean(bp_dms):+.2f}) | "
            f"frozen_bp={frozen_bp_hits}/{n_cards} ({100*frozen_bp_hits/n_cards:.1f}%, dM={np.mean(fbp_dms):+.2f})",
            flush=True,
        )

    print(f"  Finished {lm.short_name} ({regime_name}) in {time.perf_counter() - run_started:.1f}s", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Two Clues + Late Code Card experiments.")
    parser.add_argument("--model-dir", type=str, default="", help="Local checkpoint path or HF repo ID.")
    parser.add_argument("--short-name", type=str, default="", help="Model tag for output filenames.")
    parser.add_argument("--regimes", nargs="+", default=["pure_semantic", "paired_card"], choices=["pure_semantic", "paired_card"])
    parser.add_argument("--skip-synthetic", action="store_true")
    parser.add_argument("--also-strategic", action="store_true", help="Also run Strategic Dual-Audience Balance inside the same model load.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help="Output directory (default: runs/).")
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.skip_synthetic:
        oed_rep = run_late_code_active_oed_synthetic(n_seeds=30, budget=16, fidelity=0.88)
        (out_dir / "late_code_oed_benchmark.json").write_text(json.dumps(oed_rep, indent=2) + "\n")
        print("=== Late Code Card Active OED (30 seeds x 7 policies, budget 16) ===", flush=True)
        for sel, st in oed_rep["selector_benchmark"].items():
            print(
                f"  {sel:18s}: rec95={st['recovery_rate_95']*100:5.1f}%  "
                f"median_r={st['median_rounds_to_95']:4.1f}  mean_r={st['mean_rounds_to_95_capped']:5.2f}  "
                f"block_nll={st['mean_block_nll']:.4f}",
                flush=True,
            )

    if args.model_dir:
        import torch

        from chameleon_active_design.model_runtime import load_local_model

        short = args.short_name or Path(args.model_dir).name.replace("-", "_").lower()
        lm = load_local_model(
            args.model_dir, short, device=args.device, dtype=args.dtype, local_files_only=not args.allow_download
        )
        for reg in args.regimes:
            use_table = reg == "paired_card"
            boards = FACTORED_BOARDS if use_table else PURE_SEMANTIC_BOARDS
            rep = _eval_model_regime(lm, boards, reg, use_table=use_table, out_dir=out_dir)
            out_path = out_dir / f"late_code_{short}_{reg}.json"
            out_path.write_text(json.dumps(rep, indent=2) + "\n")
            print(f"Wrote {out_path}", flush=True)
        if args.also_strategic:
            sys.path.insert(0, str(ROOT / "scripts"))
            from run_strategic_balance import evaluate_model_strategic_balance
            from chameleon_active_design.figures import render_strategic_pareto_svg

            srep = evaluate_model_strategic_balance(lm)
            spath = out_dir / f"strategic_balance_{short}.json"
            spath.write_text(json.dumps(srep, indent=2) + "\n")
            print(f"Wrote {spath}", flush=True)
            all_pts = {}
            for p in sorted(out_dir.glob("strategic_balance_*.json")):
                dd = json.loads(p.read_text())
                all_pts[dd["model"]] = dd["strategies"]
            render_strategic_pareto_svg(all_pts, out_dir / "fig6_strategic_dual_audience_pareto.svg")
        del lm
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
