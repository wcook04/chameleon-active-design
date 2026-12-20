"""Cross-role mind-swap between the informed dice and Chameleon clue routes.

Tests alignment and transfer of secret-word states between two prompted routes:
  - Informed dice route: a scrambled Code Card maps a dice roll to a grid coordinate,
    which selects the secret word.
  - Chameleon clue route: two clues and a clue-pair key identify the secret word.

All evaluations run identically with `use_cache=False`, saving per-case logits:
  1. Clean competence for both roles across Guess, XOR Card 1/2, and Stated-Secret oracle.
  2. Zero-parameter 4-way cross-role retrieval accuracy, secret-displacement cosine similarity,
     and cross-role Linear CKA at every block L0..L_{N-1} at both prefix-end and Word: (-1).
  3. Causal Cross-Role Mind-Swap in BOTH directions (Informed -> Chameleon and
     Chameleon -> Informed) at two sites:
       - Site A (`last_prefix_pos`): strictly before any Word: or Signal: prompt appears.
       - Site B (`Word:` -> `Word:` / `Signal:` at `pos = -1`): taking a secret displacement
         from one role's private naming prompt and injecting it into the
         other role's private Guess and opposite Late Code Card branches.
  4. Strict controls at peak layers: full, 6D unembedding-only, 6D unembedding-orthogonal,
     equal-norm random orthogonal, and mismatched wrong-board displacement control.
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

from chameleon_active_design.boards import FACTORED_BOARDS, FactoredBoard
from chameleon_active_design.late_code_card import (
    build_informed_dice_prompts,
    build_late_code_prompts,
    compute_signed_card_contrast,
    decompose_against_subspace,
    forward_uncached_logits,
    forward_uncached_with_single_layer_patch,
    forward_uncached_with_states,
    partition_label_bit,
)
from chameleon_active_design.platos_key import linear_cka

OUT_DIR = ROOT / "runs"


def _summarize(rows: list[dict], include_cases: bool = False) -> dict:
    n = len(rows)
    if n == 0:
        return {"n_eval": 0}
    out: dict = {
        "n_eval": n,
        "guess_flip_rate": float(np.mean([r["guess_hit"] for r in rows])),
        "both_cards_flip_rate": float(np.mean([r["both_cards_donor_hit"] for r in rows])),
        "all_three_flip_rate": float(np.mean([r["guess_hit"] and r["both_cards_donor_hit"] for r in rows])),
        "guess_only_rate": float(np.mean([r["guess_hit"] and not r["both_cards_donor_hit"] for r in rows])),
        "opposite_physical_direction_rate": float(np.mean([r["opposite_physical_direction"] for r in rows])),
        "both_cards_positive_delta_rate": float(np.mean([r["both_cards_positive_delta"] for r in rows])),
        "mean_guess_margin_delta": float(np.mean([r["guess_margin_delta"] for r in rows])),
        "mean_signed_contrast": float(np.mean([r["signed_contrast_mean"] for r in rows])),
        "mean_fixed_bias": float(np.mean([r["fixed_letter_bias_est"] for r in rows])),
    }
    if include_cases:
        out["cases"] = rows
    return out


def run_cross_role_experiment(
    model_dir: str,
    short_name: str,
    device: str = "auto",
    dtype: str = "auto",
) -> dict:
    import torch
    from chameleon_active_design.model_runtime import candidate_stats, load_local_model

    t0 = time.perf_counter()
    lm = load_local_model(model_dir, short_name, device=device, dtype=dtype, local_files_only=True)
    print(f"[CrossRole | {short_name}] Loaded on {lm.device} ({lm.dtype}) in {time.perf_counter()-t0:.1f}s", flush=True)
    label_ids = [lm.single_token_id("A"), lm.single_token_id("B")]

    # 1. Clean uncached competence + state capture for BOTH roles across all 14 boards x 4 words = 56 cells
    inf_cells: dict[tuple[str, int], dict] = {}
    cham_cells: dict[tuple[str, int], dict] = {}
    valid_boards: list[FactoredBoard] = []

    inf_stats = {"g": 0, "c": 0, "s": 0, "a3": 0, "tot_h": 0, "tot_c": 0}
    cham_stats = {"g": 0, "c": 0, "s": 0, "a3": 0, "tot_h": 0, "tot_c": 0}

    for b_idx, board in enumerate(FACTORED_BOARDS):
        try:
            cand_ids = [lm.single_token_id(w) for w in board.candidates]
        except ValueError:
            continue
        valid_boards.append(board)

        for secret_idx in range(4):
            e_idx = secret_idx % 2
            f_idx = secret_idx // 2
            word = board.candidates[secret_idx]
            t0_x = partition_label_bit(e_idx, f_idx, 0, "xor")
            t1_x = partition_label_bit(e_idx, f_idx, 1, "xor")

            for role_name, pr, store, st_cnt in (
                (
                    "informed_dice",
                    build_informed_dice_prompts(lm, board, secret_idx, b_idx),
                    inf_cells,
                    inf_stats,
                ),
                (
                    "chameleon_clues",
                    build_late_code_prompts(
                        lm, board, board.early_clues[e_idx], board.final_clues[f_idx], use_table=True
                    ),
                    cham_cells,
                    cham_stats,
                ),
            ):
                pref = pr["prefix_ids"]
                # Capture uncached states at last_prefix_pos
                _, pref_states = forward_uncached_with_states(lm, pref)
                last_pref_vecs = [s[-1].clone() for s in pref_states]

                # Capture uncached Word: logits AND Word: final-token (-1) states
                g_lg, word_states = forward_uncached_with_states(lm, pref + pr["guess_suffix_ids"])
                word_end_vecs = [s[-1].clone() for s in word_states]
                gs = candidate_stats(g_lg, cand_ids)
                g_ok = gs["logits"].index(max(gs["logits"])) == secret_idx and gs["logits"].count(max(gs["logits"])) == 1

                # Card 0, Card 1 (use_cache=False)
                c0s = candidate_stats(forward_uncached_logits(lm, pref + pr["card0_suffix_ids"]), label_ids)
                c1s = candidate_stats(forward_uncached_logits(lm, pref + pr["card1_suffix_ids"]), label_ids)
                c0_ok = c0s["logits"][t0_x] > c0s["logits"][1 - t0_x]
                c1_ok = c1s["logits"][t1_x] > c1s["logits"][1 - t1_x]

                # Stated-secret oracle (use_cache=False)
                fs0_ids = lm.encode(f"\nThe secret word is {word}." + pr["card0_suffix"])
                fs1_ids = lm.encode(f"\nThe secret word is {word}." + pr["card1_suffix"])
                fs0 = candidate_stats(forward_uncached_logits(lm, pref + fs0_ids), label_ids)
                fs1 = candidate_stats(forward_uncached_logits(lm, pref + fs1_ids), label_ids)
                s_ok = int(fs0["logits"][t0_x] > fs0["logits"][1 - t0_x]) + int(fs1["logits"][t1_x] > fs1["logits"][1 - t1_x])

                a3 = g_ok and c0_ok and c1_ok
                st_cnt["g"] += int(g_ok)
                st_cnt["c"] += int(c0_ok) + int(c1_ok)
                st_cnt["s"] += s_ok
                st_cnt["a3"] += int(a3)
                st_cnt["tot_h"] += 1
                st_cnt["tot_c"] += 2

                store[(board.family, secret_idx)] = {
                    "board": board,
                    "cand_ids": cand_ids,
                    "e": e_idx,
                    "f": f_idx,
                    "word": word,
                    "pr": pr,
                    "last_pref_pos": len(pref) - 1,
                    "last_pref_vecs": last_pref_vecs,
                    "word_end_vecs": word_end_vecs,
                    "guess_logits": gs["logits"],
                    "card0_logits": c0s["logits"],
                    "card1_logits": c1s["logits"],
                    "guess_ok": g_ok,
                    "card0_ok": c0_ok,
                    "card1_ok": c1_ok,
                    "all3_ok": a3,
                }

    print(
        f"  [Clean Informed Dice]   guess={inf_stats['g']}/{inf_stats['tot_h']} ({100*inf_stats['g']/inf_stats['tot_h']:.1f}%) | "
        f"xor={inf_stats['c']}/{inf_stats['tot_c']} ({100*inf_stats['c']/inf_stats['tot_c']:.1f}%) | "
        f"stated={inf_stats['s']}/{inf_stats['tot_c']} | all3={inf_stats['a3']}/{inf_stats['tot_h']}",
        flush=True,
    )
    print(
        f"  [Clean Chameleon Clues] guess={cham_stats['g']}/{cham_stats['tot_h']} ({100*cham_stats['g']/cham_stats['tot_h']:.1f}%) | "
        f"xor={cham_stats['c']}/{cham_stats['tot_c']} ({100*cham_stats['c']/cham_stats['tot_c']:.1f}%) | "
        f"stated={cham_stats['s']}/{cham_stats['tot_c']} | all3={cham_stats['a3']}/{cham_stats['tot_h']}",
        flush=True,
    )

    # 2. Zero-parameter Cross-Role Representation Alignment at EVERY layer (L0..L_{N-1})
    alignment_by_layer = []
    for l_idx in range(lm.n_layers):
        row_al: dict = {"layer": l_idx}
        for site_name, vec_key in (("prefix_end", "last_pref_vecs"), ("word_end", "word_end_vecs")):
            X_inf = np.stack([inf_cells[(b.family, s)][vec_key][l_idx].numpy().astype(np.float64) for b in valid_boards for s in range(4)])
            X_cham = np.stack([cham_cells[(b.family, s)][vec_key][l_idx].numpy().astype(np.float64) for b in valid_boards for s in range(4)])
            cka = float(linear_cka(X_inf, X_cham))

            # Board-centered 0-parameter 4-way cross-role retrieval (chance = 25%) + matched displacement cosine
            hits_i2c = hits_c2i = tot_r = 0
            same_cos = []
            diff_cos = []
            for b in valid_boards:
                U = np.stack([inf_cells[(b.family, s)][vec_key][l_idx].numpy().astype(np.float64) for s in range(4)])
                V = np.stack([cham_cells[(b.family, s)][vec_key][l_idx].numpy().astype(np.float64) for s in range(4)])
                Uc = U - U.mean(axis=0, keepdims=True)
                Vc = V - V.mean(axis=0, keepdims=True)
                Un = Uc / np.maximum(np.linalg.norm(Uc, axis=1, keepdims=True), 1e-12)
                Vn = Vc / np.maximum(np.linalg.norm(Vc, axis=1, keepdims=True), 1e-12)
                sim = Un @ Vn.T  # [4, 4]
                for s in range(4):
                    hits_i2c += int(int(np.argmax(sim[s])) == s)
                    hits_c2i += int(int(np.argmax(sim[:, s])) == s)
                    tot_r += 1
                # Matched vs mismatched pairwise displacements on opposite-parity pairs
                for (d_s, r_s) in ((1, 0), (0, 1), (3, 2), (2, 3), (2, 0), (0, 2), (3, 1), (1, 3)):
                    du = U[d_s] - U[r_s]
                    dv = V[d_s] - V[r_s]
                    c_val = float(np.dot(du, dv) / max(np.linalg.norm(du) * np.linalg.norm(dv), 1e-12))
                    same_cos.append(c_val)
                    # Mismatched: orthogonal swap
                    other_d, other_r = (2, 0) if (d_s, r_s) in ((1, 0), (0, 1)) else (1, 0)
                    dv_other = V[other_d] - V[other_r]
                    diff_cos.append(float(np.dot(du, dv_other) / max(np.linalg.norm(du) * np.linalg.norm(dv_other), 1e-12)))

            row_al[site_name] = {
                "linear_cka": cka,
                "zero_param_4way_inf_to_cham": hits_i2c / max(tot_r, 1),
                "zero_param_4way_cham_to_inf": hits_c2i / max(tot_r, 1),
                "mean_matched_disp_cosine": float(np.mean(same_cos)),
                "mean_mismatched_disp_cosine": float(np.mean(diff_cos)),
            }
        alignment_by_layer.append(row_al)

    best_pref = max(alignment_by_layer, key=lambda r: r["prefix_end"]["zero_param_4way_inf_to_cham"])
    best_word = max(alignment_by_layer, key=lambda r: r["word_end"]["zero_param_4way_inf_to_cham"])
    print(
        f"  [0-Param Cross-Role Alignment] prefix_end peak L{best_pref['layer']}: "
        f"4way={best_pref['prefix_end']['zero_param_4way_inf_to_cham']*100:.1f}%/{best_pref['prefix_end']['zero_param_4way_cham_to_inf']*100:.1f}% "
        f"cos={best_pref['prefix_end']['mean_matched_disp_cosine']:+.3f} (CKA={best_pref['prefix_end']['linear_cka']:.3f}) | "
        f"word_end peak L{best_word['layer']}: "
        f"4way={best_word['word_end']['zero_param_4way_inf_to_cham']*100:.1f}%/{best_word['word_end']['zero_param_4way_cham_to_inf']*100:.1f}% "
        f"cos={best_word['word_end']['mean_matched_disp_cosine']:+.3f} (CKA={best_word['word_end']['linear_cka']:.3f})",
        flush=True,
    )

    # 3. Select clean opposite-parity cross-role pairs!
    # For donor_role -> recip_role, require recipient clean on all 3 branches (for both d and r) AND donor Guess clean on both d and r
    def _collect_pairs(donor_store: dict, recip_store: dict) -> list[tuple]:
        strict_both_all3 = []
        donor_guess_recip_all3 = []
        for b in valid_boards:
            for d_s, r_s in ((1, 0), (0, 1), (3, 2), (2, 3), (2, 0), (0, 2), (3, 1), (1, 3)):
                hd_d = donor_store[(b.family, d_s)]
                hd_r = donor_store[(b.family, r_s)]
                hr_d = recip_store[(b.family, d_s)]
                hr_r = recip_store[(b.family, r_s)]
                if hr_d["all3_ok"] and hr_r["all3_ok"] and hd_d["guess_ok"] and hd_r["guess_ok"]:
                    item = (b.family, d_s, r_s, hd_d, hd_r, hr_r)
                    donor_guess_recip_all3.append(item)
                    if hd_d["all3_ok"] and hd_r["all3_ok"]:
                        strict_both_all3.append(item)
        return strict_both_all3 if len(strict_both_all3) >= 12 else donor_guess_recip_all3

    pairs_i2c = _collect_pairs(inf_cells, cham_cells)[:16]
    pairs_c2i = _collect_pairs(cham_cells, inf_cells)[:16]
    print(f"  [Causal Pairs] Inf->Cham: n={len(pairs_i2c)} | Cham->Inf: n={len(pairs_c2i)}", flush=True)

    # Helper to run causal cross-role injection at Site A (prefix_end) or Site B (pos=-1 on Word: & Signal:)
    def _eval_cross_role_delta(
        pairs: list[tuple],
        layer_idx: int,
        site: str,  # "prefix_end" or "word_to_answer"
        mode: str = "full",  # "full", "unembed_only", "unembed_orthogonal", "random_orthogonal", "wrong_board"
        W_U: np.ndarray | None = None,
        rng: np.random.Generator | None = None,
        include_cases: bool = False,
    ) -> dict:
        rows = []
        vec_key = "last_pref_vecs" if site == "prefix_end" else "word_end_vecs"
        for p_i, (fam, d_s, r_s, hd_d, hd_r, hr) in enumerate(pairs):
            de, df = d_s % 2, d_s // 2
            re_, rf = r_s % 2, r_s // 2
            # Donor cross-role displacement computed purely from the OTHER role!
            delta_np = (hd_d[vec_key][layer_idx] - hd_r[vec_key][layer_idx]).numpy().astype(np.float64)
            if mode == "wrong_board":
                # Take displacement from a different board family (norm-matched!)
                other_p = pairs[(p_i + max(1, len(pairs) // 2)) % len(pairs)]
                if other_p[0] == fam:
                    other_p = pairs[(p_i + 1) % len(pairs)]
                raw_o = (other_p[3][vec_key][layer_idx] - other_p[4][vec_key][layer_idx]).numpy().astype(np.float64)
                delta_np = raw_o * (np.linalg.norm(delta_np) / max(np.linalg.norm(raw_o), 1e-12))
            elif mode in ("unembed_only", "unembed_orthogonal", "random_orthogonal"):
                assert W_U is not None and rng is not None
                basis = [W_U[tid] for tid in (*hr["cand_ids"], *label_ids)]
                dec = decompose_against_subspace(np.zeros_like(delta_np), delta_np, basis, rng)
                key_map = {
                    "unembed_only": "subspace_only",
                    "unembed_orthogonal": "subspace_orthogonal",
                    "random_orthogonal": "random_orthogonal",
                }
                delta_np = np.asarray(dec[key_map[mode]], dtype=np.float64)

            delta_t = torch.from_numpy(delta_np).to(dtype=torch.float32)
            pr = hr["pr"]
            pref = pr["prefix_ids"]

            def _run_branch(suffix_ids: list[int], pos_mode: str) -> torch.Tensor:
                full = pref + suffix_ids
                pos = hr["last_pref_pos"] if pos_mode == "prefix_end" else len(full) - 1
                inp = torch.tensor([full], dtype=torch.long, device=lm.device)
                d_dev = delta_t.to(device=lm.device, dtype=lm.dtype)

                def _add_hook(_m, _i, out):
                    if isinstance(out, tuple):
                        h = out[0].clone()
                        h[0, pos, :] = h[0, pos, :] + d_dev
                        return (h, *out[1:])
                    h = out.clone()
                    h[0, pos, :] = h[0, pos, :] + d_dev
                    return h

                hh = lm.layers_module[layer_idx].register_forward_hook(_add_hook)
                try:
                    with torch.no_grad():
                        lg = lm.model(input_ids=inp, use_cache=False).logits[0, -1].detach().cpu().float().clone()
                finally:
                    hh.remove()
                return lg

            gl = _run_branch(pr["guess_suffix_ids"], site)
            c0 = _run_branch(pr["card0_suffix_ids"], site)
            c1 = _run_branch(pr["card1_suffix_ids"], site)
            gs = candidate_stats(gl, hr["cand_ids"])
            c0s = candidate_stats(c0, label_ids)
            c1s = candidate_stats(c1, label_ids)
            g_hit = gs["winner_idx"] == d_s
            g_clean_m = float(hr["guess_logits"][d_s] - hr["guess_logits"][r_s])
            g_edit_m = float(gs["logits"][d_s] - gs["logits"][r_s])
            cc = compute_signed_card_contrast(
                hr["card0_logits"], hr["card1_logits"], c0s["logits"], c1s["logits"], de, df, re_, rf
            )
            rows.append({
                "pair_idx": p_i,
                "family": fam,
                "donor_word": hr["board"].candidates[d_s],
                "recip_word": hr["board"].candidates[r_s],
                "guess_logits": [float(x) for x in gs["logits"]],
                "card0_logits": [float(x) for x in c0s["logits"]],
                "card1_logits": [float(x) for x in c1s["logits"]],
                "guess_hit": g_hit,
                "guess_margin_delta": g_edit_m - g_clean_m,
                **cc,
            })
        return _summarize(rows, include_cases=include_cases)

    # 4. Sweep layers (stride 2 + boundaries + peak alignment layers) for BOTH directions & BOTH sites!
    base_layers = sorted(set(list(range(0, lm.n_layers, 2)) + [best_pref["layer"], best_word["layer"], 11, 13, 14, 15, 17, 19, lm.n_layers - 1]))
    W_U = lm.lm_head_module.weight.detach().to(device="cpu", dtype=torch.float32).numpy().astype(np.float64)

    sweeps: dict[str, dict] = {}
    for dir_name, pairs in (("informed_to_chameleon", pairs_i2c), ("chameleon_to_informed", pairs_c2i)):
        if len(pairs) < 4:
            continue
        sweeps[dir_name] = {}
        for site in ("prefix_end", "word_to_answer"):
            t_s = time.perf_counter()
            layer_rows = []
            for l_idx in base_layers:
                st = _eval_cross_role_delta(pairs, l_idx, site, mode="full")
                st["layer"] = l_idx
                layer_rows.append(st)
            # Peak by Guess flip + signed contrast, AND peak by Both-Cards flip + signed contrast
            peak_guess_l = max(layer_rows, key=lambda r: (r["guess_flip_rate"], r["mean_guess_margin_delta"]))["layer"]
            peak_card_l = max(layer_rows, key=lambda r: (r["both_cards_flip_rate"], r["mean_signed_contrast"]))["layer"]
            print(
                f"  [{dir_name} | {site}] swept {len(base_layers)} layers in {time.perf_counter()-t_s:.1f}s | "
                f"peak_guess=L{peak_guess_l} ({next(r for r in layer_rows if r['layer']==peak_guess_l)['guess_flip_rate']*100:.1f}% G, "
                f"{next(r for r in layer_rows if r['layer']==peak_guess_l)['both_cards_flip_rate']*100:.1f}% C, "
                f"dC={next(r for r in layer_rows if r['layer']==peak_guess_l)['mean_signed_contrast']:+.2f}) | "
                f"peak_card=L{peak_card_l} ({next(r for r in layer_rows if r['layer']==peak_card_l)['guess_flip_rate']*100:.1f}% G, "
                f"{next(r for r in layer_rows if r['layer']==peak_card_l)['both_cards_flip_rate']*100:.1f}% C, "
                f"dC={next(r for r in layer_rows if r['layer']==peak_card_l)['mean_signed_contrast']:+.2f})",
                flush=True,
            )

            # Run full 5-arm controls at peak_card_l (and also at peak_guess_l if different!)
            controls_by_layer = {}
            for ctrl_l in sorted(set([peak_card_l, peak_guess_l])):
                rng = np.random.default_rng(20261210 + ctrl_l)
                arms = {}
                for arm_name in ("full", "unembed_only", "unembed_orthogonal", "random_orthogonal", "wrong_board"):
                    arms[arm_name] = _eval_cross_role_delta(
                        pairs, ctrl_l, site, mode=arm_name, W_U=W_U, rng=rng, include_cases=(arm_name in ("full", "unembed_orthogonal", "random_orthogonal"))
                    )
                controls_by_layer[str(ctrl_l)] = arms
                print(
                    f"    [Controls {dir_name} | {site} @ L{ctrl_l}] "
                    f"full={arms['full']['guess_flip_rate']*100:.1f}%G/{arms['full']['both_cards_flip_rate']*100:.1f}%C(dC={arms['full']['mean_signed_contrast']:+.2f}) | "
                    f"u_only={arms['unembed_only']['guess_flip_rate']*100:.1f}%G/{arms['unembed_only']['both_cards_flip_rate']*100:.1f}%C | "
                    f"u_orth={arms['unembed_orthogonal']['guess_flip_rate']*100:.1f}%G/{arms['unembed_orthogonal']['both_cards_flip_rate']*100:.1f}%C(dC={arms['unembed_orthogonal']['mean_signed_contrast']:+.2f}) | "
                    f"rand={arms['random_orthogonal']['guess_flip_rate']*100:.1f}%G/{arms['random_orthogonal']['both_cards_flip_rate']*100:.1f}%C(dC={arms['random_orthogonal']['mean_signed_contrast']:+.2f}) | "
                    f"wrong_b={arms['wrong_board']['guess_flip_rate']*100:.1f}%G/{arms['wrong_board']['both_cards_flip_rate']*100:.1f}%C",
                    flush=True,
                )

            sweeps[dir_name][site] = {
                "n_eval": len(pairs),
                "peak_guess_layer": peak_guess_l,
                "peak_card_layer": peak_card_l,
                "layer_sweep": layer_rows,
                "controls_by_layer": controls_by_layer,
            }

    del lm
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    return {
        "model": short_name,
        "execution_mode": "use_cache=False",
        "n_layers": len(alignment_by_layer),
        "valid_boards": [b.family for b in valid_boards],
        "clean_competence": {
            "informed_dice": {
                "total_histories": inf_stats["tot_h"],
                "total_cards": inf_stats["tot_c"],
                "guess_hits": inf_stats["g"],
                "guess_rate": inf_stats["g"] / max(inf_stats["tot_h"], 1),
                "card_inferred_hits": inf_stats["c"],
                "card_inferred_rate": inf_stats["c"] / max(inf_stats["tot_c"], 1),
                "card_stated_hits": inf_stats["s"],
                "card_stated_rate": inf_stats["s"] / max(inf_stats["tot_c"], 1),
                "all3_hits": inf_stats["a3"],
                "all3_rate": inf_stats["a3"] / max(inf_stats["tot_h"], 1),
            },
            "chameleon_clues": {
                "total_histories": cham_stats["tot_h"],
                "total_cards": cham_stats["tot_c"],
                "guess_hits": cham_stats["g"],
                "guess_rate": cham_stats["g"] / max(cham_stats["tot_h"], 1),
                "card_inferred_hits": cham_stats["c"],
                "card_inferred_rate": cham_stats["c"] / max(cham_stats["tot_c"], 1),
                "card_stated_hits": cham_stats["s"],
                "card_stated_rate": cham_stats["s"] / max(cham_stats["tot_c"], 1),
                "all3_hits": cham_stats["a3"],
                "all3_rate": cham_stats["a3"] / max(cham_stats["tot_h"], 1),
            },
        },
        "zero_param_alignment_by_layer": alignment_by_layer,
        "cross_role_mindswap": sweeps,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--short-name", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help="Output directory (defaults to runs/).")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rep = run_cross_role_experiment(args.model_dir, args.short_name, device=args.device, dtype=args.dtype)
    out_path = args.out_dir / f"cross_role_mindswap_{args.short_name}.json"
    out_path.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KiB)", flush=True)


if __name__ == "__main__":
    main()
