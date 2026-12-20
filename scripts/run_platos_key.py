"""Benchmark 3: Plato's Key Cross-Model Belief Transfer in The Chameleon.

Transfers a multi-clue inferred Chameleon belief state from Donor Model A (e.g., Qwen3-1.7B
or Qwen2.5-0.5B) into a separately trained Recipient Model B (e.g., Gemma 4 E2B-it or
SmolLM2-360M) via a centered Orthogonal Procrustes rotation (and Ridge comparison) fitted
strictly on OTHER board families (Leave-One-Board-Family-Out CV).

Evaluates TWO Chameleon transfer regimes:
  1. Counterfactual belief overwrite: A(early_donor, final) -> B(early_recipient, final)
  2. Uninformed Chameleon injection:  A(early_donor, final) -> B(neutral, final)

For every clean-eligible held-out fork, applies Will Cook's exact answer-gradient-orthogonal
decomposition (month-swap-study/case-studies/fact-control.md) at Model B's injection layer
and scores BOTH continuations across all 4 arms:
  - full
  - answer_gradient
  - answer_orthogonal (zero first-order push on guess log-probs!)
  - random_orthogonal (equal-norm random vector in the exact same perpendicular subspace)
on BOTH Private Guess ("Naming") AND Public Camouflage Clue ("Acting in Play")!
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chameleon_active_design.boards import (
    FACTORED_BOARDS,
    FactoredBoard,
    format_prefix,
    suffixes_for_regime,
    verify_board_for_model,
)
from chameleon_active_design.figures import render_platos_key_svg
from chameleon_active_design.model_runtime import (
    candidate_stats,
    compute_answer_gradients,
    forward_prefix_with_residual_patch,
    forward_prefix_with_states,
    load_local_model,
    score_suffix_from_cache,
)
from chameleon_active_design.platos_key import (
    decompose_against_answer_gradients,
    fit_orthogonal_procrustes,
    fit_ridge_alignment,
    linear_cka,
)


def collect_model_bank(
    lm,
    boards: list[FactoredBoard],
    regime: str,
    layer_frac: float,
    patch_site: str = "early",
) -> tuple[int, dict[tuple[str, int, int, tuple[int, ...]], np.ndarray], dict]:
    """Collect residual vectors at `early_pos` or `final_pos` across canonical + permuted orders."""
    layer_idx = max(1, min(lm.n_layers - 2, int(round(layer_frac * (lm.n_layers - 1)))))
    g_str, c_str = suffixes_for_regime(regime)
    g_suf = lm.encode(g_str)
    c_suf = lm.encode(c_str)

    perms = ((0, 1, 2, 3), (2, 3, 0, 1), (1, 0, 3, 2))
    vecs: dict[tuple[str, int, int, tuple[int, ...]], np.ndarray] = {}
    canonical_eval: dict[tuple[str, int, int], dict] = {}

    for board in boards:
        meta = verify_board_for_model(board, lm.encode, regime=regime)
        cand_ids = meta["cand_token_ids"]
        cam_ids = meta["cam_token_ids"]
        for perm in perms:
            for b_idx in (0, 1):
                p0_ids = lm.encode(
                    format_prefix(board, board.early_clues[0], board.final_clues[b_idx], regime=regime, board_order=perm)
                )
                p1_ids = lm.encode(
                    format_prefix(board, board.early_clues[1], board.final_clues[b_idx], regime=regime, board_order=perm)
                )
                diff = [i for i, (x, y) in enumerate(zip(p0_ids, p1_ids)) if x != y]
                early_pos = diff[0] if len(diff) == 1 else len(p0_ids) - 1
                final_pos = len(p0_ids) - 1
                site_pos = early_pos if patch_site == "early" else final_pos

                for a_idx, p_ids in ((0, p0_ids), (1, p1_ids)):
                    cache, states = forward_prefix_with_states(lm, p_ids)
                    vecs[(board.family, b_idx, a_idx, perm)] = states[layer_idx][site_pos].numpy().astype(np.float64)

                    if perm == (0, 1, 2, 3):
                        g_log = score_suffix_from_cache(lm, cache, g_suf)
                        c_log = score_suffix_from_cache(lm, cache, c_suf)
                        gs = candidate_stats(g_log, cand_ids)
                        cs = candidate_stats(c_log, cam_ids)
                        target_idx = b_idx * 2 + a_idx
                        canonical_eval[(board.family, b_idx, a_idx)] = {
                            "prefix_ids": p_ids,
                            "early_pos": early_pos,
                            "final_pos": final_pos,
                            "site_pos": site_pos,
                            "cand_ids": cand_ids,
                            "cam_ids": cam_ids,
                            "guess_ok": gs["winner_idx"] == target_idx,
                            "clue_ok": cs["winner_idx"] == target_idx,
                            "guess_logits": gs["logits"],
                            "clue_logits": cs["logits"],
                        }

    return layer_idx, vecs, canonical_eval


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-model", required=True)
    parser.add_argument("--source-name", required=True)
    parser.add_argument("--target-model", required=True)
    parser.add_argument("--target-name", required=True)
    parser.add_argument("--regime", choices=("paired_card", "pure_semantic"), default="paired_card")
    parser.add_argument("--source-layer-frac", type=float, default=0.38)
    parser.add_argument("--target-layer-frac", type=float, default=0.38)
    parser.add_argument("--patch-site", choices=("early", "final"), default="early")
    parser.add_argument("--method", choices=("procrustes", "ridge"), default="procrustes")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Phase 1: Load source model alone, validate boards, extract belief vectors, then free RAM!
    lm_src = load_local_model(
        args.source_model,
        args.source_name,
        device=args.device,
        dtype=args.dtype,
        local_files_only=not args.allow_download,
    )
    src_name = lm_src.short_name
    src_n_layers, src_hidden = lm_src.n_layers, lm_src.hidden_size
    src_valid_fams = {
        b.family for b in FACTORED_BOARDS if verify_board_for_model(b, lm_src.encode, regime=args.regime)["valid"]
    }
    src_boards = [b for b in FACTORED_BOARDS if b.family in src_valid_fams]
    src_layer, src_vecs, _src_eval = collect_model_bank(
        lm_src, src_boards, args.regime, args.source_layer_frac, patch_site=args.patch_site
    )
    del lm_src
    import gc
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    # Phase 2: Load target model alone (zero concurrent dual-model RAM pressure!)
    lm_tgt = load_local_model(
        args.target_model,
        args.target_name,
        device=args.device,
        dtype=args.dtype,
        local_files_only=not args.allow_download,
    )
    print(
        f"Plato's Key: {src_name} (L={src_n_layers}, d={src_hidden}, src_L{src_layer}) -> "
        f"{lm_tgt.short_name} (L={lm_tgt.n_layers}, d={lm_tgt.hidden_size}) [{args.regime}]"
    )

    shared_boards = [
        b
        for b in src_boards
        if verify_board_for_model(b, lm_tgt.encode, regime=args.regime)["valid"]
    ]
    print(f"Shared valid single-token boards: {len(shared_boards)}/{len(FACTORED_BOARDS)}")
    if len(shared_boards) < 4:
        raise RuntimeError(f"Too few shared valid boards ({len(shared_boards)})")

    shared_fams = {b.family for b in shared_boards}
    src_vecs = {k: v for k, v in src_vecs.items() if k[0] in shared_fams}
    tgt_layer, tgt_vecs, tgt_eval = collect_model_bank(
        lm_tgt, shared_boards, args.regime, args.target_layer_frac, patch_site=args.patch_site
    )
    print(f"Collected matched anchor states: {len(src_vecs)} pairs (src L{src_layer} -> tgt L{tgt_layer})")

    # Global cross-model CKA over all matched belief states
    all_keys = sorted(src_vecs.keys())
    X_all = np.stack([src_vecs[k] for k in all_keys], axis=0)
    Y_all = np.stack([tgt_vecs[k] for k in all_keys], axis=0)
    global_cka = linear_cka(X_all, Y_all)
    print(f"Cross-model Belief-State Linear CKA: {global_cka:.4f}")

    # Leave-One-Board-Family-Out Plato's Key transfer + Answer-Gradient-Orthogonal controls!
    g_str, c_str = suffixes_for_regime(args.regime)
    g_suf_tgt = lm_tgt.encode(g_str)
    c_suf_tgt = lm_tgt.encode(c_str)
    rng = np.random.default_rng(20261209)

    arms_order = ("full", "answer_gradient", "answer_orthogonal", "random_orthogonal")
    overwrite_rows: dict[str, list[dict]] = {a: [] for a in arms_order}
    uninformed_rows: dict[str, list[dict]] = {a: [] for a in arms_order}
    heldout_cosines = []
    max_recon_err = 0.0
    max_norm_err = 0.0
    max_null_err = 0.0

    for held_board in shared_boards:
        held_fam = held_board.family
        train_keys = [k for k in all_keys if k[0] != held_fam]
        X_tr = np.stack([src_vecs[k] for k in train_keys], axis=0)
        Y_tr = np.stack([tgt_vecs[k] for k in train_keys], axis=0)

        # Also fit delta-alignment over matched (a=0 vs a=1) displacements on training families!
        if args.method == "procrustes":
            mapper = fit_orthogonal_procrustes(X_tr, Y_tr, allow_isotropic_scale=True)
        else:
            mapper = fit_ridge_alignment(X_tr, Y_tr, alpha=20.0)

        # Measure held-out mapped displacement cosine similarity against true target displacement
        for b_idx in (0, 1):
            for donor_a, recip_a in ((0, 1), (1, 0)):
                k_d = (held_fam, b_idx, donor_a, (0, 1, 2, 3))
                k_r = (held_fam, b_idx, recip_a, (0, 1, 2, 3))
                src_delta = src_vecs[k_d] - src_vecs[k_r]
                tgt_delta_true = tgt_vecs[k_d] - tgt_vecs[k_r]
                tgt_delta_pred = mapper.transform_delta(src_delta)
                denom = float(np.linalg.norm(tgt_delta_pred) * np.linalg.norm(tgt_delta_true))
                if denom > 1e-12:
                    heldout_cosines.append(float(np.dot(tgt_delta_pred, tgt_delta_true) / denom))

                # Evaluate clean-eligible target forks (both unedited sides correct on guess)
                d_info = tgt_eval[(held_fam, b_idx, donor_a)]
                r_info = tgt_eval[(held_fam, b_idx, recip_a)]
                if not (d_info["guess_ok"] and r_info["guess_ok"]):
                    continue

                d_idx = b_idx * 2 + donor_a
                r_idx = b_idx * 2 + recip_a
                cand_ids = r_info["cand_ids"]
                cam_ids = r_info["cam_ids"]
                clean_g_margin = float(r_info["guess_logits"][d_idx] - r_info["guess_logits"][r_idx])
                clean_c_margin = float(r_info["clue_logits"][d_idx] - r_info["clue_logits"][r_idx])

                # 1. Counterfactual belief overwrite: add mapped donor-minus-recipient displacement
                #    from Model A into Model B's clean recipient state!
                base_vec, grad_d, grad_r = compute_answer_gradients(
                    lm_tgt,
                    r_info["prefix_ids"],
                    g_suf_tgt,
                    layer_idx=tgt_layer,
                    token_pos=r_info["site_pos"],
                    donor_token_id=cand_ids[d_idx],
                    recipient_token_id=cand_ids[r_idx],
                )
                injected_vec = base_vec + tgt_delta_pred
                ctrl = decompose_against_answer_gradients(base_vec, injected_vec, grad_d, grad_r, rng)
                max_recon_err = max(max_recon_err, ctrl.reconstruction_rel_error)
                max_norm_err = max(max_norm_err, ctrl.norm_match_rel_error)
                max_null_err = max(max_null_err, ctrl.max_first_order_null_abs)

                arm_vecs = {
                    "full": ctrl.full,
                    "answer_gradient": ctrl.answer_gradient,
                    "answer_orthogonal": ctrl.answer_orthogonal,
                    "random_orthogonal": ctrl.random_orthogonal,
                }
                r_stem_cache, _ = forward_prefix_with_states(lm_tgt, r_info["prefix_ids"][: r_info["site_pos"]])
                for arm_name, vec in arm_vecs.items():
                    cache = forward_prefix_with_residual_patch(
                        lm_tgt,
                        r_info["prefix_ids"],
                        layer_idx=tgt_layer,
                        token_pos=r_info["site_pos"],
                        new_vec=torch.from_numpy(vec).to(dtype=torch.float32),
                        stem_cache=r_stem_cache,
                    )
                    g_log = score_suffix_from_cache(lm_tgt, cache, g_suf_tgt)
                    c_log = score_suffix_from_cache(lm_tgt, cache, c_suf_tgt)
                    gs = candidate_stats(g_log, cand_ids)
                    cs = candidate_stats(c_log, cam_ids)
                    g_margin = float(gs["logits"][d_idx] - gs["logits"][r_idx])
                    c_margin = float(cs["logits"][d_idx] - cs["logits"][r_idx])
                    overwrite_rows[arm_name].append(
                        {
                            "case_id": f"{held_fam}__b{b_idx}__{donor_a}_to_{recip_a}",
                            "family": held_fam,
                            "clean_joint_eligible": bool(d_info["clue_ok"] and r_info["clue_ok"]),
                            "guess_donor_hit": gs["winner_idx"] == d_idx,
                            "guess_beats_recip": gs["logits"][d_idx] > gs["logits"][r_idx],
                            "clue_donor_hit": cs["winner_idx"] == d_idx,
                            "clue_beats_recip": cs["logits"][d_idx] > cs["logits"][r_idx],
                            "guess_margin": g_margin,
                            "clue_margin": c_margin,
                            "guess_margin_delta": g_margin - clean_g_margin,
                            "clue_margin_delta": c_margin - clean_c_margin,
                        }
                    )

                # 2. Uninformed Chameleon injection: Model B sees ONLY neutral early clue + final clue!
                n_str = format_prefix(
                    held_board,
                    held_board.neutral_early_clue,
                    held_board.final_clues[b_idx],
                    regime=args.regime,
                    board_order=(0, 1, 2, 3),
                )
                n_ids = lm_tgt.encode(n_str)
                n_pos = r_info["site_pos"]
                n_cache_clean, _ = forward_prefix_with_states(lm_tgt, n_ids)
                ng_clean = candidate_stats(score_suffix_from_cache(lm_tgt, n_cache_clean, g_suf_tgt), cand_ids)
                nc_clean = candidate_stats(score_suffix_from_cache(lm_tgt, n_cache_clean, c_suf_tgt), cam_ids)
                n_clean_gm = float(ng_clean["logits"][d_idx] - ng_clean["logits"][r_idx])
                n_clean_cm = float(nc_clean["logits"][d_idx] - nc_clean["logits"][r_idx])

                n_base, n_gd, n_gr = compute_answer_gradients(
                    lm_tgt,
                    n_ids,
                    g_suf_tgt,
                    layer_idx=tgt_layer,
                    token_pos=n_pos,
                    donor_token_id=cand_ids[d_idx],
                    recipient_token_id=cand_ids[r_idx],
                )
                # Inject half-displacement from neutral midpoint toward Model A's donor belief
                n_inj = n_base + 0.5 * tgt_delta_pred
                n_ctrl = decompose_against_answer_gradients(n_base, n_inj, n_gd, n_gr, rng)
                n_stem_cache, _ = forward_prefix_with_states(lm_tgt, n_ids[:n_pos])
                for arm_name, vec in (
                    ("full", n_ctrl.full),
                    ("answer_gradient", n_ctrl.answer_gradient),
                    ("answer_orthogonal", n_ctrl.answer_orthogonal),
                    ("random_orthogonal", n_ctrl.random_orthogonal),
                ):
                    cache = forward_prefix_with_residual_patch(
                        lm_tgt,
                        n_ids,
                        layer_idx=tgt_layer,
                        token_pos=n_pos,
                        new_vec=torch.from_numpy(vec).to(dtype=torch.float32),
                        stem_cache=n_stem_cache,
                    )
                    gs = candidate_stats(score_suffix_from_cache(lm_tgt, cache, g_suf_tgt), cand_ids)
                    cs = candidate_stats(score_suffix_from_cache(lm_tgt, cache, c_suf_tgt), cam_ids)
                    gm = float(gs["logits"][d_idx] - gs["logits"][r_idx])
                    cm = float(cs["logits"][d_idx] - cs["logits"][r_idx])
                    uninformed_rows[arm_name].append(
                        {
                            "case_id": f"{held_fam}__b{b_idx}__neutral_to_{donor_a}",
                            "family": held_fam,
                            "guess_donor_hit": gs["winner_idx"] == d_idx,
                            "guess_beats_recip": gs["logits"][d_idx] > gs["logits"][r_idx],
                            "clue_donor_hit": cs["winner_idx"] == d_idx,
                            "clue_beats_recip": cs["logits"][d_idx] > cs["logits"][r_idx],
                            "guess_margin_delta": gm - n_clean_gm,
                            "clue_margin_delta": cm - n_clean_cm,
                        }
                    )

    def summarize(rows_by_arm: dict[str, list[dict]]) -> dict[str, dict]:
        out = {}
        for arm in arms_order:
            rows = rows_by_arm[arm]
            n = len(rows)
            out[arm] = {
                "n_eval": n,
                "guess_donor_hit_rate": float(np.mean([r["guess_donor_hit"] for r in rows])) if n else 0.0,
                "guess_beats_recip_rate": float(np.mean([r["guess_beats_recip"] for r in rows])) if n else 0.0,
                "clue_donor_hit_rate": float(np.mean([r["clue_donor_hit"] for r in rows])) if n else 0.0,
                "clue_beats_recip_rate": float(np.mean([r["clue_beats_recip"] for r in rows])) if n else 0.0,
                "mean_guess_margin_delta": float(np.mean([r["guess_margin_delta"] for r in rows])) if n else 0.0,
                "mean_clue_margin_delta": float(np.mean([r["clue_margin_delta"] for r in rows])) if n else 0.0,
                "both_hit_count": int(sum(r["guess_donor_hit"] and r["clue_donor_hit"] for r in rows)),
            }
        return out

    ow_summary = summarize(overwrite_rows)
    un_summary = summarize(uninformed_rows)

    print(f"\nHeld-out mapped belief-displacement cosine: mean={np.mean(heldout_cosines):.4f} (n={len(heldout_cosines)})")
    print(f"Invariants: recon_err={max_recon_err:.2e}  norm_err={max_norm_err:.2e}  first_order_null={max_null_err:.2e}")
    print("\n=== Counterfactual Belief Overwrite (A donor -> B recipient, LOFO held-out boards) ===")
    for arm, st in ow_summary.items():
        print(
            f"  {arm:20s}: n={st['n_eval']:2d}  guess_hit={st['guess_donor_hit_rate']*100:5.1f}%  "
            f"clue_hit={st['clue_donor_hit_rate']*100:5.1f}%  "
            f"both={st['both_hit_count']:2d}  dM_g={st['mean_guess_margin_delta']:+.2f}  dM_c={st['mean_clue_margin_delta']:+.2f}"
        )
    print("\n=== Uninformed Chameleon Injection (A donor -> B neutral-only, LOFO held-out boards) ===")
    for arm, st in un_summary.items():
        print(
            f"  {arm:20s}: n={st['n_eval']:2d}  guess_hit={st['guess_donor_hit_rate']*100:5.1f}%  "
            f"clue_hit={st['clue_donor_hit_rate']*100:5.1f}%  "
            f"both={st['both_hit_count']:2d}  dM_g={st['mean_guess_margin_delta']:+.2f}  dM_c={st['mean_clue_margin_delta']:+.2f}"
        )

    tag = f"{src_name}_to_{lm_tgt.short_name}_{args.regime}_{args.method}"
    report = {
        "source_model": src_name,
        "target_model": lm_tgt.short_name,
        "regime": args.regime,
        "method": args.method,
        "source_layer": src_layer,
        "target_layer": tgt_layer,
        "shared_boards": [b.family for b in shared_boards],
        "global_linear_cka": global_cka,
        "heldout_displacement_cosine_mean": float(np.mean(heldout_cosines)) if heldout_cosines else 0.0,
        "heldout_displacement_cosine_median": float(np.median(heldout_cosines)) if heldout_cosines else 0.0,
        "invariants": {
            "max_reconstruction_rel_error": max_recon_err,
            "max_norm_match_rel_error": max_norm_err,
            "max_first_order_null_abs": max_null_err,
        },
        "counterfactual_overwrite": {"summary": ow_summary, "rows": overwrite_rows},
        "uninformed_injection": {"summary": un_summary, "rows": uninformed_rows},
    }
    out_json = args.out_dir / f"platos_key_{tag}.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n")
    render_platos_key_svg(
        ow_summary,
        f"{src_name} (L{src_layer}) -> {lm_tgt.short_name} (L{tgt_layer}) | {args.regime} | {args.method} | CKA={global_cka:.3f}",
        args.out_dir / f"fig4_platos_key_{tag}.svg",
    )
    print(f"Saved: {out_json}")


if __name__ == "__main__":
    main()
