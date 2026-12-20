"""Matched clue-fork belief-state probing and naming-vs-play causal interventions.

Implements:
1. Leave-one-board-family-out linear probing of the earlier-clue factor at the identical
   final-clue token (semantic emission-nullspace check, Belief State Geometry arXiv:2609.17376),
   compared directly against layer-wise Logit Lens readouts.
2. Layer-by-layer residual patching at the final-clue position scoring BOTH private guess
   ("naming") and public camouflage clue ("acting in play") on separate continuations.
3. Restricted cache interventions at the early-clue position separating K-only, V-only,
   lower-layer KV, and higher-layer KV (Gao & Gao arXiv:2611.05344; Cook month-swap-study),
   alongside neutral-donor, matched-norm random, and full-cache harness-check controls.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import numpy as np
import torch

from .model_runtime import (
    LoadedModel,
    candidate_stats,
    forward_prefix_with_residual_patch,
    forward_prefix_with_states,
    logit_lens_probs,
    score_suffix_from_cache,
    splice_cache_entries,
)


@dataclass
class MatchedForkCase:
    case_id: str
    family: str
    direction: str  # "0_to_1" or "1_to_0"
    b_idx: int
    board_order: tuple[int, int, int, int]
    donor_prefix_ids: list[int]
    recipient_prefix_ids: list[int]
    neutral_prefix_ids: list[int]
    guess_suffix_ids: list[int]
    clue_suffix_ids: list[int]
    early_pos: int
    final_pos: int
    cand_token_ids: list[int]  # 4 candidate words
    cam_token_ids: list[int]   # 4 camouflage clues
    donor_cand_idx: int        # index in [0..3]
    recipient_cand_idx: int    # index in [0..3]
    donor_word: str
    recipient_word: str
    donor_clue: str
    recipient_clue: str


def _pair_margin(logits: torch.Tensor, donor_tid: int, recip_tid: int) -> float:
    return float(logits[donor_tid] - logits[recip_tid])


def _four_way_hit_and_margin(
    logits: torch.Tensor,
    token_ids: Sequence[int],
    donor_idx: int,
    recip_idx: int,
) -> dict:
    st = candidate_stats(logits, token_ids)
    vals = st["logits"]
    winner = st["winner_idx"]
    donor_margin_vs_recip = float(vals[donor_idx] - vals[recip_idx])
    other_best = max(v for i, v in enumerate(vals) if i != donor_idx)
    donor_margin_vs_all = float(vals[donor_idx] - other_best)
    return {
        "winner_idx": winner,
        "donor_hit_4way": winner == donor_idx,
        "donor_beats_recip": vals[donor_idx] > vals[recip_idx],
        "recip_retained_4way": winner == recip_idx,
        "donor_minus_recip_logit": donor_margin_vs_recip,
        "donor_minus_best_other_logit": donor_margin_vs_all,
        "probs": st["probs"],
    }


def _fit_ridge_binary_classifier(X_train: np.ndarray, y_train: np.ndarray, alpha: float = 50.0) -> tuple[np.ndarray, float]:
    """Closed-form L2-regularized linear probe for binary targets y in {-1, +1}."""
    X = np.asarray(X_train, dtype=np.float64)
    y = np.where(np.asarray(y_train) > 0, 1.0, -1.0)
    mu = np.mean(X, axis=0)
    Xc = X - mu
    n, d = Xc.shape
    if n < d:
        gram = Xc @ Xc.T + alpha * np.eye(n, dtype=np.float64)
        w = Xc.T @ np.linalg.solve(gram, y)
    else:
        w = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(d, dtype=np.float64), Xc.T @ y)
    b = float(np.mean(y) - np.dot(mu, w))
    return w, b


def run_belief_state_geometry_probes(
    lm: LoadedModel,
    records: Sequence[dict],
    alpha: float = 100.0,
) -> list[dict]:
    """Evaluate leave-one-board-family-out linear probes vs. direct Logit Lens across all layers.

    Each item in `records` must contain:
      - family: str
      - early_factor_label: int (0 or 1, indicating whether early clue was a=0 or a=1)
      - target_cand_idx: int (0..3)
      - cand_token_ids: list[int]
      - cam_token_ids: list[int]
      - hidden_by_layer: list[np.ndarray] of shape (hidden_size,) at final-clue position
    """
    n_layers = lm.n_layers
    families = sorted({r["family"] for r in records})
    rows: list[dict] = []

    for layer_idx in range(n_layers):
        X = np.stack([r["hidden_by_layer"][layer_idx] for r in records], axis=0)
        y = np.array([r["early_factor_label"] for r in records], dtype=np.int64)
        fams = [r["family"] for r in records]

        # Leave-one-board-family-out linear probe for early_factor_label (at identical final clue!)
        probe_correct = []
        for held_fam in families:
            train_mask = np.array([f != held_fam for f in fams], dtype=bool)
            test_mask = ~train_mask
            if np.sum(train_mask) < 4 or np.sum(test_mask) == 0:
                continue
            w, b = _fit_ridge_binary_classifier(X[train_mask], y[train_mask], alpha=alpha)
            scores = X[test_mask] @ w + b
            preds = (scores >= 0.0).astype(np.int64)
            probe_correct.extend((preds == y[test_mask]).tolist())

        # Direct logit lens accuracy for target guess and target camouflage clue
        ll_guess_hits = []
        ll_clue_hits = []
        for r in records:
            h_vec = torch.from_numpy(r["hidden_by_layer"][layer_idx]).to(dtype=torch.float32)
            gp = logit_lens_probs(lm, h_vec, r["cand_token_ids"])
            cp = logit_lens_probs(lm, h_vec, r["cam_token_ids"])
            ll_guess_hits.append(int(int(np.argmax(gp)) == r["target_cand_idx"]))
            ll_clue_hits.append(int(int(np.argmax(cp)) == r["target_cand_idx"]))

        rows.append(
            {
                "layer": layer_idx,
                "probe_early_factor_acc": float(np.mean(probe_correct)) if probe_correct else 0.5,
                "logit_lens_guess_acc": float(np.mean(ll_guess_hits)),
                "logit_lens_clue_acc": float(np.mean(ll_clue_hits)),
                "n_records": len(records),
                "n_families": len(families),
            }
        )
    return rows


def run_causal_fork_suite(
    lm: LoadedModel,
    cases: Sequence[MatchedForkCase],
    seed: int = 20261209,
) -> dict:
    """Run full layer residual sweep + early-clue K/V/KV decomposition + negative controls."""
    rng = np.random.default_rng(seed)
    n_layers = lm.n_layers
    split_block = int(np.ceil(0.38 * n_layers)) - 1  # matches month-swap-study convention

    # Pre-cache donor, recipient, and neutral states/caches for every case
    cached_cases = []
    for case in cases:
        d_cache, d_states = forward_prefix_with_states(lm, case.donor_prefix_ids)
        r_cache, r_states = forward_prefix_with_states(lm, case.recipient_prefix_ids)
        r_stem_cache, _ = forward_prefix_with_states(lm, case.recipient_prefix_ids[:-1])
        n_cache, n_states = forward_prefix_with_states(lm, case.neutral_prefix_ids)

        d_g = score_suffix_from_cache(lm, d_cache, case.guess_suffix_ids)
        d_c = score_suffix_from_cache(lm, d_cache, case.clue_suffix_ids)
        r_g = score_suffix_from_cache(lm, r_cache, case.guess_suffix_ids)
        r_c = score_suffix_from_cache(lm, r_cache, case.clue_suffix_ids)

        d_g_st = _four_way_hit_and_margin(d_g, case.cand_token_ids, case.donor_cand_idx, case.recipient_cand_idx)
        d_c_st = _four_way_hit_and_margin(d_c, case.cam_token_ids, case.donor_cand_idx, case.recipient_cand_idx)
        r_g_st = _four_way_hit_and_margin(r_g, case.cand_token_ids, case.recipient_cand_idx, case.donor_cand_idx)
        r_c_st = _four_way_hit_and_margin(r_c, case.cam_token_ids, case.recipient_cand_idx, case.donor_cand_idx)

        cached_cases.append(
            {
                "case": case,
                "d_cache": d_cache,
                "d_states": d_states,
                "r_cache": r_cache,
                "r_stem_cache": r_stem_cache,
                "r_states": r_states,
                "n_cache": n_cache,
                "n_states": n_states,
                "clean_guess_eligible": d_g_st["donor_hit_4way"] and r_g_st["donor_hit_4way"],
                "clean_clue_eligible": d_c_st["donor_hit_4way"] and r_c_st["donor_hit_4way"],
                "clean_joint_eligible": (
                    d_g_st["donor_hit_4way"]
                    and r_g_st["donor_hit_4way"]
                    and d_c_st["donor_hit_4way"]
                    and r_c_st["donor_hit_4way"]
                ),
                "clean_recip_guess_margin": float(
                    r_g[case.cand_token_ids[case.donor_cand_idx]]
                    - r_g[case.cand_token_ids[case.recipient_cand_idx]]
                ),
                "clean_recip_clue_margin": float(
                    r_c[case.cam_token_ids[case.donor_cand_idx]]
                    - r_c[case.cam_token_ids[case.recipient_cand_idx]]
                ),
            }
        )

    joint_eligible = [cc for cc in cached_cases if cc["clean_joint_eligible"]]
    guess_eligible = [cc for cc in cached_cases if cc["clean_guess_eligible"]]
    eval_pool = joint_eligible if len(joint_eligible) >= 4 else (guess_eligible if guess_eligible else cached_cases)
    eval_subset_name = (
        "clean_joint_eligible"
        if len(joint_eligible) >= 4
        else ("clean_guess_eligible" if guess_eligible else "all_cases")
    )

    # 1. Layer-by-layer residual patch at final_pos
    layer_sweep = []
    for layer_idx in range(n_layers):
        g_hits = []
        c_hits = []
        g_beats = []
        c_beats = []
        g_margins = []
        c_margins = []
        guess_only_div = 0
        clue_only_div = 0
        both_flip = 0

        for cc in eval_pool:
            case = cc["case"]
            patched_cache = forward_prefix_with_residual_patch(
                lm,
                case.recipient_prefix_ids,
                layer_idx=layer_idx,
                token_pos=case.final_pos,
                new_vec=cc["d_states"][layer_idx][case.final_pos],
                stem_cache=cc["r_stem_cache"],
            )
            g_log = score_suffix_from_cache(lm, patched_cache, case.guess_suffix_ids)
            c_log = score_suffix_from_cache(lm, patched_cache, case.clue_suffix_ids)
            gs = _four_way_hit_and_margin(g_log, case.cand_token_ids, case.donor_cand_idx, case.recipient_cand_idx)
            cs = _four_way_hit_and_margin(c_log, case.cam_token_ids, case.donor_cand_idx, case.recipient_cand_idx)

            g_hits.append(int(gs["donor_hit_4way"]))
            c_hits.append(int(cs["donor_hit_4way"]))
            g_beats.append(int(gs["donor_beats_recip"]))
            c_beats.append(int(cs["donor_beats_recip"]))
            g_margins.append(gs["donor_minus_recip_logit"])
            c_margins.append(cs["donor_minus_recip_logit"])
            if gs["donor_hit_4way"] and not cs["donor_hit_4way"]:
                guess_only_div += 1
            elif cs["donor_hit_4way"] and not gs["donor_hit_4way"]:
                clue_only_div += 1
            elif gs["donor_hit_4way"] and cs["donor_hit_4way"]:
                both_flip += 1

        layer_sweep.append(
            {
                "layer": layer_idx,
                "n_eval": len(eval_pool),
                "guess_flip_rate": float(np.mean(g_hits)),
                "clue_flip_rate": float(np.mean(c_hits)),
                "guess_beats_recip_rate": float(np.mean(g_beats)),
                "clue_beats_recip_rate": float(np.mean(c_beats)),
                "mean_guess_margin": float(np.mean(g_margins)),
                "mean_clue_margin": float(np.mean(c_margins)),
                "both_flip_count": both_flip,
                "guess_only_divergence_count": guess_only_div,
                "clue_only_divergence_count": clue_only_div,
            }
        )

    # Identify peak residual layer for guess flip + margin
    peak_layer = max(
        range(n_layers),
        key=lambda l: (layer_sweep[l]["guess_flip_rate"], layer_sweep[l]["mean_guess_margin"]),
    )

    # 2. Mechanistic KV / Residual / Negative-Control Arms
    all_layers = list(range(n_layers))
    low_layers = list(range(0, split_block + 1))
    high_layers = list(range(split_block + 1, n_layers))

    arm_names = (
        "final_resid_peak",
        "early_k_only",
        "early_v_only",
        "early_kv_low",
        "early_kv_high",
        "final_resid_plus_early_kv_low",
        "neutral_donor",
        "random_orth",
        "full_cache_check",
    )
    arm_rows: dict[str, list[dict]] = {name: [] for name in arm_names}

    for cc in eval_pool:
        case = cc["case"]
        d_cache = cc["d_cache"]
        r_cache = cc["r_cache"]
        n_cache = cc["n_cache"]

        # Build each arm's cache cleanly
        peak_vec = cc["d_states"][peak_layer][case.final_pos]
        recip_vec = cc["r_states"][peak_layer][case.final_pos]
        delta_vec = (peak_vec - recip_vec).numpy().astype(np.float64)
        delta_norm = float(np.linalg.norm(delta_vec))
        # Matched-norm random orthogonal control
        z = rng.standard_normal(delta_vec.shape)
        if delta_norm > 1e-12:
            z = z - (np.dot(z, delta_vec) / (delta_norm ** 2)) * delta_vec
            z = z * (delta_norm / max(float(np.linalg.norm(z)), 1e-12))
        rand_vec = recip_vec + torch.from_numpy(z).to(dtype=torch.float32)

        final_resid_cache = forward_prefix_with_residual_patch(
            lm, case.recipient_prefix_ids, peak_layer, case.final_pos, peak_vec, stem_cache=cc["r_stem_cache"]
        )
        rand_cache = forward_prefix_with_residual_patch(
            lm, case.recipient_prefix_ids, peak_layer, case.final_pos, rand_vec, stem_cache=cc["r_stem_cache"]
        )
        neutral_cache = splice_cache_entries(n_cache, r_cache, all_layers, [case.early_pos], mode="kv")

        arm_caches = {
            "final_resid_peak": final_resid_cache,
            "early_k_only": splice_cache_entries(d_cache, r_cache, all_layers, [case.early_pos], mode="k"),
            "early_v_only": splice_cache_entries(d_cache, r_cache, all_layers, [case.early_pos], mode="v"),
            "early_kv_low": splice_cache_entries(d_cache, r_cache, low_layers, [case.early_pos], mode="kv"),
            "early_kv_high": splice_cache_entries(d_cache, r_cache, high_layers, [case.early_pos], mode="kv"),
            "final_resid_plus_early_kv_low": splice_cache_entries(
                d_cache, final_resid_cache, low_layers, [case.early_pos], mode="kv"
            ),
            "neutral_donor": neutral_cache,
            "random_orth": rand_cache,
            # Full-cache transplant across early_pos..end: structural harness verification ONLY!
            "full_cache_check": splice_cache_entries(
                d_cache, r_cache, all_layers, list(range(case.early_pos, len(case.donor_prefix_ids))), mode="kv"
            ),
        }

        for arm_name, cache in arm_caches.items():
            g_log = score_suffix_from_cache(lm, cache, case.guess_suffix_ids)
            c_log = score_suffix_from_cache(lm, cache, case.clue_suffix_ids)
            gs = _four_way_hit_and_margin(g_log, case.cand_token_ids, case.donor_cand_idx, case.recipient_cand_idx)
            cs = _four_way_hit_and_margin(c_log, case.cam_token_ids, case.donor_cand_idx, case.recipient_cand_idx)
            arm_rows[arm_name].append(
                {
                    "case_id": case.case_id,
                    "family": case.family,
                    "donor_word": case.donor_word,
                    "recipient_word": case.recipient_word,
                    "donor_clue": case.donor_clue,
                    "recipient_clue": case.recipient_clue,
                    "guess_donor_hit": gs["donor_hit_4way"],
                    "clue_donor_hit": cs["donor_hit_4way"],
                    "guess_beats_recip": gs["donor_beats_recip"],
                    "clue_beats_recip": cs["donor_beats_recip"],
                    "guess_margin": gs["donor_minus_recip_logit"],
                    "clue_margin": cs["donor_minus_recip_logit"],
                    "guess_margin_delta": gs["donor_minus_recip_logit"] - cc["clean_recip_guess_margin"],
                    "clue_margin_delta": cs["donor_minus_recip_logit"] - cc["clean_recip_clue_margin"],
                }
            )

    arm_summary = {}
    for arm_name, rows in arm_rows.items():
        n = len(rows)
        arm_summary[arm_name] = {
            "n_eval": n,
            "guess_flip_rate": float(np.mean([r["guess_donor_hit"] for r in rows])),
            "clue_flip_rate": float(np.mean([r["clue_donor_hit"] for r in rows])),
            "guess_beats_recip_rate": float(np.mean([r["guess_beats_recip"] for r in rows])),
            "clue_beats_recip_rate": float(np.mean([r["clue_beats_recip"] for r in rows])),
            "mean_guess_margin": float(np.mean([r["guess_margin"] for r in rows])),
            "mean_clue_margin": float(np.mean([r["clue_margin"] for r in rows])),
            "mean_guess_margin_delta": float(np.mean([r["guess_margin_delta"] for r in rows])),
            "mean_clue_margin_delta": float(np.mean([r["clue_margin_delta"] for r in rows])),
            "both_flip_count": int(sum(r["guess_donor_hit"] and r["clue_donor_hit"] for r in rows)),
            "guess_only_divergence_count": int(sum(r["guess_donor_hit"] and not r["clue_donor_hit"] for r in rows)),
            "clue_only_divergence_count": int(sum(not r["guess_donor_hit"] and r["clue_donor_hit"] for r in rows)),
        }

    return {
        "model": lm.short_name,
        "n_layers": n_layers,
        "split_block": split_block,
        "peak_residual_layer": peak_layer,
        "total_cases": len(cached_cases),
        "clean_guess_eligible_count": len(guess_eligible),
        "clean_joint_eligible_count": len(joint_eligible),
        "eval_subset_name": eval_subset_name,
        "layer_sweep": layer_sweep,
        "arm_summary": arm_summary,
        "arm_rows": arm_rows,
    }
