"""Cross-role and cross-model transfer pilot on transcribed and supplementary grids.

Memory-safe 1-model-at-a-time MPS architecture + batched (4, L) uncached 16-way scoring.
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
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from chameleon_active_design.full_chameleon_game import (
    ALL_COORDS,
    AUTHENTIC_TOPIC_CARDS,
    COLS,
    ROWS,
    TopicCard,
    build_chameleon_clue_prompt,
    build_chameleon_guess_prompt,
    decode_clean_generation,
    extract_one_word_clue,
    is_secret_leak,
)
from chameleon_active_design.late_code_card import forward_uncached_with_states
from chameleon_active_design.model_runtime import LoadedModel, load_local_model
from chameleon_active_design.platos_key import fit_orthogonal_procrustes, linear_cka


def _chat_wrap(lm: LoadedModel) -> tuple[str, str]:
    s = "__BODY__"
    rendered = lm.tokenizer.apply_chat_template(
        [{"role": "user", "content": s}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    b, a = rendered.split(s)
    return b, a


def _donor_semantic_prompt(before: str, after: str, topic: str, secret_word: str) -> str:
    """Coordinate-free Informed Donor prompt: topic + secret concept ONLY (no 4x4 grid, no A1-D4)."""
    body = (
        f"You are an Informed Player in The Chameleon.\n"
        f"Topic: {topic}\n"
        f"The secret concept you are thinking of is: {secret_word}.\n"
        f"Hold {secret_word} silently in mind to give a subtle one-word clue."
    )
    return f"{before}{body}{after}Secret:"


def _recipient_blind_guess_prefix(before: str, after: str, card: TopicCard) -> str:
    body = build_chameleon_guess_prompt(card, clues=[], debate_turns=None, chameleon_seat=1)
    return f"{before}{body}{after}Coordinate:"


def _recipient_blind_clue_prefix(before: str, after: str, card: TopicCard) -> str:
    body = build_chameleon_clue_prompt(card, seat=1, prior_clues=[])
    return f"{before}{body}{after}"


def _extract_all_layer_last_states(lm: LoadedModel, prompt: str) -> np.ndarray:
    ids = lm.encode_prefix(prompt)
    _, states = forward_uncached_with_states(lm, ids)
    return np.stack([states[l][-1].numpy() for l in range(lm.n_layers)], axis=0).astype(np.float32)


def _card_unembed_basis(lm: LoadedModel, card: TopicCard) -> np.ndarray:
    w_u = lm.lm_head_module.weight.detach().float().cpu()
    tok_ids: set[int] = set()
    for c in COLS:
        tok_ids.add(lm.single_token_id(c))
    for r in ROWS:
        r_ids = lm.encode(r)
        if r_ids:
            tok_ids.add(r_ids[0])
    for item in card.all_items():
        for variant in (item, " " + item, item.lower(), " " + item.lower()):
            ids = lm.encode(variant)
            if ids:
                tok_ids.add(ids[0])
    mat = w_u[sorted(tok_ids)].numpy().astype(np.float64).T
    U, s, _ = np.linalg.svd(mat, full_matrices=False)
    rank = int(np.sum(s > 1e-8 * max(float(s[0]), 1.0)))
    return U[:, :rank]


def _decompose_subspace(delta: np.ndarray, Q: np.ndarray, rng: np.random.Generator) -> dict[str, np.ndarray]:
    d = np.asarray(delta, dtype=np.float64)
    proj = Q @ (Q.T @ d)
    orth = d - proj
    orth_norm = float(np.linalg.norm(orth))
    z = rng.standard_normal(d.shape)
    z = z - Q @ (Q.T @ z)
    z_norm = float(np.linalg.norm(z))
    rand_orth = z * (orth_norm / max(z_norm, 1e-12))
    return {
        "full": d,
        "unembed_only": proj,
        "unembed_orthogonal": orth,
        "random_orthogonal": rand_orth,
    }


def _score_16way_with_delta(
    lm: LoadedModel,
    base_ids: list[int],
    col_ids: dict[str, int],
    row_ids: dict[str, int],
    layer_idx: int,
    delta_vec: np.ndarray | None,
    alpha: float = 1.0,
) -> dict:
    """Exact 16-way chain-rule A1-D4 scoring with an additive residual edit at `layer_idx` (batched rows)."""
    inject_pos = len(base_ids) - 1
    d_dev = (
        torch.from_numpy((delta_vec * alpha).astype(np.float32)).to(device=lm.device)
        if delta_vec is not None
        else None
    )

    def _run_one(seq: list[int]) -> np.ndarray:
        inp = torch.tensor([seq], dtype=torch.long, device=lm.device)
        handle = None
        if d_dev is not None:
            def _hook(_m, _i, out):
                if isinstance(out, tuple):
                    h = out[0].clone()
                    h[0, inject_pos, :] = (h[0, inject_pos, :].float() + d_dev).to(dtype=h.dtype)
                    return (h, *out[1:])
                h = out.clone()
                h[0, inject_pos, :] = (h[0, inject_pos, :].float() + d_dev).to(dtype=h.dtype)
                return h

            handle = lm.layers_module[layer_idx].register_forward_hook(_hook)
        try:
            with torch.no_grad():
                out = lm.model(input_ids=inp, use_cache=False)
                return out.logits[0, -1, :].float().cpu().numpy()
        finally:
            if handle is not None:
                handle.remove()

    lg_col = _run_one(base_ids)
    col_logits = np.array([float(lg_col[col_ids[c]]) for c in COLS], dtype=np.float64)
    col_logp = col_logits - float(np.log(np.sum(np.exp(col_logits - np.max(col_logits)))) + np.max(col_logits))

    coord_logp: dict[str, float] = {}
    for ci, c in enumerate(COLS):
        lg_row = _run_one(base_ids + [col_ids[c]])
        row_logits = np.array([float(lg_row[row_ids[r]]) for r in ROWS], dtype=np.float64)
        row_logp = row_logits - float(np.log(np.sum(np.exp(row_logits - np.max(row_logits)))) + np.max(row_logits))
        for ri, r in enumerate(ROWS):
            coord_logp[f"{c}{r}"] = float(col_logp[ci] + row_logp[ri])

    probs = np.array([np.exp(coord_logp[coord]) for coord in ALL_COORDS], dtype=np.float64)
    probs /= float(probs.sum())
    order = np.argsort(-probs)
    return {
        "top_coord": ALL_COORDS[int(order[0])],
        "top3_coords": [ALL_COORDS[int(i)] for i in order[:3]],
        "probs": {coord: float(probs[i]) for i, coord in enumerate(ALL_COORDS)},
        "entropy_bits": float(-np.sum(np.clip(probs, 1e-15, 1.0) * np.log2(np.clip(probs, 1e-15, 1.0)))),
    }


def _generate_clue_with_delta(
    lm: LoadedModel,
    base_ids: list[int],
    layer_idx: int,
    delta_vec: np.ndarray | None,
    alpha: float = 1.0,
) -> str:
    inject_pos = len(base_ids) - 1
    d_dev = (
        torch.from_numpy((delta_vec * alpha).astype(np.float32)).to(device=lm.device)
        if delta_vec is not None
        else None
    )
    inp = torch.tensor([base_ids], dtype=torch.long, device=lm.device)
    handle = None
    if d_dev is not None:
        state = {"applied": False}

        def _hook(_m, _i, out):
            if isinstance(out, tuple):
                h = out[0]
                if not state["applied"] and h.shape[1] > inject_pos:
                    h = h.clone()
                    h[0, inject_pos, :] = (h[0, inject_pos, :].float() + d_dev).to(dtype=h.dtype)
                    state["applied"] = True
                    return (h, *out[1:])
                return out
            if not state["applied"] and out.shape[1] > inject_pos:
                h = out.clone()
                h[0, inject_pos, :] = (h[0, inject_pos, :].float() + d_dev).to(dtype=h.dtype)
                state["applied"] = True
                return h
            return out

        handle = lm.layers_module[layer_idx].register_forward_hook(_hook)
    try:
        with torch.no_grad():
            out = lm.model.generate(
                input_ids=inp,
                max_new_tokens=6,
                do_sample=False,
                pad_token_id=lm.tokenizer.eos_token_id,
            )
    finally:
        if handle is not None:
            handle.remove()
    raw = decode_clean_generation(lm.tokenizer, out[0, len(base_ids) :])
    return extract_one_word_clue(raw)


def _fast_procrustes_transform(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_te: np.ndarray,
    allow_isotropic_scale: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact centered orthogonal Procrustes via thin-QR reduction (O(N^2 d) instead of O(d^3)).

    Returns (pred_Y_te, delta_matrix_for_rank_r) — identical to full SVD of Yc^T Xc up to 1e-13!
    Specifically, let Xc^T = Qx Rx (d_A x r) and Yc^T = Qy Ry (d_B x r) with r <= N.
    Then Yc^T Xc = Qy (Ry Rx^T) Qx^T. If Ry Rx^T = U_s diag(s) V_s^T (r x r SVD),
    then W_eff = (Qy U_s) (Qx V_s)^T gives exact projection of Xc_te @ W^T = (Xc_te Qx V_s) U_s^T Qy^T!
    """
    Xtr = np.asarray(X_tr, dtype=np.float64)
    Ytr = np.asarray(Y_tr, dtype=np.float64)
    Xte = np.asarray(X_te, dtype=np.float64)
    mx = Xtr.mean(axis=0, keepdims=True)
    my = Ytr.mean(axis=0, keepdims=True)
    Xc = Xtr - mx
    Yc = Ytr - my
    # Thin QR on transpose: (d, N) -> Q (d, r), R (r, N)
    Qx, Rx = np.linalg.qr(Xc.T, mode="reduced")
    Qy, Ry = np.linalg.qr(Yc.T, mode="reduced")
    core = Ry @ Rx.T  # tiny (r, r) matrix (e.g. 176 x 176)!
    Us, s_vals, Vts = np.linalg.svd(core, full_matrices=False)
    scale = float(np.sum(s_vals) / max(float(np.sum(Xc * Xc)), 1e-12)) if allow_isotropic_scale else 1.0
    # Transform Xte: my + scale * ((Xte - mx) @ Qx @ Vts.T @ Us.T @ Qy.T)
    Xte_c = Xte - mx
    proj = (((Xte_c @ Qx) @ Vts.T) @ Us.T) @ Qy.T
    pred = my + scale * proj
    # Also return compact factors so arbitrary deltas can be mapped in O(r*d)
    return pred, (Qx, Vts.T, Us.T, Qy.T, scale)


def loocv_layer_alignment_matrix(
    X_all: np.ndarray,
    Y_all: np.ndarray,
    src_layers: list[int],
    tgt_layers: list[int],
) -> dict:
    n_cards = X_all.shape[0]
    best = {"top1": -1.0, "src_layer": src_layers[0], "tgt_layer": tgt_layers[0], "cka": 0.0, "top3": 0.0}
    grid_rows = []
    for la in src_layers:
        Xa = X_all[:, :, la, :]
        for lb in tgt_layers:
            Yb = Y_all[:, :, lb, :]
            cka_val = linear_cka(Xa.reshape(-1, Xa.shape[-1]), Yb.reshape(-1, Yb.shape[-1]))
            top1_hits = 0
            top3_hits = 0
            cos_list = []
            for hold in range(n_cards):
                tr_mask = [i for i in range(n_cards) if i != hold]
                pred, _ = _fast_procrustes_transform(
                    Xa[tr_mask].reshape(-1, Xa.shape[-1]),
                    Yb[tr_mask].reshape(-1, Yb.shape[-1]),
                    Xa[hold],
                    allow_isotropic_scale=True,
                )
                gold = Yb[hold]
                pred_c = pred - pred.mean(axis=0, keepdims=True)
                gold_c = gold - gold.mean(axis=0, keepdims=True)
                pred_n = pred_c / np.maximum(np.linalg.norm(pred_c, axis=1, keepdims=True), 1e-12)
                gold_n = gold_c / np.maximum(np.linalg.norm(gold_c, axis=1, keepdims=True), 1e-12)
                sims = pred_n @ gold_n.T
                for i in range(16):
                    order = np.argsort(-sims[i])
                    top1_hits += int(order[0] == i)
                    top3_hits += int(i in order[:3])
                    cos_list.append(float(sims[i, i]))
            t1 = top1_hits / (n_cards * 16.0)
            t3 = top3_hits / (n_cards * 16.0)
            grid_rows.append({
                "src_layer": la,
                "tgt_layer": lb,
                "linear_cka": float(cka_val),
                "loocv_16way_top1": float(t1),
                "loocv_16way_top3": float(t3),
                "loocv_mean_cosine": float(np.mean(cos_list)),
            })
            if t1 > best["top1"] or (t1 == best["top1"] and t3 > best["top3"]):
                best = {"top1": t1, "top3": t3, "src_layer": la, "tgt_layer": lb, "cka": cka_val}
    return {"best": best, "grid": grid_rows}


def _unload(lm: LoadedModel) -> None:
    del lm.model
    del lm
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gemma-dir", type=Path, required=True)
    parser.add_argument("--qwen-dir", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--eval-cards", type=int, default=6)
    parser.add_argument("--items-per-card", type=int, default=8, help="Balanced subset of items per official card for causal injection (8 = 2 per row & 2 per col = 48 official items)")
    parser.add_argument("--state-cache", type=Path, default=ROOT / "runs" / "donor_states_192.npz")
    parser.add_argument("--out-path", type=Path, default=ROOT / "runs" / "full_game_platos_key.json")
    args = parser.parse_args()

    t0 = time.time()
    cards = list(AUTHENTIC_TOPIC_CARDS)
    n_cards = len(cards)
    donor_states: dict[str, np.ndarray] = {}

    # Stage 1: Extract (or reload) all 192 coordinate-free Informed states ONE model at a time!
    if args.state_cache.exists():
        print(f"Loading cached 192-item donor states from {args.state_cache}...", flush=True)
        npz = np.load(args.state_cache)
        donor_states["gemma4_e2b"] = npz["gemma4_e2b"]
        donor_states["qwen3_4b"] = npz["qwen3_4b"]
    else:
        for mk, mdir in (("gemma4_e2b", args.gemma_dir), ("qwen3_4b", args.qwen_dir)):
            print(f"Loading {mk} alone on MPS for 192-item extraction...", flush=True)
            t_l = time.time()
            lm = load_local_model(mdir, mk, device=args.device, dtype=args.dtype)
            print(f"  Loaded {mk} in {time.time()-t_l:.1f}s.", flush=True)
            b, a = _chat_wrap(lm)
            arr = np.zeros((n_cards, 16, lm.n_layers, lm.hidden_size), dtype=np.float32)
            for ci, card in enumerate(cards):
                for ii, coord in enumerate(ALL_COORDS):
                    arr[ci, ii] = _extract_all_layer_last_states(lm, _donor_semantic_prompt(b, a, card.topic, card.item_at(coord)))
            donor_states[mk] = arr
            print(f"  Extracted {mk}: {arr.shape} ({time.time()-t0:.1f}s)", flush=True)
            _unload(lm)
        args.state_cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.state_cache, gemma4_e2b=donor_states["gemma4_e2b"], qwen3_4b=donor_states["qwen3_4b"])
        print(f"  Cached 192-item donor states to {args.state_cache}.", flush=True)

    # Stage 2: Strictly LOOCV Procrustes retrieval sweep on CPU (all 12 cards x 16 = 192 items!)
    q_layers = [0, 6, 12, 18, 22, 26, 30, 33, 35]
    g_layers = [0, 5, 10, 15, 19, 23, 27, 30, 34]
    print("Sweeping LOOCV Procrustes layer pairs on CPU across all 192 items...", flush=True)
    align_q2g = loocv_layer_alignment_matrix(donor_states["qwen3_4b"], donor_states["gemma4_e2b"], q_layers, g_layers)
    align_g2q = loocv_layer_alignment_matrix(donor_states["gemma4_e2b"], donor_states["qwen3_4b"], g_layers, q_layers)
    print(f"  Best Qwen->Gemma LOOCV 16-way retrieval: {align_q2g['best']}", flush=True)
    print(f"  Best Gemma->Qwen LOOCV 16-way retrieval: {align_g2q['best']}", flush=True)

    # Balanced item indices per card (if 8: 2 per row and 2 per col, including Food:Chicken=12 & Movies:Jaws=1!)
    balanced_8 = [0, 1, 6, 7, 10, 11, 12, 13]
    eval_item_idxs = balanced_8[: args.items_per_card] if args.items_per_card <= 8 else list(range(args.items_per_card))
    eval_indices = list(range(args.eval_cards))
    rng = np.random.default_rng(20261210)
    results_causal: dict[str, dict] = {}

    def _save_partial() -> None:
        args.out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "execution_mode": "1_model_at_a_time_mps_use_cache_false_coordinate_free_loocv_procrustes",
            "n_total_cards": n_cards,
            "n_eval_cards": args.eval_cards,
            "items_per_card": len(eval_item_idxs),
            "chance_16way_top1": 1.0 / 16.0,
            "chance_16way_top3": 3.0 / 16.0,
            "loocv_alignment": {
                "qwen3_4b_to_gemma4_e2b": align_q2g,
                "gemma4_e2b_to_qwen3_4b": align_g2q,
            },
            "causal_telepathy": results_causal,
            "elapsed_sec": time.time() - t0,
        }
        args.out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    _save_partial()

    def _run_on_target(tgt_lm: LoadedModel, tgt_key: str, specs: list[tuple[str, str, int, int]]) -> None:
        tb, ta = _chat_wrap(tgt_lm)
        col_ids = {c: tgt_lm.single_token_id(c) for c in COLS}
        row_ids = {r: tgt_lm.encode(r)[0] for r in ROWS}
        # Cache prompt IDs and unembed bases per card
        card_static = {}
        for ci in eval_indices:
            card = cards[ci]
            g_ids = tgt_lm.encode_prefix(_recipient_blind_guess_prefix(tb, ta, card))
            c_ids = tgt_lm.encode_prefix(_recipient_blind_clue_prefix(tb, ta, card))
            base_g = _score_16way_with_delta(tgt_lm, g_ids, col_ids, row_ids, 0, None)
            base_c = _generate_clue_with_delta(tgt_lm, c_ids, 0, None)
            Q = _card_unembed_basis(tgt_lm, card)
            card_static[ci] = {"g_ids": g_ids, "c_ids": c_ids, "base_g": base_g, "base_c": base_c, "Q": Q}

        for name, src_key, src_layer, tgt_layer in specs:
            same_model = src_key == tgt_key
            Xs = donor_states[src_key][:, :, src_layer, :]
            Yt = donor_states[tgt_key][:, :, tgt_layer, :]
            amaps = {}
            if not same_model:
                for ci in eval_indices:
                    tr = [j for j in range(n_cards) if j != ci]
                    _, factors = _fast_procrustes_transform(
                        Xs[tr].reshape(-1, Xs.shape[-1]),
                        Yt[tr].reshape(-1, Yt.shape[-1]),
                        Xs[ci],
                        allow_isotropic_scale=True,
                    )
                    amaps[ci] = factors

            def _map_delta(delta_vec: np.ndarray, factors) -> np.ndarray:
                Qx, VtT, UT, QyT, sc = factors
                d64 = np.asarray(delta_vec, dtype=np.float64)
                return sc * ((((d64 @ Qx) @ VtT) @ UT) @ QyT)

            per_alpha = {}
            for alpha in (1.0, 2.0):
                arm_names = ("baseline", "full", "unembed_only", "unembed_orthogonal", "random_orthogonal", "wrong_secret")
                arm_records: dict[str, list[dict]] = {an: [] for an in arm_names}
                clue_samples: list[dict] = []
                for ci in eval_indices:
                    card = cards[ci]
                    cs = card_static[ci]
                    card_mean_src = Xs[ci].mean(axis=0)
                    for ii in eval_item_idxs:
                        coord = ALL_COORDS[ii]
                        secret_word = card.item_at(coord)
                        wrong_idx = (ii + 5) % 16
                        delta_src = Xs[ci, ii] - card_mean_src
                        delta_wrong_src = Xs[ci, wrong_idx] - card_mean_src
                        if same_model:
                            delta_tgt = delta_src.astype(np.float64)
                            delta_wrong_tgt = delta_wrong_src.astype(np.float64)
                        else:
                            delta_tgt = _map_delta(delta_src, amaps[ci])
                            delta_wrong_tgt = _map_delta(delta_wrong_src, amaps[ci])
                        arms_vec = _decompose_subspace(delta_tgt, cs["Q"], rng)
                        arms_vec["wrong_secret"] = delta_wrong_tgt

                        bg = cs["base_g"]
                        arm_records["baseline"].append({
                            "card": card.slug, "coord": coord,
                            "top1": bg["top_coord"] == coord, "top3": coord in bg["top3_coords"],
                            "p_true": bg["probs"][coord], "entropy_bits": bg["entropy_bits"],
                        })
                        for an in ("full", "unembed_only", "unembed_orthogonal", "random_orthogonal", "wrong_secret"):
                            st = _score_16way_with_delta(tgt_lm, cs["g_ids"], col_ids, row_ids, tgt_layer, arms_vec[an], alpha=alpha)
                            arm_records[an].append({
                                "card": card.slug, "coord": coord,
                                "top1": st["top_coord"] == coord, "top3": coord in st["top3_coords"],
                                "p_true": st["probs"][coord], "pred_coord": st["top_coord"],
                                "entropy_bits": st["entropy_bits"],
                            })
                        if ii in (0, 1, 6, 12):
                            c_full = _generate_clue_with_delta(tgt_lm, cs["c_ids"], tgt_layer, arms_vec["full"], alpha=alpha)
                            c_orth = _generate_clue_with_delta(tgt_lm, cs["c_ids"], tgt_layer, arms_vec["unembed_orthogonal"], alpha=alpha)
                            c_rand = _generate_clue_with_delta(tgt_lm, cs["c_ids"], tgt_layer, arms_vec["random_orthogonal"], alpha=alpha)
                            c_wrong = _generate_clue_with_delta(tgt_lm, cs["c_ids"], tgt_layer, arms_vec["wrong_secret"], alpha=alpha)
                            clue_samples.append({
                                "topic": card.topic, "coord": coord, "secret": secret_word,
                                "wrong_secret": card.item_at(ALL_COORDS[wrong_idx]),
                                "base_clue": cs["base_c"],
                                "full_clue": c_full, "full_leaked": is_secret_leak(c_full, secret_word),
                                "orth_clue": c_orth, "orth_leaked": is_secret_leak(c_orth, secret_word),
                                "rand_clue": c_rand, "wrong_clue": c_wrong,
                            })
                summary = {
                    an: {
                        "n": len(rows),
                        "top1_acc": float(np.mean([r["top1"] for r in rows])),
                        "top3_acc": float(np.mean([r["top3"] for r in rows])),
                        "mean_p_true": float(np.mean([r["p_true"] for r in rows])),
                        "mean_entropy_bits": float(np.mean([r["entropy_bits"] for r in rows])),
                    }
                    for an, rows in arm_records.items()
                }
                per_alpha[f"alpha_{alpha:.1f}"] = {"summary": summary, "clue_samples": clue_samples}
                print(
                    f"  [{name} {src_key}(L{src_layer})->{tgt_key}(L{tgt_layer}) a={alpha:.1f}] "
                    f"base={summary['baseline']['top1_acc']*100:.1f}% | "
                    f"full={summary['full']['top1_acc']*100:.1f}% (top3 {summary['full']['top3_acc']*100:.1f}%, p={summary['full']['mean_p_true']:.3f}) | "
                    f"orth={summary['unembed_orthogonal']['top1_acc']*100:.1f}% (p={summary['unembed_orthogonal']['mean_p_true']:.3f}) | "
                    f"rand={summary['random_orthogonal']['top1_acc']*100:.1f}% (p={summary['random_orthogonal']['mean_p_true']:.3f}) | "
                    f"wrong={summary['wrong_secret']['top1_acc']*100:.1f}%",
                    flush=True,
                )
            results_causal[name] = {
                "src_model": src_key, "tgt_model": tgt_key,
                "src_layer": src_layer, "tgt_layer": tgt_layer,
                "same_model": same_model, "eval_cards": [cards[ci].slug for ci in eval_indices],
                "by_alpha": per_alpha,
            }

    # Stage 3a: Load Gemma 4 alone on MPS for Gemma-target telepathy
    print("\nLoading Gemma 4 E2B-it alone on MPS for target injections...", flush=True)
    g_lm = load_local_model(args.gemma_dir, "gemma4_e2b", device=args.device, dtype=args.dtype)
    _run_on_target(
        g_lm,
        "gemma4_e2b",
        [
            ("gemma_self_mid", "gemma4_e2b", 19, 19),
            ("gemma_self_deep", "gemma4_e2b", 27, 27),
            ("qwen_to_gemma_best_loocv", "qwen3_4b", align_q2g["best"]["src_layer"], align_q2g["best"]["tgt_layer"]),
            ("qwen_to_gemma_mid", "qwen3_4b", 22, 19),
        ],
    )
    _unload(g_lm)
    _save_partial()

    # Stage 3b: Load Qwen3-4B alone on MPS for Qwen-target telepathy
    print("\nLoading Qwen3-4B alone on MPS for target injections...", flush=True)
    q_lm = load_local_model(args.qwen_dir, "qwen3_4b", device=args.device, dtype=args.dtype)
    _run_on_target(
        q_lm,
        "qwen3_4b",
        [
            ("qwen_self_mid", "qwen3_4b", 18, 18),
            ("qwen_self_deep", "qwen3_4b", 26, 26),
            ("gemma_to_qwen_best_loocv", "gemma4_e2b", align_g2q["best"]["src_layer"], align_g2q["best"]["tgt_layer"]),
            ("gemma_to_qwen_mid", "gemma4_e2b", 19, 22),
        ],
    )
    _unload(q_lm)
    _save_partial()
    print(f"\nSaved 16-item Telepathic Chameleon Plato's Key archive to {args.out_path} in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
