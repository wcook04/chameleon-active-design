"""Early Active-KV Clue-Slot Plato's Key on Authentic 16-Item The Chameleon Topic Cards.

Addresses the exact mechanistic boundary uncovered by late final-token injection:
even with 99.0% (190/192) strictly LOOCV cross-model Procrustes retrieval at late layers,
injecting at the final prompt token (inside Gemma 4's L15-L34 shared-KV stack) produced
near-zero causal shifts (12.5% -> 16.7%) and zero clue changes.

Here we inject strictly at an EARLY ACTIVE-KV LAYER (L5/L9 in Gemma 4, strictly before the
L15 shared-KV boundary; L6/L12 in Qwen3-4B) at an UPSTREAM CLUE SLOT POSITION ("Clue 1: <slot>")
preceding the task instructions so every subsequent attention layer reads our injected vector
through its K/V cache to search the 16-item grid (A1-D4, 6.25% chance) and generate a clue.

Two complementary modes with strict Leave-One-Topic-Card-Out Procrustes (trained on the other
11 Topic Cards = 176 items, never seeing the test Topic Card) and exact controls:
  - Mode A (Blind Slot Telepathy): recipient sees neutral "Clue 1: mystery" (0 signal); donor
    sees coordinate-free "Topic: <T>\nConcept: <item>" (NO 4x4 grid, NO A1-D4 coordinates).
  - Mode B (1-Token Counterfactual Clue Overwrite): recipient sees a verified 1-token clue for
    item X on an official Topic Card (e.g. "shark" -> B1: Jaws), and we inject the LOOCV-mapped
    displacement (donor_clue - recip_clue) at the exact single-token clue slot, measuring:
      (1) 16-way target flip (6.25% chance) across full, unembed_only, unembed_orthogonal,
          random_orthogonal (exact matched norm), and wrong_secret;
      (2) Live Seat-2 camouflage clue generation (does the Chameleon switch its spoken clue?).

Strictly 1-model-at-a-time MPS architecture + atomic checkpointing + --resume support.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time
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
    decode_clean_generation,
    extract_one_word_clue,
    is_secret_leak,
)
from chameleon_active_design.late_code_card import forward_uncached_with_states
from chameleon_active_design.model_runtime import LoadedModel, load_local_model
from chameleon_active_design.platos_key import linear_cka


# Curated 1-word clues per official Topic Card (4 distinct items across all 4 rows & 4 cols).
# Verified single-token in BOTH Gemma 4 and Qwen3-4B tokenizers (with leading space).
OFFICIAL_CARD_CLUE_ANCHORS: dict[str, tuple[tuple[str, str], ...]] = {
    "food": (
        ("A1", "crust"),       # Pizza
        ("B3", "dairy"),       # Cheese
        ("C1", "salmon"),      # Fish
        ("D4", "steak"),       # Beef
    ),
    "movies": (
        ("A1", "dinosaur"),    # Jurassic Park
        ("B1", "shark"),       # Jaws
        ("D2", "iceberg"),     # Titanic
        ("A4", "swamp"),       # Shrek
    ),
    "countries_01": (
        ("A2", "paris"),       # France
        ("B2", "dollar"),      # USA
        ("C1", "sushi"),       # Japan
        ("D4", "pyramid"),     # Egypt
    ),
    "fairy_tales": (
        ("A1", "pumpkin"),     # Cinderella
        ("B2", "tower"),       # Rapunzel
        ("C3", "wooden"),      # Pinocchio
        ("C4", "cookie"),      # Gingerbread Man
    ),
    "musicals": (
        ("B1", "kitten"),      # Cats
        ("A2", "mask"),        # Phantom of the Opera
        ("D2", "founding"),    # Hamilton
        ("A4", "safari"),      # Lion King
    ),
    "countries_02": (
        ("A1", "rugby"),       # New Zealand
        ("B4", "lucky"),       # Ireland (verbatim from physical box example!)
        ("D2", "gods"),        # Greece
        ("D4", "pope"),        # Vatican City
    ),
}

NEUTRAL_SLOT_WORD = "mystery"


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


def _donor_concept_prompt(before: str, after: str, topic: str, item: str) -> str:
    """Coordinate-free concept prompt ending RIGHT on the secret concept (no 4x4 grid, no A1-D4)."""
    return f"{before}Topic: {topic}\nSecret item: {item}"


def _slot_guess_prompt_and_pos(
    lm: LoadedModel,
    before: str,
    after: str,
    card: TopicCard,
    clue_word: str,
) -> tuple[list[int], int]:
    """Build Chameleon 16-way guess prompt with `clue_word` at an exact verified single-token slot."""
    prefix_before_slot = (
        f"{before}You are the Chameleon in a 4-player game of The Chameleon.\n"
        f"{card.format_grid()}\n\n"
        f"Player 1 gave Clue 1:"
    )
    suffix_after_slot = (
        f"\nWhich ONE of the 16 items on the Topic Card matches Clue 1? "
        f"Reply in the exact format: Coordinate: <coord>{after}Coordinate:"
    )
    pre_ids = lm.encode_prefix(prefix_before_slot)
    slot_ids = lm.encode(" " + clue_word)
    if len(slot_ids) != 1:
        raise ValueError(f"{lm.short_name}: expected single token for {' ' + clue_word!r}, got {slot_ids}")
    full_ids = lm.encode_prefix(prefix_before_slot + " " + clue_word + suffix_after_slot)
    slot_pos = len(pre_ids)
    if full_ids[slot_pos] != slot_ids[0]:
        raise RuntimeError(
            f"{lm.short_name}: slot token boundary drift for {clue_word!r}: "
            f"expected {slot_ids[0]} at pos {slot_pos}, got {full_ids[slot_pos]}"
        )
    return full_ids, slot_pos


def _slot_clue_gen_prompt_and_pos(
    lm: LoadedModel,
    before: str,
    after: str,
    card: TopicCard,
    clue_word: str,
) -> tuple[list[int], int]:
    """Build Seat-2 Chameleon clue-generation prompt with `clue_word` at an exact single-token slot."""
    prefix_before_slot = (
        f"{before}You are Player 2 (THE CHAMELEON) in The Chameleon.\n"
        f"{card.format_grid()}\n\n"
        f"Player 1 gave Clue 1:"
    )
    suffix_after_slot = (
        f"\nDeduce which item on the grid Player 1 is hinting at, and give ONE outside association word "
        f"(NOT an item name on the grid and NOT '{clue_word}') to blend in. Reply with ONLY one word.{after}"
    )
    pre_ids = lm.encode_prefix(prefix_before_slot)
    slot_ids = lm.encode(" " + clue_word)
    if len(slot_ids) != 1:
        raise ValueError(f"{lm.short_name}: expected single token for {' ' + clue_word!r}, got {slot_ids}")
    full_ids = lm.encode_prefix(prefix_before_slot + " " + clue_word + suffix_after_slot)
    slot_pos = len(pre_ids)
    if full_ids[slot_pos] != slot_ids[0]:
        raise RuntimeError(f"{lm.short_name}: clue-gen slot boundary drift for {clue_word!r}")
    return full_ids, slot_pos


def _extract_state_at_pos(lm: LoadedModel, seq_ids: list[int], pos: int) -> np.ndarray:
    _, states = forward_uncached_with_states(lm, seq_ids)
    return np.stack([states[l][pos].numpy() for l in range(lm.n_layers)], axis=0).astype(np.float32)


def _fast_procrustes(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_te: np.ndarray,
    allow_isotropic_scale: bool = True,
) -> tuple[np.ndarray, tuple]:
    """Exact rank-r thin-QR centered orthogonal Procrustes (eliminates null-space noise)."""
    Xtr = np.asarray(X_tr, dtype=np.float64)
    Ytr = np.asarray(Y_tr, dtype=np.float64)
    Xte = np.asarray(X_te, dtype=np.float64)
    mx = Xtr.mean(axis=0, keepdims=True)
    my = Ytr.mean(axis=0, keepdims=True)
    Xc = Xtr - mx
    Yc = Ytr - my
    Qx, Rx = np.linalg.qr(Xc.T, mode="reduced")
    Qy, Ry = np.linalg.qr(Yc.T, mode="reduced")
    Us, s_vals, Vts = np.linalg.svd(Ry @ Rx.T, full_matrices=False)
    scale = float(np.sum(s_vals) / max(float(np.sum(Xc * Xc)), 1e-12)) if allow_isotropic_scale else 1.0
    pred = my + scale * ((((Xte - mx) @ Qx) @ Vts.T) @ Us.T) @ Qy.T
    return pred, (Qx, Vts.T, Us.T, Qy.T, scale)


def _map_delta(delta_vec: np.ndarray, factors: tuple) -> np.ndarray:
    Qx, VtT, UT, QyT, sc = factors
    d64 = np.asarray(delta_vec, dtype=np.float64)
    return sc * ((((d64 @ Qx) @ VtT) @ UT) @ QyT)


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


def _decompose(delta: np.ndarray, Q: np.ndarray, rng: np.random.Generator) -> dict[str, np.ndarray]:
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


def _score_16way_at_slot(
    lm: LoadedModel,
    base_ids: list[int],
    slot_pos: int,
    col_ids: dict[str, int],
    row_ids: dict[str, int],
    layer_idx: int,
    delta_vec: np.ndarray | None,
    alpha: float = 1.0,
) -> dict:
    """Exact 16-way chain-rule scoring (use_cache=False) with additive edit at upstream `slot_pos`."""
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
                    h[0, slot_pos, :] = (h[0, slot_pos, :].float() + d_dev).to(dtype=h.dtype)
                    return (h, *out[1:])
                h = out.clone()
                h[0, slot_pos, :] = (h[0, slot_pos, :].float() + d_dev).to(dtype=h.dtype)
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


def _gen_clue_at_slot(
    lm: LoadedModel,
    base_ids: list[int],
    slot_pos: int,
    layer_idx: int,
    delta_vec: np.ndarray | None,
    alpha: float = 1.0,
) -> str:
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
                if not state["applied"] and h.shape[1] > slot_pos:
                    h = h.clone()
                    h[0, slot_pos, :] = (h[0, slot_pos, :].float() + d_dev).to(dtype=h.dtype)
                    state["applied"] = True
                    return (h, *out[1:])
                return out
            if not state["applied"] and out.shape[1] > slot_pos:
                h = out.clone()
                h[0, slot_pos, :] = (h[0, slot_pos, :].float() + d_dev).to(dtype=h.dtype)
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
    return extract_one_word_clue(decode_clean_generation(lm.tokenizer, out[0, len(base_ids) :]))


def _loocv_early_sweep(X_all: np.ndarray, Y_all: np.ndarray, src_layers: list[int], tgt_layers: list[int]) -> dict:
    n_cards = X_all.shape[0]
    best = {"top1": -1.0, "top3": 0.0, "src_layer": src_layers[0], "tgt_layer": tgt_layers[0], "cka": 0.0}
    rows = []
    for la in src_layers:
        Xa = X_all[:, :, la, :]
        for lb in tgt_layers:
            Yb = Y_all[:, :, lb, :]
            cka = linear_cka(Xa.reshape(-1, Xa.shape[-1]), Yb.reshape(-1, Yb.shape[-1]))
            t1, t3, cos_vals = 0, 0, []
            for hold in range(n_cards):
                tr = [i for i in range(n_cards) if i != hold]
                pred, _ = _fast_procrustes(
                    Xa[tr].reshape(-1, Xa.shape[-1]),
                    Yb[tr].reshape(-1, Yb.shape[-1]),
                    Xa[hold],
                )
                gold = Yb[hold]
                pc = pred - pred.mean(axis=0, keepdims=True)
                gc_ = gold - gold.mean(axis=0, keepdims=True)
                pn = pc / np.maximum(np.linalg.norm(pc, axis=1, keepdims=True), 1e-12)
                gn = gc_ / np.maximum(np.linalg.norm(gc_, axis=1, keepdims=True), 1e-12)
                sims = pn @ gn.T
                for i in range(16):
                    order = np.argsort(-sims[i])
                    t1 += int(order[0] == i)
                    t3 += int(i in order[:3])
                    cos_vals.append(float(sims[i, i]))
            r1 = t1 / (n_cards * 16.0)
            r3 = t3 / (n_cards * 16.0)
            rows.append({
                "src_layer": la, "tgt_layer": lb, "linear_cka": float(cka),
                "loocv_16way_top1": float(r1), "loocv_16way_top3": float(r3),
                "loocv_mean_cosine": float(np.mean(cos_vals)),
            })
            if r1 > best["top1"] or (r1 == best["top1"] and r3 > best["top3"]):
                best = {"top1": r1, "top3": r3, "src_layer": la, "tgt_layer": lb, "cka": cka}
    return {"best": best, "grid": rows}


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
    parser.add_argument("--state-cache", type=Path, default=ROOT / "runs" / "overnight_full_game" / "early_concept_states_192.npz")
    parser.add_argument("--out-path", type=Path, default=ROOT / "runs" / "overnight_full_game" / "early_slot_platos_key.json")
    parser.add_argument("--card-pause-sec", type=float, default=0.0, help="Optional GPU breather pause (seconds) between cards")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    cards = list(AUTHENTIC_TOPIC_CARDS)
    n_cards = len(cards)
    official_cards = cards[:6]

    # Stage 1: Extract (or reload) coordinate-free concept-end states (12 x 16) + anchor clue-slot states (6 x 4)
    concept_states: dict[str, np.ndarray] = {}
    anchor_slot_states: dict[str, np.ndarray] = {}
    if args.state_cache.exists():
        print(f"Loading cached early concept & anchor states from {args.state_cache}...", flush=True)
        npz = np.load(args.state_cache)
        for mk in ("gemma4_e2b", "qwen3_4b"):
            concept_states[mk] = npz[f"{mk}_concepts"]
            anchor_slot_states[mk] = npz[f"{mk}_anchors"]
    else:
        for mk, mdir in (("gemma4_e2b", args.gemma_dir), ("qwen3_4b", args.qwen_dir)):
            print(f"Loading {mk} alone on MPS for early-layer concept & clue-slot extraction...", flush=True)
            tl = time.time()
            lm = load_local_model(mdir, mk, device=args.device, dtype=args.dtype)
            print(f"  Loaded {mk} in {time.time()-tl:.1f}s.", flush=True)
            b, a = _chat_wrap(lm)
            c_arr = np.zeros((n_cards, 16, lm.n_layers, lm.hidden_size), dtype=np.float32)
            for ci, card in enumerate(cards):
                for ii, coord in enumerate(ALL_COORDS):
                    ids = lm.encode_prefix(_donor_concept_prompt(b, a, card.topic, card.item_at(coord)))
                    c_arr[ci, ii] = _extract_state_at_pos(lm, ids, len(ids) - 1)
            a_arr = np.zeros((len(official_cards), 4, lm.n_layers, lm.hidden_size), dtype=np.float32)
            for ci, card in enumerate(official_cards):
                for ai, (_, clue_w) in enumerate(OFFICIAL_CARD_CLUE_ANCHORS[card.slug]):
                    ids, spos = _slot_guess_prompt_and_pos(lm, b, a, card, clue_w)
                    a_arr[ci, ai] = _extract_state_at_pos(lm, ids, spos)
            concept_states[mk] = c_arr
            anchor_slot_states[mk] = a_arr
            print(f"  Extracted {mk}: concepts={c_arr.shape}, anchors={a_arr.shape} ({time.time()-t0:.1f}s)", flush=True)
            _unload(lm)
        args.state_cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            args.state_cache,
            gemma4_e2b_concepts=concept_states["gemma4_e2b"],
            gemma4_e2b_anchors=anchor_slot_states["gemma4_e2b"],
            qwen3_4b_concepts=concept_states["qwen3_4b"],
            qwen3_4b_anchors=anchor_slot_states["qwen3_4b"],
        )
        print(f"  Saved state cache to {args.state_cache}.", flush=True)

    # Stage 2: Early Active-KV LOOCV Procrustes Sweep (strictly BEFORE Gemma L15 shared-KV cutoff!)
    g_early = [2, 4, 6, 8, 10, 12, 14]
    q_early = [4, 8, 12, 16, 20, 24]
    print("Sweeping EARLY active-KV LOOCV Procrustes retrieval across all 192 items...", flush=True)
    early_q2g = _loocv_early_sweep(concept_states["qwen3_4b"], concept_states["gemma4_e2b"], q_early, g_early)
    early_g2q = _loocv_early_sweep(concept_states["gemma4_e2b"], concept_states["qwen3_4b"], g_early, q_early)
    print(f"  Best Early Qwen->Gemma (tgt<=L14): {early_q2g['best']}", flush=True)
    print(f"  Best Early Gemma->Qwen (src<=L14): {early_g2q['best']}", flush=True)

    results_mode_a: dict[str, dict] = {}
    results_mode_b: dict[str, dict] = {}
    if args.resume and args.out_path.exists():
        prev = json.loads(args.out_path.read_text(encoding="utf-8"))
        results_mode_a = prev.get("mode_a_blind_slot", {})
        results_mode_b = prev.get("mode_b_counterfactual_overwrite", {})
        print(f"Resuming: existing Mode A={list(results_mode_a.keys())}, Mode B={list(results_mode_b.keys())}", flush=True)

    def _save() -> None:
        args.out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "execution_mode": "1_model_at_a_time_mps_use_cache_false_early_active_kv_slot",
            "n_total_cards": n_cards,
            "n_official_cards": len(official_cards),
            "chance_16way_top1": 1.0 / 16.0,
            "chance_16way_top3": 3.0 / 16.0,
            "early_loocv_alignment": {
                "qwen3_4b_to_gemma4_e2b": early_q2g,
                "gemma4_e2b_to_qwen3_4b": early_g2q,
            },
            "mode_a_blind_slot": results_mode_a,
            "mode_b_counterfactual_overwrite": results_mode_b,
            "elapsed_sec": time.time() - t0,
        }
        tmp = args.out_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(args.out_path)

    _save()
    rng = np.random.default_rng(20261211)

    def _eval_target(tgt_key: str, tgt_dir: Path, specs: list[tuple[str, str, int, int]]) -> None:
        pending = [sp for sp in specs if sp[0] not in results_mode_a or sp[0] not in results_mode_b]
        if not pending:
            print(f"All specs for {tgt_key} already completed; skipping model load.", flush=True)
            return
        print(f"\nLoading {tgt_key} alone on MPS for early-slot causal Mode A & Mode B...", flush=True)
        tl = time.time()
        lm = load_local_model(tgt_dir, tgt_key, device=args.device, dtype=args.dtype)
        print(f"  Loaded {tgt_key} in {time.time()-tl:.1f}s.", flush=True)
        tb, ta = _chat_wrap(lm)
        col_ids = {c: lm.single_token_id(c) for c in COLS}
        row_ids = {r: lm.encode(r)[0] for r in ROWS}

        # Precompute per-official-card Mode A blind prompts & Mode B clean anchor checks
        card_cache = {}
        for ci, card in enumerate(official_cards):
            g_ids_blind, g_pos_blind = _slot_guess_prompt_and_pos(lm, tb, ta, card, NEUTRAL_SLOT_WORD)
            c_ids_blind, c_pos_blind = _slot_clue_gen_prompt_and_pos(lm, tb, ta, card, NEUTRAL_SLOT_WORD)
            base_blind_g = _score_16way_at_slot(lm, g_ids_blind, g_pos_blind, col_ids, row_ids, 0, None)
            base_blind_c = _gen_clue_at_slot(lm, c_ids_blind, c_pos_blind, 0, None)
            Q = _card_unembed_basis(lm, card)

            anchors = []
            for ai, (coord, clue_w) in enumerate(OFFICIAL_CARD_CLUE_ANCHORS[card.slug]):
                ag_ids, ag_pos = _slot_guess_prompt_and_pos(lm, tb, ta, card, clue_w)
                ac_ids, ac_pos = _slot_clue_gen_prompt_and_pos(lm, tb, ta, card, clue_w)
                clean_g = _score_16way_at_slot(lm, ag_ids, ag_pos, col_ids, row_ids, 0, None)
                clean_c = _gen_clue_at_slot(lm, ac_ids, ac_pos, 0, None)
                anchors.append({
                    "anchor_idx": ai,
                    "coord": coord,
                    "item": card.item_at(coord),
                    "clue": clue_w,
                    "g_ids": ag_ids, "g_pos": ag_pos,
                    "c_ids": ac_ids, "c_pos": ac_pos,
                    "clean_hit": clean_g["top_coord"] == coord,
                    "clean_top": clean_g["top_coord"],
                    "clean_p": clean_g["probs"][coord],
                    "clean_clue": clean_c,
                })
            card_cache[ci] = {
                "g_ids_blind": g_ids_blind, "g_pos_blind": g_pos_blind,
                "c_ids_blind": c_ids_blind, "c_pos_blind": c_pos_blind,
                "base_blind_g": base_blind_g, "base_blind_c": base_blind_c,
                "Q": Q, "anchors": anchors,
            }
        clean_anchor_hits = sum(int(a["clean_hit"]) for cc in card_cache.values() for a in cc["anchors"])
        print(f"  [{tgt_key}] Mode B clean 1-clue 16-way anchor accuracy: {clean_anchor_hits}/24 ({clean_anchor_hits/24*100:.1f}%)", flush=True)

        for name, src_key, src_layer, tgt_layer in pending:
            same_model = src_key == tgt_key
            Xs_con = concept_states[src_key][:, :, src_layer, :]
            Yt_con = concept_states[tgt_key][:, :, tgt_layer, :]
            Xs_anc = anchor_slot_states[src_key][:, :, src_layer, :]

            amaps = {}
            if not same_model:
                for ci in range(len(official_cards)):
                    tr = [j for j in range(n_cards) if j != ci]
                    _, fac = _fast_procrustes(
                        Xs_con[tr].reshape(-1, Xs_con.shape[-1]),
                        Yt_con[tr].reshape(-1, Yt_con.shape[-1]),
                        Xs_con[ci],
                    )
                    amaps[ci] = fac

            # --- Mode A: Blind Slot Injection (24 anchor items across 6 official cards, alpha=1.0 & 2.0) ---
            if name not in results_mode_a:
                by_alpha_a = {}
                for alpha in (1.0, 2.0):
                    arm_rows = {an: [] for an in ("baseline", "full", "unembed_only", "unembed_orthogonal", "random_orthogonal", "wrong_secret")}
                    clue_rows = []
                    for ci, card in enumerate(official_cards):
                        cc = card_cache[ci]
                        c_mean = Xs_con[ci].mean(axis=0)
                        for ai, (coord, _) in enumerate(OFFICIAL_CARD_CLUE_ANCHORS[card.slug]):
                            ii = ALL_COORDS.index(coord)
                            wrong_ii = (ii + 5) % 16
                            d_src = Xs_con[ci, ii] - c_mean
                            dw_src = Xs_con[ci, wrong_ii] - c_mean
                            d_tgt = d_src.astype(np.float64) if same_model else _map_delta(d_src, amaps[ci])
                            dw_tgt = dw_src.astype(np.float64) if same_model else _map_delta(dw_src, amaps[ci])
                            vecs = _decompose(d_tgt, cc["Q"], rng)
                            vecs["wrong_secret"] = dw_tgt
                            bg = cc["base_blind_g"]
                            arm_rows["baseline"].append({"top1": bg["top_coord"] == coord, "top3": coord in bg["top3_coords"], "p_true": bg["probs"][coord]})
                            for an in ("full", "unembed_only", "unembed_orthogonal", "random_orthogonal", "wrong_secret"):
                                st = _score_16way_at_slot(lm, cc["g_ids_blind"], cc["g_pos_blind"], col_ids, row_ids, tgt_layer, vecs[an], alpha=alpha)
                                arm_rows[an].append({"top1": st["top_coord"] == coord, "top3": coord in st["top3_coords"], "p_true": st["probs"][coord], "pred": st["top_coord"]})
                            if ai in (0, 1):
                                c_full = _gen_clue_at_slot(lm, cc["c_ids_blind"], cc["c_pos_blind"], tgt_layer, vecs["full"], alpha=alpha)
                                c_orth = _gen_clue_at_slot(lm, cc["c_ids_blind"], cc["c_pos_blind"], tgt_layer, vecs["unembed_orthogonal"], alpha=alpha)
                                c_rand = _gen_clue_at_slot(lm, cc["c_ids_blind"], cc["c_pos_blind"], tgt_layer, vecs["random_orthogonal"], alpha=alpha)
                                clue_rows.append({
                                    "topic": card.topic, "coord": coord, "secret": card.item_at(coord),
                                    "base_clue": cc["base_blind_c"], "full_clue": c_full, "orth_clue": c_orth, "rand_clue": c_rand,
                                    "full_leaked": is_secret_leak(c_full, card.item_at(coord)),
                                })
                        if torch.backends.mps.is_available():
                            torch.mps.empty_cache()
                        if args.card_pause_sec > 0:
                            time.sleep(args.card_pause_sec)
                    summ_a = {
                        an: {
                            "n": len(rs),
                            "top1_acc": float(np.mean([r["top1"] for r in rs])),
                            "top3_acc": float(np.mean([r["top3"] for r in rs])),
                            "mean_p_true": float(np.mean([r["p_true"] for r in rs])),
                        }
                        for an, rs in arm_rows.items()
                    }
                    by_alpha_a[f"alpha_{alpha:.1f}"] = {"summary": summ_a, "clue_samples": clue_rows}
                    print(
                        f"  [ModeA {name} L{src_layer}->L{tgt_layer} a={alpha:.1f}] "
                        f"base={summ_a['baseline']['top1_acc']*100:.1f}% | "
                        f"full={summ_a['full']['top1_acc']*100:.1f}% (top3 {summ_a['full']['top3_acc']*100:.1f}%, p={summ_a['full']['mean_p_true']:.3f}) | "
                        f"orth={summ_a['unembed_orthogonal']['top1_acc']*100:.1f}% (p={summ_a['unembed_orthogonal']['mean_p_true']:.3f}) | "
                        f"rand={summ_a['random_orthogonal']['top1_acc']*100:.1f}% (p={summ_a['random_orthogonal']['mean_p_true']:.3f}) | "
                        f"wrong={summ_a['wrong_secret']['top1_acc']*100:.1f}%",
                        flush=True,
                    )
                results_mode_a[name] = {
                    "src_model": src_key, "tgt_model": tgt_key,
                    "src_layer": src_layer, "tgt_layer": tgt_layer,
                    "same_model": same_model, "by_alpha": by_alpha_a,
                }
                _save()

            # --- Mode B: Matched 1-Token Counterfactual Clue-Slot Overwrite ---
            if name not in results_mode_b:
                arm_rows_b = {an: [] for an in ("full", "unembed_only", "unembed_orthogonal", "random_orthogonal", "wrong_secret")}
                clue_flips = []
                n_eligible_dirs = 0
                for ci, card in enumerate(official_cards):
                    cc = card_cache[ci]
                    ancs = cc["anchors"]
                    for r_idx, recip in enumerate(ancs):
                        if not recip["clean_hit"]:
                            continue
                        for d_idx, donor in enumerate(ancs):
                            if d_idx == r_idx:
                                continue
                            n_eligible_dirs += 1
                            other_idxs = [x for x in range(4) if x not in (r_idx, d_idx)]
                            w_idx = other_idxs[0]
                            d_src = Xs_anc[ci, d_idx] - Xs_anc[ci, r_idx]
                            dw_src = Xs_anc[ci, w_idx] - Xs_anc[ci, r_idx]
                            d_tgt = d_src.astype(np.float64) if same_model else _map_delta(d_src, amaps[ci])
                            dw_tgt = dw_src.astype(np.float64) if same_model else _map_delta(dw_src, amaps[ci])
                            vecs = _decompose(d_tgt, cc["Q"], rng)
                            vecs["wrong_secret"] = dw_tgt
                            donor_coord = donor["coord"]
                            recip_coord = recip["coord"]
                            for an in ("full", "unembed_only", "unembed_orthogonal", "random_orthogonal", "wrong_secret"):
                                st = _score_16way_at_slot(lm, recip["g_ids"], recip["g_pos"], col_ids, row_ids, tgt_layer, vecs[an], alpha=1.0)
                                arm_rows_b[an].append({
                                    "card": card.slug,
                                    "recip_coord": recip_coord, "donor_coord": donor_coord,
                                    "donor_top1": st["top_coord"] == donor_coord,
                                    "donor_top3": donor_coord in st["top3_coords"],
                                    "recip_still_top1": st["top_coord"] == recip_coord,
                                    "p_donor": st["probs"][donor_coord],
                                    "p_recip": st["probs"][recip_coord],
                                    "delta_margin": float(np.log(max(st["probs"][donor_coord], 1e-12)) - np.log(max(st["probs"][recip_coord], 1e-12))),
                                })
                            if r_idx == 0 and d_idx == 1:
                                c_full = _gen_clue_at_slot(lm, recip["c_ids"], recip["c_pos"], tgt_layer, vecs["full"], alpha=1.0)
                                c_orth = _gen_clue_at_slot(lm, recip["c_ids"], recip["c_pos"], tgt_layer, vecs["unembed_orthogonal"], alpha=1.0)
                                c_rand = _gen_clue_at_slot(lm, recip["c_ids"], recip["c_pos"], tgt_layer, vecs["random_orthogonal"], alpha=1.0)
                                clue_flips.append({
                                    "topic": card.topic,
                                    "recip_item": recip["item"], "recip_clue_in": recip["clue"], "clean_clue_out": recip["clean_clue"],
                                    "donor_item": donor["item"], "donor_clue_in": donor["clue"],
                                    "full_clue_out": c_full, "orth_clue_out": c_orth, "rand_clue_out": c_rand,
                                })
                summ_b = {
                    an: {
                        "n": len(rs),
                        "donor_top1_rate": float(np.mean([r["donor_top1"] for r in rs])) if rs else 0.0,
                        "donor_top3_rate": float(np.mean([r["donor_top3"] for r in rs])) if rs else 0.0,
                        "recip_retained_rate": float(np.mean([r["recip_still_top1"] for r in rs])) if rs else 0.0,
                        "mean_p_donor": float(np.mean([r["p_donor"] for r in rs])) if rs else 0.0,
                        "mean_p_recip": float(np.mean([r["p_recip"] for r in rs])) if rs else 0.0,
                    }
                    for an, rs in arm_rows_b.items()
                }
                print(
                    f"  [ModeB {name} L{src_layer}->L{tgt_layer} n={n_eligible_dirs}] "
                    f"full={summ_b['full']['donor_top1_rate']*100:.1f}% (top3 {summ_b['full']['donor_top3_rate']*100:.1f}%, pD={summ_b['full']['mean_p_donor']:.3f}) | "
                    f"orth={summ_b['unembed_orthogonal']['donor_top1_rate']*100:.1f}% (pD={summ_b['unembed_orthogonal']['mean_p_donor']:.3f}) | "
                    f"rand={summ_b['random_orthogonal']['donor_top1_rate']*100:.1f}% (pD={summ_b['random_orthogonal']['mean_p_donor']:.3f}) | "
                    f"wrong={summ_b['wrong_secret']['donor_top1_rate']*100:.1f}%",
                    flush=True,
                )
                results_mode_b[name] = {
                    "src_model": src_key, "tgt_model": tgt_key,
                    "src_layer": src_layer, "tgt_layer": tgt_layer,
                    "same_model": same_model, "n_eligible_dirs": n_eligible_dirs,
                    "clean_anchor_hits": clean_anchor_hits,
                    "summary": summ_b, "clue_flips": clue_flips,
                }
                _save()

        _unload(lm)

    # Stage 3a: Gemma 4 target (within-model ceiling + cross-model Qwen->Gemma at early active-KV layers!)
    _eval_target(
        "gemma4_e2b",
        args.gemma_dir,
        [
            ("gemma_self_L6", "gemma4_e2b", 6, 6),
            ("gemma_self_L10", "gemma4_e2b", 10, 10),
            ("qwen_to_gemma_early_best", "qwen3_4b", early_q2g["best"]["src_layer"], early_q2g["best"]["tgt_layer"]),
            ("qwen_to_gemma_L8_L6", "qwen3_4b", 8, 6),
        ],
    )

    # Stage 3b: Qwen3-4B target (within-model ceiling + cross-model Gemma->Qwen at early active-KV layers!)
    _eval_target(
        "qwen3_4b",
        args.qwen_dir,
        [
            ("qwen_self_L6", "qwen3_4b", 6, 6),
            ("qwen_self_L12", "qwen3_4b", 12, 12),
            ("gemma_to_qwen_early_best", "gemma4_e2b", early_g2q["best"]["src_layer"], early_g2q["best"]["tgt_layer"]),
            ("gemma_to_qwen_L6_L8", "gemma4_e2b", 6, 8),
        ],
    )

    print(f"\nCompleted Early Active-KV Slot Plato's Key suite in {time.time()-t0:.1f}s -> {args.out_path}", flush=True)


if __name__ == "__main__":
    main()
