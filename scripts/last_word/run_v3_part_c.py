"""Part C of Last Word v3 (`docs/last-word/next-experiment.md`):
Transfer only after a native direct-item effect on Qwen3-4B L12.

Phases (strictly 1 model per isolated process):
  1. `--phase native_qwen`: Clean Qwen L12 clue-token substitution on direct-item contrast D
     across all 12 pairs x 2 orders. Checks exact zero self-replacement, predicted direction,
     and wrong-cue sign. Gate requires overall D > 0 AND >=4/5 families positive. If passed,
     also caches Qwen L12 training states on the 64 non-Countries old histories.
  2. `--phase extract_gemma`: Runs ONLY if native gate passed. Extracts Gemma 4 E2B-it L19
     clue-token states on the same 64 non-Countries training histories + 12 pairs x 2 orders.
  3. `--phase transfer_qwen`: Fits centered rank-reduced Procrustes (removing the centered null
     singular direction, reporting exact numerical rank) strictly on non-Countries training
     deltas, holding both Countries grids out together. Compares genuine, 19 within-family
     shuffles, wrong donor, equal-norm isotropic, and native on identical recipients.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts" / "last_word") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "last_word"))

import numpy as np

from chameleon_active_design.gate0_spec import OFFICIAL_CARD_BY_SLUG
from chameleon_active_design.last_word_design import PAIRS
from chameleon_active_design.section4_active_design import SECTION4_HISTORIES_80
from v3_common import (
    V3_FAMILIES,
    apply_runtime_guards,
    build_v3_direct_item_prompt,
    check_disk_and_trace_cap,
    family_of_card,
    peak_memory_mb,
    render_user_turn,
    write_atomic_json,
)


GEMMA_LAYER = 19
QWEN_LAYER = 12


def _locate_clue_slot_last_token(lm: Any, rendered: str, slot_player: int, clue_word: str) -> tuple[list[int], int]:
    marker = f"  Player {slot_player}: {clue_word}"
    pos_char = rendered.find(marker)
    if pos_char < 0:
        raise ValueError(f"Could not find {marker!r} in rendered prompt")
    sub = rendered[: pos_char + len(marker)]
    sub_ids = lm.encode_prefix(sub)
    full_ids = lm.encode_prefix(rendered)
    if full_ids[: len(sub_ids)] != sub_ids:
        raise ValueError(f"Clue boundary merged at {marker!r}")
    return full_ids, len(sub_ids) - 1


def _capture_token_state(lm: Any, seq_ids: Sequence[int], layer_idx: int, token_pos: int) -> np.ndarray:
    import torch

    buf: list[Any] = []

    def _hook(_m, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        buf.append(h[0, token_pos].detach().to(device="cpu", dtype=torch.float32))

    handle = lm.layers_module[layer_idx].register_forward_hook(_hook)
    try:
        inp = torch.tensor([list(seq_ids)], dtype=torch.long, device=lm.device)
        with torch.no_grad():
            _ = lm.model(input_ids=inp, use_cache=False)
        del inp
    finally:
        handle.remove()
    return buf[0].numpy()


def _score_direct_item_with_l12_intervention(
    lm: Any,
    turn_end_id: int,
    prompt_prefix: str,
    item_name: str,
    token_pos: int,
    replace_vec: np.ndarray | None = None,
    add_delta: np.ndarray | None = None,
) -> float:
    import torch

    base_ids = lm.encode_prefix(prompt_prefix)
    full_ids = lm.encode_prefix(prompt_prefix + " " + item_name)
    cids = full_ids[len(base_ids) :]

    handle = None
    if replace_vec is not None or add_delta is not None:
        vec_t = torch.from_numpy(replace_vec if replace_vec is not None else add_delta)

        def _hook(_m, _inp, out):
            is_tup = isinstance(out, tuple)
            h = (out[0] if is_tup else out).clone()
            v = vec_t.to(device=h.device, dtype=h.dtype)
            if replace_vec is not None:
                h[0, token_pos, :] = v
            else:
                h[0, token_pos, :] = h[0, token_pos, :] + v
            return (h, *out[1:]) if is_tup else h

        handle = lm.layers_module[QWEN_LAYER].register_forward_hook(_hook)

    try:
        inp = torch.tensor([full_ids], dtype=torch.long, device=lm.device)
        with torch.no_grad():
            out = lm.model(input_ids=inp, use_cache=False)
            logits = out.logits[0].detach().to(device="cpu", dtype=torch.float32)
        del inp, out
    finally:
        if handle is not None:
            handle.remove()

    p_len = len(base_ids)
    lp = 0.0
    for j, tid in enumerate(cids):
        row = logits[p_len - 1 + j].to(torch.float64)
        lp += float(row[tid].item()) - float(torch.logsumexp(row, dim=-1).item())
    srow = logits[p_len + len(cids) - 1].to(torch.float64)
    lp += float(srow[turn_end_id].item()) - float(torch.logsumexp(srow, dim=-1).item())
    return lp


def _non_countries_old_histories():
    """64 distinct old non-Countries histories (verified disjoint from v3's 48 clue histories)."""
    v3_clues = {
        (p.card, tuple(w.lower() for w in p.history(side, late)))
        for p in PAIRS
        for side in (0, 1)
        for late in (False, True)
    }
    out = []
    for h in SECTION4_HISTORIES_80:
        if h.family == "countries":
            continue
        if (h.card_slug, tuple(w.lower() for w in h.clues)) in v3_clues:
            raise ValueError(f"Training history collides with v3 test history: {h.hist_id}")
        out.append(h)
    return out


def _fit_rank_reduced_centered_procrustes(x_src: np.ndarray, y_tgt: np.ndarray, rcond: float = 1e-8) -> dict[str, Any]:
    """Centered thin orthogonal Procrustes removing centered null singular directions (rank <= n_train - 1).

    Projects source deltas strictly onto the active training-span subspace U_r (dimension r = numerical rank)
    so out-of-span directions are mapped to zero rather than arbitrary orthogonal completion.
    """
    x = x_src.astype(np.float64)
    y = y_tgt.astype(np.float64)
    mu_x = x.mean(axis=0, keepdims=True)
    mu_y = y.mean(axis=0, keepdims=True)
    xc = x - mu_x
    yc = y - mu_y

    # SVD of centered source matrix xc = U_x S_x V_x^T to remove exact null directions of xc
    _, sx, vxt = np.linalg.svd(xc, full_matrices=False)
    thresh = rcond * float(sx[0])
    rank_x = int(np.sum(sx > thresh))
    vx_r = vxt[:rank_x].T  # [d_src, rank_x] orthonormal basis of training span

    # Solve Procrustes strictly in the r-dimensional active subspace
    xc_sub = xc @ vx_r  # [n, r]
    cov = xc_sub.T @ yc  # [r, d_tgt]
    u_c, s_c, vt_c = np.linalg.svd(cov, full_matrices=False)
    rank_cov = int(np.sum(s_c > rcond * float(s_c[0])))
    q_sub = u_c[:, :rank_cov] @ vt_c[:rank_cov, :]  # [r, d_tgt]
    w_map = vx_r @ q_sub  # [d_src, d_tgt], strictly zero on null(xc)!
    scale = float(np.sum(s_c[:rank_cov]) / max(float(np.sum(xc_sub * xc_sub)), 1e-12))

    return {
        "mu_x": mu_x[0],
        "mu_y": mu_y[0],
        "W": w_map,
        "scale": scale,
        "n_train": int(len(x)),
        "rank_x": rank_x,
        "rank_cov": rank_cov,
        "s_x_min_retained": float(sx[rank_x - 1]),
        "s_x_dropped_max": float(sx[rank_x]) if rank_x < len(sx) else 0.0,
    }


def _map_delta(fit: dict[str, Any], dg: np.ndarray) -> np.ndarray:
    return (fit["scale"] * ((dg.astype(np.float64) - fit["mu_x"]) @ fit["W"]) + fit["mu_y"]).astype(np.float32)


def _equal_family_summary(pair_rows: Sequence[dict[str, Any]], key: str) -> dict[str, Any]:
    by_f: dict[str, list[float]] = {}
    for r in pair_rows:
        by_f.setdefault(r["family"], []).append(float(r[key]))
    fm = {f: sum(v) / len(v) for f, v in by_f.items()}
    overall = sum(fm.values()) / len(fm)
    lofo = {fo: sum(v for f, v in fm.items() if f != fo) / (len(fm) - 1) for fo in fm}
    return {
        "overall": overall,
        "by_family": fm,
        "n_families_positive": sum(1 for v in fm.values() if v > 0),
        "lofo": lofo,
        "all_lofo_positive": all(v > 0 for v in lofo.values()),
    }


def _extract_states_for_model(lm: Any, layer_idx: int, out_npz: Path) -> dict[str, Any]:
    tok = lm.tokenizer
    train_h = _non_countries_old_histories()
    tr_real, tr_base, tr_fam = [], [], []
    for h in train_h:
        card = OFFICIAL_CARD_BY_SLUG[h.card_slug]
        r_real = render_user_turn(tok, build_v3_direct_item_prompt(card, h.dice, h.clues, True)) + "Item:"
        ids_r, pos_r = _locate_clue_slot_last_token(lm, r_real, 1, h.clues[0])
        tr_real.append(_capture_token_state(lm, ids_r, layer_idx, pos_r))

        r_base = render_user_turn(tok, build_v3_direct_item_prompt(card, h.dice, ("classic", h.clues[1], h.clues[2]), True)) + "Item:"
        ids_b, pos_b = _locate_clue_slot_last_token(lm, r_base, 1, "classic")
        tr_base.append(_capture_token_state(lm, ids_b, layer_idx, pos_b))
        tr_fam.append(h.family)

    # 12 v3 pairs x 2 orders -> 24 (neutral, cue0, cue1) state triples
    te_neu, te_a, te_b = [], [], []
    for p in PAIRS:
        card = OFFICIAL_CARD_BY_SLUG[p.card]
        for late in (False, True):
            slot = 3 if late else 1
            h_a = p.history(0, late)
            h_b = p.history(1, late)
            h_n = (*p.common[::-1], "classic") if late else ("classic", *p.common)
            for lst, cl, cw in ((te_neu, h_n, "classic"), (te_a, h_a, p.cues[0]), (te_b, h_b, p.cues[1])):
                rend = render_user_turn(tok, build_v3_direct_item_prompt(card, p.roll, cl, True)) + "Item:"
                ids, pos = _locate_clue_slot_last_token(lm, rend, slot, cw)
                lst.append(_capture_token_state(lm, ids, layer_idx, pos))

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        train_real=np.stack(tr_real, axis=0),
        train_base=np.stack(tr_base, axis=0),
        train_families=np.array(tr_fam),
        test_neutral=np.stack(te_neu, axis=0),
        test_a=np.stack(te_a, axis=0),
        test_b=np.stack(te_b, axis=0),
    )
    return {"layer": layer_idx, "n_train": len(tr_real), "n_test_slots": len(te_neu), "dim": int(tr_real[0].shape[0])}


def run_native_qwen_gate(qwen_dir: Path, run_dir: Path, device: str, dtype: str, nice_level: int, cpu_threads: int) -> dict[str, Any]:
    apply_runtime_guards(nice_level, cpu_threads)
    manifest = json.loads((run_dir / "manifest.json").read_text("utf-8"))
    turn_end_id = int(manifest["tokenizer_preflight"]["qwen3_4b"]["turn_end_token_id"])
    c_dir = run_dir / "part_c"
    c_dir.mkdir(parents=True, exist_ok=True)
    gate_path = c_dir / "part_c_native_gate.json"
    if gate_path.exists():
        saved = json.loads(gate_path.read_text("utf-8"))
        if saved.get("manifest_hash") == manifest["manifest_hash"]:
            print(f"[Part C Native] Reusing verified native gate: passed={saved['passed']}", flush=True)
            return saved

    from chameleon_active_design.model_runtime import load_local_model

    t0 = time.time()
    print(f"[Part C Native] Loading Qwen3-4B ({qwen_dir.name}) ...", flush=True)
    lm = load_local_model(
        qwen_dir, short_name="qwen3_4b", device=device, dtype=dtype, local_files_only=True, num_threads=cpu_threads
    )
    tok = lm.tokenizer

    self_diffs = []
    pair_rows = []
    wrong_cue_moves = []
    for idx, p in enumerate(PAIRS):
        card = OFFICIAL_CARD_BY_SLUG[p.card]
        item_a, item_b = p.items
        ds = {}
        for order_name, late in (("early", False), ("late", True)):
            slot = 3 if late else 1
            h_a = p.history(0, late)
            h_b = p.history(1, late)
            h_n = (*p.common[::-1], "classic") if late else ("classic", *p.common)
            pref_n = render_user_turn(tok, build_v3_direct_item_prompt(card, p.roll, h_n, True)) + "Item:"
            pref_a = render_user_turn(tok, build_v3_direct_item_prompt(card, p.roll, h_a, True)) + "Item:"
            pref_b = render_user_turn(tok, build_v3_direct_item_prompt(card, p.roll, h_b, True)) + "Item:"

            ids_n, pos_n = _locate_clue_slot_last_token(lm, pref_n, slot, "classic")
            ids_a, pos_a = _locate_clue_slot_last_token(lm, pref_a, slot, p.cues[0])
            ids_b, pos_b = _locate_clue_slot_last_token(lm, pref_b, slot, p.cues[1])

            h_vec_n = _capture_token_state(lm, ids_n, QWEN_LAYER, pos_n)
            h_vec_a = _capture_token_state(lm, ids_a, QWEN_LAYER, pos_a)
            h_vec_b = _capture_token_state(lm, ids_b, QWEN_LAYER, pos_b)

            # 1. Exact zero self-replacement check on neutral recipient
            l_clean_n = (
                _score_direct_item_with_l12_intervention(lm, turn_end_id, pref_n, item_a, pos_n)
                - _score_direct_item_with_l12_intervention(lm, turn_end_id, pref_n, item_b, pos_n)
            )
            l_self_n = (
                _score_direct_item_with_l12_intervention(lm, turn_end_id, pref_n, item_a, pos_n, replace_vec=h_vec_n)
                - _score_direct_item_with_l12_intervention(lm, turn_end_id, pref_n, item_b, pos_n, replace_vec=h_vec_n)
            )
            self_diffs.append(abs(l_clean_n - l_self_n))

            # 2. Native cue A vs cue B injected into identical neutral recipient
            l_inj_a = (
                _score_direct_item_with_l12_intervention(lm, turn_end_id, pref_n, item_a, pos_n, replace_vec=h_vec_a)
                - _score_direct_item_with_l12_intervention(lm, turn_end_id, pref_n, item_b, pos_n, replace_vec=h_vec_a)
            )
            l_inj_b = (
                _score_direct_item_with_l12_intervention(lm, turn_end_id, pref_n, item_a, pos_n, replace_vec=h_vec_b)
                - _score_direct_item_with_l12_intervention(lm, turn_end_id, pref_n, item_b, pos_n, replace_vec=h_vec_b)
            )
            ds[order_name] = 0.5 * (l_inj_a - l_inj_b)
            # Wrong-cue sign: injecting B into neutral moves L(a-b) negatively relative to injecting A (i.e. l_inj_b - l_inj_a < 0)
            wrong_cue_moves.append(l_inj_b - l_inj_a)

        pair_rows.append(
            {
                "pair_idx": idx,
                "card": p.card,
                "family": family_of_card(p.card),
                "D_early": ds["early"],
                "D_late": ds["late"],
                "D_mean": 0.5 * (ds["early"] + ds["late"]),
            }
        )

    eq = _equal_family_summary(pair_rows, "D_mean")
    max_self = max(self_diffs)
    passed = bool(max_self <= 1e-4 and eq["overall"] > 0.0 and eq["n_families_positive"] >= 4)

    # If native gate passed, extract Qwen L12 states right now in the same load!
    q_states_meta = None
    if passed:
        print("[Part C Native] Gate PASSED — caching Qwen L12 states for 64 non-Countries training + 24 test slots ...", flush=True)
        q_states_meta = _extract_states_for_model(lm, QWEN_LAYER, c_dir / "qwen_l12_v3_states.npz")

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_hash": manifest["manifest_hash"],
        "elapsed_sec": round(time.time() - t0, 2),
        "peak_memory": peak_memory_mb(),
        "passed": passed,
        "max_self_replace_diff": max_self,
        "mean_wrong_cue_shift": sum(wrong_cue_moves) / len(wrong_cue_moves),
        "summary": eq,
        "pairs": pair_rows,
        "qwen_states_cached": q_states_meta,
    }
    write_atomic_json(gate_path, payload)
    print(
        f"[Part C Native DONE] passed={passed} | D={eq['overall']:+.4f} ({eq['n_families_positive']}/5 fam pos), "
        f"max_self_diff={max_self:.6f}, wrong_cue_shift={payload['mean_wrong_cue_shift']:+.4f} ({payload['elapsed_sec']}s)",
        flush=True,
    )

    del lm
    gc.collect()
    import torch

    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return payload


def run_extract_gemma(gemma_dir: Path, run_dir: Path, device: str, dtype: str, nice_level: int, cpu_threads: int) -> None:
    apply_runtime_guards(nice_level, cpu_threads)
    c_dir = run_dir / "part_c"
    gate = json.loads((c_dir / "part_c_native_gate.json").read_text("utf-8"))
    if not gate["passed"]:
        print("[Part C Gemma] Native Qwen L12 gate did not pass; skipping Gemma extraction.", flush=True)
        return
    out_npz = c_dir / "gemma_l19_v3_states.npz"
    if out_npz.exists():
        print(f"[Part C Gemma] Reusing cached {out_npz}", flush=True)
        return

    from chameleon_active_design.model_runtime import load_local_model

    t0 = time.time()
    print(f"[Part C Gemma] Loading Gemma 4 E2B-it ({gemma_dir.name}) ...", flush=True)
    lm = load_local_model(
        gemma_dir, short_name="gemma4_e2b", device=device, dtype=dtype, local_files_only=True, num_threads=cpu_threads
    )
    meta = _extract_states_for_model(lm, GEMMA_LAYER, out_npz)
    print(f"[Part C Gemma DONE] {meta} ({time.time() - t0:.1f}s)", flush=True)
    del lm
    gc.collect()
    import torch

    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def run_transfer_qwen(qwen_dir: Path, run_dir: Path, device: str, dtype: str, nice_level: int, cpu_threads: int) -> dict[str, Any]:
    apply_runtime_guards(nice_level, cpu_threads)
    manifest = json.loads((run_dir / "manifest.json").read_text("utf-8"))
    turn_end_id = int(manifest["tokenizer_preflight"]["qwen3_4b"]["turn_end_token_id"])
    c_dir = run_dir / "part_c"
    gate = json.loads((c_dir / "part_c_native_gate.json").read_text("utf-8"))
    if not gate["passed"]:
        print("[Part C Transfer] Native Qwen L12 gate did not pass; skipping transfer.", flush=True)
        return {"skipped": True, "reason": "native_gate_failed"}

    g_npz = np.load(c_dir / "gemma_l19_v3_states.npz")
    q_npz = np.load(c_dir / "qwen_l12_v3_states.npz")
    dg_tr = g_npz["train_real"] - g_npz["train_base"]
    dq_tr = q_npz["train_real"] - q_npz["train_base"]
    fams_tr = list(g_npz["train_families"])

    fit_gen = _fit_rank_reduced_centered_procrustes(dg_tr, dq_tr)

    # 19 within-family shuffles (permute targets strictly within each of the 4 non-Countries training families!)
    rng = np.random.default_rng(98501)
    fam_indices: dict[str, list[int]] = {}
    for idx_t, f in enumerate(fams_tr):
        fam_indices.setdefault(str(f), []).append(idx_t)

    shuf_fits = []
    for _ in range(19):
        perm = np.arange(len(dq_tr))
        for idxs in fam_indices.values():
            arr = np.array(idxs, dtype=int)
            perm[arr] = rng.permutation(arr)
        shuf_fits.append(_fit_rank_reduced_centered_procrustes(dg_tr, dq_tr[perm]))

    g_da = g_npz["test_a"] - g_npz["test_neutral"]  # [24, d_g]
    g_db = g_npz["test_b"] - g_npz["test_neutral"]  # [24, d_g]
    gen_da = [_map_delta(fit_gen, g_da[k]) for k in range(24)]
    gen_db = [_map_delta(fit_gen, g_db[k]) for k in range(24)]
    wrong_da = [gen_da[(k + 2) % 24] for k in range(24)]
    wrong_db = [gen_db[(k + 2) % 24] for k in range(24)]
    iso_da, iso_db = [], []
    for k in range(24):
        ra = rng.standard_normal(gen_da[k].shape).astype(np.float32)
        ra *= float(np.linalg.norm(gen_da[k])) / max(float(np.linalg.norm(ra)), 1e-12)
        rb = rng.standard_normal(gen_db[k].shape).astype(np.float32)
        rb *= float(np.linalg.norm(gen_db[k])) / max(float(np.linalg.norm(rb)), 1e-12)
        iso_da.append(ra)
        iso_db.append(rb)

    from chameleon_active_design.model_runtime import load_local_model

    t0 = time.time()
    print(f"[Part C Transfer] Loading Qwen3-4B ({qwen_dir.name}) | Procrustes rank_x={fit_gen['rank_x']}, rank_cov={fit_gen['rank_cov']} ...", flush=True)
    lm = load_local_model(
        qwen_dir, short_name="qwen3_4b", device=device, dtype=dtype, local_files_only=True, num_threads=cpu_threads
    )
    tok = lm.tokenizer

    # Precompute recipient prefixes and positions once
    recip_meta = []
    for p in PAIRS:
        card = OFFICIAL_CARD_BY_SLUG[p.card]
        for late in (False, True):
            slot = 3 if late else 1
            h_n = (*p.common[::-1], "classic") if late else ("classic", *p.common)
            pref_n = render_user_turn(tok, build_v3_direct_item_prompt(card, p.roll, h_n, True)) + "Item:"
            _, pos_n = _locate_clue_slot_last_token(lm, pref_n, slot, "classic")
            recip_meta.append((p, pref_n, pos_n))

    def _eval_delta_list(da_list: Sequence[np.ndarray], db_list: Sequence[np.ndarray]) -> dict[str, Any]:
        pair_rows = []
        for pidx, p in enumerate(PAIRS):
            item_a, item_b = p.items
            d_ord = []
            for o_i in (0, 1):
                k = pidx * 2 + o_i
                _, pref_n, pos_n = recip_meta[k]
                la = (
                    _score_direct_item_with_l12_intervention(lm, turn_end_id, pref_n, item_a, pos_n, add_delta=da_list[k])
                    - _score_direct_item_with_l12_intervention(lm, turn_end_id, pref_n, item_b, pos_n, add_delta=da_list[k])
                )
                lb = (
                    _score_direct_item_with_l12_intervention(lm, turn_end_id, pref_n, item_a, pos_n, add_delta=db_list[k])
                    - _score_direct_item_with_l12_intervention(lm, turn_end_id, pref_n, item_b, pos_n, add_delta=db_list[k])
                )
                d_ord.append(0.5 * (la - lb))
            pair_rows.append({"pair_idx": pidx, "card": p.card, "family": family_of_card(p.card), "D_mean": sum(d_ord) / 2.0})
        return {"summary": _equal_family_summary(pair_rows, "D_mean"), "pairs": pair_rows}

    res_gen = _eval_delta_list(gen_da, gen_db)
    res_wrong = _eval_delta_list(wrong_da, wrong_db)
    res_iso = _eval_delta_list(iso_da, iso_db)

    shuf_ds = []
    for s_i, sf in enumerate(shuf_fits):
        sda = [_map_delta(sf, g_da[k]) for k in range(24)]
        sdb = [_map_delta(sf, g_db[k]) for k in range(24)]
        sr = _eval_delta_list(sda, sdb)
        shuf_ds.append(sr["summary"]["overall"])
        if (s_i + 1) % 5 == 0 or s_i + 1 == 19:
            print(f"  [Part C Shuffles] {s_i+1}/19 done | latest D={shuf_ds[-1]:+.4f}", flush=True)

    gen_d = res_gen["summary"]["overall"]
    beats_all_19 = all(gen_d > v + 1e-12 for v in shuf_ds)
    survives_lofo = bool(res_gen["summary"]["all_lofo_positive"])
    transfer_claim_supported = bool(gen_d > 0.0 and beats_all_19 and survives_lofo)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.time() - t0, 2),
        "procrustes_rank": {
            "n_train": fit_gen["n_train"],
            "rank_x": fit_gen["rank_x"],
            "rank_cov": fit_gen["rank_cov"],
            "s_x_min_retained": fit_gen["s_x_min_retained"],
            "s_x_dropped_max": fit_gen["s_x_dropped_max"],
            "scale": fit_gen["scale"],
        },
        "native_D": gate["summary"]["overall"],
        "genuine": res_gen,
        "wrong_donor": res_wrong,
        "isotropic": res_iso,
        "within_family_shuffles_19": {
            "values": shuf_ds,
            "mean": sum(shuf_ds) / len(shuf_ds),
            "max": max(shuf_ds),
            "min": min(shuf_ds),
            "genuine_rank_ties_against": 1 + sum(1 for v in shuf_ds if v >= gen_d - 1e-12),
            "beats_all_19_strict": beats_all_19,
        },
        "transfer_claim_supported": transfer_claim_supported,
    }
    write_atomic_json(c_dir / "part_c_transfer_summary.json", payload)
    print(
        f"[Part C Transfer DONE] gen_D={gen_d:+.4f} vs shuf_max={max(shuf_ds):+.4f} (rank={payload['within_family_shuffles_19']['genuine_rank_ties_against']}/20), "
        f"wrong={res_wrong['summary']['overall']:+.4f}, iso={res_iso['summary']['overall']:+.4f}, "
        f"claim_supported={transfer_claim_supported} ({payload['elapsed_sec']}s)",
        flush=True,
    )

    del lm
    gc.collect()
    import torch

    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("native_qwen", "extract_gemma", "transfer_qwen"), required=True)
    parser.add_argument("--qwen-dir", type=Path, required=True)
    parser.add_argument("--gemma-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--nice-level", type=int, default=15)
    parser.add_argument("--cpu-threads", type=int, default=2)
    args = parser.parse_args()

    if args.phase == "native_qwen":
        run_native_qwen_gate(args.qwen_dir, args.run_dir, args.device, args.dtype, args.nice_level, args.cpu_threads)
    elif args.phase == "extract_gemma":
        run_extract_gemma(args.gemma_dir, args.run_dir, args.device, args.dtype, args.nice_level, args.cpu_threads)
    elif args.phase == "transfer_qwen":
        run_transfer_qwen(args.qwen_dir, args.run_dir, args.device, args.dtype, args.nice_level, args.cpu_threads)


if __name__ == "__main__":
    main()
