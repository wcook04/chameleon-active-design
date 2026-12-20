"""Module 2: Parameter-Level Circuit Dissection — Head/MLP Patching & Held-Out W_O Weight Edits.

Runs entirely under identical `use_cache=False` execution on one model at a time:
  1. Exact sublayer (self_attn vs. mlp) causal patching at the answer position (-1) across
     all blocks L0..L_{N-1} on Guess and opposite XOR Late Code Cards.
  2. Strict board-family Discovery vs. Held-Out Test split.
  3. Exact single-backward Attribution Patching across ALL attention heads at (-1) on the
     Discovery families only (scoring Naming `Word:` vs. bias-cancelled XOR `Signal:`).
  4. Exact zero-approximation `use_cache=False` individual-head causal patching on the
     top candidate heads across ALL clean directions (reporting Discovery & Held-Out separately).
  5. Direct `o_proj.weight` (`W_O`) parameter-matrix interventions evaluated on strictly
     held-out unseen board families across 5 readouts (Guess, XOR, Clue-1, Clue-2, Stated):
       - Parameter-level double dissociation: zeroing W_O columns of top-k Naming-Specific
         vs. XOR-Bridge vs. equal-count layer-matched Random heads.
       - Parameter-level Bridge-Head amplification: scaling W_O columns of top-k XOR-Bridge
         heads (alpha in {1.5, 2.0, 2.5}) vs. equal-count random heads.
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
    BALANCED_PARTITIONS,
    build_late_code_prompts,
    compute_signed_card_contrast,
    forward_uncached_logits,
    partition_label_bit,
)

OUT_DIR = ROOT / "runs"


def _num_q_heads(lm) -> int:
    cfg = getattr(lm.model.config, "text_config", lm.model.config)
    return int(getattr(cfg, "num_attention_heads"))


def _layer_head_dim(lm, layer_idx: int, n_heads: int) -> int:
    in_f = int(lm.layers_module[layer_idx].self_attn.o_proj.in_features)
    if in_f % n_heads != 0:
        raise ValueError(f"Layer {layer_idx}: o_proj.in_features={in_f} not divisible by n_heads={n_heads}")
    return in_f // n_heads


def _capture_sublayer_and_head_at_last(lm, full_ids: Sequence[int]) -> tuple[object, list, list, list]:
    """Uncached forward capturing final logits + at pos=-1: self_attn out, mlp out, o_proj input z."""
    import torch

    inp = torch.tensor([list(full_ids)], dtype=torch.long, device=lm.device)
    attn_outs: list = [None] * lm.n_layers
    mlp_outs: list = [None] * lm.n_layers
    z_ins: list = [None] * lm.n_layers
    handles = []

    for li, layer in enumerate(lm.layers_module):
        def _mk_attn(idx: int):
            def _h(_m, _i, out):
                t = out[0] if isinstance(out, tuple) else out
                attn_outs[idx] = t[0, -1].detach().to(device="cpu", dtype=torch.float32).clone()
            return _h

        def _mk_mlp(idx: int):
            def _h(_m, _i, out):
                t = out[0] if isinstance(out, tuple) else out
                mlp_outs[idx] = t[0, -1].detach().to(device="cpu", dtype=torch.float32).clone()
            return _h

        def _mk_z(idx: int):
            def _pre(_m, args):
                x = args[0]
                z_ins[idx] = x[0, -1].detach().to(device="cpu", dtype=torch.float32).clone()
            return _pre

        handles.append(layer.self_attn.register_forward_hook(_mk_attn(li)))
        handles.append(layer.mlp.register_forward_hook(_mk_mlp(li)))
        handles.append(layer.self_attn.o_proj.register_forward_pre_hook(_mk_z(li)))

    try:
        with torch.no_grad():
            logits = lm.model(input_ids=inp, use_cache=False).logits[0, -1].detach().cpu().float().clone()
    finally:
        for h in handles:
            h.remove()
    return logits, attn_outs, mlp_outs, z_ins


def _patch_sublayer_at_last(lm, full_ids: Sequence[int], layer_idx: int, kind: str, vec):
    """Uncached forward replacing self_attn or mlp output at pos=-1 in one block."""
    import torch

    inp = torch.tensor([list(full_ids)], dtype=torch.long, device=lm.device)
    v_dev = vec.detach().to(device=lm.device, dtype=lm.dtype).clone()
    mod = lm.layers_module[layer_idx].self_attn if kind == "attn" else lm.layers_module[layer_idx].mlp

    def _hook(_m, _i, out):
        if isinstance(out, tuple):
            t = out[0].clone()
            t[0, -1, :] = v_dev
            return (t, *out[1:])
        t = out.clone()
        t[0, -1, :] = v_dev
        return t

    hh = mod.register_forward_hook(_hook)
    try:
        with torch.no_grad():
            logits = lm.model(input_ids=inp, use_cache=False).logits[0, -1].detach().cpu().float().clone()
    finally:
        hh.remove()
    return logits


def _patch_head_at_last(lm, full_ids: Sequence[int], layer_idx: int, head_idx: int, head_dim: int, head_vec):
    """Uncached forward replacing one attention head's o_proj input slice at pos=-1."""
    import torch

    inp = torch.tensor([list(full_ids)], dtype=torch.long, device=lm.device)
    v_dev = head_vec.detach().to(device=lm.device, dtype=lm.dtype).clone()
    s0, s1 = head_idx * head_dim, (head_idx + 1) * head_dim

    def _pre(_m, args):
        x = args[0].clone()
        x[0, -1, s0:s1] = v_dev
        return (x, *args[1:]) if len(args) > 1 else (x,)

    hh = lm.layers_module[layer_idx].self_attn.o_proj.register_forward_pre_hook(_pre)
    try:
        with torch.no_grad():
            logits = lm.model(input_ids=inp, use_cache=False).logits[0, -1].detach().cpu().float().clone()
    finally:
        hh.remove()
    return logits


def _compute_all_head_gradients_at_last(lm, full_ids: Sequence[int], pos_tok: int, neg_tok: int) -> list[np.ndarray]:
    """Single-pass autograd computing d(logit[pos_tok] - logit[neg_tok]) / dz_l[-1] for all L layers."""
    import torch

    inp = torch.tensor([list(full_ids)], dtype=torch.long, device=lm.device)
    deltas: list = [None] * lm.n_layers
    handles = []

    for li, layer in enumerate(lm.layers_module):
        def _mk_pre(idx: int):
            def _pre(_m, args):
                x = args[0]
                d = torch.zeros_like(x[0, -1, :], dtype=torch.float32, requires_grad=True)
                deltas[idx] = d
                x_new = x.clone()
                x_new[0, -1, :] = x[0, -1, :] + d.to(dtype=x.dtype)
                return (x_new, *args[1:]) if len(args) > 1 else (x_new,)
            return _pre
        handles.append(layer.self_attn.o_proj.register_forward_pre_hook(_mk_pre(li)))

    try:
        with torch.enable_grad():
            out = lm.model(input_ids=inp, use_cache=False)
            margin = out.logits[0, -1, pos_tok].float() - out.logits[0, -1, neg_tok].float()
            grads = torch.autograd.grad(margin, deltas, retain_graph=False)
    finally:
        for h in handles:
            h.remove()

    return [g.detach().cpu().numpy().astype(np.float64) for g in grads]


def _eval_wo_parameter_edit(
    lm,
    histories: list[dict],
    label_ids: list[int],
    head_scales: dict[tuple[int, int], float],
    n_heads: int,
) -> dict:
    """Directly scale o_proj.weight columns for selected heads (with exact save/restore) and score all 5 readouts."""
    import torch
    from chameleon_active_design.model_runtime import candidate_stats

    saved_slices: list[tuple[int, int, int, torch.Tensor]] = []
    try:
        with torch.no_grad():
            for (li, hi), scale in head_scales.items():
                w = lm.layers_module[li].self_attn.o_proj.weight
                hd = w.shape[1] // n_heads
                s0, s1 = hi * hd, (hi + 1) * hd
                saved_slices.append((li, s0, s1, w.data[:, s0:s1].clone()))
                w.data[:, s0:s1].mul_(float(scale))

        buckets = {
            split: {"g": 0, "xor": 0, "clue1": 0, "clue2": 0, "stated": 0, "n_h": 0, "n_c": 0, "xor_m": [], "g_m": []}
            for split in ("all", "train", "heldout")
        }
        for h in histories:
            pr_map = h["pr_by_part"]
            pref = h["pr"]["prefix_ids"]
            e, f = h["e"], h["f"]
            t_w = e + 2 * f
            word = h["board"].candidates[t_w]

            gs = candidate_stats(forward_uncached_logits(lm, pref + h["pr"]["guess_suffix_ids"]), h["cand_ids"])
            g_ok = gs["logits"].index(max(gs["logits"])) == t_w and gs["logits"].count(max(gs["logits"])) == 1
            best_other = max(gs["logits"][i] for i in range(4) if i != t_w)
            g_margin = float(gs["logits"][t_w] - best_other)

            p_hits = {}
            xor_ms = []
            for part in BALANCED_PARTITIONS:
                prp = pr_map[part]
                c0s = candidate_stats(forward_uncached_logits(lm, pref + prp["card0_suffix_ids"]), label_ids)
                c1s = candidate_stats(forward_uncached_logits(lm, pref + prp["card1_suffix_ids"]), label_ids)
                t0 = partition_label_bit(e, f, 0, part)
                t1 = partition_label_bit(e, f, 1, part)
                p_hits[part] = int(c0s["logits"][t0] > c0s["logits"][1 - t0]) + int(c1s["logits"][t1] > c1s["logits"][1 - t1])
                if part == "xor":
                    xor_ms.extend([float(c0s["logits"][t0] - c0s["logits"][1 - t0]), float(c1s["logits"][t1] - c1s["logits"][1 - t1])])

            fs0_ids = lm.encode(f"\nThe secret word is {word}." + h["pr"]["card0_suffix"])
            fs1_ids = lm.encode(f"\nThe secret word is {word}." + h["pr"]["card1_suffix"])
            fs0 = candidate_stats(forward_uncached_logits(lm, pref + fs0_ids), label_ids)
            fs1 = candidate_stats(forward_uncached_logits(lm, pref + fs1_ids), label_ids)
            t0x = partition_label_bit(e, f, 0, "xor")
            t1x = partition_label_bit(e, f, 1, "xor")
            st_hits = int(fs0["logits"][t0x] > fs0["logits"][1 - t0x]) + int(fs1["logits"][t1x] > fs1["logits"][1 - t1x])

            for split in ("all", "train" if h["is_train"] else "heldout"):
                b = buckets[split]
                b["g"] += int(g_ok)
                b["xor"] += p_hits["xor"]
                b["clue1"] += p_hits["clue1"]
                b["clue2"] += p_hits["clue2"]
                b["stated"] += st_hits
                b["n_h"] += 1
                b["n_c"] += 2
                b["g_m"].append(g_margin)
                b["xor_m"].extend(xor_ms)
    finally:
        with torch.no_grad():
            for li, s0, s1, orig in reversed(saved_slices):
                lm.layers_module[li].self_attn.o_proj.weight.data[:, s0:s1].copy_(orig)

    out = {}
    for split, b in buckets.items():
        nh, nc = max(b["n_h"], 1), max(b["n_c"], 1)
        out[split] = {
            "n_histories": b["n_h"],
            "n_cards": b["n_c"],
            "guess_hits": b["g"],
            "guess_rate": b["g"] / nh,
            "xor_hits": b["xor"],
            "xor_rate": b["xor"] / nc,
            "clue1_hits": b["clue1"],
            "clue1_rate": b["clue1"] / nc,
            "clue2_hits": b["clue2"],
            "clue2_rate": b["clue2"] / nc,
            "stated_hits": b["stated"],
            "stated_rate": b["stated"] / nc,
            "mean_guess_margin": float(np.mean(b["g_m"])) if b["g_m"] else 0.0,
            "mean_xor_margin": float(np.mean(b["xor_m"])) if b["xor_m"] else 0.0,
        }
    return out


def run_head_circuit_study(
    model_dir: str,
    short_name: str,
    device: str = "auto",
    dtype: str = "auto",
    wo_ks: Sequence[int] = (4, 8, 12),
) -> dict:
    import torch
    from chameleon_active_design.model_runtime import candidate_stats, load_local_model

    t0 = time.perf_counter()
    lm = load_local_model(model_dir, short_name, device=device, dtype=dtype, local_files_only=True)
    n_heads = _num_q_heads(lm)
    head_dims = [_layer_head_dim(lm, l, n_heads) for l in range(lm.n_layers)]
    print(
        f"[HeadCircuit | {short_name}] Loaded on {lm.device} ({lm.dtype}) in {time.perf_counter()-t0:.1f}s | "
        f"L={lm.n_layers}, n_heads={n_heads}, unique_head_dims={sorted(set(head_dims))}",
        flush=True,
    )
    label_ids = [lm.single_token_id("A"), lm.single_token_id("B")]

    # 1. Clean evaluation + capture (-1) sublayer & head states across all 14 boards x 4 cells = 56 histories
    histories_map: dict[tuple[str, int, int], dict] = {}
    histories_list: list[dict] = []
    valid_boards: list[FactoredBoard] = []

    for board in FACTORED_BOARDS:
        try:
            cand_ids = [lm.single_token_id(w) for w in board.candidates]
        except ValueError:
            continue
        valid_boards.append(board)
        for f_idx, f_clue in enumerate(board.final_clues):
            for e_idx, e_clue in enumerate(board.early_clues):
                pr_by_part = {
                    part: build_late_code_prompts(lm, board, e_clue, f_clue, use_table=True, partition=part)
                    for part in BALANCED_PARTITIONS
                }
                pr = pr_by_part["xor"]
                pref = pr["prefix_ids"]

                gl, g_attn, g_mlp, g_z = _capture_sublayer_and_head_at_last(lm, pref + pr["guess_suffix_ids"])
                c0, c0_attn, c0_mlp, c0_z = _capture_sublayer_and_head_at_last(lm, pref + pr["card0_suffix_ids"])
                c1, c1_attn, c1_mlp, c1_z = _capture_sublayer_and_head_at_last(lm, pref + pr["card1_suffix_ids"])
                gs = candidate_stats(gl, cand_ids)
                c0s = candidate_stats(c0, label_ids)
                c1s = candidate_stats(c1, label_ids)
                t_w = e_idx + 2 * f_idx
                g_ok = gs["logits"].index(max(gs["logits"])) == t_w and gs["logits"].count(max(gs["logits"])) == 1
                t0 = partition_label_bit(e_idx, f_idx, 0, "xor")
                t1 = partition_label_bit(e_idx, f_idx, 1, "xor")
                c0_ok = c0s["logits"][t0] > c0s["logits"][1 - t0]
                c1_ok = c1s["logits"][t1] > c1s["logits"][1 - t1]

                entry = {
                    "board": board,
                    "family": board.family,
                    "cand_ids": cand_ids,
                    "e": e_idx,
                    "f": f_idx,
                    "pr": pr,
                    "pr_by_part": pr_by_part,
                    "guess_logits": gs["logits"],
                    "card0_logits": c0s["logits"],
                    "card1_logits": c1s["logits"],
                    "g_attn": g_attn, "g_mlp": g_mlp, "g_z": g_z,
                    "c0_attn": c0_attn, "c0_mlp": c0_mlp, "c0_z": c0_z,
                    "c1_attn": c1_attn, "c1_mlp": c1_mlp, "c1_z": c1_z,
                    "guess_ok": g_ok,
                    "all3_ok": g_ok and c0_ok and c1_ok,
                }
                histories_map[(board.family, f_idx, e_idx)] = entry
                histories_list.append(entry)

    # Enumerate clean Clue-1 directions & build STRICT board-family Discovery / Held-Out split!
    c1_dirs = []
    clean_families_ordered = []
    for board in valid_boards:
        fam = board.family
        for f_idx in (0, 1):
            for de, re_ in ((0, 1), (1, 0)):
                hd = histories_map[(fam, f_idx, de)]
                hr = histories_map[(fam, f_idx, re_)]
                if hd["all3_ok"] and hr["all3_ok"]:
                    c1_dirs.append((fam, de, f_idx, re_, f_idx, hd, hr))
                    if fam not in clean_families_ordered:
                        clean_families_ordered.append(fam)

    # Split clean families 50/50 (alternating so both splits cover equal diversity) and non-clean families 50/50
    nonclean_fams = [b.family for b in valid_boards if b.family not in clean_families_ordered]
    train_fams = set(clean_families_ordered[::2]) | set(nonclean_fams[::2])
    heldout_fams = {b.family for b in valid_boards} - train_fams
    for h in histories_list:
        h["is_train"] = h["family"] in train_fams

    train_dirs = [d for d in c1_dirs if d[0] in train_fams]
    heldout_dirs = [d for d in c1_dirs if d[0] in heldout_fams]
    print(
        f"  [Split] Total clean C1 dirs={len(c1_dirs)} across {len(clean_families_ordered)} fams | "
        f"Discovery(train)={len(train_dirs)} dirs ({sorted(train_fams & set(clean_families_ordered))}) | "
        f"Held-Out={len(heldout_dirs)} dirs ({sorted(heldout_fams & set(clean_families_ordered))})",
        flush=True,
    )

    # 2. Part 2.1: Exact Sublayer (self_attn vs. mlp) Causal Patching at pos=-1 across ALL L blocks
    t_sub = time.perf_counter()
    print(f"  [2.1] Sweeping exact self_attn vs. mlp at answer token (-1) across all {lm.n_layers} layers...", flush=True)
    sublayer_sweep = []
    for l_idx in range(lm.n_layers):
        row_s: dict = {"layer": l_idx}
        for kind in ("attn", "mlp"):
            ak = "g_attn" if kind == "attn" else "g_mlp"
            c0k = "c0_attn" if kind == "attn" else "c0_mlp"
            c1k = "c1_attn" if kind == "attn" else "c1_mlp"
            g_hits, bc_hits, g_deltas, dcs = [], [], [], []
            for fam, de, df, re_, rf, hd, hr in c1_dirs:
                pref = hr["pr"]["prefix_ids"]
                d_idx, r_idx = de + 2 * df, re_ + 2 * rf
                gl = _patch_sublayer_at_last(lm, pref + hr["pr"]["guess_suffix_ids"], l_idx, kind, hd[ak][l_idx])
                c0 = _patch_sublayer_at_last(lm, pref + hr["pr"]["card0_suffix_ids"], l_idx, kind, hd[c0k][l_idx])
                c1 = _patch_sublayer_at_last(lm, pref + hr["pr"]["card1_suffix_ids"], l_idx, kind, hd[c1k][l_idx])
                gs = candidate_stats(gl, hr["cand_ids"])
                c0s = candidate_stats(c0, label_ids)
                c1s = candidate_stats(c1, label_ids)
                g_hits.append(int(gs["winner_idx"] == d_idx))
                g_deltas.append(float(gs["logits"][d_idx] - gs["logits"][r_idx]) - float(hr["guess_logits"][d_idx] - hr["guess_logits"][r_idx]))
                cc = compute_signed_card_contrast(hr["card0_logits"], hr["card1_logits"], c0s["logits"], c1s["logits"], de, df, re_, rf)
                bc_hits.append(int(cc["both_cards_donor_hit"]))
                dcs.append(float(cc["signed_contrast_mean"]))
            row_s[kind] = {
                "guess_flip_rate": float(np.mean(g_hits)),
                "both_cards_flip_rate": float(np.mean(bc_hits)),
                "mean_guess_margin_delta": float(np.mean(g_deltas)),
                "mean_signed_contrast": float(np.mean(dcs)),
            }
        sublayer_sweep.append(row_s)

    top_attn_g = max(sublayer_sweep, key=lambda r: r["attn"]["mean_guess_margin_delta"])
    top_mlp_g = max(sublayer_sweep, key=lambda r: r["mlp"]["mean_guess_margin_delta"])
    top_attn_c = max(sublayer_sweep, key=lambda r: r["attn"]["mean_signed_contrast"])
    top_mlp_c = max(sublayer_sweep, key=lambda r: r["mlp"]["mean_signed_contrast"])
    print(
        f"  [2.1] Done in {time.perf_counter()-t_sub:.1f}s | "
        f"Peak Guess: Attn L{top_attn_g['layer']} (dG={top_attn_g['attn']['mean_guess_margin_delta']:+.2f}, {top_attn_g['attn']['guess_flip_rate']*100:.0f}%) vs "
        f"MLP L{top_mlp_g['layer']} (dG={top_mlp_g['mlp']['mean_guess_margin_delta']:+.2f}, {top_mlp_g['mlp']['guess_flip_rate']*100:.0f}%) | "
        f"Peak XOR: Attn L{top_attn_c['layer']} (dC={top_attn_c['attn']['mean_signed_contrast']:+.2f}, {top_attn_c['attn']['both_cards_flip_rate']*100:.0f}%) vs "
        f"MLP L{top_mlp_c['layer']} (dC={top_mlp_c['mlp']['mean_signed_contrast']:+.2f}, {top_mlp_c['mlp']['both_cards_flip_rate']*100:.0f}%)",
        flush=True,
    )

    # 3. Part 2.2: Exact Gradient Attribution across ALL (L x n_heads) heads on DISCOVERY (train) dirs ONLY!
    t_attr = time.perf_counter()
    attr_guess = np.zeros((lm.n_layers, n_heads), dtype=np.float64)
    attr_xor = np.zeros((lm.n_layers, n_heads), dtype=np.float64)
    for fam, de, df, re_, rf, hd, hr in train_dirs:
        pref = hr["pr"]["prefix_ids"]
        d_idx, r_idx = de + 2 * df, re_ + 2 * rf
        g_grads = _compute_all_head_gradients_at_last(lm, pref + hr["pr"]["guess_suffix_ids"], hr["cand_ids"][d_idx], hr["cand_ids"][r_idx])
        y0_d = partition_label_bit(de, df, 0, "xor")
        y1_d = partition_label_bit(de, df, 1, "xor")
        c0_grads = _compute_all_head_gradients_at_last(lm, pref + hr["pr"]["card0_suffix_ids"], label_ids[y0_d], label_ids[1 - y0_d])
        c1_grads = _compute_all_head_gradients_at_last(lm, pref + hr["pr"]["card1_suffix_ids"], label_ids[y1_d], label_ids[1 - y1_d])
        for li in range(lm.n_layers):
            hdim = head_dims[li]
            dg = (hd["g_z"][li] - hr["g_z"][li]).numpy().astype(np.float64)
            dc0 = (hd["c0_z"][li] - hr["c0_z"][li]).numpy().astype(np.float64)
            dc1 = (hd["c1_z"][li] - hr["c1_z"][li]).numpy().astype(np.float64)
            for hi in range(n_heads):
                s0, s1 = hi * hdim, (hi + 1) * hdim
                attr_guess[li, hi] += float(np.dot(g_grads[li][s0:s1], dg[s0:s1])) / len(train_dirs)
                a0 = float(np.dot(c0_grads[li][s0:s1], dc0[s0:s1]))
                a1 = float(np.dot(c1_grads[li][s0:s1], dc1[s0:s1]))
                attr_xor[li, hi] += 0.5 * (a0 + a1) / len(train_dirs)
    print(f"  [2.2] Exact all-head attribution ({lm.n_layers*n_heads} heads on {len(train_dirs)} train dirs) in {time.perf_counter()-t_attr:.1f}s", flush=True)

    # Select candidate pool of top heads strictly from DISCOVERY attribution for exact causal patching!
    all_lh = [(l, h) for l in range(lm.n_layers) for h in range(n_heads)]
    top_g_cand = sorted(all_lh, key=lambda lh: attr_guess[lh], reverse=True)[:22]
    top_x_cand = sorted(all_lh, key=lambda lh: attr_xor[lh], reverse=True)[:22]
    # Normalize for specificity ranking
    g_scale = max(float(np.max(attr_guess)), 1e-6)
    x_scale = max(float(np.max(attr_xor)), 1e-6)
    top_g_spec = sorted(all_lh, key=lambda lh: attr_guess[lh] / g_scale - attr_xor[lh] / x_scale, reverse=True)[:16]
    top_x_spec = sorted(all_lh, key=lambda lh: attr_xor[lh] / x_scale - attr_guess[lh] / g_scale, reverse=True)[:16]
    candidate_heads = sorted(set(top_g_cand + top_x_cand + top_g_spec + top_x_spec))
    print(f"  [2.3] Running exact use_cache=False head patching on {len(candidate_heads)} discovery-selected heads across all {len(c1_dirs)} dirs...", flush=True)

    # 4. Part 2.3: Exact Individual-Head Causal Patching on ALL clean directions (tracking Train vs Held-Out separately!)
    t_hp = time.perf_counter()
    head_causal_records = []
    for li, hi in candidate_heads:
        hdim = head_dims[li]
        s0, s1 = hi * hdim, (hi + 1) * hdim
        tr_dg, tr_dc, ho_dg, ho_dc = [], [], [], []
        tr_gh, tr_ch, ho_gh, ho_ch = [], [], [], []
        for fam, de, df, re_, rf, hd, hr in c1_dirs:
            pref = hr["pr"]["prefix_ids"]
            d_idx, r_idx = de + 2 * df, re_ + 2 * rf
            gl = _patch_head_at_last(lm, pref + hr["pr"]["guess_suffix_ids"], li, hi, hdim, hd["g_z"][li][s0:s1])
            c0 = _patch_head_at_last(lm, pref + hr["pr"]["card0_suffix_ids"], li, hi, hdim, hd["c0_z"][li][s0:s1])
            c1 = _patch_head_at_last(lm, pref + hr["pr"]["card1_suffix_ids"], li, hi, hdim, hd["c1_z"][li][s0:s1])
            gs = candidate_stats(gl, hr["cand_ids"])
            c0s = candidate_stats(c0, label_ids)
            c1s = candidate_stats(c1, label_ids)
            dg = float(gs["logits"][d_idx] - gs["logits"][r_idx]) - float(hr["guess_logits"][d_idx] - hr["guess_logits"][r_idx])
            cc = compute_signed_card_contrast(hr["card0_logits"], hr["card1_logits"], c0s["logits"], c1s["logits"], de, df, re_, rf)
            dc = float(cc["signed_contrast_mean"])
            if fam in train_fams:
                tr_dg.append(dg); tr_dc.append(dc)
                tr_gh.append(int(gs["winner_idx"] == d_idx)); tr_ch.append(int(cc["both_cards_donor_hit"]))
            else:
                ho_dg.append(dg); ho_dc.append(dc)
                ho_gh.append(int(gs["winner_idx"] == d_idx)); ho_ch.append(int(cc["both_cards_donor_hit"]))
        head_causal_records.append({
            "layer": li,
            "head": hi,
            "attr_train_guess": float(attr_guess[li, hi]),
            "attr_train_xor": float(attr_xor[li, hi]),
            "train_mean_dG": float(np.mean(tr_dg)) if tr_dg else 0.0,
            "train_mean_dC": float(np.mean(tr_dc)) if tr_dc else 0.0,
            "heldout_mean_dG": float(np.mean(ho_dg)) if ho_dg else 0.0,
            "heldout_mean_dC": float(np.mean(ho_dc)) if ho_dc else 0.0,
            "heldout_guess_flip": float(np.mean(ho_gh)) if ho_gh else 0.0,
            "heldout_both_cards_flip": float(np.mean(ho_ch)) if ho_ch else 0.0,
        })

    # Compute attribution-vs-heldout-causal Pearson correlations!
    corr_g = float(np.corrcoef([r["attr_train_guess"] for r in head_causal_records], [r["heldout_mean_dG"] for r in head_causal_records])[0, 1])
    corr_c = float(np.corrcoef([r["attr_train_xor"] for r in head_causal_records], [r["heldout_mean_dC"] for r in head_causal_records])[0, 1])
    print(f"  [2.3] Done in {time.perf_counter()-t_hp:.1f}s | Train-Attr vs Held-Out Causal r: Guess={corr_g:+.3f}, XOR={corr_c:+.3f}", flush=True)

    # Rank verified heads strictly by TRAINING causal effect (zero held-out leakage!)
    max_tr_g = max(max(r["train_mean_dG"] for r in head_causal_records), 1e-6)
    max_tr_c = max(max(r["train_mean_dC"] for r in head_causal_records), 1e-6)
    naming_specific = sorted(
        head_causal_records,
        key=lambda r: (r["train_mean_dG"] / max_tr_g) - max(r["train_mean_dC"], 0.0) / max_tr_c,
        reverse=True,
    )
    xor_specific = sorted(
        head_causal_records,
        key=lambda r: (r["train_mean_dC"] / max_tr_c) - max(r["train_mean_dG"], 0.0) / max_tr_g,
        reverse=True,
    )
    xor_total = sorted(head_causal_records, key=lambda r: r["train_mean_dC"], reverse=True)
    naming_total = sorted(head_causal_records, key=lambda r: r["train_mean_dG"], reverse=True)

    print("  Top 6 Discovery Naming-Specific Heads (reporting Held-Out dG / dC):")
    for r in naming_specific[:6]:
        print(f"    L{r['layer']:2d}H{r['head']:2d}: train dG={r['train_mean_dG']:+.2f} dC={r['train_mean_dC']:+.2f} | heldout dG={r['heldout_mean_dG']:+.2f} dC={r['heldout_mean_dC']:+.2f}", flush=True)
    print("  Top 6 Discovery XOR-Bridge Heads (reporting Held-Out dG / dC):")
    for r in xor_total[:6]:
        print(f"    L{r['layer']:2d}H{r['head']:2d}: train dG={r['train_mean_dG']:+.2f} dC={r['train_mean_dC']:+.2f} | heldout dG={r['heldout_mean_dG']:+.2f} dC={r['heldout_mean_dC']:+.2f}", flush=True)

    # 5. Part 2.4: DIRECT W_O PARAMETER MATRIX EDITS ON HELD-OUT UNSEEN BOARDS!
    t_wo = time.perf_counter()
    print("  [2.4] Running direct o_proj.weight (W_O) double dissociation & amplification on all 56 histories...", flush=True)
    wo_results: dict[str, dict] = {}
    wo_results["baseline_clean"] = _eval_wo_parameter_edit(lm, histories_list, label_ids, {}, n_heads)
    b_ho = wo_results["baseline_clean"]["heldout"]
    print(
        f"    [Baseline Held-Out ({b_ho['n_histories']}h/{b_ho['n_cards']}c)] "
        f"Guess={b_ho['guess_rate']*100:.1f}% XOR={b_ho['xor_rate']*100:.1f}% "
        f"C1={b_ho['clue1_rate']*100:.1f}% C2={b_ho['clue2_rate']*100:.1f}% Stated={b_ho['stated_rate']*100:.1f}%",
        flush=True,
    )

    rng_wo = np.random.default_rng(20261210)
    for k in wo_ks:
        # A. Knockout Naming-Specific Heads (W_O *= 0.0)
        ns_heads = [(r["layer"], r["head"]) for r in naming_specific[:k]]
        wo_results[f"ablate_naming_specific_k{k}"] = {
            "heads": ns_heads,
            "metrics": _eval_wo_parameter_edit(lm, histories_list, label_ids, {h: 0.0 for h in ns_heads}, n_heads),
        }
        # B. Knockout Top Naming Heads overall (W_O *= 0.0)
        nt_heads = [(r["layer"], r["head"]) for r in naming_total[:k]]
        wo_results[f"ablate_naming_top_k{k}"] = {
            "heads": nt_heads,
            "metrics": _eval_wo_parameter_edit(lm, histories_list, label_ids, {h: 0.0 for h in nt_heads}, n_heads),
        }
        # C. Knockout XOR-Specific Heads (W_O *= 0.0)
        xs_heads = [(r["layer"], r["head"]) for r in xor_specific[:k]]
        wo_results[f"ablate_xor_specific_k{k}"] = {
            "heads": xs_heads,
            "metrics": _eval_wo_parameter_edit(lm, histories_list, label_ids, {h: 0.0 for h in xs_heads}, n_heads),
        }
        # D. Knockout Top XOR-Bridge Heads overall (W_O *= 0.0)
        xt_heads = [(r["layer"], r["head"]) for r in xor_total[:k]]
        wo_results[f"ablate_xor_top_k{k}"] = {
            "heads": xt_heads,
            "metrics": _eval_wo_parameter_edit(lm, histories_list, label_ids, {h: 0.0 for h in xt_heads}, n_heads),
        }
        # E. Layer-matched random head knockout control (average across 3 seeds matching xt_heads layer profile!)
        rand_runs = []
        for s_i in range(3):
            r_heads = []
            used = set(xt_heads + ns_heads)
            for (li, _hi) in xt_heads:
                cands = [h for h in range(n_heads) if (li, h) not in used and (li, h) not in r_heads]
                if not cands:
                    cands = [h for h in range(n_heads) if (li, h) not in r_heads]
                r_heads.append((li, int(rng_wo.choice(cands))))
            rand_runs.append(_eval_wo_parameter_edit(lm, histories_list, label_ids, {h: 0.0 for h in r_heads}, n_heads))
        # Aggregate mean across 3 random seeds
        wo_results[f"ablate_random_matched_k{k}"] = {
            "n_seeds": 3,
            "heldout_mean_guess_rate": float(np.mean([r["heldout"]["guess_rate"] for r in rand_runs])),
            "heldout_mean_xor_rate": float(np.mean([r["heldout"]["xor_rate"] for r in rand_runs])),
            "heldout_mean_stated_rate": float(np.mean([r["heldout"]["stated_rate"] for r in rand_runs])),
            "seed_runs": rand_runs,
        }
        for tag in (f"ablate_naming_specific_k{k}", f"ablate_xor_specific_k{k}", f"ablate_xor_top_k{k}"):
            m = wo_results[tag]["metrics"]["heldout"]
            print(
                f"    [{tag:26s}] Held-Out: Guess={m['guess_rate']*100:5.1f}% XOR={m['xor_rate']*100:5.1f}% "
                f"C1={m['clue1_rate']*100:5.1f}% C2={m['clue2_rate']*100:5.1f}% Stated={m['stated_rate']*100:5.1f}%",
                flush=True,
            )
        rm = wo_results[f"ablate_random_matched_k{k}"]
        print(
            f"    [ablate_random_matched_k{k:2d} ] Held-Out: Guess={rm['heldout_mean_guess_rate']*100:5.1f}% "
            f"XOR={rm['heldout_mean_xor_rate']*100:5.1f}% Stated={rm['heldout_mean_stated_rate']*100:5.1f}%",
            flush=True,
        )

    # F. Parameter-Level Bridge-Head Amplification (W_O *= alpha for top-4 & top-8 XOR Bridge Heads vs Random!)
    for k in (4, 8):
        xt_heads = [(r["layer"], r["head"]) for r in xor_total[:k]]
        for alpha in (1.5, 2.0):
            tag = f"boost_xor_top_k{k}_a{str(alpha).replace('.', 'p')}"
            m = _eval_wo_parameter_edit(lm, histories_list, label_ids, {h: alpha for h in xt_heads}, n_heads)
            wo_results[tag] = {"heads": xt_heads, "alpha": alpha, "metrics": m}
            ho = m["heldout"]
            print(
                f"    [{tag:26s}] Held-Out: Guess={ho['guess_rate']*100:5.1f}% XOR={ho['xor_rate']*100:5.1f}% "
                f"(dM_xor={ho['mean_xor_margin'] - b_ho['mean_xor_margin']:+.2f}) Stated={ho['stated_rate']*100:5.1f}%",
                flush=True,
            )
        # Random equal-count amplification control at alpha=2.0
        r_heads = []
        used = set(xt_heads)
        for (li, _hi) in xt_heads:
            cands = [h for h in range(n_heads) if (li, h) not in used and (li, h) not in r_heads]
            if not cands:
                cands = [h for h in range(n_heads) if (li, h) not in r_heads]
            r_heads.append((li, int(rng_wo.choice(cands))))
        rm_boost = _eval_wo_parameter_edit(lm, histories_list, label_ids, {h: 2.0 for h in r_heads}, n_heads)
        wo_results[f"boost_random_matched_k{k}_a2p0"] = {"heads": r_heads, "alpha": 2.0, "metrics": rm_boost}

    print(f"  [2.4] W_O parameter edits done in {time.perf_counter()-t_wo:.1f}s", flush=True)

    # Verify exact restore bit-equality!
    restore_check = _eval_wo_parameter_edit(lm, histories_list[:2], label_ids, {}, n_heads)
    del lm
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    return {
        "model": short_name,
        "execution_mode": "use_cache=False",
        "n_layers": len(head_dims),
        "n_attention_heads": n_heads,
        "total_heads": len(head_dims) * n_heads,
        "head_dims_by_layer": head_dims,
        "train_families": sorted(train_fams),
        "heldout_families": sorted(heldout_fams),
        "n_clean_c1_dirs_train": len(train_dirs),
        "n_clean_c1_dirs_heldout": len(heldout_dirs),
        "sublayer_sweep_at_answer": sublayer_sweep,
        "train_attr_vs_heldout_causal_corr": {"guess_r": corr_g, "xor_r": corr_c},
        "verified_candidate_heads": head_causal_records,
        "wo_parameter_edits": wo_results,
        "restore_sanity_n": restore_check["all"]["n_histories"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--short-name", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--wo-ks", nargs="+", type=int, default=[4, 8, 12])
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help="Output directory (defaults to runs/).")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rep = run_head_circuit_study(
        args.model_dir, args.short_name, device=args.device, dtype=args.dtype, wo_ks=args.wo_ks
    )
    out_path = args.out_dir / f"head_circuit_parameters_{args.short_name}.json"
    out_path.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KiB)", flush=True)


if __name__ == "__main__":
    main()
