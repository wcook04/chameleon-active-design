"""Exploratory Stage 5B Extension (§5): Plato's Key on Private 16-Way Board Inference (P).

Stage 5B showed that on open-word S_E (where clean Qwen3-4B itself has S_E = +0.038),
the native Qwen L12 substitution gate fails (mean_S = -0.0514). Stage 1 showed that clean
Qwen3-4B's real 16-item signal resides in private board inference P (+0.650, where both
frozen head circuits rank #1/20).

This lightweight (~3-4 min) check reuses the already-extracted Gemma L19 / Qwen L12
Procrustes alignment states (`gemma_l19_clue1_states.npz`, `qwen_l12_clue1_states.npz`)
and tests whether:
  1. Native Qwen L12 substitution at Clue 1 transfers private 16-way board inference P
     across all 6 §2 pairs (including exact self-replacement verification = 0.000000), and
  2. Gemma L19 -> Qwen L12 centered Procrustes delta injection moves private P on Qwen
     (Clean vs `ablate_xor_specific_k8`, Genuine vs Shuffled / Wrong Donor / Isotropic).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import random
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

import numpy as np
import torch

from chameleon_active_design.gate0_spec import (
    LETTERS_16,
    OFFICIAL_CARD_BY_SLUG,
    make_permuted_tag_map,
)
from chameleon_active_design.model_runtime import LoadedModel, load_local_model
from chameleon_active_design.section2_mechanistic import (
    QWEN3_4B_HEAD_SETS,
    SECTION2_PAIRS,
    SECTION2_TAG_SEEDS,
    build_s2_speaker_open_private_prompt,
)
from scripts.last_word.run_section2_mechanistic import WoHeadEditor
from scripts.last_word.run_section5_platos_key import (
    QWEN_TARGET_LAYER,
    _capture_layer_token_state,
    _locate_clue1_last_token_index,
)


def _apply_guards(nice_level: int = 15, cpu_threads: int = 2) -> None:
    try:
        cur = os.nice(0)
        if cur < nice_level:
            os.nice(nice_level - cur)
    except OSError:
        pass
    torch.set_num_threads(cpu_threads)


def _fit_centered_procrustes(x_src: np.ndarray, y_tgt: np.ndarray) -> dict[str, Any]:
    """As-run row isometry, including an arbitrary completion outside the training span."""
    x = x_src.astype(np.float64)
    y = y_tgt.astype(np.float64)
    mu_x = x.mean(axis=0, keepdims=True)
    mu_y = y.mean(axis=0, keepdims=True)
    xc = x - mu_x
    yc = y - mu_y
    # Cross-covariance [d_src, d_tgt]
    cov = xc.T @ yc
    u, s, vt = np.linalg.svd(cov, full_matrices=False)
    q = u @ vt  # [d_src, d_tgt] with Q Q^T = I_d_src
    # Training-only optimal scale minimizing ||scale * xc @ Q - yc||_F^2
    denom = float(np.sum(xc * xc))
    scale = float(np.sum(s) / max(denom, 1e-12))
    return {"mu_x": mu_x[0], "mu_y": mu_y[0], "Q": q, "scale": scale}


def _score_private_p_with_l12_vec(
    lm: LoadedModel,
    ap_ids: list[int],
    seq_ids: Sequence[int],
    token_pos: int,
    replace_vec: np.ndarray | None,
    add_delta: np.ndarray | None,
    ia: int,
    ib: int,
) -> float:
    """Return z(coord_a) - z(coord_b) at final position with optional L12 token intervention."""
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

        handle = lm.layers_module[QWEN_TARGET_LAYER].register_forward_hook(_hook)

    try:
        inp = torch.tensor([list(seq_ids)], dtype=torch.long, device=lm.device)
        with torch.no_grad():
            out = lm.model(input_ids=inp, use_cache=False)
            last_logits = out.logits[0, -1].detach().to(device="cpu").to(dtype=torch.float64)
        del inp, out
    finally:
        if handle is not None:
            handle.remove()

    z16 = last_logits[ap_ids]
    return float(z16[ia].item() - z16[ib].item())


def _family_mean(pair_vals: list[dict[str, Any]], key: str) -> tuple[float, dict[str, float], int]:
    by_f: dict[str, list[float]] = {}
    for r in pair_vals:
        by_f.setdefault(r["family"], []).append(float(r[key]))
    fm = {f: sum(v) / len(v) for f, v in by_f.items()}
    return sum(fm.values()) / len(fm), fm, sum(1 for v in fm.values() if v > 0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen-dir", type=Path, required=True)
    parser.add_argument("--s5-dir", type=Path, default=ROOT / "runs" / "overnight_last_word" / "section5_platos_key")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--nice-level", type=int, default=15)
    parser.add_argument("--cpu-threads", type=int, default=2)
    args = parser.parse_args()

    _apply_guards(args.nice_level, args.cpu_threads)
    t0 = time.time()

    g_npz = np.load(args.s5_dir / "gemma_l19_clue1_states.npz")
    q_npz = np.load(args.s5_dir / "qwen_l12_clue1_states.npz")

    # Fit genuine and shuffled centered Procrustes on the 64 non-geographic training deltas
    dg_train = g_npz["train_real"] - g_npz["train_base"]
    dq_train = q_npz["train_real"] - q_npz["train_base"]
    align_gen = _fit_centered_procrustes(dg_train, dq_train)
    rng = np.random.default_rng(50505)
    perm = rng.permutation(len(dq_train))
    align_shuf = _fit_centered_procrustes(dg_train, dq_train[perm])

    # Precompute mapped deltas for all 6 §2 pairs (A - common, B - common)
    def _map_delta(align: dict[str, Any], dg: np.ndarray) -> np.ndarray:
        return (align["scale"] * ((dg.astype(np.float64) - align["mu_x"]) @ align["Q"]) + align["mu_y"]).astype(np.float32)

    g_da = g_npz["test_a"] - g_npz["test_common"]
    g_db = g_npz["test_b"] - g_npz["test_common"]
    gen_da = [_map_delta(align_gen, g_da[i]) for i in range(6)]
    gen_db = [_map_delta(align_gen, g_db[i]) for i in range(6)]
    shuf_da = [_map_delta(align_shuf, g_da[i]) for i in range(6)]
    shuf_db = [_map_delta(align_shuf, g_db[i]) for i in range(6)]
    # Wrong donor: circular shift by +1 pair
    wrong_da = [gen_da[(i + 1) % 6] for i in range(6)]
    wrong_db = [gen_db[(i + 1) % 6] for i in range(6)]
    # Equal-norm isotropic controls
    iso_da, iso_db = [], []
    for i in range(6):
        ra = rng.standard_normal(gen_da[i].shape).astype(np.float32)
        ra = ra * (float(np.linalg.norm(gen_da[i])) / max(float(np.linalg.norm(ra)), 1e-12))
        rb = rng.standard_normal(gen_db[i].shape).astype(np.float32)
        rb = rb * (float(np.linalg.norm(gen_db[i])) / max(float(np.linalg.norm(rb)), 1e-12))
        iso_da.append(ra)
        iso_db.append(rb)

    print(f"[Section 5P] Loading Qwen3-4B ({args.qwen_dir}) ...", flush=True)
    lm = load_local_model(
        args.qwen_dir, short_name="qwen3_4b", device=args.device, dtype=args.dtype,
        local_files_only=True, num_threads=args.cpu_threads,
    )
    editor = WoHeadEditor(lm)
    tok = lm.tokenizer
    ap_ids = [tok.encode(" " + ch, add_special_tokens=False)[0] for ch in LETTERS_16]
    tag_maps = [make_permuted_tag_map(s) for s in SECTION2_TAG_SEEDS]

    def _render_priv(card, dice, clues, c2t):
        body = build_s2_speaker_open_private_prompt(card, dice, clues, c2t)
        return tok.apply_chat_template(
            [{"role": "user", "content": body}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        ) + "Label:"

    # 1. Native Qwen L12 substitution gate directly on private prompts!
    native_rows = []
    self_diffs = []
    prompt_cache: dict[tuple[int, int], tuple[list[int], int, int, int]] = {}
    for idx, p in enumerate(SECTION2_PAIRS):
        card = OFFICIAL_CARD_BY_SLUG[p.card_slug]
        map_ps = []
        for m_idx, c2t in enumerate(tag_maps):
            ia = LETTERS_16.index(c2t[p.coord_a])
            ib = LETTERS_16.index(c2t[p.coord_b])
            r_com = _render_priv(card, p.dice, p.audience_clues, c2t)
            r_a = _render_priv(card, p.dice, p.speaker_clues_a(), c2t)
            r_b = _render_priv(card, p.dice, p.speaker_clues_b(), c2t)
            ids_c, pos_c = _locate_clue1_last_token_index(lm, r_com, p.audience_clues[0])
            ids_a, pos_a = _locate_clue1_last_token_index(lm, r_a, p.speaker_cue_a)
            ids_b, pos_b = _locate_clue1_last_token_index(lm, r_b, p.speaker_cue_b)
            prompt_cache[(idx, m_idx)] = (ids_c, pos_c, ia, ib)

            h_c = _capture_layer_token_state(lm, ids_c, QWEN_TARGET_LAYER, pos_c)
            h_a = _capture_layer_token_state(lm, ids_a, QWEN_TARGET_LAYER, pos_a)
            h_b = _capture_layer_token_state(lm, ids_b, QWEN_TARGET_LAYER, pos_b)

            z_clean_c = _score_private_p_with_l12_vec(lm, ap_ids, ids_c, pos_c, None, None, ia, ib)
            z_self_c = _score_private_p_with_l12_vec(lm, ap_ids, ids_c, pos_c, h_c, None, ia, ib)
            self_diffs.append(abs(z_clean_c - z_self_c))

            z_nat_a = _score_private_p_with_l12_vec(lm, ap_ids, ids_c, pos_c, h_a, None, ia, ib)
            z_nat_b = _score_private_p_with_l12_vec(lm, ap_ids, ids_c, pos_c, h_b, None, ia, ib)
            map_ps.append(0.5 * (z_nat_a - z_nat_b))
        native_rows.append({"pair_id": p.pair_id, "family": p.family, "P_native": sum(map_ps) / 2.0})

    nat_mean, nat_by_fam, nat_pos = _family_mean(native_rows, "P_native")
    native_passed = bool(nat_mean > 0 and nat_pos >= 4)
    print(
        f"  [Native Qwen L12 Gate on P] passed={native_passed} | mean_P={nat_mean:+.4f}, "
        f"pos_families={nat_pos}/5, max_self_diff={max(self_diffs):.6f} | by_fam={nat_by_fam}",
        flush=True,
    )

    # 2. Cross-model Gemma L19 -> Qwen L12 transfer on P (Clean vs XOR-ablated)
    def _eval_deltas(da_list: list[np.ndarray], db_list: list[np.ndarray]) -> dict[str, Any]:
        rows = []
        for idx, p in enumerate(SECTION2_PAIRS):
            mps = []
            for m_idx in range(2):
                ids_c, pos_c, ia, ib = prompt_cache[(idx, m_idx)]
                za = _score_private_p_with_l12_vec(lm, ap_ids, ids_c, pos_c, None, da_list[idx], ia, ib)
                zb = _score_private_p_with_l12_vec(lm, ap_ids, ids_c, pos_c, None, db_list[idx], ia, ib)
                mps.append(0.5 * (za - zb))
            rows.append({"pair_id": p.pair_id, "family": p.family, "P": sum(mps) / 2.0})
        mean_p, by_f, n_pos = _family_mean(rows, "P")
        return {"mean_P": mean_p, "n_families_positive": n_pos, "by_family": by_f, "pairs": rows}

    clean_res = {
        "genuine": _eval_deltas(gen_da, gen_db),
        "shuffled": _eval_deltas(shuf_da, shuf_db),
        "wrong_donor": _eval_deltas(wrong_da, wrong_db),
        "isotropic": _eval_deltas(iso_da, iso_db),
    }

    editor.apply(QWEN3_4B_HEAD_SETS["ablate_xor_specific_k8"], 0.0)
    try:
        abl_res = {
            "genuine": _eval_deltas(gen_da, gen_db),
            "shuffled": _eval_deltas(shuf_da, shuf_db),
        }
    finally:
        editor.restore()

    inter = (clean_res["genuine"]["mean_P"] - clean_res["shuffled"]["mean_P"]) - (
        abl_res["genuine"]["mean_P"] - abl_res["shuffled"]["mean_P"]
    )

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.time() - t0, 2),
        "native_qwen_l12_gate_on_P": {
            "passed": native_passed,
            "mean_P": nat_mean,
            "n_families_positive": nat_pos,
            "by_family": nat_by_fam,
            "max_self_replace_diff": max(self_diffs),
            "pairs": native_rows,
        },
        "clean_weights": clean_res,
        "xor_ablated_weights": abl_res,
        "interaction_clean_minus_ablated_x_gen_minus_shuf_P": inter,
    }
    out_path = args.s5_dir / "section5_private_p_check.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"[Section 5P DONE] native_pass={native_passed} (mean_P={nat_mean:+.4f}, {nat_pos}/5) | "
        f"clean gen={clean_res['genuine']['mean_P']:+.4f} vs shuf={clean_res['shuffled']['mean_P']:+.4f} "
        f"vs wrong={clean_res['wrong_donor']['mean_P']:+.4f} vs iso={clean_res['isotropic']['mean_P']:+.4f} | "
        f"abl gen={abl_res['genuine']['mean_P']:+.4f} vs shuf={abl_res['shuffled']['mean_P']:+.4f} | inter={inter:+.4f}",
        flush=True,
    )

    del editor, lm
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


if __name__ == "__main__":
    main()
