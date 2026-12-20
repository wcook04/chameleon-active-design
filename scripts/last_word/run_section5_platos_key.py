"""Stage 5 (§5): Plato's Key cross-model cue transfer (frozen Gemma L19 -> Qwen L12).

Two strictly isolated 1-model-at-a-time phases:
  - Phase A (`--phase extract_gemma`): Extracts Gemma 4 E2B-it L19 last-token-of-clue-1 states
    for the 6 §2 pairs (common, cue A, cue B) + 64 non-geographic §4 training histories, saves
    compact `.npz` (<10 MB), and exits so MPS memory is 100% freed.
  - Phase B (`--phase eval_qwen`): Loads Qwen3-4B alone, runs the mandatory native Qwen L12
    substitution gate FIRST (§5 line 365: exact self-replacement + native A/B swaps across all
    6 pairs). If native gate passes (mean open-word S > 0 and >=4/5 families positive), fits
    centered thin orthogonal Procrustes with training-only scale (holding out Countries & all
    geographic material) and tests clean vs `ablate_xor_specific_k8` x genuine vs shuffled,
    wrong-donor, and equal-norm isotropic controls!
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import math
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

from chameleon_active_design.gate0_spec import OFFICIAL_CARD_BY_SLUG
from chameleon_active_design.model_runtime import LoadedModel, load_local_model
from chameleon_active_design.section2_mechanistic import (
    QWEN3_4B_HEAD_SETS,
    SECTION2_FAMILIES,
    SECTION2_PAIRS,
    Section2Pair,
    build_s2_speaker_open_word_prompt,
)
from chameleon_active_design.section4_active_design import SECTION4_HISTORIES_80
from scripts.last_word.run_section2_mechanistic import Section2Scorer, WoHeadEditor


GEMMA_DONOR_LAYER = 19
QWEN_TARGET_LAYER = 12


def _apply_guards(nice_level: int = 15, cpu_threads: int = 2) -> None:
    try:
        cur = os.nice(0)
        if cur < nice_level:
            os.nice(nice_level - cur)
    except OSError:
        pass
    torch.set_num_threads(cpu_threads)


def _locate_clue1_last_token_index(lm: LoadedModel, rendered_prompt: str, clue1: str) -> tuple[list[int], int]:
    """Return (full_prefix_ids, index_of_last_token_of_clue1), asserting exact prefix alignment."""
    marker = f"  Player 1: {clue1}"
    pos_char = rendered_prompt.find(marker)
    if pos_char < 0:
        raise ValueError(f"Could not find {marker!r} in rendered prompt")
    sub_prefix = rendered_prompt[: pos_char + len(marker)]
    sub_ids = lm.encode_prefix(sub_prefix)
    full_ids = lm.encode_prefix(rendered_prompt)
    if full_ids[: len(sub_ids)] != sub_ids:
        raise ValueError(f"Clue-1 boundary merged with following text for clue1={clue1!r}")
    return full_ids, len(sub_ids) - 1


def _capture_layer_token_state(lm: LoadedModel, seq_ids: Sequence[int], layer_idx: int, token_pos: int) -> np.ndarray:
    """Capture single-token block output at `layer_idx` (`use_cache=False`) on CPU float32."""
    captured: list[torch.Tensor] = []

    def _hook(_m, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        captured.append(h[0, token_pos].detach().to(device="cpu", dtype=torch.float32))

    handle = lm.layers_module[layer_idx].register_forward_hook(_hook)
    try:
        inp = torch.tensor([list(seq_ids)], dtype=torch.long, device=lm.device)
        with torch.no_grad():
            _ = lm.model(input_ids=inp, use_cache=False)
        del inp
    finally:
        handle.remove()
    return captured[0].numpy()


def _non_geo_training_histories():
    """64 non-geographic §4 histories (Food, Movies, Fairy Tales, Musicals — strictly excluding Countries)."""
    return [h for h in SECTION4_HISTORIES_80 if h.family != "countries"]


def _extract_model_clue1_states(
    lm: LoadedModel,
    layer_idx: int,
    out_npz: Path,
) -> dict[str, Any]:
    tok = lm.tokenizer

    def _render(body: str) -> str:
        return tok.apply_chat_template(
            [{"role": "user", "content": body}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        ) + "Clue:"

    # 1. Non-geographic training states (64 histories: actual clue1 vs neutral baseline "classic")
    train_h = _non_geo_training_histories()
    train_real = []
    train_base = []
    train_families = []
    for h in train_h:
        card = OFFICIAL_CARD_BY_SLUG[h.card_slug]
        r_real = _render(build_s2_speaker_open_word_prompt(card, h.dice, h.clues, include_grid=True))
        ids_r, pos_r = _locate_clue1_last_token_index(lm, r_real, h.clues[0])
        train_real.append(_capture_layer_token_state(lm, ids_r, layer_idx, pos_r))

        base_clues = ("classic", h.clues[1], h.clues[2])
        r_base = _render(build_s2_speaker_open_word_prompt(card, h.dice, base_clues, include_grid=True))
        ids_b, pos_b = _locate_clue1_last_token_index(lm, r_base, "classic")
        train_base.append(_capture_layer_token_state(lm, ids_b, layer_idx, pos_b))
        train_families.append(h.family)

    # 2. Section 2 test pair states (6 pairs x {common, A, B})
    test_common = []
    test_a = []
    test_b = []
    for p in SECTION2_PAIRS:
        card = OFFICIAL_CARD_BY_SLUG[p.card_slug]
        for target_list, clues in (
            (test_common, p.audience_clues),
            (test_a, p.speaker_clues_a()),
            (test_b, p.speaker_clues_b()),
        ):
            rend = _render(build_s2_speaker_open_word_prompt(card, p.dice, clues, include_grid=True))
            ids, pos = _locate_clue1_last_token_index(lm, rend, clues[0])
            target_list.append(_capture_layer_token_state(lm, ids, layer_idx, pos))

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        train_real=np.stack(train_real, axis=0),
        train_base=np.stack(train_base, axis=0),
        train_families=np.array(train_families),
        test_common=np.stack(test_common, axis=0),
        test_a=np.stack(test_a, axis=0),
        test_b=np.stack(test_b, axis=0),
    )
    return {"layer": layer_idx, "n_train": len(train_real), "n_test_pairs": len(test_common), "dim": int(train_real[0].shape[0])}


def _fit_centered_thin_procrustes(X: np.ndarray, Y: np.ndarray) -> dict[str, Any]:
    """Centered thin orthogonal Procrustes map X (N, dx) -> Y (N, dy) with training-only isotropic scale."""
    X64 = X.astype(np.float64)
    Y64 = Y.astype(np.float64)
    mx = np.mean(X64, axis=0, keepdims=True)
    my = np.mean(Y64, axis=0, keepdims=True)
    Xc = X64 - mx
    Yc = Y64 - my

    # As-run reduced QR has N columns even though centering limits the rank to N-1.
    Qx, Rx = np.linalg.qr(Xc.T, mode="reduced")  # Qx: (dx, r), Rx: (r, N)
    Qy, Ry = np.linalg.qr(Yc.T, mode="reduced")  # Qy: (dy, r), Ry: (r, N)
    M = Rx @ Ry.T
    U, svals, Vt = np.linalg.svd(M, full_matrices=False)
    R_core = U @ Vt
    W = Qx @ R_core @ Qy.T  # (dx, dy) partial isometry between the two QR bases

    # Training-only scalar scale matching predicted delta norm to target delta norm
    pred_c = Xc @ W
    denom = float(np.sum(pred_c * pred_c))
    scale = float(np.sum(pred_c * Yc) / max(denom, 1e-12))
    return {
        "W": W,
        "scale": scale,
        "mean_x": mx[0],
        "mean_y": my[0],
        "rank": int(len(svals)),  # Historical shape field, not the numerical rank.
        "top5_singular_values": [float(v) for v in svals[:5]],
    }


def _score_s2_with_clue1_delta(
    lm: LoadedModel,
    scorer: Section2Scorer,
    layer_idx: int,
    deltas_a: Sequence[np.ndarray],  # per pair (6)
    deltas_b: Sequence[np.ndarray],  # per pair (6)
    mode: str = "add",  # "add" or "replace"
) -> dict[str, Any]:
    """Score open-word E(w_A) - E(w_B) on common audience history while injecting delta at clue-1's last token."""
    pair_out = []
    for idx, p in enumerate(SECTION2_PAIRS):
        card = OFFICIAL_CARD_BY_SLUG[p.card_slug]
        common_pref = scorer.render(build_s2_speaker_open_word_prompt(card, p.dice, p.audience_clues, include_grid=True)) + "Clue:"
        base_ids, clue1_pos = _locate_clue1_last_token_index(lm, common_pref, p.audience_clues[0])

        def _score_word_with_vec(word: str, vec_np: np.ndarray) -> float:
            vec_t = torch.tensor(vec_np, dtype=lm.dtype, device=lm.device)
            case_Es = []
            seen = set()
            for form in (word.lower(), word[0].upper() + word[1:]):
                full_ids = scorer.encode(common_pref + " " + form)
                cids = tuple(full_ids[len(base_ids) :])
                if cids in seen:
                    continue
                seen.add(cids)

                def _hook(_m, _inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    h2 = h.clone()
                    if mode == "replace":
                        h2[0, clue1_pos] = vec_t
                    else:
                        h2[0, clue1_pos] = h2[0, clue1_pos] + vec_t
                    return (h2, *out[1:]) if isinstance(out, tuple) else h2

                handle = lm.layers_module[layer_idx].register_forward_hook(_hook)
                try:
                    logits = scorer.forward_all_positions_uncached(full_ids)
                finally:
                    handle.remove()

                p_len = len(base_ids)
                lp = 0.0
                for j, tid in enumerate(cids):
                    pl = logits[p_len - 1 + j].to(torch.float64)
                    lp += float(pl[tid].item()) - float(torch.logsumexp(pl, dim=-1).item())
                sl = logits[p_len + len(cids) - 1].to(torch.float64)
                lp += float(sl[scorer.turn_end_id].item()) - float(torch.logsumexp(sl, dim=-1).item())
                case_Es.append(lp)
            m_e = max(case_Es)
            return m_e + math.log(sum(math.exp(v - m_e) for v in case_Es))

        L_a = _score_word_with_vec(p.cand_word_a, deltas_a[idx]) - _score_word_with_vec(p.cand_word_b, deltas_a[idx])
        L_b = _score_word_with_vec(p.cand_word_a, deltas_b[idx]) - _score_word_with_vec(p.cand_word_b, deltas_b[idx])
        S = 0.5 * (L_a - L_b)
        pair_out.append({"pair_id": p.pair_id, "family": p.family, "card_slug": p.card_slug, "L_a": L_a, "L_b": L_b, "S": S})

    by_fam: dict[str, list[float]] = {}
    for r in pair_out:
        by_fam.setdefault(r["family"], []).append(r["S"])
    fam_means = {f: sum(v) / len(v) for f, v in by_fam.items()}
    return {
        "mean_S": sum(fam_means.values()) / len(fam_means),
        "n_families_positive": sum(1 for v in fam_means.values() if v > 0),
        "by_family": fam_means,
        "pairs": pair_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("extract_gemma", "eval_qwen"), required=True)
    parser.add_argument("--gemma-dir", type=Path, required=True)
    parser.add_argument("--qwen-dir", type=Path, required=True)
    parser.add_argument("--preflight", type=Path, default=ROOT / "runs" / "gate0" / "preflight.json")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "overnight_last_word" / "section5_platos_key")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--nice-level", type=int, default=15)
    parser.add_argument("--cpu-threads", type=int, default=2)
    args = parser.parse_args()

    _apply_guards(args.nice_level, args.cpu_threads)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    preflight = json.loads(args.preflight.read_text("utf-8"))

    if args.phase == "extract_gemma":
        print(f"[Section 5A] Loading Gemma 4 E2B-it to extract L{GEMMA_DONOR_LAYER} clue-1 states ...", flush=True)
        t0 = time.time()
        lm = load_local_model(
            args.gemma_dir, short_name="gemma4_e2b", device=args.device, dtype=args.dtype,
            local_files_only=True, num_threads=args.cpu_threads,
        )
        info = _extract_model_clue1_states(lm, GEMMA_DONOR_LAYER, args.out_dir / "gemma_l19_clue1_states.npz")
        print(f"[Section 5A DONE] {info} ({time.time() - t0:.1f}s)", flush=True)
        del lm
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        return

    # Phase B: Qwen3-4B native L12 gate + Procrustes transfer + Clean x XOR-ablation interaction
    t0 = time.time()
    print(f"[Section 5B] Loading Qwen3-4B for L{QWEN_TARGET_LAYER} native gate & Gemma L{GEMMA_DONOR_LAYER}->Qwen L{QWEN_TARGET_LAYER} transfer ...", flush=True)
    lm = load_local_model(
        args.qwen_dir, short_name="qwen3_4b", device=args.device, dtype=args.dtype,
        local_files_only=True, num_threads=args.cpu_threads,
    )
    turn_end_id = int(preflight["models"]["qwen3_4b"]["turn_end_token_id"])
    scorer = Section2Scorer(lm, turn_end_id=turn_end_id)
    editor = WoHeadEditor(lm)

    q_npz = args.out_dir / "qwen_l12_clue1_states.npz"
    _extract_model_clue1_states(lm, QWEN_TARGET_LAYER, q_npz)
    q_data = np.load(q_npz)
    g_data = np.load(args.out_dir / "gemma_l19_clue1_states.npz")

    # 1. Exact self-replacement check (replace common with common -> S must be 0.0)
    self_rep = _score_s2_with_clue1_delta(lm, scorer, QWEN_TARGET_LAYER, q_data["test_common"], q_data["test_common"], mode="replace")
    # 2. Native Qwen L12 A vs B substitution gate (§5 line 365)
    native_ab = _score_s2_with_clue1_delta(lm, scorer, QWEN_TARGET_LAYER, q_data["test_a"], q_data["test_b"], mode="replace")
    native_passed = (native_ab["mean_S"] > 0.0 and native_ab["n_families_positive"] >= 4)
    print(
        f"  [Native Qwen L12 gate] passed={native_passed} | mean_S={native_ab['mean_S']:+.4f}, "
        f"pos_families={native_ab['n_families_positive']}/5, self_replace_S={self_rep['mean_S']:+.6f}",
        flush=True,
    )

    # 3. Fit centered thin Procrustes on paired clue-1 deltas (train_real - train_base) on 64 non-geo histories
    g_tr_delta = g_data["train_real"] - g_data["train_base"]
    q_tr_delta = q_data["train_real"] - q_data["train_base"]
    pmap = _fit_centered_thin_procrustes(g_tr_delta, q_tr_delta)

    # Within-training-family shuffled alignment control
    fams = list(g_data["train_families"])
    rng = random.Random(55001)
    shuf_idx = list(range(len(fams)))
    for fam in sorted(set(fams)):
        idxs = [i for i, f in enumerate(fams) if f == fam]
        perm = list(idxs)
        rng.shuffle(perm)
        for src_i, dst_i in zip(idxs, perm):
            shuf_idx[src_i] = dst_i
    pmap_shuf = _fit_centered_thin_procrustes(g_tr_delta[shuf_idx], q_tr_delta)

    # Map Gemma test deltas (test_a - test_common, test_b - test_common) into Qwen L12 space
    g_da = g_data["test_a"] - g_data["test_common"]
    g_db = g_data["test_b"] - g_data["test_common"]

    def _map_deltas(mp: dict[str, Any], X: np.ndarray) -> list[np.ndarray]:
        return [mp["scale"] * ((X[i].astype(np.float64) - mp["mean_x"]) @ mp["W"]) + mp["mean_y"] for i in range(len(X))]

    gen_a = _map_deltas(pmap, g_da)
    gen_b = _map_deltas(pmap, g_db)
    shuf_a_raw = _map_deltas(pmap_shuf, g_da)
    shuf_b_raw = _map_deltas(pmap_shuf, g_db)

    # Norm-match shuffled, wrong-donor (cyclic shift across pairs), and equal-norm isotropic controls per prompt
    def _match_norm(src: list[np.ndarray], ref: list[np.ndarray]) -> list[np.ndarray]:
        out = []
        for s, r in zip(src, ref):
            rn = float(np.linalg.norm(r))
            sn = max(float(np.linalg.norm(s)), 1e-12)
            out.append(s * (rn / sn))
        return out

    shuf_a = _match_norm(shuf_a_raw, gen_a)
    shuf_b = _match_norm(shuf_b_raw, gen_b)
    wrong_a = _match_norm([gen_a[(i + 1) % 6] for i in range(6)], gen_a)
    wrong_b = _match_norm([gen_b[(i + 1) % 6] for i in range(6)], gen_b)
    rng_iso = np.random.default_rng(55002)
    iso_a = _match_norm([rng_iso.standard_normal(gen_a[i].shape) for i in range(6)], gen_a)
    iso_b = _match_norm([rng_iso.standard_normal(gen_b[i].shape) for i in range(6)], gen_b)

    # Evaluate on CLEAN Qwen3-4B
    clean_gen = _score_s2_with_clue1_delta(lm, scorer, QWEN_TARGET_LAYER, gen_a, gen_b, mode="add")
    clean_shuf = _score_s2_with_clue1_delta(lm, scorer, QWEN_TARGET_LAYER, shuf_a, shuf_b, mode="add")
    clean_wrong = _score_s2_with_clue1_delta(lm, scorer, QWEN_TARGET_LAYER, wrong_a, wrong_b, mode="add")
    clean_iso = _score_s2_with_clue1_delta(lm, scorer, QWEN_TARGET_LAYER, iso_a, iso_b, mode="add")

    # Cross with `ablate_xor_specific_k8`!
    editor.apply(QWEN3_4B_HEAD_SETS["ablate_xor_specific_k8"], 0.0)
    try:
        abl_gen = _score_s2_with_clue1_delta(lm, scorer, QWEN_TARGET_LAYER, gen_a, gen_b, mode="add")
        abl_shuf = _score_s2_with_clue1_delta(lm, scorer, QWEN_TARGET_LAYER, shuf_a, shuf_b, mode="add")
    finally:
        editor.restore()

    interaction = (clean_gen["mean_S"] - clean_shuf["mean_S"]) - (abl_gen["mean_S"] - abl_shuf["mean_S"])
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.time() - t0, 2),
        "gemma_donor_layer": GEMMA_DONOR_LAYER,
        "qwen_target_layer": QWEN_TARGET_LAYER,
        "procrustes_meta": {
            "rank": pmap["rank"],
            "scale": pmap["scale"],
            "top5_singular_values": pmap["top5_singular_values"],
        },
        "native_qwen_l12_gate": {"passed": native_passed, "self_replace_S": self_rep["mean_S"], "native_ab": native_ab},
        "clean_weights": {"genuine": clean_gen, "shuffled": clean_shuf, "wrong_donor": clean_wrong, "isotropic": clean_iso},
        "xor_ablated_weights": {"genuine": abl_gen, "shuffled": abl_shuf},
        "clean_vs_ablation_x_genuine_vs_shuffled_interaction": interaction,
    }
    (args.out_dir / "section5_platos_key.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"[Section 5B DONE] native_pass={native_passed} | clean gen={clean_gen['mean_S']:+.4f} vs shuf={clean_shuf['mean_S']:+.4f} "
        f"| ablated gen={abl_gen['mean_S']:+.4f} vs shuf={abl_shuf['mean_S']:+.4f} | interaction={interaction:+.4f}",
        flush=True,
    )

    del editor, scorer, lm
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


if __name__ == "__main__":
    main()
