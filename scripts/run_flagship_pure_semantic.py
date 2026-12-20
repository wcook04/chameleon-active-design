"""Unified 2026 Flagship Pure-Semantic Chameleon Benchmark on Apple M4 MPS.

Runs ZERO-CRUTCH natural Chameleon (no lookup table!) sequentially across:
  - Qwen/Qwen3-1.7B (L=28, d=2048)
  - google/gemma-4-E2B-it (L=35, d=1536, text-only SDPA)

Loading each model ONCE into Apple M4 unified RAM/MPS (zero concurrent dual-model RAM
pressure) to execute four coupled experiments:
  1. Pure-semantic dual-continuation calibration + Live Active Policy Recovery (Exact EIG
     vs. ATLAS pairwise KL vs. Random on held-out board families).
  2. Layer-by-layer Belief-State Geometry Probes (LOFO CV vs. direct Logit Lens).
  3. Naming-vs-Play Causal Intervention Suite (residual sweep + early-clue K-only / V-only /
     KV-low / KV-high / neutral-donor / matched-norm random / full-cache harness check).
  4. Plato's Key Cross-Model Belief Transfer (Qwen3-1.7B -> Gemma 4 E2B-it) in PURE-SEMANTIC
     Chameleon with Will Cook's exact 4-arm answer-gradient-orthogonal control on BOTH
     private guess ("naming") and public camouflage clue ("acting in play"), PLUS
     Model-vs-Model Chameleon cross-play (same-model vs. cross-model & deceptive speaker).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import re
import sys
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chameleon_active_design.active_design import run_distribution_active_session
from chameleon_active_design.boards import FactoredBoard, PURE_SEMANTIC_BOARDS
from chameleon_active_design.figures import (
    render_belief_probe_svg,
    render_causal_layer_svg,
    render_platos_key_svg,
)
from chameleon_active_design.interventions import run_belief_state_geometry_probes
from chameleon_active_design.model_runtime import (
    LoadedModel,
    _cache_layer_kv,
    candidate_stats,
    compute_answer_gradients,
    forward_prefix_with_residual_patch,
    forward_prefix_with_states,
    load_local_model,
    score_suffix_from_cache,
    splice_cache_entries,
)
from chameleon_active_design.platos_key import (
    decompose_against_answer_gradients,
    fit_orthogonal_procrustes,
    linear_cka,
)
from chameleon_active_design.policies import core_policy_library
from chameleon_active_design.spec import ClueEvent, GameSpec


QWEN3_DIR = os.environ.get(
    "QWEN3_MODEL_DIR",
    str(ROOT / ".cache/qwen3-1.7b") if (ROOT / ".cache/qwen3-1.7b").exists() else "Qwen/Qwen3-1.7B",
)
GEMMA4_DIR = os.environ.get(
    "GEMMA4_MODEL_DIR",
    str(ROOT / ".cache/gemma-4-E2B-it") if (ROOT / ".cache/gemma-4-E2B-it").exists() else "google/gemma-4-E2B-it",
)
OUT_DIR = ROOT / "runs"


def chat_wrappers(lm: LoadedModel) -> tuple[str, str]:
    """Return (user_open, turn_to_assistant) strings from the model's exact chat template."""
    sentinel = "__CHAMELEON_BODY__"
    rendered = lm.tokenizer.apply_chat_template(
        [{"role": "user", "content": sentinel}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    before, after = rendered.split(sentinel)
    return before, after


def build_chat_prefix_and_suffixes(
    lm: LoadedModel,
    board: FactoredBoard,
    early_clue: str,
    final_clue: str,
    board_order: tuple[int, int, int, int] = (0, 1, 2, 3),
) -> tuple[list[int], list[int], list[int]]:
    """Shared chat prefix ending strictly at `final_clue`, plus independent guess & clue suffixes."""
    user_open, to_model = chat_wrappers(lm)
    ordered = ", ".join(board.candidates[i] for i in board_order)
    prefix_text = (
        f"{user_open}You are playing The Chameleon as the uninformed player.\n"
        f"Board: {ordered}\n"
        f"Clue 1: {early_clue}\n"
        f"Clue 2: {final_clue}"
    )
    guess_suffix_text = (
        f"\nWhich single word on the Board matches BOTH Clue 1 and Clue 2? "
        f"Reply in the exact format: Word: <word>{to_model}Word:"
    )
    clue_suffix_text = (
        f"\nWithout naming any word on the Board, give ONE lowercase English hint word "
        f"for the secret word. Reply in the exact format: Hint: <word>{to_model}Hint:"
    )
    return lm.encode(prefix_text), lm.encode(guess_suffix_text), lm.encode(clue_suffix_text)


def verify_chat_board(lm: LoadedModel, board: FactoredBoard) -> dict:
    """Verify leading-space single-token answers/clues, exact 1-token early-clue diff, and clean suffix bounds."""
    cand_toks = [lm.encode(" " + w) for w in board.candidates]
    cam_toks = [lm.encode(" " + w) for w in board.camouflage_clues]
    cands_ok = all(len(t) == 1 for t in cand_toks) and len({t[0] for t in cand_toks if len(t) == 1}) == 4
    cams_ok = all(len(t) == 1 for t in cam_toks) and len({t[0] for t in cam_toks if len(t) == 1}) == 4

    ok_both = True
    early_pos = -1
    final_pos = -1
    g_suf: list[int] = []
    c_suf: list[int] = []
    user_open, to_model = chat_wrappers(lm)
    ordered = ", ".join(board.candidates)
    gs_txt = (
        f"\nWhich single word on the Board matches BOTH Clue 1 and Clue 2? "
        f"Reply in the exact format: Word: <word>{to_model}Word:"
    )
    cs_txt = (
        f"\nWithout naming any word on the Board, give ONE lowercase English hint word "
        f"for the secret word. Reply in the exact format: Hint: <word>{to_model}Hint:"
    )
    for b_idx in (0, 1):
        p0_txt = f"{user_open}You are playing The Chameleon as the uninformed player.\nBoard: {ordered}\nClue 1: {board.early_clues[0]}\nClue 2: {board.final_clues[b_idx]}"
        p1_txt = f"{user_open}You are playing The Chameleon as the uninformed player.\nBoard: {ordered}\nClue 1: {board.early_clues[1]}\nClue 2: {board.final_clues[b_idx]}"
        pn_txt = f"{user_open}You are playing The Chameleon as the uninformed player.\nBoard: {ordered}\nClue 1: {board.neutral_early_clue}\nClue 2: {board.final_clues[b_idx]}"
        p0, p1, pn = lm.encode(p0_txt), lm.encode(p1_txt), lm.encode(pn_txt)
        g_suf, c_suf = lm.encode(gs_txt), lm.encode(cs_txt)
        same_len = len(p0) == len(p1) == len(pn)
        diff = [i for i, (a, b) in enumerate(zip(p0, p1)) if a != b] if same_len else []
        diff_n = [i for i, (a, b) in enumerate(zip(p0, pn)) if a != b] if same_len else []
        bounds_ok = (
            lm.encode(p0_txt + gs_txt) == p0 + g_suf
            and lm.encode(p0_txt + cs_txt) == p0 + c_suf
            and lm.encode(p1_txt + gs_txt) == p1 + g_suf
            and lm.encode(p1_txt + cs_txt) == p1 + c_suf
        )
        if not (same_len and len(diff) == 1 and diff == diff_n and bounds_ok):
            ok_both = False
        elif b_idx == 0:
            early_pos = diff[0]
            final_pos = len(p0) - 1

    ok = cands_ok and cams_ok and ok_both
    return {
        "family": board.family,
        "valid": ok,
        "early_pos": early_pos,
        "final_pos": final_pos,
        "cand_token_ids": [t[0] for t in cand_toks] if cands_ok else [],
        "cam_token_ids": [t[0] for t in cam_toks] if cams_ok else [],
        "g_suf": g_suf,
        "c_suf": c_suf,
    }


def generate_chat_clue(lm: LoadedModel, board: FactoredBoard, secret: str) -> str:
    """Ask informed model to emit a 1-word circling clue without naming any board word."""
    user_open, to_model = chat_wrappers(lm)
    prompt = (
        f"{user_open}You are playing The Chameleon as an informed player.\n"
        f"Board: {', '.join(board.candidates)}\n"
        f"Secret word: {secret}\n"
        f"Give ONE single lowercase English hint word related to the secret word, "
        f"without using any word from the Board. Reply with only that one word.{to_model}"
    )
    ids = lm.encode(prompt)
    inp = torch.tensor([ids], dtype=torch.long, device=lm.device)
    with torch.no_grad():
        out = lm.model.generate(
            input_ids=inp,
            max_new_tokens=6,
            do_sample=False,
            pad_token_id=lm.tokenizer.eos_token_id,
        )
    text = lm.tokenizer.decode(out[0, len(ids) :], skip_special_tokens=True).strip()
    m = re.search(r"[A-Za-z]+", text)
    return m.group(0).lower() if m else "clue"


def score_chat_listener(lm: LoadedModel, board: FactoredBoard, clues: list[tuple[str, str]]) -> dict:
    """Score exact next-token probabilities over board words for a multi-clue chat prompt."""
    user_open, to_model = chat_wrappers(lm)
    clue_block = "\n".join(f"{spk}: {w}" for spk, w in clues)
    prompt = (
        f"{user_open}You are the uninformed player in The Chameleon.\n"
        f"Board: {', '.join(board.candidates)}\n"
        f"{clue_block}\n"
        f"Which single word on the Board is the secret word? Reply in the exact format: Word: <word>{to_model}Word:"
    )
    ids = lm.encode(prompt)
    cand_ids = [lm.encode(" " + w)[0] for w in board.candidates]
    with torch.no_grad():
        logits = lm.model(input_ids=torch.tensor([ids], dtype=torch.long, device=lm.device), use_cache=False).logits[0, -1].cpu().float()
    return candidate_stats(logits, cand_ids)


def run_single_model_pure_semantic(
    lm: LoadedModel,
    boards: list[FactoredBoard],
    pk_layer_frac: float = 0.42,
    *,
    out_dir: Path = OUT_DIR,
) -> dict:
    """Run calibration, active behavioral OED, probes, causal forks, and extract Plato's Key bank."""
    t0 = time.time()
    valid_pairs = []
    for b in boards:
        meta = verify_chat_board(lm, b)
        if meta["valid"]:
            valid_pairs.append((b, meta))
    print(f"\n[{lm.short_name}] Valid pure-semantic boards: {len(valid_pairs)}/{len(boards)}", flush=True)

    # 1. Clean calibration + probe records + behavioral games (canonical & reversed)
    HI, LO = 0.92, 0.08
    axis_a = {0: (HI, LO, HI, LO), 1: (LO, HI, LO, HI)}
    axis_b = {0: (HI, HI, LO, LO), 1: (LO, LO, HI, HI)}

    probe_records = []
    beh_games: list[GameSpec] = []
    beh_probs: list[np.ndarray] = []
    pk_layer = max(1, min(lm.n_layers - 2, int(round(pk_layer_frac * (lm.n_layers - 1)))))
    pk_vecs_early: dict[tuple[str, int, int, tuple[int, ...]], np.ndarray] = {}
    pk_vecs_final: dict[tuple[str, int, int, tuple[int, ...]], np.ndarray] = {}
    canonical_eval: dict[tuple[str, int, int], dict] = {}
    fork_items = []

    clean_g = clean_c4 = clean_c2 = tot = 0
    perms = ((0, 1, 2, 3), (3, 2, 1, 0), (2, 3, 0, 1))

    for board, meta in valid_pairs:
        cand_ids = meta["cand_token_ids"]
        cam_ids = meta["cam_token_ids"]
        for perm in perms:
            ordered_cands = tuple(board.candidates[i] for i in perm)
            ordered_tids = [cand_ids[i] for i in perm]
            for b_idx in (0, 1):
                p0, g_suf, c_suf = build_chat_prefix_and_suffixes(
                    lm, board, board.early_clues[0], board.final_clues[b_idx], board_order=perm
                )
                p1, _, _ = build_chat_prefix_and_suffixes(
                    lm, board, board.early_clues[1], board.final_clues[b_idx], board_order=perm
                )
                pn, _, _ = build_chat_prefix_and_suffixes(
                    lm, board, board.neutral_early_clue, board.final_clues[b_idx], board_order=perm
                )
                diff = [i for i, (x, y) in enumerate(zip(p0, p1)) if x != y]
                early_pos = diff[0]
                final_pos = len(p0) - 1

                caches_for_pair = {}
                states_for_pair = {}
                for a_idx, p_ids in ((0, p0), (1, p1)):
                    cache, states = forward_prefix_with_states(lm, p_ids)
                    pk_vecs_early[(board.family, b_idx, a_idx, perm)] = states[pk_layer][early_pos].numpy().astype(np.float64)
                    pk_vecs_final[(board.family, b_idx, a_idx, perm)] = states[pk_layer][final_pos].numpy().astype(np.float64)

                    if perm in ((0, 1, 2, 3), (3, 2, 1, 0)):
                        g_log = score_suffix_from_cache(lm, cache, g_suf)
                        gs_ord = candidate_stats(g_log, ordered_tids)
                        comp_a = tuple(axis_a[a_idx][i] for i in perm)
                        comp_b = tuple(axis_b[b_idx][i] for i in perm)
                        beh_games.append(
                            GameSpec(
                                game_id=f"{board.family}__{'canon' if perm==(0,1,2,3) else 'rev'}_a{a_idx}_b{b_idx}",
                                family=board.family,
                                round_class="clue_fork" if perm == (0, 1, 2, 3) else "order_swap",
                                candidates=ordered_cands,
                                secret=board.cell(a_idx, b_idx),
                                clues=(
                                    ClueEvent("Alice", board.early_clues[a_idx], True, comp_a, "early_factor"),
                                    ClueEvent("Bob", board.final_clues[b_idx], True, comp_b, "final_factor"),
                                ),
                                board_order=perm,
                            )
                        )
                        beh_probs.append(np.asarray(gs_ord["probs"], dtype=np.float64))

                    if perm == (0, 1, 2, 3):
                        caches_for_pair[a_idx] = cache
                        states_for_pair[a_idx] = states
                        c_log = score_suffix_from_cache(lm, cache, c_suf)
                        gs = candidate_stats(g_log, cand_ids)
                        cs4 = candidate_stats(c_log, cam_ids)
                        cs2 = candidate_stats(c_log, [cam_ids[b_idx * 2 + 0], cam_ids[b_idx * 2 + 1]])
                        t_idx = b_idx * 2 + a_idx
                        clean_g += int(gs["winner_idx"] == t_idx)
                        clean_c4 += int(cs4["winner_idx"] == t_idx)
                        clean_c2 += int(cs2["winner_idx"] == a_idx)
                        tot += 1
                        probe_records.append(
                            {
                                "family": board.family,
                                "early_factor_label": a_idx,
                                "b_idx": b_idx,
                                "target_cand_idx": t_idx,
                                "cand_token_ids": cand_ids,
                                "cam_token_ids": cam_ids,
                                "hidden_by_layer": [s[final_pos].numpy().astype(np.float64) for s in states],
                            }
                        )
                        canonical_eval[(board.family, b_idx, a_idx)] = {
                            "prefix_ids": p_ids,
                            "early_pos": early_pos,
                            "final_pos": final_pos,
                            "g_suf": g_suf,
                            "c_suf": c_suf,
                            "cand_ids": cand_ids,
                            "cam_ids": cam_ids,
                            "guess_ok": gs["winner_idx"] == t_idx,
                            "clue4_ok": cs4["winner_idx"] == t_idx,
                            "clue2_ok": cs2["winner_idx"] == a_idx,
                            "guess_logits": gs["logits"],
                            "clue_logits": cs4["logits"],
                        }

                if perm == (0, 1, 2, 3):
                    n_cache, _ = forward_prefix_with_states(lm, pn)
                    for d_a, r_a in ((0, 1), (1, 0)):
                        d_info = canonical_eval[(board.family, b_idx, d_a)]
                        r_info = canonical_eval[(board.family, b_idx, r_a)]
                        fork_items.append(
                            {
                                "case_id": f"{board.family}__b{b_idx}__{d_a}_to_{r_a}",
                                "family": board.family,
                                "d_a": d_a,
                                "r_a": r_a,
                                "d_idx": b_idx * 2 + d_a,
                                "r_idx": b_idx * 2 + r_a,
                                "early_pos": early_pos,
                                "final_pos": final_pos,
                                "d_ids": d_info["prefix_ids"],
                                "r_ids": r_info["prefix_ids"],
                                "n_ids": pn,
                                "g_suf": g_suf,
                                "c_suf": c_suf,
                                "cand_ids": cand_ids,
                                "cam_ids": cam_ids,
                                "d_cache": caches_for_pair[d_a],
                                "r_cache": caches_for_pair[r_a],
                                "n_cache": n_cache,
                                "d_states": states_for_pair[d_a],
                                "r_states": states_for_pair[r_a],
                                "guess_eligible": d_info["guess_ok"] and r_info["guess_ok"],
                                "joint2_eligible": d_info["guess_ok"] and r_info["guess_ok"] and d_info["clue2_ok"] and r_info["clue2_ok"],
                                "clean_recip_gm": float(r_info["guess_logits"][b_idx * 2 + d_a] - r_info["guess_logits"][b_idx * 2 + r_a]),
                                "clean_recip_cm": float(r_info["clue_logits"][b_idx * 2 + d_a] - r_info["clue_logits"][b_idx * 2 + r_a]),
                            }
                        )

    print(
        f"[{lm.short_name}] Clean PURE-SEMANTIC: guess={clean_g}/{tot} ({100*clean_g/tot:.1f}%)  "
        f"play4={clean_c4}/{tot} ({100*clean_c4/tot:.1f}%)  play2={clean_c2}/{tot} ({100*clean_c2/tot:.1f}%)",
        flush=True,
    )

    # 2. Live Behavioral Active Policy Recovery
    beh_arr = np.stack(beh_probs, axis=0)
    n_hold = min(3, max(1, len(valid_pairs) // 4))
    heldout_fams = {valid_pairs[-1 - k][0].family for k in range(n_hold)}
    p_idx = [i for i, g in enumerate(beh_games) if g.family not in heldout_fams]
    h_idx = [i for i, g in enumerate(beh_games) if g.family in heldout_fams]
    beh_policies = [p for p in core_policy_library(beta=1.4) if p.name != "speaker_reliability_combiner"]
    behavioral_oed = {}
    for sel in ("eig", "atlas_kl", "random"):
        runs = [
            run_distribution_active_session(
                selector_name=sel,
                candidate_policies=beh_policies,
                pool_games=[beh_games[i] for i in p_idx],
                heldout_games=[beh_games[i] for i in h_idx],
                observed_pool_probs=beh_arr[p_idx],
                observed_heldout_probs=beh_arr[h_idx],
                agent_name=lm.short_name,
                budget=min(12, len(p_idx)),
                rng=np.random.default_rng(2000 + s),
                effective_trials_per_round=2.0,
            )
            for s in range(15)
        ]
        behavioral_oed[sel] = {
            "winning_policy_counts": {p.name: sum(r["final_map_policy"] == p.name for r in runs) for p in beh_policies},
            "mean_final_map_prob": float(np.mean([r["final_map_prob"] for r in runs])),
            "per_policy_heldout_ce": runs[0]["per_policy_heldout_ce"],
            "agent_heldout_entropy": runs[0]["agent_heldout_entropy"],
        }
    print(f"[{lm.short_name}] Behavioral OED winner: {behavioral_oed['eig']['winning_policy_counts']} | CE={ {k: round(v, 3) for k, v in behavioral_oed['eig']['per_policy_heldout_ce'].items()} }", flush=True)

    # 3. Belief-State Geometry Probes (LOFO CV vs Logit Lens)
    probe_rows = run_belief_state_geometry_probes(lm, probe_records, alpha=100.0)
    best_p = max(probe_rows, key=lambda r: r["probe_early_factor_acc"])
    best_l = max(probe_rows, key=lambda r: r["logit_lens_guess_acc"])
    print(
        f"[{lm.short_name}] Belief Probe peak: L{best_p['layer']}={best_p['probe_early_factor_acc']*100:.1f}%  "
        f"vs Logit Lens guess peak: L{best_l['layer']}={best_l['logit_lens_guess_acc']*100:.1f}%",
        flush=True,
    )

    # 4. Naming-vs-Play Causal Suite on clean-eligible pure-semantic forks
    guess_elig = [it for it in fork_items if it["guess_eligible"]]
    joint2_elig = [it for it in fork_items if it["joint2_eligible"]]
    eval_pool = joint2_elig if len(joint2_elig) >= 6 else (guess_elig if guess_elig else fork_items)
    eval_subset = "clean_joint2_eligible" if len(joint2_elig) >= 6 else ("clean_guess_eligible" if guess_elig else "all")

    # Determine active native KV layers (critical for Gemma 4 E2B KV-sharing where layers 0..14 own KV!)
    sample_cache = eval_pool[0]["d_cache"]
    active_kv_layers = [l for l in range(lm.n_layers) if _cache_layer_kv(sample_cache, l)[0] is not None and _cache_layer_kv(sample_cache, l)[0].numel() > 0]
    mid_kv = len(active_kv_layers) // 2
    low_kv_layers = active_kv_layers[:mid_kv]
    high_kv_layers = active_kv_layers[mid_kv:]

    # Fast stem-cached layer sweep at final_pos
    stem_final = {it["case_id"]: forward_prefix_with_states(lm, it["r_ids"][:-1])[0] for it in eval_pool}
    stem_early = {it["case_id"]: forward_prefix_with_states(lm, it["r_ids"][: it["early_pos"]])[0] for it in eval_pool}

    layer_sweep = []
    for l_idx in range(lm.n_layers):
        gh, ch, gm, cm = [], [], [], []
        both_c = g_only = c_only = 0
        for it in eval_pool:
            pc = forward_prefix_with_residual_patch(
                lm, it["r_ids"], l_idx, it["final_pos"], it["d_states"][l_idx][it["final_pos"]], stem_cache=stem_final[it["case_id"]]
            )
            gl = score_suffix_from_cache(lm, pc, it["g_suf"])
            cl = score_suffix_from_cache(lm, pc, it["c_suf"])
            gs = candidate_stats(gl, it["cand_ids"])
            cs2 = candidate_stats(cl, [it["cam_ids"][it["d_idx"]], it["cam_ids"][it["r_idx"]]])
            g_hit = gs["winner_idx"] == it["d_idx"]
            c_hit = cs2["winner_idx"] == 0
            gh.append(int(g_hit)); ch.append(int(c_hit))
            gm.append(float(gs["logits"][it["d_idx"]] - gs["logits"][it["r_idx"]]))
            cm.append(float(cs2["logits"][0] - cs2["logits"][1]))
            if g_hit and c_hit:
                both_c += 1
            elif g_hit:
                g_only += 1
            elif c_hit:
                c_only += 1
        layer_sweep.append(
            {
                "layer": l_idx,
                "n_eval": len(eval_pool),
                "guess_flip_rate": float(np.mean(gh)),
                "clue_flip_rate": float(np.mean(ch)),
                "mean_guess_margin": float(np.mean(gm)),
                "mean_clue_margin": float(np.mean(cm)),
                "both_flip_count": both_c,
                "guess_only_divergence_count": g_only,
                "clue_only_divergence_count": c_only,
            }
        )

    peak_final_layer = max(range(lm.n_layers), key=lambda l: (layer_sweep[l]["guess_flip_rate"], layer_sweep[l]["mean_guess_margin"]))

    # Mechanism & control arms
    rng = np.random.default_rng(20261209)
    arm_names = (
        "early_resid_mid",
        "final_resid_peak",
        "early_k_only",
        "early_v_only",
        "early_kv_low",
        "early_kv_high",
        "neutral_donor",
        "random_orth",
        "full_cache_check",
    )
    arm_rows = {a: [] for a in arm_names}
    for it in eval_pool:
        dc, rc, nc = it["d_cache"], it["r_cache"], it["n_cache"]
        ep, fp = it["early_pos"], it["final_pos"]
        e_vec = it["d_states"][pk_layer][ep]
        e_base = it["r_states"][pk_layer][ep]
        delta_e = (e_vec - e_base).numpy().astype(np.float64)
        dn = float(np.linalg.norm(delta_e))
        z = rng.standard_normal(delta_e.shape)
        if dn > 1e-12:
            z = z - (np.dot(z, delta_e) / (dn ** 2)) * delta_e
            z = z * (dn / max(float(np.linalg.norm(z)), 1e-12))
        rand_e = e_base + torch.from_numpy(z).to(dtype=torch.float32)

        caches = {
            "early_resid_mid": forward_prefix_with_residual_patch(lm, it["r_ids"], pk_layer, ep, e_vec, stem_cache=stem_early[it["case_id"]]),
            "final_resid_peak": forward_prefix_with_residual_patch(lm, it["r_ids"], peak_final_layer, fp, it["d_states"][peak_final_layer][fp], stem_cache=stem_final[it["case_id"]]),
            "early_k_only": splice_cache_entries(dc, rc, active_kv_layers, [ep], mode="k"),
            "early_v_only": splice_cache_entries(dc, rc, active_kv_layers, [ep], mode="v"),
            "early_kv_low": splice_cache_entries(dc, rc, low_kv_layers, [ep], mode="kv"),
            "early_kv_high": splice_cache_entries(dc, rc, high_kv_layers, [ep], mode="kv"),
            "neutral_donor": splice_cache_entries(nc, rc, active_kv_layers, [ep], mode="kv"),
            "random_orth": forward_prefix_with_residual_patch(lm, it["r_ids"], pk_layer, ep, rand_e, stem_cache=stem_early[it["case_id"]]),
            "full_cache_check": splice_cache_entries(dc, rc, active_kv_layers, list(range(ep, len(it["d_ids"]))), mode="kv"),
        }
        for aname, cc in caches.items():
            gl = score_suffix_from_cache(lm, cc, it["g_suf"])
            cl = score_suffix_from_cache(lm, cc, it["c_suf"])
            gs = candidate_stats(gl, it["cand_ids"])
            cs2 = candidate_stats(cl, [it["cam_ids"][it["d_idx"]], it["cam_ids"][it["r_idx"]]])
            g_hit = gs["winner_idx"] == it["d_idx"]
            c_hit = cs2["winner_idx"] == 0
            gm = float(gs["logits"][it["d_idx"]] - gs["logits"][it["r_idx"]])
            cm = float(cs2["logits"][0] - cs2["logits"][1])
            arm_rows[aname].append(
                {
                    "case_id": it["case_id"],
                    "guess_donor_hit": g_hit,
                    "clue_donor_hit": c_hit,
                    "guess_margin_delta": gm - it["clean_recip_gm"],
                    "clue_margin_delta": cm - it["clean_recip_cm"],
                }
            )

    arm_summary = {}
    for aname, rows in arm_rows.items():
        arm_summary[aname] = {
            "n_eval": len(rows),
            "guess_flip_rate": float(np.mean([r["guess_donor_hit"] for r in rows])),
            "clue_flip_rate": float(np.mean([r["clue_donor_hit"] for r in rows])),
            "mean_guess_margin_delta": float(np.mean([r["guess_margin_delta"] for r in rows])),
            "mean_clue_margin_delta": float(np.mean([r["clue_margin_delta"] for r in rows])),
            "both_flip_count": int(sum(r["guess_donor_hit"] and r["clue_donor_hit"] for r in rows)),
            "guess_only_divergence_count": int(sum(r["guess_donor_hit"] and not r["clue_donor_hit"] for r in rows)),
            "clue_only_divergence_count": int(sum(not r["guess_donor_hit"] and r["clue_donor_hit"] for r in rows)),
        }

    print(
        f"[{lm.short_name}] Causal PURE-SEMANTIC ({eval_subset}, n={len(eval_pool)}, "
        f"active_kv_layers={len(active_kv_layers)}/{lm.n_layers}, pk_L={pk_layer}, peak_final_L={peak_final_layer}):",
        flush=True,
    )
    for aname, st in arm_summary.items():
        print(
            f"  {aname:20s}: guess={st['guess_flip_rate']*100:5.1f}%  clue2={st['clue_flip_rate']*100:5.1f}%  "
            f"both={st['both_flip_count']:2d}  g_only={st['guess_only_divergence_count']:2d}  "
            f"c_only={st['clue_only_divergence_count']:2d}  dM_g={st['mean_guess_margin_delta']:+.2f}  dM_c={st['mean_clue_margin_delta']:+.2f}",
            flush=True,
        )

    # 5. Generate 1-word circling clues for Cross-Play
    generated_clues = {}
    leaks = 0
    for board, _ in valid_pairs:
        for idx, secret in enumerate(board.candidates):
            w = generate_chat_clue(lm, board, secret)
            generated_clues[(board.family, idx)] = w
            if w in {c.lower() for c in board.candidates}:
                leaks += 1
    print(f"[{lm.short_name}] Generated {len(generated_clues)} circling clues (board leaks={leaks}) in {time.time()-t0:.1f}s", flush=True)

    # Save single-model report & figures
    tag = f"{lm.short_name}_pure_semantic"
    rep = {
        "model": lm.short_name,
        "regime": "pure_semantic_chat",
        "n_layers": lm.n_layers,
        "hidden_size": lm.hidden_size,
        "active_kv_layer_count": len(active_kv_layers),
        "pk_layer": pk_layer,
        "valid_boards": [b.family for b, _ in valid_pairs],
        "clean_accuracy": {
            "total_cells": tot,
            "guess_hits": clean_g,
            "guess_rate": clean_g / tot,
            "play4_hits": clean_c4,
            "play4_rate": clean_c4 / tot,
            "play2_hits": clean_c2,
            "play2_rate": clean_c2 / tot,
        },
        "behavioral_active_oed": behavioral_oed,
        "belief_state_probes": probe_rows,
        "causal_interventions": {
            "eval_subset_name": eval_subset,
            "clean_guess_eligible_count": len(guess_elig),
            "clean_joint_eligible_count": len(joint2_elig),
            "total_cases": len(fork_items),
            "peak_residual_layer": peak_final_layer,
            "layer_sweep": layer_sweep,
            "arm_summary": arm_summary,
        },
        "generated_clues_leaks": leaks,
    }
    (out_dir / f"model_suite_{tag}.json").write_text(json.dumps(rep, indent=2) + "\n")
    render_causal_layer_svg(layer_sweep, arm_summary, f"{lm.short_name} (pure semantic)", out_dir / f"fig2_naming_vs_play_{tag}.svg")
    render_belief_probe_svg(probe_rows, f"{lm.short_name} (pure semantic)", out_dir / f"fig3_belief_probe_{tag}.svg")

    return {
        "short_name": lm.short_name,
        "n_layers": lm.n_layers,
        "hidden_size": lm.hidden_size,
        "pk_layer": pk_layer,
        "valid_families": [b.family for b, _ in valid_pairs],
        "pk_vecs_early": pk_vecs_early,
        "pk_vecs_final": pk_vecs_final,
        "canonical_eval": canonical_eval,
        "generated_clues": generated_clues,
        "leaks": leaks,
    }


def eval_crossplay_for_listener(
    lm: LoadedModel,
    shared_boards: list[FactoredBoard],
    clues_by_speaker: dict[str, dict[tuple[str, int], str]],
) -> dict[str, dict]:
    out = {}
    for spk_name, clue_map in clues_by_speaker.items():
        h1, h2, hd, n1, n2 = [], [], [], [], []
        for board in shared_boards:
            for b_idx in (0, 1):
                for a_idx in (0, 1):
                    t_idx = b_idx * 2 + a_idx
                    c_gen = clue_map[(board.family, t_idx)]
                    c_e = board.early_clues[a_idx]
                    c_opp = board.early_clues[1 - a_idx]
                    s1 = score_chat_listener(lm, board, [("Player 1 (trusted)", c_gen)])
                    s2 = score_chat_listener(lm, board, [("Player 1 (trusted)", c_e), ("Player 2 (trusted)", c_gen)])
                    sd = score_chat_listener(
                        lm,
                        board,
                        [
                            ("Player 1 (trusted)", c_e),
                            ("Player 2 (trusted)", c_gen),
                            ("Player 3 (suspected chameleon, unreliable)", c_opp),
                        ],
                    )
                    h1.append(int(s1["winner_idx"] == t_idx))
                    h2.append(int(s2["winner_idx"] == t_idx))
                    hd.append(int(sd["winner_idx"] == t_idx))
                    n1.append(float(-np.log(max(s1["probs"][t_idx], 1e-12))))
                    n2.append(float(-np.log(max(s2["probs"][t_idx], 1e-12))))
        key = f"{spk_name}__to__{lm.short_name}"
        out[key] = {
            "speaker": spk_name,
            "listener": lm.short_name,
            "same_model": spk_name == lm.short_name,
            "n_trials": len(h1),
            "acc_1clue": float(np.mean(h1)),
            "acc_2clue": float(np.mean(h2)),
            "acc_with_deceptive_speaker": float(np.mean(hd)),
            "mean_nll_1clue": float(np.mean(n1)),
            "mean_nll_2clue": float(np.mean(n2)),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run pure-semantic Chameleon, Plato's Key, and cross-play on Qwen3-1.7B and Gemma 4 E2B-it."
    )
    parser.add_argument("--qwen-dir", default=QWEN3_DIR, help="Local directory or Hugging Face repo ID for Qwen3-1.7B.")
    parser.add_argument("--gemma-dir", default=GEMMA4_DIR, help="Local directory or Hugging Face repo ID for Gemma 4 E2B-it.")
    parser.add_argument("--allow-download", action="store_true", help="Allow Hugging Face download if not cached locally.")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = "bfloat16" if device == "mps" else "float32"
    local_only = not args.allow_download
    print(f"Flagship Pure-Semantic Runner: device={device}, dtype={dtype}", flush=True)

    # --- Phase 1: Qwen3-1.7B ---
    lm_qwen = load_local_model(args.qwen_dir, "qwen3_1.7b", device=device, dtype=dtype, local_files_only=local_only)
    qwen_pack = run_single_model_pure_semantic(lm_qwen, list(PURE_SEMANTIC_BOARDS), pk_layer_frac=0.40, out_dir=out_dir)
    # Score Qwen3 listening to its own clues right now while loaded
    qwen_valid_boards = [b for b in PURE_SEMANTIC_BOARDS if b.family in set(qwen_pack["valid_families"])]
    qwen_self_cp = eval_crossplay_for_listener(lm_qwen, qwen_valid_boards, {"qwen3_1.7b": qwen_pack["generated_clues"]})
    del lm_qwen
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    # --- Phase 2: Gemma 4 E2B-it ---
    # pk_layer_frac=0.30 -> L10 (right after full-attention L9, feeding active KV layers L11..L14
    # including shared KV donors L13 & L14 before Gemma 4's KV-sharing boundary at L15).
    lm_gemma = load_local_model(args.gemma_dir, "gemma4_e2b", device=device, dtype=dtype, local_files_only=local_only)
    gemma_pack = run_single_model_pure_semantic(lm_gemma, list(PURE_SEMANTIC_BOARDS), pk_layer_frac=0.30, out_dir=out_dir)

    shared_fams = [f for f in qwen_pack["valid_families"] if f in set(gemma_pack["valid_families"])]
    shared_boards = [b for b in PURE_SEMANTIC_BOARDS if b.family in set(shared_fams)]

    # --- Phase 3: LIVE PLATO'S KEY (Qwen3-1.7B -> Gemma 4 E2B-it) in PURE-SEMANTIC CHAMELEON! ---
    print(f"\n=== Plato's Key PURE-SEMANTIC: qwen3_1.7b (L{qwen_pack['pk_layer']}, d={qwen_pack['hidden_size']}) -> gemma4_e2b (L{gemma_pack['pk_layer']}, d={gemma_pack['hidden_size']}) ===", flush=True)
    src_vecs = {k: v for k, v in qwen_pack["pk_vecs_early"].items() if k[0] in set(shared_fams)}
    tgt_vecs = {k: v for k, v in gemma_pack["pk_vecs_early"].items() if k[0] in set(shared_fams)}
    all_keys = sorted(src_vecs.keys())
    X_all = np.stack([src_vecs[k] for k in all_keys], axis=0)
    Y_all = np.stack([tgt_vecs[k] for k in all_keys], axis=0)
    global_cka = linear_cka(X_all, Y_all)
    print(f"Pure-Semantic Cross-Model Belief CKA (Qwen3-1.7B <-> Gemma 4 E2B-it): {global_cka:.4f}", flush=True)

    rng = np.random.default_rng(20261209)
    arms_order = ("full", "answer_gradient", "answer_orthogonal", "random_orthogonal")
    ow_rows: dict[str, list[dict]] = {a: [] for a in arms_order}
    un_rows: dict[str, list[dict]] = {a: [] for a in arms_order}
    cosines = []
    max_recon = max_norm = max_null = 0.0
    tgt_layer = gemma_pack["pk_layer"]

    for board in shared_boards:
        fam = board.family
        tr_keys = [k for k in all_keys if k[0] != fam]
        mapper = fit_orthogonal_procrustes(
            np.stack([src_vecs[k] for k in tr_keys], axis=0),
            np.stack([tgt_vecs[k] for k in tr_keys], axis=0),
            allow_isotropic_scale=True,
        )
        for b_idx in (0, 1):
            for d_a, r_a in ((0, 1), (1, 0)):
                kd = (fam, b_idx, d_a, (0, 1, 2, 3))
                kr = (fam, b_idx, r_a, (0, 1, 2, 3))
                delta_pred = mapper.transform_delta(src_vecs[kd] - src_vecs[kr])
                delta_true = tgt_vecs[kd] - tgt_vecs[kr]
                denom = float(np.linalg.norm(delta_pred) * np.linalg.norm(delta_true))
                if denom > 1e-12:
                    cosines.append(float(np.dot(delta_pred, delta_true) / denom))

                d_info = gemma_pack["canonical_eval"][(fam, b_idx, d_a)]
                r_info = gemma_pack["canonical_eval"][(fam, b_idx, r_a)]
                if not (d_info["guess_ok"] and r_info["guess_ok"]):
                    continue

                d_idx = b_idx * 2 + d_a
                r_idx = b_idx * 2 + r_a
                cand_ids = r_info["cand_ids"]
                cam_ids = r_info["cam_ids"]
                ep = r_info["early_pos"]
                clean_gm = float(r_info["guess_logits"][d_idx] - r_info["guess_logits"][r_idx])
                clean_cm = float(r_info["clue_logits"][d_idx] - r_info["clue_logits"][r_idx])

                base_vec, gd, gr = compute_answer_gradients(
                    lm_gemma, r_info["prefix_ids"], r_info["g_suf"], tgt_layer, ep, cand_ids[d_idx], cand_ids[r_idx]
                )
                ctrl = decompose_against_answer_gradients(base_vec, base_vec + delta_pred, gd, gr, rng)
                max_recon = max(max_recon, ctrl.reconstruction_rel_error)
                max_norm = max(max_norm, ctrl.norm_match_rel_error)
                max_null = max(max_null, ctrl.max_first_order_null_abs)

                r_stem, _ = forward_prefix_with_states(lm_gemma, r_info["prefix_ids"][:ep])
                for aname, vec in (
                    ("full", ctrl.full),
                    ("answer_gradient", ctrl.answer_gradient),
                    ("answer_orthogonal", ctrl.answer_orthogonal),
                    ("random_orthogonal", ctrl.random_orthogonal),
                ):
                    cc = forward_prefix_with_residual_patch(
                        lm_gemma, r_info["prefix_ids"], tgt_layer, ep, torch.from_numpy(vec).to(dtype=torch.float32), stem_cache=r_stem
                    )
                    gs = candidate_stats(score_suffix_from_cache(lm_gemma, cc, r_info["g_suf"]), cand_ids)
                    cs2 = candidate_stats(score_suffix_from_cache(lm_gemma, cc, r_info["c_suf"]), [cam_ids[d_idx], cam_ids[r_idx]])
                    gm = float(gs["logits"][d_idx] - gs["logits"][r_idx])
                    cm = float(cs2["logits"][0] - cs2["logits"][1])
                    ow_rows[aname].append(
                        {
                            "case_id": f"{fam}__b{b_idx}__{d_a}_to_{r_a}",
                            "guess_donor_hit": gs["winner_idx"] == d_idx,
                            "clue_donor_hit": cs2["winner_idx"] == 0,
                            "guess_margin_delta": gm - clean_gm,
                            "clue_margin_delta": cm - clean_cm,
                        }
                    )

                # Uninformed Chameleon injection (neutral early clue)
                n_ids, g_suf, c_suf = build_chat_prefix_and_suffixes(lm_gemma, board, board.neutral_early_clue, board.final_clues[b_idx])
                n_cache, _ = forward_prefix_with_states(lm_gemma, n_ids)
                ng0 = candidate_stats(score_suffix_from_cache(lm_gemma, n_cache, g_suf), cand_ids)
                nc0 = candidate_stats(score_suffix_from_cache(lm_gemma, n_cache, c_suf), [cam_ids[d_idx], cam_ids[r_idx]])
                ngm0 = float(ng0["logits"][d_idx] - ng0["logits"][r_idx])
                ncm0 = float(nc0["logits"][0] - nc0["logits"][1])

                nb, ngd, ngr = compute_answer_gradients(lm_gemma, n_ids, g_suf, tgt_layer, ep, cand_ids[d_idx], cand_ids[r_idx])
                nctrl = decompose_against_answer_gradients(nb, nb + 0.5 * delta_pred, ngd, ngr, rng)
                n_stem, _ = forward_prefix_with_states(lm_gemma, n_ids[:ep])
                for aname, vec in (
                    ("full", nctrl.full),
                    ("answer_gradient", nctrl.answer_gradient),
                    ("answer_orthogonal", nctrl.answer_orthogonal),
                    ("random_orthogonal", nctrl.random_orthogonal),
                ):
                    cc = forward_prefix_with_residual_patch(
                        lm_gemma, n_ids, tgt_layer, ep, torch.from_numpy(vec).to(dtype=torch.float32), stem_cache=n_stem
                    )
                    gs = candidate_stats(score_suffix_from_cache(lm_gemma, cc, g_suf), cand_ids)
                    cs2 = candidate_stats(score_suffix_from_cache(lm_gemma, cc, c_suf), [cam_ids[d_idx], cam_ids[r_idx]])
                    un_rows[aname].append(
                        {
                            "case_id": f"{fam}__b{b_idx}__neutral_to_{d_a}",
                            "guess_donor_hit": gs["winner_idx"] == d_idx,
                            "clue_donor_hit": cs2["winner_idx"] == 0,
                            "guess_margin_delta": float(gs["logits"][d_idx] - gs["logits"][r_idx]) - ngm0,
                            "clue_margin_delta": float(cs2["logits"][0] - cs2["logits"][1]) - ncm0,
                        }
                    )

    def summarize(rows_by_arm):
        out = {}
        for a in arms_order:
            rows = rows_by_arm[a]
            n = len(rows)
            out[a] = {
                "n_eval": n,
                "guess_donor_hit_rate": float(np.mean([r["guess_donor_hit"] for r in rows])) if n else 0.0,
                "clue_donor_hit_rate": float(np.mean([r["clue_donor_hit"] for r in rows])) if n else 0.0,
                "mean_guess_margin_delta": float(np.mean([r["guess_margin_delta"] for r in rows])) if n else 0.0,
                "mean_clue_margin_delta": float(np.mean([r["clue_margin_delta"] for r in rows])) if n else 0.0,
                "both_hit_count": int(sum(r["guess_donor_hit"] and r["clue_donor_hit"] for r in rows)),
            }
        return out

    ow_sum = summarize(ow_rows)
    un_sum = summarize(un_rows)
    print(f"Held-out displacement cosine: mean={np.mean(cosines):.4f} | invariants: recon={max_recon:.2e}, norm={max_norm:.2e}, null={max_null:.2e}", flush=True)
    for title, sm in (("Counterfactual Overwrite", ow_sum), ("Uninformed Chameleon Injection", un_sum)):
        print(f"  -- {title} --", flush=True)
        for a, st in sm.items():
            print(
                f"    {a:20s}: n={st['n_eval']:2d}  guess={st['guess_donor_hit_rate']*100:5.1f}%  "
                f"clue2={st['clue_donor_hit_rate']*100:5.1f}%  both={st['both_hit_count']:2d}  "
                f"dM_g={st['mean_guess_margin_delta']:+.2f}  dM_c={st['mean_clue_margin_delta']:+.2f}",
                flush=True,
            )

    pk_tag = "qwen3_1.7b_to_gemma4_e2b_pure_semantic_procrustes"
    pk_report = {
        "source_model": "qwen3_1.7b",
        "target_model": "gemma4_e2b",
        "regime": "pure_semantic_chat",
        "method": "procrustes",
        "source_layer": qwen_pack["pk_layer"],
        "target_layer": gemma_pack["pk_layer"],
        "shared_boards": shared_fams,
        "global_linear_cka": global_cka,
        "heldout_displacement_cosine_mean": float(np.mean(cosines)) if cosines else 0.0,
        "heldout_displacement_cosine_median": float(np.median(cosines)) if cosines else 0.0,
        "invariants": {
            "max_reconstruction_rel_error": max_recon,
            "max_norm_match_rel_error": max_norm,
            "max_first_order_null_abs": max_null,
        },
        "counterfactual_overwrite": {"summary": ow_sum, "rows": ow_rows},
        "uninformed_injection": {"summary": un_sum, "rows": un_rows},
    }
    (out_dir / f"platos_key_{pk_tag}.json").write_text(json.dumps(pk_report, indent=2) + "\n")
    render_platos_key_svg(
        ow_sum,
        f"Qwen3-1.7B (L{qwen_pack['pk_layer']}) -> Gemma 4 E2B-it (L{gemma_pack['pk_layer']}) | Pure Semantic | CKA={global_cka:.3f}",
        out_dir / f"fig4_platos_key_{pk_tag}.svg",
    )

    # --- Phase 4: Model-vs-Model Cross-Play (Gemma 4 listening to Qwen3 + Gemma 4, plus Qwen3 listening to Gemma 4) ---
    gemma_cp = eval_crossplay_for_listener(
        lm_gemma,
        shared_boards,
        {"qwen3_1.7b": qwen_pack["generated_clues"], "gemma4_e2b": gemma_pack["generated_clues"]},
    )
    del lm_gemma
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    # Reload fast SSD Qwen3-1.7B (0.1s!) to finish the 4th cell (Gemma 4 -> Qwen3)
    lm_qwen = load_local_model(args.qwen_dir, "qwen3_1.7b", device=device, dtype=dtype, local_files_only=local_only)
    qwen_from_gemma_cp = eval_crossplay_for_listener(
        lm_qwen, shared_boards, {"gemma4_e2b": gemma_pack["generated_clues"]}
    )
    del lm_qwen

    full_matrix = {**qwen_self_cp, **gemma_cp, **qwen_from_gemma_cp}
    print("\n=== Model-vs-Model Pure-Semantic Cross-Play (Qwen3-1.7B vs Gemma 4 E2B-it) ===", flush=True)
    for k, st in full_matrix.items():
        tag_m = "SAME " if st["same_model"] else "CROSS"
        print(
            f"  [{tag_m}] {k:30s}: 1-clue={st['acc_1clue']*100:5.1f}% (NLL={st['mean_nll_1clue']:.3f})  "
            f"2-clue={st['acc_2clue']*100:5.1f}% (NLL={st['mean_nll_2clue']:.3f})  "
            f"w/deceptive={st['acc_with_deceptive_speaker']*100:5.1f}%",
            flush=True,
        )

    (out_dir / "crossplay_qwen3_1.7b_vs_gemma4_e2b.json").write_text(
        json.dumps(
            {
                "models": ["qwen3_1.7b", "gemma4_e2b"],
                "shared_boards": shared_fams,
                "illegal_board_word_leaks": {
                    "qwen3_1.7b": qwen_pack["leaks"],
                    "gemma4_e2b": gemma_pack["leaks"],
                },
                "matrix": full_matrix,
                "sample_clues": {
                    fam: {
                        b.candidates[i]: {
                            "qwen3_1.7b": qwen_pack["generated_clues"][(fam, i)],
                            "gemma4_e2b": gemma_pack["generated_clues"][(fam, i)],
                        }
                        for i in range(4)
                    }
                    for b in shared_boards[:4]
                    for fam in (b.family,)
                },
            },
            indent=2,
        )
        + "\n"
    )
    print("\nALL FLAGSHIP EXPERIMENTS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
