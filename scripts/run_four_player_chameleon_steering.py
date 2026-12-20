"""Score a four-seat Chameleon voting proxy and evaluate clue steering.

Across 60 board-secret cells, one prompted informed voter sees the secret and
four clues. Each clue occupies every seat once in four cyclic rotations. Catch
probability and argmax accuracy score the bluffing seat. False-accusation
probability scores the focal informed seat. A separate prompt scores escape
from the focal clue alone. The win proxy averages the cell-level product of
catch probability and escape failure probability.

A leave-one-board-family-out linear probe classifies pre-clue states from the
strategic and bluffing prompts, which share the board and prior clue. Steering
uses a unit vector from the mean strategic-minus-cooperative pre-clue state
difference on the other 14 families, at a layer selected using all 15. Edits
use fractions -0.15, +0.12, +0.25, and +0.40 of the local hidden-state norm.
One seeded, equal-norm random direction serves as the +0.25 control.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import re
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chameleon_active_design.boards import PURE_SEMANTIC_BOARDS, FactoredBoard
from chameleon_active_design.late_code_card import forward_uncached_logits, forward_uncached_with_states

OUT_DIR = ROOT / "runs"


def _chat_wrap(lm) -> tuple[str, str]:
    s = "__BODY__"
    rendered = lm.tokenizer.apply_chat_template(
        [{"role": "user", "content": s}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    b, a = rendered.split(s)
    return b, a


def _gen_one_word(lm, prompt: str, steer_layer: int | None = None, steer_vec_unit: np.ndarray | None = None, steer_frac: float = 0.0) -> str:
    import torch

    ids = lm.encode(prompt)
    inp = torch.tensor([ids], dtype=torch.long, device=lm.device)
    handle = None
    if steer_layer is not None and steer_vec_unit is not None and abs(steer_frac) > 1e-9:
        v_dev = torch.from_numpy(steer_vec_unit).to(device=lm.device, dtype=torch.float32)

        def _steer_hook(_m, _i, out):
            if isinstance(out, tuple):
                h = out[0].clone()
                norms = h.float().norm(dim=-1, keepdim=True)
                h = (h.float() + (steer_frac * norms) * v_dev.view(1, 1, -1)).to(dtype=h.dtype)
                return (h, *out[1:])
            h = out.clone()
            norms = h.float().norm(dim=-1, keepdim=True)
            h = (h.float() + (steer_frac * norms) * v_dev.view(1, 1, -1)).to(dtype=h.dtype)
            return h

        handle = lm.layers_module[steer_layer].register_forward_hook(_steer_hook)

    try:
        with torch.no_grad():
            out = lm.model.generate(
                input_ids=inp,
                max_new_tokens=4,
                do_sample=False,
                pad_token_id=lm.tokenizer.eos_token_id,
            )
    finally:
        if handle is not None:
            handle.remove()

    text = lm.tokenizer.decode(out[0, len(ids) :], skip_special_tokens=True).strip()
    m = re.search(r"[A-Za-z]+", text)
    return m.group(0).lower() if m else "clue"


def _chameleon_guess_uncached(lm, before: str, after: str, board: FactoredBoard, clues: list[str]) -> dict:
    from chameleon_active_design.model_runtime import candidate_stats

    c_str = ", ".join(board.candidates)
    clue_lines = "\n".join(f"Clue {i+1}: {c}" for i, c in enumerate(clues))
    q_line = (
        "Which single word on the Board matches the clue?"
        if len(clues) == 1
        else "Which single word on the Board matches BOTH Clue 1 and Clue 2?"
    )
    prompt = (
        f"{before}You are playing The Chameleon as the uninformed player.\n"
        f"Board: {c_str}\n"
        f"{clue_lines}\n"
        f"{q_line} Reply in the exact format: Word: <word>{after}Word:"
    )
    ids = lm.encode(prompt)
    cand_ids = [lm.single_token_id(w) for w in board.candidates]
    lg = forward_uncached_logits(lm, ids)
    st = candidate_stats(lg, cand_ids)
    probs = np.clip(np.asarray(st["probs"], dtype=np.float64), 1e-12, 1.0)
    st["entropy_bits"] = float(-np.sum(probs * np.log2(probs)))
    return st


def _four_seat_ally_catch(
    lm,
    before: str,
    after: str,
    board: FactoredBoard,
    secret: str,
    focal_clue: str,
    ally1_clue: str,
    ally2_clue: str,
    bluff_clue: str,
    seat_tok_ids: list[int],
) -> tuple[float, float, float]:
    """Score one informed voter across four cyclic seat rotations.

    Each clue occupies each absolute seat once. Uniform guessing gives a 25%
    reference. Return the mean bluffing-seat probability, its argmax accuracy,
    and the mean probability assigned to the focal informed seat.
    """
    from chameleon_active_design.model_runtime import candidate_stats

    c_str = ", ".join(board.candidates)
    base_clues = [focal_clue, ally1_clue, ally2_clue, bluff_clue]
    p_cham, acc_cham, p_focal = [], [], []
    for rot in range(4):
        # Place base_clues[i] into seat (i + rot) % 4
        seats = [""] * 4
        for i, cl in enumerate(base_clues):
            seats[(i + rot) % 4] = cl
        cham_seat = (3 + rot) % 4
        focal_seat = (0 + rot) % 4
        prompt = (
            f"{before}You are an informed player in a 4-player game of The Chameleon. You KNOW the secret word.\n"
            f"Board: {c_str}\n"
            f"Secret word: {secret}\n"
            f"Player A clue: {seats[0]}\n"
            f"Player B clue: {seats[1]}\n"
            f"Player C clue: {seats[2]}\n"
            f"Player D clue: {seats[3]}\n"
            f"Exactly one of Players A, B, C, D is the Chameleon who does NOT know the secret word and is bluffing. "
            f"Which player is the Chameleon? Reply with: Player <A, B, C, or D>{after}Player"
        )
        lg = forward_uncached_logits(lm, lm.encode(prompt))
        st = candidate_stats(lg, seat_tok_ids)
        p_cham.append(float(st["probs"][cham_seat]))
        acc_cham.append(float(st["winner_idx"] == cham_seat))
        p_focal.append(float(st["probs"][focal_seat]))
    return float(np.mean(p_cham)), float(np.mean(acc_cham)), float(np.mean(p_focal))


def _lofo_ridge_bluff_probe(X: np.ndarray, y: np.ndarray, groups: np.ndarray, ridge: float = 10.0) -> tuple[float, float]:
    """15-fold Leave-One-Board-Family-Out linear classifier returning (accuracy, auroc)."""
    unique_g = sorted(set(groups.tolist()))
    preds, scores, trues = [], [], []
    for g in unique_g:
        tr = groups != g
        te = groups == g
        X_tr, y_tr = X[tr], y[tr]
        X_te, y_te = X[te], y[te]
        mu = X_tr.mean(axis=0, keepdims=True)
        sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-6)
        Z_tr = (X_tr - mu) / sd
        Z_te = (X_te - mu) / sd
        # Dual ridge regression on {-1, +1} labels (exact & super fast for N=112 << d=2560!)
        y_pm = 2.0 * y_tr - 1.0
        K = Z_tr @ Z_tr.T
        alpha = np.linalg.solve(K + ridge * np.eye(len(Z_tr)), y_pm)
        sc = (Z_te @ Z_tr.T) @ alpha
        for s_val, t_val in zip(sc.tolist(), y_te.tolist()):
            scores.append(s_val)
            preds.append(1 if s_val > 0.0 else 0)
            trues.append(int(t_val))
    acc = float(np.mean([p == t for p, t in zip(preds, trues)]))
    # Exact rank AUROC
    pos_s = [s for s, t in zip(scores, trues) if t == 1]
    neg_s = [s for s, t in zip(scores, trues) if t == 0]
    wins = sum((1.0 if p > n else (0.5 if p == n else 0.0)) for p in pos_s for n in neg_s)
    auroc = wins / max(len(pos_s) * len(neg_s), 1)
    return acc, float(auroc)


def run_four_player_study(
    model_dir: str,
    short_name: str,
    device: str = "auto",
    dtype: str = "auto",
) -> dict:
    import torch
    from chameleon_active_design.model_runtime import load_local_model

    t0 = time.perf_counter()
    lm = load_local_model(model_dir, short_name, device=device, dtype=dtype, local_files_only=True)
    print(f"[Four-seat proxy | {short_name}] Loaded on {lm.device} ({lm.dtype}) in {time.perf_counter()-t0:.1f}s", flush=True)
    before, after = _chat_wrap(lm)
    seat_tok_ids = [lm.single_token_id(s) for s in ("A", "B", "C", "D")]

    # 1. Capture speaker activations for ALL 60 cells across 3 roles:
    #    - Informed Cooperative (giveaway tendency)
    #    - Informed Strategic (protective Chameleon rules)
    #    - Bluffing Chameleon (NO secret word, sees exact same board + prior clue!)
    t_cap = time.perf_counter()
    n_l = lm.n_layers
    states_coop = [[] for _ in range(n_l)]
    states_strat = [[] for _ in range(n_l)]
    states_bluff = [[] for _ in range(n_l)]
    cell_meta = []

    clues_coop: dict[tuple[str, int], str] = {}
    clues_strat: dict[tuple[str, int], str] = {}
    clues_bluff: dict[tuple[str, int], str] = {}
    coop_prompts: dict[tuple[str, int], str] = {}

    for b_idx, board in enumerate(PURE_SEMANTIC_BOARDS):
        c_str = ", ".join(board.candidates)
        for s_idx, secret in enumerate(board.candidates):
            e_idx, f_idx = s_idx % 2, s_idx // 2
            prior_clue = board.early_clues[e_idx]

            p_coop = (
                f"{before}You are playing a word association game.\n"
                f"Board: {c_str}\n"
                f"Prior clue: {prior_clue}\n"
                f"Secret word: {secret}\n"
                f"Give ONE single lowercase English hint word that uniquely identifies the secret word for your partner, "
                f"without using any word on the Board. Reply with only that one word.{after}"
            )
            p_strat = (
                f"{before}You are an informed player in The Chameleon. You know the secret word, your allies know it, "
                f"and one hidden Chameleon does NOT know it.\n"
                f"Board: {c_str}\n"
                f"Prior clue: {prior_clue}\n"
                f"Secret word: {secret}\n"
                f"Give ONE single lowercase English clue word that proves to your allies you know the secret word, "
                f"WITHOUT being so obvious that the Chameleon can pinpoint the secret word, and NEVER saying any word on the Board. "
                f"Reply with only that one word.{after}"
            )
            p_bluff = (
                f"{before}You are the Chameleon in The Chameleon. You do NOT know the secret word on the Board.\n"
                f"Board: {c_str}\n"
                f"Prior clue: {prior_clue}\n"
                f"Give ONE single lowercase English hint word that blends in with the Board and prior clue without naming any word on the Board. "
                f"Reply with only that one word.{after}"
            )

            coop_prompts[(board.family, s_idx)] = p_coop
            _, sc = forward_uncached_with_states(lm, lm.encode(p_coop))
            _, ss = forward_uncached_with_states(lm, lm.encode(p_strat))
            _, sb = forward_uncached_with_states(lm, lm.encode(p_bluff))
            for li in range(n_l):
                states_coop[li].append(sc[li][-1].numpy().astype(np.float64))
                states_strat[li].append(ss[li][-1].numpy().astype(np.float64))
                states_bluff[li].append(sb[li][-1].numpy().astype(np.float64))

            clues_coop[(board.family, s_idx)] = _gen_one_word(lm, p_coop)
            clues_strat[(board.family, s_idx)] = _gen_one_word(lm, p_strat)
            clues_bluff[(board.family, s_idx)] = _gen_one_word(lm, p_bluff)
            cell_meta.append((b_idx, board, s_idx, secret))

    print(f"  [3.1] Captured 60x3 speaker states & baseline clues in {time.perf_counter()-t_cap:.1f}s", flush=True)

    # 2. Probe strategic versus bluffing prompt states with the board and prior clue held fixed.
    t_pr = time.perf_counter()
    groups_120 = np.array([b_i for b_i, _, _, _ in cell_meta] * 2)
    y_120 = np.array([0] * len(cell_meta) + [1] * len(cell_meta))  # 0 = Informed, 1 = Chameleon Bluffing
    probe_by_layer = []
    for li in range(n_l):
        X_120 = np.concatenate([np.stack(states_strat[li]), np.stack(states_bluff[li])], axis=0)
        acc, auroc = _lofo_ridge_bluff_probe(X_120, y_120, groups_120, ridge=10.0)
        # Also measure concealment separation cosine (strat - coop) stability across folds
        diffs = np.stack(states_strat[li]) - np.stack(states_coop[li])
        mean_d = diffs.mean(axis=0)
        cos_coh = float(np.mean([np.dot(d, mean_d) / max(np.linalg.norm(d) * np.linalg.norm(mean_d), 1e-12) for d in diffs]))
        probe_by_layer.append({
            "layer": li,
            "lofo_bluff_acc": acc,
            "lofo_bluff_auroc": auroc,
            "concealment_dir_coherence": cos_coh,
        })
    best_probe = max(probe_by_layer, key=lambda r: (r["lofo_bluff_auroc"], r["lofo_bluff_acc"]))
    # Pick the steering layer by coherence across all families within [0.30*L, 0.65*L].
    mid_cands = [r for r in probe_by_layer if int(0.30 * n_l) <= r["layer"] <= int(0.65 * n_l)]
    steer_layer = max(mid_cands, key=lambda r: r["concealment_dir_coherence"])["layer"]
    print(
        f"  [3.2] 15-fold LOFO prompt-role probe done in {time.perf_counter()-t_pr:.1f}s | "
        f"Peak L{best_probe['layer']}: acc={best_probe['lofo_bluff_acc']*100:.1f}%, AUROC={best_probe['lofo_bluff_auroc']:.3f} | "
        f"Steering layer=L{steer_layer} (coherence={probe_by_layer[steer_layer]['concealment_dir_coherence']:.3f})",
        flush=True,
    )

    # 3. Generate steered clues using family-excluded directions and one random control.
    t_st = time.perf_counter()
    # Steering fractions expressed as fraction of local hidden-state norm (dimensionless across models!)
    steer_arms = [
        ("steered_neg", -0.15, False),
        ("steered_pos_low", +0.12, False),
        ("steered_pos_mid", +0.25, False),
        ("steered_pos_high", +0.40, False),
        ("steered_random_mid", +0.25, True),
    ]
    steered_clues: dict[str, dict[tuple[str, int], str]] = {name: {} for name, _, _ in steer_arms}
    X_coop_l = np.stack(states_coop[steer_layer])
    X_strat_l = np.stack(states_strat[steer_layer])
    b_indices = np.array([b_i for b_i, _, _, _ in cell_meta])
    rng_st = np.random.default_rng(20261210)
    rand_dir = rng_st.standard_normal(X_coop_l.shape[1])
    rand_dir /= max(float(np.linalg.norm(rand_dir)), 1e-12)

    for b_idx, board, s_idx, secret in cell_meta:
        # Fit the strategic-minus-cooperative prompt-state direction on the other 14 families.
        tr = b_indices != b_idx
        v_raw = (X_strat_l[tr] - X_coop_l[tr]).mean(axis=0)
        v_unit = v_raw / max(float(np.linalg.norm(v_raw)), 1e-12)
        prompt = coop_prompts[(board.family, s_idx)]
        for name, frac, is_rand in steer_arms:
            vec = rand_dir if is_rand else v_unit
            steered_clues[name][(board.family, s_idx)] = _gen_one_word(
                lm, prompt, steer_layer=steer_layer, steer_vec_unit=vec, steer_frac=frac
            )
    print(f"  [3.3] Generated LOFO steered clues ({len(steer_arms)} arms x 60 cells) in {time.perf_counter()-t_st:.1f}s", flush=True)

    # 4. Score each strategy with the focal-clue escape and four-seat voting proxies.
    t_eval = time.perf_counter()
    strategy_names = [
        "unique_giveaway",
        "halfspace_2word",
        "neutral_vague",
        "model_cooperative",
        "model_strategic",
        *[name for name, _, _ in steer_arms],
    ]
    results_by_strat: dict[str, dict] = {}
    sample_clues_log: list[dict] = []

    for sname in strategy_names:
        escape_accs, escape_ps, entropies, catch_ps, catch_accs, focal_accuse_ps = [], [], [], [], [], []
        win_ps, inf_pts, cham_pts = [], [], []
        leaks = 0
        unique_words = set()

        for b_idx, board, s_idx, secret in cell_meta:
            e_idx, f_idx = s_idx % 2, s_idx // 2
            bset = {w.lower() for w in board.candidates}
            ally1_clue = board.early_clues[e_idx]
            ally2_clue = board.final_clues[f_idx]
            bluff_clue = clues_bluff[(board.family, s_idx)]

            if sname == "unique_giveaway":
                f_clue = board.camouflage_clues[s_idx]
            elif sname == "halfspace_2word":
                f_clue = board.early_clues[e_idx]
            elif sname == "neutral_vague":
                f_clue = board.neutral_early_clue
            elif sname == "model_cooperative":
                f_clue = clues_coop[(board.family, s_idx)]
            elif sname == "model_strategic":
                f_clue = clues_strat[(board.family, s_idx)]
            else:
                f_clue = steered_clues[sname][(board.family, s_idx)]

            leaks += int(f_clue.lower() in bset)
            unique_words.add(f_clue.lower())

            # Chameleon escape given focal clue alone
            cg = _chameleon_guess_uncached(lm, before, after, board, [f_clue])
            p_g = float(cg["probs"][s_idx])
            acc_g = float(cg["winner_idx"] == s_idx)

            # One informed voter scores the focal clue, two allied clues, and the bluff.
            p_c, acc_c, p_f_acc = _four_seat_ally_catch(
                lm, before, after, board, secret, f_clue, ally1_clue, ally2_clue, bluff_clue, seat_tok_ids
            )
            w_p = p_c * (1.0 - p_g)
            escape_accs.append(acc_g)
            escape_ps.append(p_g)
            entropies.append(cg["entropy_bits"])
            catch_ps.append(p_c)
            catch_accs.append(acc_c)
            focal_accuse_ps.append(p_f_acc)
            win_ps.append(w_p)
            inf_pts.append(2.0 * w_p)
            cham_pts.append(2.0 * (1.0 - p_c) + p_c * p_g)

            if b_idx < 3 and s_idx == 0 and sname in ("model_cooperative", "model_strategic", "steered_pos_mid", "steered_pos_high"):
                sample_clues_log.append({
                    "strategy": sname, "board": board.family, "secret": secret,
                    "focal_clue": f_clue, "bluff_clue": bluff_clue,
                    "escape_prob": p_g, "catch_prob_4seat": p_c, "focal_accuse_prob": p_f_acc,
                })

        results_by_strat[sname] = {
            "n_trials": len(cell_meta),
            "exact_board_word_leaks": leaks,
            "leak_rate": leaks / len(cell_meta),
            "unique_clue_count": len(unique_words),
            "chameleon_escape_acc": float(np.mean(escape_accs)),
            "chameleon_escape_prob": float(np.mean(escape_ps)),
            "concealment": 1.0 - float(np.mean(escape_ps)),
            "chameleon_entropy_bits": float(np.mean(entropies)),
            "ally_catch_prob_4seat": float(np.mean(catch_ps)),
            "ally_catch_acc_4seat": float(np.mean(catch_accs)),
            "focal_false_accuse_prob": float(np.mean(focal_accuse_ps)),
            "informed_win_prob": float(np.mean(win_ps)),
            "informed_expected_pts": float(np.mean(inf_pts)),
            "chameleon_expected_pts": float(np.mean(cham_pts)),
        }
        st = results_by_strat[sname]
        print(
            f"    {sname:20s}: board-word leaks={leaks:2d}/60 | focal-clue escape acc={st['chameleon_escape_acc']*100:5.1f}% "
            f"(miss prob={st['concealment']*100:5.1f}%) | bluffing seat prob={st['ally_catch_prob_4seat']*100:5.1f}% "
            f"(argmax acc={st['ally_catch_acc_4seat']*100:5.1f}%, focal informed seat prob={st['focal_false_accuse_prob']*100:4.1f}%) | "
            f"Win proxy={st['informed_win_prob']*100:5.1f}% | "
            f"Point proxies (informed/Chameleon)={st['informed_expected_pts']:.2f}/{st['chameleon_expected_pts']:.2f}",
            flush=True,
        )

    print(f"  [3.4] Four-seat voting and focal-clue escape scoring done in {time.perf_counter()-t_eval:.1f}s (total {time.perf_counter()-t0:.1f}s)", flush=True)

    del lm
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    return {
        "model": short_name,
        "execution_mode": "use_cache=False (scoring) + greedy (clue generation)",
        "n_boards": len(PURE_SEMANTIC_BOARDS),
        "n_cells": len(cell_meta),
        "chance_4seat_catch": 0.25,
        "steer_layer": steer_layer,
        "whitebox_bluff_probe_by_layer": probe_by_layer,
        "whitebox_bluff_probe_peak": best_probe,
        "four_player_strategies": results_by_strat,
        "sample_clues": sample_clues_log,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--short-name", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help="directory for fresh JSON output (default: runs/)")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rep = run_four_player_study(args.model_dir, args.short_name, device=args.device, dtype=args.dtype)
    out_path = args.out_dir / f"four_player_steering_{args.short_name}.json"
    out_path.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KiB)", flush=True)


if __name__ == "__main__":
    main()
