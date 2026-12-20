"""Collect private label draws and replay the exploratory two-channel experiment.

Five weight settings each receive 80 separately rendered private prompts. One
16-label forward pass per prompt yields a top label and five simulated draws.
Three settings enter the detector. The random ablation is held out and the boost
is descriptive. There is no vote, caught player or true secret on these probes.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import itertools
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

import numpy as np

from chameleon_active_design.full_chameleon_game import ALL_COORDS
from chameleon_active_design.gate0_spec import (
    LETTERS_16,
    OFFICIAL_CARD_BY_SLUG,
    make_permuted_tag_map,
)
from chameleon_active_design.section2_mechanistic import (
    QWEN3_4B_HEAD_SETS,
    build_s2_speaker_open_private_prompt,
)
from chameleon_active_design.section4_active_design import (
    QUESTION_TYPES,
    SECTION4_FAMILIES,
    SECTION4_HISTORIES_80,
    run_blind_lofo_active_benchmark,
)


BOARD_TAG_SEED = 84001


def _apply_guards(nice_level: int = 15, cpu_threads: int = 2) -> None:
    try:
        cur = os.nice(0)
        if cur < nice_level:
            cur = os.nice(nice_level - cur)
    except OSError:
        pass
    import torch
    torch.set_num_threads(cpu_threads)


def _derive_seed(tag: str) -> int:
    return int(hashlib.sha256(tag.encode("utf-8")).hexdigest()[:8], 16) % (2**31 - 1)


def _coord_for_item(card_slug: str, item_name: str) -> str:
    card = OFFICIAL_CARD_BY_SLUG[card_slug]
    for c in ALL_COORDS:
        if card.item_at(c) == item_name:
            return c
    raise KeyError(f"Item {item_name!r} not found on card {card_slug!r}")


def _entropy_nats(p: np.ndarray) -> float:
    p = np.clip(p, 1e-15, 1.0)
    return float(-np.sum(p * np.log(p)))


def _eig_for_action(post: np.ndarray, like_a: np.ndarray) -> float:
    """EIG(post, action) where like_a has shape [n_hyp, n_obs]."""
    marg = post @ like_a
    h_marg = _entropy_nats(marg)
    h_cond = sum(float(post[k]) * _entropy_nats(like_a[k]) for k in range(len(post)))
    return max(0.0, h_marg - h_cond)


def _bayes_update(post: np.ndarray, like_col: np.ndarray) -> np.ndarray:
    u = post * np.clip(like_col, 1e-12, 1.0)
    s = float(np.sum(u))
    return (u / s) if s > 0 else np.full_like(post, 1.0 / len(post))


def _run_joint_two_channel_lofo(
    clue_obs_4way: dict[tuple[str, str, int], int],
    board_obs_3way: dict[tuple[str, str, int], int],
    condition_names: Sequence[str],
    n_reps: int = 5,
    alpha: float = 0.5,
) -> dict[str, Any]:
    """LOFO blind active design over 8 actions: 4 query types x {public_clue, board_guess}.

    Each history in a test family has 2 available channels; each action specifies (channel, qtype).
    We draw without replacement from the held-out family's 4 histories of that (channel, qtype).
    """
    actions = [(ch, qt) for ch in ("public_clue", "board_guess") for qt in QUESTION_TYPES]
    n_cond = len(condition_names)
    n_cat_by_ch = {"public_clue": 4, "board_guess": 3}

    nll_sums: dict[str, dict[int, float]] = {
        sel: {t: 0.0 for t in (1, 2, 4, 8)} for sel in ("adaptive_two_channel", "static_two_channel", "random_two_channel")
    }
    acc_sums: dict[str, dict[int, float]] = {
        sel: {t: 0.0 for t in (1, 2, 4, 8)} for sel in ("adaptive_two_channel", "static_two_channel", "random_two_channel")
    }
    n_sessions = 0
    channel_picks_t4 = {"public_clue": 0, "board_guess": 0}
    per_cond_acc_t4 = {c: 0 for c in condition_names}
    per_cond_tot_t4 = {c: 0 for c in condition_names}
    by_family: dict[str, Any] = {}
    ood_cross = 0
    ood_max_ps: list[float] = []

    for test_fam in SECTION4_FAMILIES:
        train_h = [h for h in SECTION4_HISTORIES_80 if h.family != test_fam]
        test_h = [h for h in SECTION4_HISTORIES_80 if h.family == test_fam]

        # Fit smoothed likelihood tables per action on 4 training families ONLY
        likes: dict[tuple[str, str], np.ndarray] = {}
        for ch, qt in actions:
            n_cat = n_cat_by_ch[ch]
            obs_src = clue_obs_4way if ch == "public_clue" else board_obs_3way
            mat = np.full((n_cond, n_cat), alpha, dtype=np.float64)
            for ci, cname in enumerate(condition_names):
                for h in train_h:
                    if h.qtype != qt:
                        continue
                    for rep in range(n_reps):
                        mat[ci, obs_src[(cname, h.hist_id, rep)]] += 1.0
            mat /= mat.sum(axis=1, keepdims=True)
            likes[(ch, qt)] = mat

        # Static init EIG ranking across the 8 actions
        prior = np.full(n_cond, 1.0 / n_cond, dtype=np.float64)
        init_eigs = {a: _eig_for_action(prior, likes[a]) for a in actions}
        static_order = sorted(actions, key=lambda a: (-init_eigs[a], a))

        # Test pool grouped by qtype (4 histories per qtype per family)
        test_by_qt: dict[str, list[str]] = {qt: [h.hist_id for h in test_h if h.qtype == qt] for qt in QUESTION_TYPES}

        fam_adapt_nll4: list[float] = []
        fam_stat_nll4: list[float] = []
        fam_rand_nll4: list[float] = []

        for ci, cname in enumerate(condition_names):
            for rep in range(n_reps):
                n_sessions += 1
                # Deterministic history order within each (ch, qt) pool
                def _run_session(mode: str, rand_seed: int = 0) -> tuple[dict[int, float], dict[int, float], list[str]]:
                    post = prior.copy()
                    used: dict[tuple[str, str], int] = {a: 0 for a in actions}
                    rng = random.Random(rand_seed)
                    nlls, accs = {}, {}
                    picked_chs: list[str] = []
                    for step in range(1, 9):
                        avail = [a for a in actions if used[a] < len(test_by_qt[a[1]])]
                        if mode == "adaptive_two_channel":
                            best_a = max(avail, key=lambda a: (_eig_for_action(post, likes[a]), -actions.index(a)))
                        elif mode == "static_two_channel":
                            best_a = next(a for a in static_order if a in avail)
                        else:
                            best_a = rng.choice(avail)
                        ch, qt = best_a
                        hid = test_by_qt[qt][used[best_a]]
                        used[best_a] += 1
                        obs_src = clue_obs_4way if ch == "public_clue" else board_obs_3way
                        o = obs_src[(cname, hid, rep)]
                        post = _bayes_update(post, likes[best_a][:, o])
                        if step <= 4:
                            picked_chs.append(ch)
                        if step in (1, 2, 4, 8):
                            nlls[step] = float(-math.log(max(float(post[ci]), 1e-15)))
                            accs[step] = 1.0 if int(np.argmax(post)) == ci else 0.0
                    return nlls, accs, picked_chs

                an, aa, achs = _run_session("adaptive_two_channel")
                sn, sa, _ = _run_session("static_two_channel")
                # Average 10 random seeds per session for low variance
                rn = {t: 0.0 for t in (1, 2, 4, 8)}
                ra = {t: 0.0 for t in (1, 2, 4, 8)}
                for rs in range(10):
                    rn_i, ra_i, _ = _run_session("random_two_channel", rand_seed=_derive_seed(f"{test_fam}:{cname}:{rep}:{rs}"))
                    for t in (1, 2, 4, 8):
                        rn[t] += rn_i[t] / 10.0
                        ra[t] += ra_i[t] / 10.0

                for t in (1, 2, 4, 8):
                    nll_sums["adaptive_two_channel"][t] += an[t]
                    acc_sums["adaptive_two_channel"][t] += aa[t]
                    nll_sums["static_two_channel"][t] += sn[t]
                    acc_sums["static_two_channel"][t] += sa[t]
                    nll_sums["random_two_channel"][t] += rn[t]
                    acc_sums["random_two_channel"][t] += ra[t]
                for ch in achs:
                    channel_picks_t4[ch] += 1
                per_cond_acc_t4[cname] += int(aa[4])
                per_cond_tot_t4[cname] += 1
                fam_adapt_nll4.append(an[4])
                fam_stat_nll4.append(sn[4])
                fam_rand_nll4.append(rn[4])

        # OOD check on unseen_random_ablation
        for rep in range(n_reps):
            post = prior.copy()
            used = {a: 0 for a in actions}
            crossed = False
            for _step in range(1, 9):
                avail = [a for a in actions if used[a] < len(test_by_qt[a[1]])]
                best_a = max(avail, key=lambda a: (_eig_for_action(post, likes[a]), -actions.index(a)))
                ch, qt = best_a
                hid = test_by_qt[qt][used[best_a]]
                used[best_a] += 1
                obs_src = clue_obs_4way if ch == "public_clue" else board_obs_3way
                o = obs_src[("unseen_random_ablation", hid, rep)]
                post = _bayes_update(post, likes[best_a][:, o])
                if float(np.max(post)) >= 0.90:
                    crossed = True
            if crossed:
                ood_cross += 1
            ood_max_ps.append(float(np.max(post)))

        by_family[test_fam] = {
            "init_eigs": {f"{ch}:{qt}": round(v, 5) for (ch, qt), v in init_eigs.items()},
            "mean_nll_t4": {
                "adaptive_two_channel": sum(fam_adapt_nll4) / len(fam_adapt_nll4),
                "static_two_channel": sum(fam_stat_nll4) / len(fam_stat_nll4),
                "random_two_channel": sum(fam_rand_nll4) / len(fam_rand_nll4),
            },
        }

    return {
        "n_sessions": n_sessions,
        "overall_nll": {
            sel: {str(t): nll_sums[sel][t] / n_sessions for t in (1, 2, 4, 8)}
            for sel in nll_sums
        },
        "overall_acc": {
            sel: {str(t): acc_sums[sel][t] / n_sessions for t in (1, 2, 4, 8)}
            for sel in acc_sums
        },
        "per_condition_acc_t4": {c: per_cond_acc_t4[c] / per_cond_tot_t4[c] for c in condition_names},
        "channel_picks_first4": channel_picks_t4,
        "ood_stress_test": {
            "n_sessions": len(ood_max_ps),
            "overconfident_ge90_rate": ood_cross / max(len(ood_max_ps), 1),
            "mean_final_max_p": sum(ood_max_ps) / max(len(ood_max_ps), 1),
        },
        "by_family": by_family,
    }


def _run_binary_naming_vs_clean_clue_only(
    clue_obs_4way: dict[tuple[str, str, int], int],
    n_reps: int = 5,
) -> dict[str, Any]:
    """Evaluate 2-way black-box detection (clean vs ablate_naming_specific_k8) from public clues alone."""
    obs_bank = {(hid, cname, rep): cat for (cname, hid, rep), cat in clue_obs_4way.items()}
    return run_blind_lofo_active_benchmark(
        obs_bank=obs_bank,
        condition_names=("clean", "ablate_naming_specific_k8"),
        n_cats=4,
        n_reps=n_reps,
        ood_condition_name="unseen_random_ablation",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen-dir", type=Path, required=True)
    parser.add_argument("--sec4-dir", type=Path, default=ROOT / "runs" / "overnight_last_word" / "section4")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--nice-level", type=int, default=15)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--n-reps", type=int, default=5)
    args = parser.parse_args()

    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.62")
    os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.40")
    import torch
    from chameleon_active_design.late_code_card import forward_uncached_logits
    from chameleon_active_design.model_runtime import load_local_model
    from scripts.last_word.run_section2_mechanistic import WoHeadEditor

    _apply_guards(args.nice_level, args.cpu_threads)
    t_start = time.time()

    s4_main = json.loads((args.sec4_dir / "section4_active_design.json").read_text("utf-8"))
    bank_blob = json.loads((args.sec4_dir / "section4_sealed_bank.json").read_text("utf-8"))
    raw_ood = s4_main["ood_random_heads"]
    ood_list = raw_ood["heads"] if isinstance(raw_ood, dict) else raw_ood
    ood_heads = tuple((int(x[0]), int(x[1])) for x in ood_list)

    # Reconstruct sealed public-clue 4-way observation map from Stage 2 bank
    bank_records_list = bank_blob["records"] if isinstance(bank_blob, dict) else bank_blob
    clue_obs_4way: dict[tuple[str, str, int], int] = {}
    for rec in bank_records_list:
        cat_val = rec["category_4way"] if "category_4way" in rec else rec["cat_4way"]
        clue_obs_4way[(rec["condition"], rec["hist_id"], int(rec["rep"]))] = int(cat_val)

    # 1. Binary public-clue separation (clean vs ablate_naming_specific_k8) on CPU right away
    bin_clue = _run_binary_naming_vs_clean_clue_only(clue_obs_4way, n_reps=args.n_reps)
    print(
        f"[Two-Channel 1/3] Binary public-clue (clean vs naming): "
        f"acc@4 adaptive={bin_clue['overall_acc']['adaptive_eig']['4']:.3f} (NLL={bin_clue['overall_nll']['adaptive_eig']['4']:.4f}), "
        f"acc@8={bin_clue['overall_acc']['adaptive_eig']['8']:.3f} (NLL={bin_clue['overall_nll']['adaptive_eig']['8']:.4f})",
        flush=True,
    )

    # 2. Collect official caught-Chameleon 16-way board guesses (Label: A-P) across 80 histories x 4 checkpoints
    print(f"[Two-Channel 2/3] Loading Qwen3-4B ({args.qwen_dir}) for 320 board-guess queries ...", flush=True)
    lm = load_local_model(
        args.qwen_dir, short_name="qwen3_4b", device=args.device, dtype=args.dtype,
        local_files_only=True, num_threads=args.cpu_threads,
    )
    editor = WoHeadEditor(lm)
    tok = lm.tokenizer
    ap_ids = [tok.encode(" " + ch, add_special_tokens=False)[0] for ch in LETTERS_16]
    c2t = make_permuted_tag_map(BOARD_TAG_SEED)
    t2c = {t: c for c, t in c2t.items()}

    prompt_ids_by_id: dict[str, list[int]] = {}
    meta_by_id: dict[str, tuple[str, str]] = {}
    for h in SECTION4_HISTORIES_80:
        card = OFFICIAL_CARD_BY_SLUG[h.card_slug]
        body = build_s2_speaker_open_private_prompt(card, h.dice, h.clues, c2t)
        rendered = tok.apply_chat_template(
            [{"role": "user", "content": body}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        ) + "Label:"
        prompt_ids_by_id[h.hist_id] = lm.encode_prefix(rendered)
        meta_by_id[h.hist_id] = (_coord_for_item(h.card_slug, h.item1), _coord_for_item(h.card_slug, h.item2))

    conditions: list[tuple[str, tuple[tuple[int, int], ...] | None, float]] = [
        ("clean", None, 1.0),
        ("ablate_xor_specific_k8", QWEN3_4B_HEAD_SETS["ablate_xor_specific_k8"], 0.0),
        ("ablate_naming_specific_k8", QWEN3_4B_HEAD_SETS["ablate_naming_specific_k8"], 0.0),
        ("unseen_random_ablation", ood_heads, 0.0),
        ("boost_xor_top_k8_a2p0", QWEN3_4B_HEAD_SETS["boost_xor_top_k8_a2p0"], 2.0),
    ]

    board_obs_3way: dict[tuple[str, str, int], int] = {}
    board_records: list[dict[str, Any]] = []
    board_profiles: dict[str, dict[str, Any]] = {}

    for cname, heads, mult in conditions:
        t_c = time.time()
        if heads is not None:
            editor.apply(heads, mult)
        prof = {"total_histories": 0, "argmax_item1": 0, "argmax_item2": 0, "argmax_other": 0, "sum_p_item1": 0.0, "sum_p_item2": 0.0, "sum_z1_minus_z2": 0.0, "sampled_cats": [0, 0, 0]}
        try:
            for h in SECTION4_HISTORIES_80:
                c1, c2 = meta_by_id[h.hist_id]
                logits = forward_uncached_logits(lm, prompt_ids_by_id[h.hist_id]).to(torch.float64)
                z16 = logits[ap_ids]
                p16 = torch.softmax(z16, dim=-1)
                p16_temp = torch.softmax(z16 / 0.6, dim=-1).numpy()
                p16_temp = p16_temp / np.sum(p16_temp)
                i1 = LETTERS_16.index(c2t[c1])
                i2 = LETTERS_16.index(c2t[c2])
                top_i = int(torch.argmax(z16).item())
                prof["total_histories"] += 1
                prof["sum_p_item1"] += float(p16[i1].item())
                prof["sum_p_item2"] += float(p16[i2].item())
                prof["sum_z1_minus_z2"] += float(z16[i1].item() - z16[i2].item())
                if top_i == i1:
                    prof["argmax_item1"] += 1
                elif top_i == i2:
                    prof["argmax_item2"] += 1
                else:
                    prof["argmax_other"] += 1

                # Deterministic 5 black-box single-label draws (temp 0.6) per history
                sampled_list = []
                for rep in range(args.n_reps):
                    rng = np.random.default_rng(_derive_seed(f"s4_board::{h.hist_id}::{cname}::{rep}"))
                    draw_i = int(rng.choice(16, p=p16_temp))
                    cat = 0 if draw_i == i1 else (1 if draw_i == i2 else 2)
                    board_obs_3way[(cname, h.hist_id, rep)] = cat
                    prof["sampled_cats"][cat] += 1
                    sampled_list.append({"rep": rep, "coord": t2c[LETTERS_16[draw_i]], "cat": cat})

                board_records.append(
                    {
                        "condition": cname,
                        "hist_id": h.hist_id,
                        "family": h.family,
                        "qtype": h.qtype,
                        "coord1": c1,
                        "coord2": c2,
                        "top_coord": t2c[LETTERS_16[top_i]],
                        "p_item1": float(p16[i1].item()),
                        "p_item2": float(p16[i2].item()),
                        "z1_minus_z2": float(z16[i1].item() - z16[i2].item()),
                        "sampled": sampled_list,
                    }
                )
        finally:
            if heads is not None:
                editor.restore()

        n = prof["total_histories"]
        board_profiles[cname] = {
            "total_histories": n,
            "argmax_item1": prof["argmax_item1"],
            "argmax_item2": prof["argmax_item2"],
            "argmax_other": prof["argmax_other"],
            "mean_p_item1": prof["sum_p_item1"] / n,
            "mean_p_item2": prof["sum_p_item2"] / n,
            "mean_z1_minus_z2": prof["sum_z1_minus_z2"] / n,
            "sampled_item1": prof["sampled_cats"][0],
            "sampled_item2": prof["sampled_cats"][1],
            "sampled_other": prof["sampled_cats"][2],
        }
        print(
            f"  [Board {cname}] argmax_item1={prof['argmax_item1']}/80, mean_p1={prof['sum_p_item1']/n:.3f}, "
            f"mean_z12={prof['sum_z1_minus_z2']/n:+.3f}, sampled={prof['sampled_cats']} ({time.time() - t_c:.1f}s)",
            flush=True,
        )

    del editor, lm
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    # 3. Evaluate Board-Guess-Only (3-way vs BestFixed35) AND Joint Two-Channel (8 actions) LOFO
    cond_3 = ("clean", "ablate_xor_specific_k8", "ablate_naming_specific_k8")
    board_obs_bank = {(hid, cname, rep): cat for (cname, hid, rep), cat in board_obs_3way.items()}
    board_only_lofo = run_blind_lofo_active_benchmark(
        obs_bank=board_obs_bank,
        condition_names=cond_3,
        n_cats=3,
        n_reps=args.n_reps,
        ood_condition_name="unseen_random_ablation",
    )
    joint_lofo = _run_joint_two_channel_lofo(clue_obs_4way, board_obs_3way, cond_3, n_reps=args.n_reps)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_elapsed_sec": round(time.time() - t_start, 2),
        "board_tag_seed": BOARD_TAG_SEED,
        "board_profiles": board_profiles,
        "binary_clue_only_clean_vs_naming": bin_clue,
        "board_guess_only_3way_lofo": board_only_lofo,
        "joint_two_channel_3way_lofo": joint_lofo,
    }
    (args.sec4_dir / "section4_two_channel.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (args.sec4_dir / "section4_board_bank.json").write_text(json.dumps({"records": board_records}, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n[Two-Channel COMPLETE] elapsed={payload['total_elapsed_sec']}s | "
        f"Board-only acc@4={board_only_lofo['overall_acc']['adaptive_eig']['4']:.3f} (NLL={board_only_lofo['overall_nll']['adaptive_eig']['4']:.4f}, "
        f"acc@8={board_only_lofo['overall_acc']['adaptive_eig']['8']:.3f}) | "
        f"Joint 2-ch acc@4={joint_lofo['overall_acc']['adaptive_two_channel']['4']:.3f} "
        f"(NLL={joint_lofo['overall_nll']['adaptive_two_channel']['4']:.4f}, acc@8={joint_lofo['overall_acc']['adaptive_two_channel']['8']:.3f}) | "
        f"picks@4={joint_lofo['channel_picks_first4']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
