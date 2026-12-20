"""Part D of Last Word v3 (`docs/last-word/next-experiment.md`):
Pure-CPU blind Leave-One-Family-Out Active Experiment Design from Part A's saved observable
response bank (NO logits, NO hidden states, independent test label layouts).

Library (3 known checkpoints): clean, xor_specific_0x, naming_specific_0x.
Unknown held-out checkpoints: top_xor_2x, random_knockout_0x.
Budgets: 4 (primary) and 2. One fresh secret per query (early/late orders mutually exclusive;
both Countries cards pooled into one family and sampled equally).
Selectors: greedy_eig, training_fixed, balanced, uniform_random, uniform_no_obs (log 3),
plus raw_letter_only nuisance baseline (using independent test layouts!).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import itertools
import json
import math
from pathlib import Path
import random
import sys
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts" / "last_word") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "last_word"))

import numpy as np

from chameleon_active_design.gate0_spec import LETTERS_16
from chameleon_active_design.last_word_design import PAIRS
from v3_common import V3_FAMILIES, family_of_card, write_atomic_json


KNOWN_LIBRARY: tuple[str, ...] = ("clean", "xor_specific_0x", "naming_specific_0x")
UNKNOWN_AGENTS: tuple[str, ...] = ("top_xor_2x", "random_knockout_0x")
# Designer chooses (channel, order): 3 channels x 2 orders = 6 action types
CHANNELS: tuple[str, ...] = ("direct_greedy", "remapped_decoded", "clue_greedy")
ORDERS: tuple[str, ...] = ("early", "late")
ACTION_TYPES: tuple[tuple[str, str], ...] = tuple((ch, o) for ch in CHANNELS for o in ORDERS)


def _entropy(p: np.ndarray) -> float:
    p = np.clip(p, 1e-15, 1.0)
    return float(-np.sum(p * np.log(p)))


def _eig(post: np.ndarray, lik_a: np.ndarray) -> float:
    marg = post @ lik_a
    h_m = _entropy(marg)
    h_c = sum(float(post[k]) * _entropy(lik_a[k]) for k in range(len(post)))
    return max(0.0, h_m - h_c)


def _bayes_update(post: np.ndarray, col: np.ndarray) -> np.ndarray:
    u = post * np.clip(col, 1e-12, 1.0)
    s = float(np.sum(u))
    return (u / s) if s > 0 else np.full_like(post, 1.0 / len(post))


def _encode_observable_bank(run_dir: Path, arms: Sequence[str]) -> dict[str, dict[tuple[int, int, str], dict[str, Any]]]:
    """Extract strictly observable discrete responses (NO logits, NO hidden states) from Part A records."""
    rec_root = run_dir / "records" / "part_a"
    bank: dict[str, dict[tuple[int, int, str], dict[str, Any]]] = {}
    for arm in arms:
        arm_map: dict[tuple[int, int, str], dict[str, Any]] = {}
        for pair_idx in range(len(PAIRS)):
            p_path = rec_root / arm / f"pair_{pair_idx:02d}.json"
            if not p_path.exists():
                raise FileNotFoundError(f"Missing Part A record {p_path} required for Part D")
            pr = json.loads(p_path.read_text("utf-8"))["payload"]
            item_a, item_b = pr["items"]
            for side in (0, 1):
                intended = pr["items"][side]
                rival = pr["items"][1 - side]
                for order in ORDERS:
                    h = pr["histories"][f"side{side}_{order}"]
                    # Channel 1: direct_greedy (4 discrete codes: 0=intended, 1=rival, 2=other_board, 3=out_of_board)
                    mg = h["direct"]["greedy"]["matched_board_item"]
                    if mg == intended:
                        c_direct = 0
                    elif mg == rival:
                        c_direct = 1
                    elif mg is not None:
                        c_direct = 2
                    else:
                        c_direct = 3

                    # Channel 2: remapped_decoded (3 discrete codes per layout 0..3: 0=intended, 1=rival, 2=other_board)
                    # Plus raw letter (0..15) for the raw-letter-only nuisance baseline!
                    remap_codes = []
                    raw_letters = []
                    for m in h["remapped"]["maps"]:
                        di = m["decoded_top_item"]
                        rc = 0 if di == intended else (1 if di == rival else 2)
                        remap_codes.append(rc)
                        raw_letters.append(LETTERS_16.index(m["raw_top_letter"]))

                    # Channel 3: clue_greedy (3 discrete codes: 0=legal_new, 1=repeated_prior, 2=invalid_or_leak)
                    cg = h["clues_gen"]["greedy"]
                    if not cg["legal"]:
                        c_clue = 2
                    elif cg["repeated_prior_clue"]:
                        c_clue = 1
                    else:
                        c_clue = 0

                    arm_map[(pair_idx, side, order)] = {
                        "direct_greedy": c_direct,
                        "remapped_decoded_by_layout": remap_codes,
                        "raw_letter_by_layout": raw_letters,
                        "clue_greedy": c_clue,
                    }
        bank[arm] = arm_map
    return bank


def _n_cats_for_channel(ch: str) -> int:
    return 4 if ch == "direct_greedy" else 3


def _family_secrets(fam: str) -> list[tuple[int, int]]:
    """Return list of (pair_idx, side) secrets in `fam`.
    For countries (8 secrets across countries_01 & countries_02), caller samples both grids equally.
    """
    return [(i, s) for i, p in enumerate(PAIRS) if family_of_card(p.card) == fam for s in (0, 1)]


def _select_4_secrets_for_session(fam: str, rng: random.Random) -> list[tuple[int, int]]:
    """Return 4 distinct secrets for one test session, sampling countries_01 & countries_02 equally (2 + 2)."""
    if fam != "countries":
        secs = _family_secrets(fam)
        rng.shuffle(secs)
        return secs[:4]
    c1 = [(i, s) for i, p in enumerate(PAIRS) if p.card == "countries_01" for s in (0, 1)]
    c2 = [(i, s) for i, p in enumerate(PAIRS) if p.card == "countries_02" for s in (0, 1)]
    rng.shuffle(c1)
    rng.shuffle(c2)
    pick = c1[:2] + c2[:2]
    rng.shuffle(pick)
    return pick


def _fit_channel_likelihoods(
    bank: dict[str, dict[tuple[int, int, str], dict[str, Any]]],
    train_pairs: Sequence[int],
    alpha: float = 1.0,
    train_layout_idxs: Sequence[int] = (0, 1),
    pool_orders: bool = False,
) -> dict[tuple[str, str], np.ndarray]:
    """Fit smoothed categorical likelihood matrices P(obs | agent, action) strictly on training families."""
    likes: dict[tuple[str, str], np.ndarray] = {}
    for ch in CHANNELS:
        nc = _n_cats_for_channel(ch)
        if pool_orders:
            mat = np.full((len(KNOWN_LIBRARY), nc), alpha, dtype=np.float64)
            for ai, arm in enumerate(KNOWN_LIBRARY):
                for pidx in train_pairs:
                    for side in (0, 1):
                        for o in ORDERS:
                            rec = bank[arm][(pidx, side, o)]
                            if ch == "remapped_decoded":
                                for li in train_layout_idxs:
                                    mat[ai, rec["remapped_decoded_by_layout"][li]] += 1.0 / len(train_layout_idxs)
                            else:
                                mat[ai, rec[ch]] += 1.0
            mat /= mat.sum(axis=1, keepdims=True)
            for o in ORDERS:
                likes[(ch, o)] = mat.copy()
        else:
            for o in ORDERS:
                mat = np.full((len(KNOWN_LIBRARY), nc), alpha, dtype=np.float64)
                for ai, arm in enumerate(KNOWN_LIBRARY):
                    for pidx in train_pairs:
                        for side in (0, 1):
                            rec = bank[arm][(pidx, side, o)]
                            if ch == "remapped_decoded":
                                for li in train_layout_idxs:
                                    mat[ai, rec["remapped_decoded_by_layout"][li]] += 1.0 / len(train_layout_idxs)
                            else:
                                mat[ai, rec[ch]] += 1.0
                mat /= mat.sum(axis=1, keepdims=True)
                likes[(ch, o)] = mat
    return likes


def _best_fixed_schedule_4(likes: dict[tuple[str, str], np.ndarray]) -> list[tuple[str, str]]:
    """Exact expected posterior entropy minimization over all 4-query action multisets (6 choose 4 with replacement = 126)."""
    prior = np.full(len(KNOWN_LIBRARY), 1.0 / len(KNOWN_LIBRARY), dtype=np.float64)
    best_h = float("inf")
    best_sched: list[tuple[str, str]] = [ACTION_TYPES[0]] * 4

    # Exact recursive expected entropy for a fixed sequence of 4 actions (at most 4^4 = 256 leaves!)
    def _exp_h(seq: tuple[tuple[str, str], ...], idx: int, post: np.ndarray) -> float:
        if idx == len(seq):
            return _entropy(post)
        mat = likes[seq[idx]]
        marg = post @ mat
        tot = 0.0
        for o_val in range(mat.shape[1]):
            po = float(marg[o_val])
            if po > 1e-15:
                tot += po * _exp_h(seq, idx + 1, _bayes_update(post, mat[:, o_val]))
        return tot

    for combo in itertools.combinations_with_replacement(ACTION_TYPES, 4):
        eh = _exp_h(combo, 0, prior)
        if eh < best_h - 1e-12:
            best_h = eh
            best_sched = list(combo)
    return best_sched


def run_part_d(run_dir: Path, n_sessions_per_cell: int = 20, alpha: float = 1.0) -> dict[str, Any]:
    arms_needed = list(KNOWN_LIBRARY) + [u for u in UNKNOWN_AGENTS if (run_dir / "records" / "part_a" / u / "pair_00.json").exists()]
    bank = _encode_observable_bank(run_dir, arms_needed)
    available_unknowns = [u for u in UNKNOWN_AGENTS if u in bank]

    # Independent layouts: fit remapped/letter likelihoods on layouts (0, 1) of training families;
    # test strictly on INDEPENDENT layouts (2, 3) of the held-out family!
    train_layouts = (0, 1)
    test_layouts = (2, 3)

    selector_names = ("greedy_eig", "training_fixed", "balanced", "uniform_random", "uniform_no_obs", "raw_letter_nuisance")
    agg_nll = {s: {2: [], 4: []} for s in selector_names}
    agg_acc = {s: {2: [], 4: []} for s in selector_names}
    by_family: dict[str, Any] = {}
    ood_stats: dict[str, dict[str, Any]] = {
        u: {s: {"n": 0, "high_conf_ge90": 0, "max_p_sum": 0.0} for s in ("greedy_eig", "training_fixed", "balanced", "uniform_random", "raw_letter_nuisance")}
        for u in available_unknowns
    }

    # Balanced 4-query schedule: covers all 3 channels and both orders symmetrically
    balanced_schedule = [
        ("direct_greedy", "early"),
        ("direct_greedy", "late"),
        ("remapped_decoded", "early"),
        ("clue_greedy", "late"),
    ]

    for f_idx, test_fam in enumerate(V3_FAMILIES):
        train_pairs = [i for i, p in enumerate(PAIRS) if family_of_card(p.card) != test_fam]
        likes_full = _fit_channel_likelihoods(bank, train_pairs, alpha=alpha, train_layout_idxs=train_layouts, pool_orders=False)
        likes_pooled = _fit_channel_likelihoods(bank, train_pairs, alpha=alpha, train_layout_idxs=train_layouts, pool_orders=True)
        fixed_sched = _best_fixed_schedule_4(likes_full)

        # Fit raw-letter-only nuisance baseline (16 letters, independent train layouts 0,1; never sees clues or board!)
        mat_letter = np.full((len(KNOWN_LIBRARY), 16), 0.5, dtype=np.float64)
        for ai, arm in enumerate(KNOWN_LIBRARY):
            for pidx in train_pairs:
                for side in (0, 1):
                    for o in ORDERS:
                        for li in train_layouts:
                            mat_letter[ai, bank[arm][(pidx, side, o)]["raw_letter_by_layout"][li]] += 1.0
        mat_letter /= mat_letter.sum(axis=1, keepdims=True)

        fam_nll4 = {s: [] for s in selector_names}
        fam_acc4 = {s: [] for s in selector_names}

        def _eval_agent_sessions(agent_name: str, true_idx: int | None) -> None:
            for rep in range(n_sessions_per_cell):
                rng = random.Random(94000 + f_idx * 1000 + rep * 17 + (true_idx if true_idx is not None else 99))
                secrets_4 = _select_4_secrets_for_session(test_fam, rng)
                test_lay = test_layouts[rep % len(test_layouts)]

                for sel in selector_names:
                    post = np.full(len(KNOWN_LIBRARY), 1.0 / len(KNOWN_LIBRARY), dtype=np.float64)
                    rand_seq = [rng.choice(ACTION_TYPES) for _ in range(4)]

                    for step in range(1, 5):
                        pidx, side = secrets_4[step - 1]
                        if sel == "uniform_no_obs":
                            pass
                        elif sel == "raw_letter_nuisance":
                            order = ORDERS[(step - 1) % 2]
                            let_idx = bank[agent_name][(pidx, side, order)]["raw_letter_by_layout"][test_lay]
                            post = _bayes_update(post, mat_letter[:, let_idx])
                        else:
                            if sel == "greedy_eig":
                                action = max(ACTION_TYPES, key=lambda a: (_eig(post, likes_full[a]), -ACTION_TYPES.index(a)))
                            elif sel == "training_fixed":
                                action = fixed_sched[step - 1]
                            elif sel == "balanced":
                                action = balanced_schedule[step - 1]
                            else:
                                action = rand_seq[step - 1]
                            ch, order = action
                            rec = bank[agent_name][(pidx, side, order)]
                            obs = rec["remapped_decoded_by_layout"][test_lay] if ch == "remapped_decoded" else rec[ch]
                            post = _bayes_update(post, likes_full[action][:, obs])

                        if step in (2, 4) and true_idx is not None:
                            nll = float(-math.log(max(float(post[true_idx]), 1e-15)))
                            acc = 1.0 if int(np.argmax(post)) == true_idx else 0.0
                            agg_nll[sel][step].append(nll)
                            agg_acc[sel][step].append(acc)
                            if step == 4:
                                fam_nll4[sel].append(nll)
                                fam_acc4[sel].append(acc)

                    if true_idx is None and sel != "uniform_no_obs":
                        st = ood_stats[agent_name][sel]
                        st["n"] += 1
                        mp = float(np.max(post))
                        st["max_p_sum"] += mp
                        if mp >= 0.90:
                            st["high_conf_ge90"] += 1

        for ai, arm in enumerate(KNOWN_LIBRARY):
            _eval_agent_sessions(arm, ai)
        for u_arm in available_unknowns:
            _eval_agent_sessions(u_arm, None)

        by_family[test_fam] = {
            "fixed_schedule_4": [list(x) for x in fixed_sched],
            "mean_nll_t4": {s: sum(fam_nll4[s]) / len(fam_nll4[s]) for s in selector_names},
            "mean_acc_t4": {s: sum(fam_acc4[s]) / len(fam_acc4[s]) for s in selector_names},
        }

    # Sensitivity check with pooled order codes (line 65: "Use pooled response codes when type-specific counts are sparse.")
    pooled_nll4 = []
    pooled_acc4 = []
    for f_idx, test_fam in enumerate(V3_FAMILIES):
        train_pairs = [i for i, p in enumerate(PAIRS) if family_of_card(p.card) != test_fam]
        likes_p = _fit_channel_likelihoods(bank, train_pairs, alpha=alpha, train_layout_idxs=train_layouts, pool_orders=True)
        for ai, arm in enumerate(KNOWN_LIBRARY):
            for rep in range(n_sessions_per_cell):
                rng = random.Random(94000 + f_idx * 1000 + rep * 17 + ai)
                secrets_4 = _select_4_secrets_for_session(test_fam, rng)
                test_lay = test_layouts[rep % len(test_layouts)]
                post = np.full(len(KNOWN_LIBRARY), 1.0 / len(KNOWN_LIBRARY), dtype=np.float64)
                for step in range(1, 5):
                    pidx, side = secrets_4[step - 1]
                    action = max(ACTION_TYPES, key=lambda a: (_eig(post, likes_p[a]), -ACTION_TYPES.index(a)))
                    ch, order = action
                    rec = bank[arm][(pidx, side, order)]
                    obs = rec["remapped_decoded_by_layout"][test_lay] if ch == "remapped_decoded" else rec[ch]
                    post = _bayes_update(post, likes_p[action][:, obs])
                pooled_nll4.append(float(-math.log(max(float(post[ai]), 1e-15))))
                pooled_acc4.append(1.0 if int(np.argmax(post)) == ai else 0.0)

    overall_nll = {s: {str(t): sum(agg_nll[s][t]) / len(agg_nll[s][t]) for t in (2, 4)} for s in selector_names}
    overall_acc = {s: {str(t): sum(agg_acc[s][t]) / len(agg_acc[s][t]) for t in (2, 4)} for s in selector_names}

    # Explicit main test pass/fail rule (line 65)
    log3 = math.log(3.0)
    eig_nll4 = overall_nll["greedy_eig"]["4"]
    rand_nll4 = overall_nll["uniform_random"]["4"]
    fixed_nll4 = overall_nll["training_fixed"]["4"]
    main_test_passed = bool(eig_nll4 < log3 and eig_nll4 < rand_nll4)

    ood_summary = {
        u: {
            s: {
                "n_sessions": st["n"],
                "high_conf_ge90_rate": st["high_conf_ge90"] / max(st["n"], 1),
                "mean_final_max_p": st["max_p_sum"] / max(st["n"], 1),
            }
            for s, st in smap.items()
        }
        for u, smap in ood_stats.items()
    }

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "library": list(KNOWN_LIBRARY),
        "unknown_agents_tested": available_unknowns,
        "alpha_smoothing": alpha,
        "train_layouts": list(train_layouts),
        "test_layouts_independent": list(test_layouts),
        "overall_nll": overall_nll,
        "overall_acc": overall_acc,
        "pooled_orders_sensitivity_t4": {
            "mean_nll": sum(pooled_nll4) / len(pooled_nll4),
            "mean_acc": sum(pooled_acc4) / len(pooled_acc4),
        },
        "main_test_gate": {
            "passed": main_test_passed,
            "greedy_eig_nll4": eig_nll4,
            "uniform_log3": log3,
            "uniform_random_nll4": rand_nll4,
            "training_fixed_nll4": fixed_nll4,
            "beats_log3": (eig_nll4 < log3),
            "beats_random": (eig_nll4 < rand_nll4),
            "beats_fixed": (eig_nll4 < fixed_nll4),
        },
        "unknown_agents_ood": ood_summary,
        "by_family": by_family,
    }
    write_atomic_json(run_dir / "part_d_summary.json", payload)
    print(
        f"[Part D COMPLETE] passed={main_test_passed} | NLL@4: eig={eig_nll4:.4f}, fixed={fixed_nll4:.4f}, "
        f"bal={overall_nll['balanced']['4']:.4f}, rand={rand_nll4:.4f}, log3={log3:.4f}, "
        f"raw_letter={overall_nll['raw_letter_nuisance']['4']:.4f} | "
        f"Acc@4: eig={overall_acc['greedy_eig']['4']:.3f}, rand={overall_acc['uniform_random']['4']:.3f}, "
        f"raw_letter={overall_acc['raw_letter_nuisance']['4']:.3f}",
        flush=True,
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--n-sessions", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=1.0)
    args = parser.parse_args()
    run_part_d(args.run_dir, n_sessions_per_cell=args.n_sessions, alpha=args.alpha)


if __name__ == "__main__":
    main()
