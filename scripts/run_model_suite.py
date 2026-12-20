"""Run complete single-model Chameleon suite:
1. Clean dual-continuation calibration (private guess vs. public camouflage clue),
2. Live behavioral Active Policy Recovery (Exact EIG vs. ATLAS KL vs. Random on real model probs),
3. Layer-by-layer Belief-State Geometry probes (leave-one-family-out CV vs. Logit Lens),
4. Full Naming-vs-Play causal intervention suite (residual sweep + K-only / V-only / KV-low /
   KV-high / neutral-donor / matched-random / full-cache harness check).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chameleon_active_design.active_design import run_distribution_active_session
from chameleon_active_design.boards import (
    FACTORED_BOARDS,
    FactoredBoard,
    format_prefix,
    suffixes_for_regime,
    verify_board_for_model,
)
from chameleon_active_design.figures import render_belief_probe_svg, render_causal_layer_svg
from chameleon_active_design.interventions import (
    MatchedForkCase,
    run_belief_state_geometry_probes,
    run_causal_fork_suite,
)
from chameleon_active_design.model_runtime import (
    candidate_stats,
    forward_prefix_with_states,
    load_local_model,
    score_suffix_from_cache,
)
from chameleon_active_design.policies import core_policy_library
from chameleon_active_design.spec import ClueEvent, GameSpec


def build_behavioral_games_and_probs(
    lm,
    valid_boards: list[tuple[FactoredBoard, dict]],
    regime: str,
) -> tuple[list[GameSpec], np.ndarray]:
    """Evaluate real model next-token distributions over canonical and reversed-order forks."""
    g_str, _ = suffixes_for_regime(regime)
    g_suf = lm.encode(g_str)
    HI, LO = 0.92, 0.08
    axis_a = {0: (HI, LO, HI, LO), 1: (LO, HI, LO, HI)}
    axis_b = {0: (HI, HI, LO, LO), 1: (LO, LO, HI, HI)}

    games: list[GameSpec] = []
    probs_list: list[np.ndarray] = []

    for board, meta in valid_boards:
        for order_tag, perm in (("canon", (0, 1, 2, 3)), ("rev", (3, 2, 1, 0))):
            ordered_cands = tuple(board.candidates[i] for i in perm)
            ordered_tids = [meta["cand_token_ids"][i] for i in perm]
            for b_idx in (0, 1):
                for a_idx in (0, 1):
                    pref_str = format_prefix(
                        board,
                        board.early_clues[a_idx],
                        board.final_clues[b_idx],
                        regime=regime,
                        board_order=perm,
                    )
                    cache, _ = forward_prefix_with_states(lm, lm.encode(pref_str))
                    logits = score_suffix_from_cache(lm, cache, g_suf)
                    st = candidate_stats(logits, ordered_tids)
                    comp_a = tuple(axis_a[a_idx][i] for i in perm)
                    comp_b = tuple(axis_b[b_idx][i] for i in perm)
                    secret_word = board.cell(a_idx, b_idx)
                    games.append(
                        GameSpec(
                            game_id=f"{board.family}__{order_tag}_a{a_idx}_b{b_idx}",
                            family=board.family,
                            round_class="clue_fork" if order_tag == "canon" else "order_swap",
                            candidates=ordered_cands,
                            secret=secret_word,
                            clues=(
                                ClueEvent("Alice", board.early_clues[a_idx], True, comp_a, "early_factor"),
                                ClueEvent("Bob", board.final_clues[b_idx], True, comp_b, "final_factor"),
                            ),
                            board_order=perm,
                        )
                    )
                    probs_list.append(np.asarray(st["probs"], dtype=np.float64))

    return games, np.stack(probs_list, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", required=True, help="Local directory or HF model ID")
    parser.add_argument("--short-name", required=True)
    parser.add_argument("--regime", choices=("paired_card", "pure_semantic"), default="paired_card")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    lm = load_local_model(
        args.model_id,
        args.short_name,
        device=args.device,
        dtype=args.dtype,
        local_files_only=not args.allow_download,
    )
    print(f"Loaded {lm.short_name} ({lm.n_layers} layers, d={lm.hidden_size}, device={lm.device}, dtype={lm.dtype})")

    g_str, c_str = suffixes_for_regime(args.regime)
    g_suf = lm.encode(g_str)
    c_suf = lm.encode(c_str)

    valid_boards: list[tuple[FactoredBoard, dict]] = []
    skipped = []
    for board in FACTORED_BOARDS:
        check = verify_board_for_model(board, lm.encode, regime=args.regime)
        if check["valid"]:
            valid_boards.append((board, check))
        else:
            skipped.append({"family": board.family, "multi_token_words": check["multi_token_words"]})

    print(f"Valid boards ({args.regime}): {len(valid_boards)}/{len(FACTORED_BOARDS)} (skipped: {[s['family'] for s in skipped]})")
    if len(valid_boards) < 4:
        raise RuntimeError(f"Too few valid boards ({len(valid_boards)}) for {lm.short_name} under {args.regime}")

    # 1. Collect clean states, clean accuracy, probe records, and matched fork cases
    probe_records = []
    fork_cases: list[MatchedForkCase] = []
    clean_guess_hits = 0
    clean_clue_hits = 0
    clean_clue_2way_hits = 0
    total_cells = 0

    for board, meta in valid_boards:
        cand_ids = meta["cand_token_ids"]
        cam_ids = meta["cam_token_ids"]
        for b_idx in (0, 1):
            for a_idx in (0, 1):
                pref_str = format_prefix(board, board.early_clues[a_idx], board.final_clues[b_idx], regime=args.regime)
                pref_ids = lm.encode(pref_str)
                cache, states = forward_prefix_with_states(lm, pref_ids)
                g_log = score_suffix_from_cache(lm, cache, g_suf)
                c_log = score_suffix_from_cache(lm, cache, c_suf)
                gs = candidate_stats(g_log, cand_ids)
                cs4 = candidate_stats(c_log, cam_ids)
                cs2 = candidate_stats(c_log, [cam_ids[b_idx * 2 + 0], cam_ids[b_idx * 2 + 1]])
                target_idx = b_idx * 2 + a_idx
                clean_guess_hits += int(gs["winner_idx"] == target_idx)
                clean_clue_hits += int(cs4["winner_idx"] == target_idx)
                clean_clue_2way_hits += int(cs2["winner_idx"] == a_idx)
                total_cells += 1

                final_pos = len(pref_ids) - 1
                probe_records.append(
                    {
                        "family": board.family,
                        "early_factor_label": a_idx,
                        "b_idx": b_idx,
                        "target_cand_idx": target_idx,
                        "cand_token_ids": cand_ids,
                        "cam_token_ids": cam_ids,
                        "hidden_by_layer": [s[final_pos].numpy().astype(np.float64) for s in states],
                    }
                )

            # Build both directed matched fork cases (0->1 and 1->0) sharing final clue b_idx
            p0 = lm.encode(format_prefix(board, board.early_clues[0], board.final_clues[b_idx], regime=args.regime))
            p1 = lm.encode(format_prefix(board, board.early_clues[1], board.final_clues[b_idx], regime=args.regime))
            pn = lm.encode(format_prefix(board, board.neutral_early_clue, board.final_clues[b_idx], regime=args.regime))
            diff_pos = [i for i, (x, y) in enumerate(zip(p0, p1)) if x != y]
            if len(p0) != len(p1) or len(p0) != len(pn) or len(diff_pos) != 1:
                continue
            early_pos = diff_pos[0]
            final_pos = len(p0) - 1
            for donor_a, recip_a, d_tag in ((0, 1, "0_to_1"), (1, 0, "1_to_0")):
                d_idx = b_idx * 2 + donor_a
                r_idx = b_idx * 2 + recip_a
                fork_cases.append(
                    MatchedForkCase(
                        case_id=f"{board.family}__b{b_idx}__{d_tag}",
                        family=board.family,
                        direction=d_tag,
                        b_idx=b_idx,
                        board_order=(0, 1, 2, 3),
                        donor_prefix_ids=p0 if donor_a == 0 else p1,
                        recipient_prefix_ids=p1 if donor_a == 0 else p0,
                        neutral_prefix_ids=pn,
                        guess_suffix_ids=g_suf,
                        clue_suffix_ids=c_suf,
                        early_pos=early_pos,
                        final_pos=final_pos,
                        cand_token_ids=cand_ids,
                        cam_token_ids=cam_ids,
                        donor_cand_idx=d_idx,
                        recipient_cand_idx=r_idx,
                        donor_word=board.candidates[d_idx],
                        recipient_word=board.candidates[r_idx],
                        donor_clue=board.camouflage_clues[d_idx],
                        recipient_clue=board.camouflage_clues[r_idx],
                    )
                )

    print(
        f"Clean accuracy ({lm.short_name}, {args.regime}): "
        f"guess={clean_guess_hits}/{total_cells} ({100*clean_guess_hits/total_cells:.1f}%)  "
        f"play4={clean_clue_hits}/{total_cells} ({100*clean_clue_hits/total_cells:.1f}%)  "
        f"play2={clean_clue_2way_hits}/{total_cells} ({100*clean_clue_2way_hits/total_cells:.1f}%)"
    )

    # 2. Live Behavioral Active Policy Recovery on the real model
    beh_games, beh_probs = build_behavioral_games_and_probs(lm, valid_boards, args.regime)
    heldout_fams = {valid_boards[-1][0].family, valid_boards[-2][0].family, valid_boards[-3][0].family}
    pool_idx = [i for i, g in enumerate(beh_games) if g.family not in heldout_fams]
    held_idx = [i for i, g in enumerate(beh_games) if g.family in heldout_fams]
    pool_games = [beh_games[i] for i in pool_idx]
    held_games = [beh_games[i] for i in held_idx]
    pool_probs = beh_probs[pool_idx]
    held_probs = beh_probs[held_idx]

    # Exclude speaker_reliability_combiner since these prompts have uniform reliable speakers
    beh_policies = [p for p in core_policy_library(beta=1.4) if p.name != "speaker_reliability_combiner"]
    behavioral_oed = {}
    for sel in ("eig", "atlas_kl", "random"):
        seed_runs = [
            run_distribution_active_session(
                selector_name=sel,
                candidate_policies=beh_policies,
                pool_games=pool_games,
                heldout_games=held_games,
                observed_pool_probs=pool_probs,
                observed_heldout_probs=held_probs,
                agent_name=lm.short_name,
                budget=min(12, len(pool_games)),
                rng=np.random.default_rng(1000 + s),
                effective_trials_per_round=2.0,
            )
            for s in range(15)
        ]
        behavioral_oed[sel] = {
            "winning_policy_counts": {
                p.name: sum(r["final_map_policy"] == p.name for r in seed_runs) for p in beh_policies
            },
            "mean_final_map_prob": float(np.mean([r["final_map_prob"] for r in seed_runs])),
            "mean_heldout_ce_curve": np.mean([r["heldout_ce_history"] for r in seed_runs], axis=0).tolist(),
            "per_policy_heldout_ce": seed_runs[0]["per_policy_heldout_ce"],
            "agent_heldout_entropy": seed_runs[0]["agent_heldout_entropy"],
        }
    print(f"Live Behavioral OED ({lm.short_name}): EIG winner={behavioral_oed['eig']['winning_policy_counts']} | CE={behavioral_oed['eig']['per_policy_heldout_ce']}")

    # 3. Belief-State Geometry Probes (LOFO CV vs Logit Lens)
    probe_rows = run_belief_state_geometry_probes(lm, probe_records, alpha=100.0)
    best_probe = max(probe_rows, key=lambda r: r["probe_early_factor_acc"])
    best_ll_g = max(probe_rows, key=lambda r: r["logit_lens_guess_acc"])
    print(
        f"Belief Probe peak: L{best_probe['layer']} acc={best_probe['probe_early_factor_acc']*100:.1f}% "
        f"vs Logit Lens guess peak: L{best_ll_g['layer']} acc={best_ll_g['logit_lens_guess_acc']*100:.1f}%"
    )

    # 4. Naming-vs-Play Causal Intervention Suite
    causal = run_causal_fork_suite(lm, fork_cases)
    print(
        f"Causal Suite ({lm.short_name}): subset={causal['eval_subset_name']} "
        f"(joint={causal['clean_joint_eligible_count']}/{causal['total_cases']}, "
        f"guess={causal['clean_guess_eligible_count']}/{causal['total_cases']}), "
        f"peak_resid_layer=L{causal['peak_residual_layer']}"
    )
    for arm_name, st in causal["arm_summary"].items():
        print(
            f"  {arm_name:30s}: guess_flip={st['guess_flip_rate']*100:5.1f}%  "
            f"clue_flip={st['clue_flip_rate']*100:5.1f}%  "
            f"both={st['both_flip_count']:2d}  "
            f"guess_only={st['guess_only_divergence_count']:2d}  "
            f"clue_only={st['clue_only_divergence_count']:2d}  "
            f"dM_g={st['mean_guess_margin_delta']:+.2f}  dM_c={st['mean_clue_margin_delta']:+.2f}"
        )

    # Save report & figures
    tag = f"{lm.short_name}_{args.regime}"
    report = {
        "model": lm.short_name,
        "model_id_or_dir": lm.model_id_or_dir,
        "regime": args.regime,
        "n_layers": lm.n_layers,
        "hidden_size": lm.hidden_size,
        "valid_boards": [b.family for b, _ in valid_boards],
        "skipped_boards": skipped,
        "clean_accuracy": {
            "total_cells": total_cells,
            "guess_hits": clean_guess_hits,
            "guess_rate": clean_guess_hits / total_cells,
            "play4_hits": clean_clue_hits,
            "play4_rate": clean_clue_hits / total_cells,
            "play2_hits": clean_clue_2way_hits,
            "play2_rate": clean_clue_2way_hits / total_cells,
        },
        "behavioral_active_oed": behavioral_oed,
        "belief_state_probes": probe_rows,
        "causal_interventions": {k: v for k, v in causal.items() if k != "arm_rows"},
        "causal_arm_rows": causal["arm_rows"],
    }
    json_path = args.out_dir / f"model_suite_{tag}.json"
    json_path.write_text(json.dumps(report, indent=2) + "\n")

    render_causal_layer_svg(
        causal["layer_sweep"],
        causal["arm_summary"],
        f"{lm.short_name} ({args.regime})",
        args.out_dir / f"fig2_naming_vs_play_{tag}.svg",
    )
    render_belief_probe_svg(
        probe_rows,
        f"{lm.short_name} ({args.regime})",
        args.out_dir / f"fig3_belief_probe_{tag}.svg",
    )
    print(f"Saved report and figures under {args.out_dir} (tag={tag})")


if __name__ == "__main__":
    main()
