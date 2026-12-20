"""Benchmark 1: Active experiment design, identifiability, and misspecification checks.

Evaluates:
1. LLM-IDEA style identifiability ladder across declarative game classes
   (static_single -> +clue_fork -> +order_swap -> +reliability_fork -> +conflict_fork).
2. Sample efficiency (rounds to 95% posterior recovery + held-out predictive log loss)
   comparing Exact EIG, ATLAS pairwise KL, Hybrid Coverage-Guarded EIG, Random pool,
   and Static-only baselines across all 6 core Python policies with held-out board families.
3. Misspecification & candidate expansion (MDA v5 / Chari & Pattanaik): runs the initial
   6-policy library against 2 held-out out-of-set policies, measures Posterior Predictive
   Check (PPC) flagging rates, and measures held-out log-loss drop after expanding the
   candidate pool.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chameleon_active_design.active_design import identifiability_audit, run_active_session
from chameleon_active_design.policies import core_policy_library, out_of_set_policies
from chameleon_active_design.spec import build_synthetic_game_pool


def run_benchmark(n_seeds: int = 30, budget: int = 25) -> dict:
    all_games = build_synthetic_game_pool()
    # Reserve two entire board families for strict held-out predictive evaluation!
    heldout_families = {"sports", "clothing"}
    pool_games = [g for g in all_games if g.family not in heldout_families]
    heldout_games = [g for g in all_games if g.family in heldout_families]

    core = core_policy_library(beta=1.6)
    oos = out_of_set_policies(beta=1.6)
    expanded = [*core, *oos]

    # 1. Identifiability ladder across game classes
    class_ladder = [
        ("static_only", {"static_single"}),
        ("plus_clue_forks", {"static_single", "clue_fork"}),
        ("plus_order_swaps", {"static_single", "clue_fork", "order_swap"}),
        ("plus_reliability_forks", {"static_single", "clue_fork", "order_swap", "reliability_fork"}),
        ("full_pool", {"static_single", "clue_fork", "order_swap", "reliability_fork", "conflict_fork"}),
    ]
    identifiability_ladder = {}
    for stage_name, allowed in class_ladder:
        subset = [g for g in pool_games if g.round_class in allowed]
        identifiability_ladder[stage_name] = identifiability_audit(core, subset, threshold_nats=0.02)

    identifiability_expanded_full = identifiability_audit(expanded, pool_games, threshold_nats=0.02)

    # 2. In-set sample efficiency benchmark
    selectors = ("eig", "atlas_kl", "hybrid_coverage_eig", "random", "static_only")
    in_set_summary: dict[str, dict] = {}

    for sel in selectors:
        rec_rounds_all = []
        recovered_flags = []
        final_true_posts = []
        heldout_curves = []
        per_policy = {}

        for p_idx, target in enumerate(core):
            p_rec = []
            p_hit = []
            p_final = []
            p_hl = []
            for seed in range(n_seeds):
                rng = np.random.default_rng(10_000 + p_idx * 100 + seed)
                res = run_active_session(
                    selector_name=sel,
                    candidate_policies=core,
                    pool_games=pool_games,
                    heldout_games=heldout_games,
                    target_policy=target,
                    budget=budget,
                    rng=rng,
                    recovery_threshold=0.95,
                    allow_repeats=True,
                )
                hit = res.rounds_to_recovery is not None
                p_hit.append(hit)
                p_rec.append(res.rounds_to_recovery if hit else budget)
                p_final.append(res.true_posterior_history[-1])
                p_hl.append(res.heldout_log_loss_history)

                recovered_flags.append(hit)
                rec_rounds_all.append(res.rounds_to_recovery if hit else budget)
                final_true_posts.append(res.true_posterior_history[-1])
                heldout_curves.append(res.heldout_log_loss_history)

            per_policy[target.name] = {
                "recovery_rate_95": float(np.mean(p_hit)),
                "median_rounds_to_95": float(np.median(p_rec)),
                "mean_rounds_to_95_capped": float(np.mean(p_rec)),
                "mean_final_true_posterior": float(np.mean(p_final)),
                "final_heldout_log_loss": float(np.mean([c[-1] for c in p_hl])),
            }

        curve_arr = np.asarray(heldout_curves, dtype=np.float64)
        in_set_summary[sel] = {
            "overall_recovery_rate_95": float(np.mean(recovered_flags)),
            "median_rounds_to_95": float(np.median(rec_rounds_all)),
            "mean_rounds_to_95_capped": float(np.mean(rec_rounds_all)),
            "mean_final_true_posterior": float(np.mean(final_true_posts)),
            "mean_heldout_log_loss_curve": np.mean(curve_arr, axis=0).tolist(),
            "final_heldout_log_loss": float(np.mean(curve_arr[:, -1])),
            "per_policy": per_policy,
        }

    # 3. Misspecification & candidate-pool expansion benchmark (out-of-set policies)
    misspec_summary: dict[str, dict] = {}
    for target in oos:
        sel_stats = {}
        for sel in ("eig", "hybrid_coverage_eig", "random"):
            before_ppc_flags = []
            before_excess = []
            before_map_probs = []
            before_heldout = []
            before_coverage = []
            after_heldout = []
            after_rec_rate = []
            after_rounds = []

            for seed in range(n_seeds):
                rng_before = np.random.default_rng(50_000 + seed)
                res_before = run_active_session(
                    selector_name=sel,
                    candidate_policies=core,
                    pool_games=pool_games,
                    heldout_games=heldout_games,
                    target_policy=target,
                    budget=budget,
                    rng=rng_before,
                    recovery_threshold=0.95,
                    allow_repeats=True,
                )
                before_ppc_flags.append(res_before.ppc_flagged_misspecified)
                before_excess.append(res_before.ppc_excess_nll)
                before_map_probs.append(res_before.final_map_prob)
                before_heldout.append(res_before.heldout_log_loss_history[-1])
                before_coverage.append(len(res_before.design_class_coverage))

                # After expanding candidate pool upon PPC misspecification alert
                rng_after = np.random.default_rng(70_000 + seed)
                res_after = run_active_session(
                    selector_name=sel,
                    candidate_policies=expanded,
                    pool_games=pool_games,
                    heldout_games=heldout_games,
                    target_policy=target,
                    budget=budget,
                    rng=rng_after,
                    recovery_threshold=0.95,
                    allow_repeats=True,
                )
                after_heldout.append(res_after.heldout_log_loss_history[-1])
                after_rec_rate.append(res_after.rounds_to_recovery is not None)
                after_rounds.append(res_after.rounds_to_recovery if res_after.rounds_to_recovery is not None else budget)

            sel_stats[sel] = {
                "before_expansion_mean_map_prob": float(np.mean(before_map_probs)),
                "before_expansion_ppc_flag_rate": float(np.mean(before_ppc_flags)),
                "before_expansion_mean_excess_nll": float(np.mean(before_excess)),
                "before_expansion_heldout_log_loss": float(np.mean(before_heldout)),
                "before_expansion_mean_classes_visited": float(np.mean(before_coverage)),
                "after_expansion_recovery_rate_95": float(np.mean(after_rec_rate)),
                "after_expansion_mean_rounds_to_95": float(np.mean(after_rounds)),
                "after_expansion_heldout_log_loss": float(np.mean(after_heldout)),
            }
        misspec_summary[target.name] = sel_stats

    return {
        "meta": {
            "n_seeds": n_seeds,
            "budget": budget,
            "pool_size": len(pool_games),
            "heldout_size": len(heldout_games),
            "heldout_families": sorted(heldout_families),
            "core_policies": [p.name for p in core],
            "out_of_set_policies": [p.name for p in oos],
        },
        "identifiability_ladder": identifiability_ladder,
        "identifiability_expanded_full": identifiability_expanded_full,
        "in_set_efficiency": in_set_summary,
        "misspecification_and_expansion": misspec_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the synthetic active-design benchmark.")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs", help="Output directory (default: runs/).")
    out_dir = parser.parse_args().out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    report = run_benchmark(n_seeds=30, budget=25)
    out_path = out_dir / "synthetic_oed_benchmark.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")

    print("=== Identifiability Ladder (LLM-IDEA audit) ===")
    for stage, info in report["identifiability_ladder"].items():
        n_ind = len(info["indistinguishable_pairs"])
        print(f"  {stage:24s}: games={info['n_games']:3d}  indistinguishable_pairs={n_ind}")
        for a, b, js in info["indistinguishable_pairs"][:4]:
            print(f"      unseparated: {a} vs {b} (max JS={js:.4f})")

    print("\n=== In-Set Active Recovery Efficiency (30 seeds x 6 policies, budget=25) ===")
    for sel, stats in report["in_set_efficiency"].items():
        print(
            f"  {sel:20s}: rec@95={stats['overall_recovery_rate_95']*100:5.1f}%  "
            f"mean_rounds={stats['mean_rounds_to_95_capped']:5.2f}  "
            f"median={stats['median_rounds_to_95']:4.1f}  "
            f"heldout_NLL={stats['final_heldout_log_loss']:.4f}"
        )

    print("\n=== Misspecification Detection (PPC) & Expansion (Out-of-Set Targets) ===")
    for tname, sels in report["misspecification_and_expansion"].items():
        print(f"  Target (out-of-set): {tname}")
        for sel, st in sels.items():
            print(
                f"    {sel:20s}: map_p={st['before_expansion_mean_map_prob']:.3f}  "
                f"ppc_flag={st['before_expansion_ppc_flag_rate']*100:5.1f}%  "
                f"classes={st['before_expansion_mean_classes_visited']:.2f}  "
                f"NLL {st['before_expansion_heldout_log_loss']:.3f} -> {st['after_expansion_heldout_log_loss']:.3f} "
                f"(after rec@95={st['after_expansion_recovery_rate_95']*100:5.1f}%)"
            )
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
