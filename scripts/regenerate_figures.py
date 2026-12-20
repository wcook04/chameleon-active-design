"""Rebuild the results figures from archived JSON without loading model weights."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "data"
FIGURES = ROOT / "results" / "figures"
sys.path.insert(0, str(ROOT / "src"))

from chameleon_active_design.figures import (
    render_belief_probe_svg,
    render_board_choices_svg,
    render_causal_layer_svg,
    render_cross_role_mindswap_svg,
    render_echo_replay_svg,
    render_head_circuit_wo_svg,
    render_runner_up_svg,
    render_gain_svg,
    render_late_code_depth_svg,
    render_oed_recovery_svg,
    render_pair_response_svg,
    render_platos_key_svg,
    render_relabel_example_svg,
    render_strategic_pareto_svg,
    render_uncached_depth_and_partitions_svg,
)


def load_report(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def render_figures(out_dir: Path) -> None:
    synthetic = load_report(DATA / "synthetic_oed_benchmark.json")
    render_oed_recovery_svg(synthetic, out_dir / "fig1_active_oed_recovery.svg")

    for path in sorted(DATA.glob("model_suite_*.json")):
        report = load_report(path)
        tag = path.stem.removeprefix("model_suite_")
        regime = report["regime"]
        title = f"{report['model']} ({'pure semantic' if regime == 'pure_semantic_chat' else regime})"
        causal = report["causal_interventions"]
        render_causal_layer_svg(
            causal["layer_sweep"], causal["arm_summary"], title,
            out_dir / f"fig2_naming_vs_play_{tag}.svg",
        )
        render_belief_probe_svg(
            report["belief_state_probes"], title, out_dir / f"fig3_belief_probe_{tag}.svg",
        )

    for path in sorted(DATA.glob("platos_key_*.json")):
        report = load_report(path)
        tag = path.stem.removeprefix("platos_key_")
        source_layer, target_layer = report["source_layer"], report["target_layer"]
        if report["regime"] == "pure_semantic_chat":
            source, target, description = "Qwen3-1.7B", "Gemma 4 E2B-it", "Pure Semantic"
        else:
            source, target = report["source_model"], report["target_model"]
            description = f"{report['regime']} | {report['method']}"
        subtitle = (
            f"{source} (L{source_layer}) -> {target} (L{target_layer}) | "
            f"{description} | CKA={report['global_linear_cka']:.3f}"
        )
        render_platos_key_svg(
            report["counterfactual_overwrite"]["summary"], subtitle,
            out_dir / f"fig4_platos_key_{tag}.svg",
        )

    for path in sorted(DATA.glob("late_code_*.json")):
        if path.name.startswith("late_code_uncached"):
            continue
        report = load_report(path)
        causal = report.get("causal_suite")
        if causal is None:
            continue
        tag = path.stem.removeprefix("late_code_")
        render_late_code_depth_svg(
            causal["early_layer_sweep"], causal["controls"], f"{report['model']} ({report['regime']})",
            out_dir / f"fig5_late_code_depth_{tag}.svg",
        )

    unc_qwen = DATA / "late_code_uncached_qwen3_4b_paired_card.json"
    unc_gemma = DATA / "late_code_uncached_gemma4_e2b_paired_card.json"
    if unc_qwen.exists() and unc_gemma.exists():
        render_uncached_depth_and_partitions_svg(
            load_report(unc_qwen),
            load_report(unc_gemma),
            out_dir / "fig7_uncached_depth_and_partitions.svg",
        )

    cr_qwen = DATA / "cross_role_mindswap_qwen3_4b.json"
    cr_gemma = DATA / "cross_role_mindswap_gemma4_e2b.json"
    if cr_qwen.exists() and cr_gemma.exists():
        render_cross_role_mindswap_svg(
            load_report(cr_qwen),
            load_report(cr_gemma),
            out_dir / "fig8_cross_role_mindswap.svg",
        )

    hc_qwen = DATA / "head_circuit_parameters_qwen3_4b.json"
    hc_gemma = DATA / "head_circuit_parameters_gemma4_e2b.json"
    if hc_qwen.exists() and hc_gemma.exists():
        render_head_circuit_wo_svg(
            load_report(hc_qwen),
            load_report(hc_gemma),
            out_dir / "fig9_head_circuit_wo_parameters.svg",
        )

    last_word = DATA.parent / "last_word"
    render_board_choices_svg(load_report(last_word / "summary.json"), out_dir / "fig10_board_choices.svg")
    render_echo_replay_svg(load_report(last_word / "games.json"), out_dir / "fig11_echo_replay.svg")
    render_relabel_example_svg(load_report(last_word / "screen.json"), out_dir / "fig12_relabelling.svg")
    render_pair_response_svg(load_report(last_word / "summary.json"), out_dir / "fig13_pair_response.svg")

    day = load_report(DATA.parent / "day_run" / "summary.json")
    render_runner_up_svg(day, out_dir / "fig14_runner_up.svg")
    render_gain_svg(day, out_dir / "fig15_gain.svg")

    strategic = {}
    for path in sorted(DATA.glob("strategic_balance_*.json")):
        report = load_report(path)
        strategic[report["model"]] = report["strategies"]
    render_strategic_pareto_svg(strategic, out_dir / "fig6_strategic_dual_audience_pareto.svg")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare with the saved SVGs without overwriting them.")
    args = parser.parse_args()

    with TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        render_figures(out_dir)
        regenerated = sorted(out_dir.glob("*.svg"))
        if args.check:
            saved = {path.name: path for path in FIGURES.glob("*.svg")}
            differences = []
            for path in regenerated:
                existing = saved.pop(path.name, None)
                if existing is None or existing.read_bytes() != path.read_bytes():
                    differences.append(f"Missing or changed: {path.name}")
            differences.extend(f"No JSON source for: {name}" for name in sorted(saved))
            for problem in differences:
                print(problem, file=sys.stderr)
            if differences:
                return 1
            print(f"Verified {len(regenerated)} SVGs against the archived JSON.")
        else:
            for path in regenerated:
                (FIGURES / path.name).write_bytes(path.read_bytes())
            print(f"Regenerated {len(regenerated)} SVGs under results/figures/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
