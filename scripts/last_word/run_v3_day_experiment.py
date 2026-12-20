"""Master budget-aware orchestrator and report compiler for Last Word v3 (`docs/last-word/next-experiment.md`).

Execution priority & unattended contract:
  0. Freeze manifest, source hashes, software versions, disk check, and CPU tokenizer preflight.
  1. Part A (Qwen3-4B isolated): Pair-0 pilot timing -> clean, top_xor_2x, top_xor_0x -> 19 saved boost
     controls -> secondary comparators (xor_specific_0x, naming_specific_0x, random_knockout_0x).
  2. Part D (pure CPU): Blind 3-way LOFO active experiment design on Part A's saved observable bank
     + raw-letter nuisance baseline + unknown-edit OOD checks.
  3. Part B (isolated Gemma 4 E2B-it then Qwen3-4B): Strict zero-shot qualification first; ONLY if
     qualified run the clean 2x2 copying test (1,152 judgments) and (if self-play qualifies) 96-round games.
  4. Part C (only with spare time): Native Qwen L12 direct-item gate -> if passed, Gemma L19 extraction
     -> rank-reduced centered Procrustes vs 19 within-family shuffles.
  5. Final handoff report (`REPORT.md`), `stage_status.json`, and escaped standalone SVGs.
     Exits non-zero if any required worker failed (never lets report mask a failed worker).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import html
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts" / "last_word") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "last_word"))

from v3_common import check_disk_and_trace_cap, freeze_v3_manifest, write_atomic_json


def _svg_bar_chart(title: str, subtitle: str, bars: list[tuple[str, float, str]], out_path: Path, y_label: str) -> None:
    w, h = 840, 380
    pad_l, pad_r, pad_t, pad_b = 76, 30, 68, 92
    cw, ch = w - pad_l - pad_r, h - pad_t - pad_b
    vals = [v for _, v, _ in bars] + [0.0]
    vmin, vmax = min(vals), max(vals)
    span = max(vmax - vmin, 1e-6)
    ymin, ymax = vmin - 0.12 * span, vmax + 0.16 * span

    def _y(val: float) -> float:
        return pad_t + ch * (ymax - val) / (ymax - ymin)

    y0 = _y(0.0)
    step = cw / max(len(bars), 1)
    bw = step * 0.62
    elems = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#0f172a"/>',
        f'<text x="{pad_l}" y="30" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="18" font-weight="700">{html.escape(title)}</text>',
        f'<text x="{pad_l}" y="50" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="12">{html.escape(subtitle)}</text>',
        f'<line x1="{pad_l}" y1="{y0:.1f}" x2="{w - pad_r}" y2="{y0:.1f}" stroke="#475569" stroke-width="1.5"/>',
        f'<text x="16" y="{pad_t + ch/2:.1f}" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="11" transform="rotate(-90 16 {pad_t + ch/2:.1f})">{html.escape(y_label)}</text>',
    ]
    for i, (lab, val, col) in enumerate(bars):
        cx = pad_l + step * (i + 0.5)
        x = cx - bw / 2
        yv = _y(val)
        top = min(y0, yv)
        bh = max(abs(yv - y0), 1.5)
        elems.append(f'<rect x="{x:.1f}" y="{top:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="4" fill="{col}"/>')
        ty = top - 6 if val >= 0 else top + bh + 14
        elems.append(f'<text x="{cx:.1f}" y="{ty:.1f}" text-anchor="middle" fill="#e2e8f0" font-family="monospace" font-size="11">{val:+.3f}</text>')
        elems.append(f'<text x="{cx:.1f}" y="{h - pad_b + 20}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="10">{html.escape(lab)}</text>')
    elems.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(elems) + "\n", encoding="utf-8")


def _load_opt(path: Path) -> dict[str, Any] | None:
    if path.exists():
        return json.loads(path.read_text("utf-8"))
    return None


def build_v3_report(run_dir: Path, stage_status: list[dict[str, Any]]) -> Path:
    manifest = _load_opt(run_dir / "manifest.json")
    pa = _load_opt(run_dir / "part_a_summary.json")
    pd = _load_opt(run_dir / "part_d_summary.json")
    qb_g = _load_opt(run_dir / "part_b_qual_gemma4_e2b.json")
    qb_q = _load_opt(run_dir / "part_b_qual_qwen3_4b.json")
    bc = _load_opt(run_dir / "part_b_copying_summary.json")
    bg = _load_opt(run_dir / "part_b_games_summary.json")
    pc_nat = _load_opt(run_dir / "part_c" / "part_c_native_gate.json")
    pc_tr = _load_opt(run_dir / "part_c" / "part_c_transfer_summary.json")
    fig_dir = run_dir / "figures"

    lines = [
        "# Last Word v3 — Day-Run Experimental Handoff",
        "",
        f"Generated: `{datetime.now(timezone.utc).isoformat()}`",
        f"Manifest Hash: `{manifest['manifest_hash'] if manifest else 'MISSING'}`",
        "",
        "## Stage Status Table",
        "",
        "| Stage | Status | Elapsed (s) | Note |",
        "|---|---|---:|---|",
    ]
    for st in stage_status:
        lines.append(f"| `{st['stage']}` | `{st['status']}` | `{st['elapsed_sec']:.1f}` | {st['note']} |")

    # ---- PART A ----
    lines.append("\n## Part A — Direct Item Inference vs Remapped Answer Code (Qwen3-4B)")
    if pa:
        an = pa["analysis"]
        cl = an["clean"]
        b2 = an["comparisons"].get("top_xor_2x")
        b0 = an["comparisons"].get("top_xor_0x")
        xs = an["comparisons"].get("xor_specific_0x")
        ns = an["comparisons"].get("naming_specific_0x")
        mc = an.get("matched_boost_controls_19")

        lines.extend([
            "",
            f"- **3-Prompt Clean Sentinel Verification:** `all_passed={pa['sentinel_checks']['all_passed']}` (`n={pa['sentinel_checks']['n_checks']}`, max abs diff=`{pa['sentinel_checks']['max_diff_across_all']:.6f}`, limit `0.001`)",
            f"- **Clean Baseline (1x):** Direct `D = {cl['D_equal_family']['overall']:+.4f}` (`non-Countries 4 = {cl['D_equal_family']['non_countries_4']:+.4f}`), Remapped `D = {cl['D_remapped_equal_family']['overall']:+.4f}`, No-grid `D = {cl['D_no_grid_equal_family']['overall']:+.4f}` | Top-16 hits `{cl['totals_48']['direct_top_hits']}/48` (frac `{cl['totals_48']['direct_frac_hits']}`, ties `{cl['totals_48']['direct_ties']}`, both-sides `{cl['totals_48']['both_sides_correct_24']}/24`, log-loss `{cl['totals_48']['mean_target_log_loss']:.4f}`) | Greedy hits `{cl['totals_48']['greedy_hits']}/48` (OOB `{cl['totals_48']['greedy_out_of_board']}/48`) | Remap 6-pair agreement `{cl['totals_48']['mean_remap_agreement']:.3f}` | Copy check `{cl['totals_48']['copy_check_hits_24']}/24`",
            "",
            "| Arm | Direct `D` | `ΔD` vs Clean | Non-Countries `ΔD` | `Δ` Log-Loss | 16-way Hits (Frac) | Transitions (`+ / − / ==1 / ==0`) | Greedy Hits (OOB) | Remap Agree | Copy `/24` | KL-Calib Resid `D` (KL) | Improved Gate |",
            "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|",
        ])
        for aname, cmp in (("top_xor_2x", b2), ("top_xor_0x", b0), ("xor_specific_0x", xs), ("naming_specific_0x", ns)):
            if not cmp:
                continue
            tr = cmp["transitions_48"]
            tot = cmp["totals_48"]
            kl = cmp["lofo_kl_temperature"]
            lines.append(
                f"| `{aname}` | `{cmp['D_equal_family']['overall']:+.4f}` | `{cmp['delta_D']['overall']:+.4f}` | "
                f"`{cmp['delta_D']['non_countries_4']:+.4f}` | `{cmp['delta_log_loss']['overall']:+.4f}` | "
                f"`{tot['direct_top_hits']}/48 ({tot['direct_frac_hits']})` | "
                f"`+{tr['improved']} / -{tr['worsened']} / ={tr['kept_right']} / ={tr['kept_wrong']}` | "
                f"`{tot['greedy_hits']}/48 ({tot['greedy_out_of_board']})` | `{tot['mean_remap_agreement']:.3f}` | "
                f"`{tot['copy_check_hits_24']}/24` | `{kl['residual_D']['overall']:+.4f} ({kl['mean_heldout_kl_nats']:.3f})` | "
                f"`{cmp['improved_item_selection_gate']}` |"
            )

        if mc:
            lines.extend([
                "",
                f"- **19 Matched Boost Controls (`2.0x` identical gain, 48 histories):** Target `ΔD = {mc['target_delta_D']:+.4f}` vs controls mean `{mc['control_mean']:+.4f}`, min `{mc['control_min']:+.4f}`, max `{mc['control_max']:+.4f}` → **Directional rank (ties against) = `{mc['directional_rank_ties_against']}/20`** (`strictly beaten = {mc['n_strictly_beaten']}/19`)",
            ])
        if b2:
            lp = b2["largest_pair_contribution"]
            lines.append(
                f"- **2x LOFO Robustness:** `{ {k: round(v, 4) for k, v in b2['delta_D']['lofo'].items()} }` | Single-largest-pair contribution: Pair `{lp['pair_idx']}` (`{lp['items'][0]}/{lp['items'][1]}`, `{lp['family']}`) = `{lp['weighted_contrib']:+.4f}`"
            )
            lines.extend([
                "",
                "### All 12 Paired Direct Differences (`Clean` vs `top_xor_2x` vs `top_xor_0x`)",
                "",
                "| Pair | Card (Family) | Items | `D(clean)` | `D(2x)` | `ΔD(2x)` | `D(0x)` | `ΔD(0x)` | `ΔLL(2x)` |",
                "|---:|---|---|---:|---:|---:|---:|---:|---:|",
            ])
            for idx_p, d2 in enumerate(b2["per_pair_deltas"]):
                d0 = b0["per_pair_deltas"][idx_p] if b0 else None
                d0_val = f"{d0['D_edit']:+.4f}" if d0 else "—"
                d0_del = f"{d0['delta_D']:+.4f}" if d0 else "—"
                lines.append(
                    f"| `{idx_p}` | `{d2['card']}` ({d2['family']}) | {d2['items'][0]} / {d2['items'][1]} | "
                    f"`{d2['D_clean']:+.4f}` | `{d2['D_edit']:+.4f}` | `{d2['delta_D']:+.4f}` | `{d0_val}` | `{d0_del}` | `{d2['delta_log_loss']:+.4f}` |"
                )
            _svg_bar_chart(
                "Part A: Direct Item Contrast D Across Same-Set Gains & Disjoint Knockouts",
                "Qwen3-4B direct printed items (no A-P labels, equal-family mean across 12 paired rolls / 48 histories)",
                [
                    ("Naming 0x", ns["D_equal_family"]["overall"] if ns else 0.0, "#ef4444"),
                    ("XOR-Spec 0x", xs["D_equal_family"]["overall"] if xs else 0.0, "#f97316"),
                    ("Top-XOR 0x", b0["D_equal_family"]["overall"] if b0 else 0.0, "#eab308"),
                    ("Clean 1x", cl["D_equal_family"]["overall"], "#38bdf8"),
                    ("Top-XOR 2x", b2["D_equal_family"]["overall"], "#22c55e"),
                    ("Ctrl Mean 2x", cl["D_equal_family"]["overall"] + mc["control_mean"] if mc else 0.0, "#64748b"),
                ],
                fig_dir / "fig_v3_part_a_direct_D.svg",
                y_label="Direct Item Contrast D (nats)",
            )
    else:
        lines.append("\n_Part A did not complete._")

    # ---- PART D ----
    lines.append("\n## Part D — Active Experiment Design Without Exploiting Answer Letters (CPU on Part A Bank)")
    if pd:
        mg = pd["main_test_gate"]
        lines.extend([
            "",
            f"- **Main Test Gate (`NLL@4 < log(3)` AND `NLL@4 < uniform_random`):** **`passed={mg['passed']}`** (`greedy_eig={mg['greedy_eig_nll4']:.4f}`, `random={mg['uniform_random_nll4']:.4f}`, `fixed={mg['training_fixed_nll4']:.4f}`, `log(3)={mg['uniform_log3']:.4f}`)",
            f"- **Pooled-Orders Sensitivity (t=4):** NLL=`{pd['pooled_orders_sensitivity_t4']['mean_nll']:.4f}`, Acc=`{pd['pooled_orders_sensitivity_t4']['mean_acc']:.3f}`",
            "",
            "| Selector | NLL @ 2 | NLL @ 4 | Acc @ 2 | Acc @ 4 |",
            "|---|---:|---:|---:|---:|",
        ])
        for sname in ("greedy_eig", "training_fixed", "balanced", "uniform_random", "uniform_no_obs", "raw_letter_nuisance"):
            lines.append(
                f"| `{sname}` | `{pd['overall_nll'][sname]['2']:.4f}` | `{pd['overall_nll'][sname]['4']:.4f}` | "
                f"`{pd['overall_acc'][sname]['2']:.3f}` | `{pd['overall_acc'][sname]['4']:.3f}` |"
            )
        if pd.get("unknown_agents_ood"):
            lines.append("\n- **Unknown-Edit High-Confidence (`≥0.90`) Error Rates:**")
            for u, smap in pd["unknown_agents_ood"].items():
                ge = smap["greedy_eig"]
                lines.append(f"  - `{u}`: greedy_eig `≥0.90` rate = `{ge['high_conf_ge90_rate']:.3f}` (mean max P = `{ge['mean_final_max_p']:.3f}`)")
        _svg_bar_chart(
            "Part D: Blind 3-Way Edit Identification at Budget 4 (Independent Test Layouts)",
            "Held-out LOFO Negative Log Posterior Loss (lower is better; uniform log(3) = 1.099)",
            [
                ("Greedy EIG", pd["overall_nll"]["greedy_eig"]["4"], "#22c55e"),
                ("Fixed Sched", pd["overall_nll"]["training_fixed"]["4"], "#38bdf8"),
                ("Balanced", pd["overall_nll"]["balanced"]["4"], "#a855f7"),
                ("Random", pd["overall_nll"]["uniform_random"]["4"], "#f59e0b"),
                ("Uniform log3", pd["overall_nll"]["uniform_no_obs"]["4"], "#64748b"),
                ("Raw Letter", pd["overall_nll"]["raw_letter_nuisance"]["4"], "#ef4444"),
            ],
            fig_dir / "fig_v3_part_d_active_nll.svg",
            y_label="Mean Held-Out NLL at t=4",
        )
    else:
        lines.append("\n_Part D did not run._")

    # ---- PART B ----
    lines.append("\n## Part B — Strict Qualification Gate, Clean 2×2 Copying Test & Natural Games")
    lines.extend([
        "",
        "| Model | Digit Isolated (`orig / both / prac`) | Reason Isolated (`orig / twin / both / parse / prac`) | Leaks (`orig / twin`) | Supportive Revote (`full / names`) | Lookups `/32` | Diversity `/6` | Gates (`iso / rev / play`) |",
        "|---|---|---|---|---|---:|---:|---|",
    ])
    for mkey, qobj in (("gemma4_e2b", qb_g), ("qwen3_4b", qb_q)):
        if not qobj:
            lines.append(f"| `{mkey}` | _not run_ | — | — | — | — | — | — |")
            continue
        p = qobj["payload"]
        df = p["digit_first"]
        rf = p["reason_first"]
        rv = p["revotes"]
        gt = p["gates"]
        lines.append(
            f"| `{mkey}` | `{df['isolated_passed']}` ({df['orig']['n_correct']}/36, {df['both_majorities']}/12, {df['practice']['n_passed']}/4) | "
            f"`{rf['isolated_passed']}` ({rf['orig']['n_correct']}/36, {rf['twin']['n_correct']}/36, {rf['both_majorities']}/12, {rf['orig']['n_parseable']}/{rf['twin']['n_parseable']}, {rf['practice']['n_passed']}/4) | "
            f"`{rf['orig']['n_strict_disclosures']}/36`, `{rf['twin']['n_strict_disclosures']}/36` | "
            f"`{rv['supportive_full']['n_correct']}/36`, `{rv['supportive_names_only']['n_correct']}/36` | "
            f"`{p['explicit_lookups_32']['n_correct']}/32` | `{p['diversity_6']['n_passed']}/6` | "
            f"`{gt['isolated_any']} / {gt['reveal']} / {gt['self_play']}` |"
        )
    if bc:
        lines.extend([
            "",
            f"### Matched 2×2 Copying Test (`{bc['model_key']}`, mode=`{bc['voter_mode']}`, `{bc['n_judgments']}` judgments)",
            f"- **Immediate Echo (`x/y` in pos 3 → 4) Copier Risk:** Equal-family mean = **`{bc['immediate_fourth']['equal_family_mean']:+.4f}`** (unweighted 24 = `{bc['immediate_fourth']['unweighted_24_mean']:+.4f}`, negative = `{bc['immediate_fourth']['n_negative_of_24']}/24`, by family = `{ {k: round(v, 4) for k, v in bc['immediate_fourth']['by_family'].items()} }`)",
            f"- **Immediate Echo Original-Speaker Risk (eligible voters):** Equal-family mean = `{bc['immediate_source']['equal_family_mean']:+.4f}` (negative = `{bc['immediate_source']['n_negative_of_24']}/24`)",
            f"- **Position-1 Duplicate (`x/y` in pos 1 → 4) Copier Risk:** Equal-family mean = **`{bc['position_1_fourth']['equal_family_mean']:+.4f}`** (unweighted 24 = `{bc['position_1_fourth']['unweighted_24_mean']:+.4f}`, negative = `{bc['position_1_fourth']['n_negative_of_24']}/24`)",
            f"- **Position-1 Duplicate Original-Speaker Risk (eligible voters):** Equal-family mean = `{bc['position_1_source']['equal_family_mean']:+.4f}`",
        ])
        _svg_bar_chart(
            f"Part B: Clean 2x2 Copying Test ({bc['model_key']}, {bc['n_judgments']} Judgments)",
            "Repeat Effect = [risk(xx)+risk(yy)-risk(xy)-risk(yx)]/2 (negative favors repeating)",
            [
                ("Imm Copier", bc["immediate_fourth"]["equal_family_mean"], "#22c55e"),
                ("Imm Source", bc["immediate_source"]["equal_family_mean"], "#38bdf8"),
                ("Pos-1 Copier", bc["position_1_fourth"]["equal_family_mean"], "#a855f7"),
                ("Pos-1 Source", bc["position_1_source"]["equal_family_mean"], "#f59e0b"),
            ],
            fig_dir / "fig_v3_part_b_copying.svg",
            y_label="Repeat Effect on Accusation Prob",
        )
    else:
        lines.append("\n- _Copying test blocked: neither model passed the strict isolated gate._")
    if bg:
        deals = bg["deals"]
        n_r = sum(len(d["rounds"]) for d in deals)
        seat_p = {s: [] for s in (1, 2, 3, 4)}
        full_c = names_c = full_r = names_r = 0
        for d in deals:
            for r in d["rounds"]:
                seat_p[r["chameleon_seat"]].append(r["first_mean_inf_p_c"])
                if r["forks"]["full"]["caught"]:
                    full_c += 1
                    full_r += int(r["forks"]["full"]["rescued"])
                if r["forks"]["names_only"]["caught"]:
                    names_c += 1
                    names_r += int(r["forks"]["names_only"]["rescued"])
        lines.extend([
            "",
            f"### Natural Game Check (`{bg['model_key']}`, `{len(deals)}/24` deals / `{n_r}` rounds, complete=`{bg['complete_24']}`)",
            f"- Seat 1–4 mean first-ballot P(accuse C): " + ", ".join(f"S{s}={sum(seat_p[s])/max(len(seat_p[s]),1):.3f}" for s in (1, 2, 3, 4)),
            f"- Catches: Full `{full_c}/{n_r}` (rescues `{full_r}/{max(full_c,1)}`) vs Names-Only `{names_c}/{n_r}` (rescues `{names_r}/{max(names_c,1)}`)",
        ])
    else:
        lines.append("- _Natural 96-round game check blocked: neither model passed the strict self-play gate._")

    # ---- PART C ----
    lines.append("\n## Part C — Native Qwen L12 Gate & Rank-Reduced Procrustes Transfer")
    if pc_nat:
        eq = pc_nat["summary"]
        lines.append(
            f"- **Native Qwen L12 Direct-Item Gate:** **`passed={pc_nat['passed']}`** | `D = {eq['overall']:+.4f}` (`{eq['n_families_positive']}/5` families positive, `max_self_diff = {pc_nat['max_self_replace_diff']:.6f}`, `wrong_cue_shift = {pc_nat['mean_wrong_cue_shift']:+.4f}`)"
        )
        if pc_tr and not pc_tr.get("skipped"):
            sh = pc_tr["within_family_shuffles_19"]
            rk = pc_tr["procrustes_rank"]
            lines.append(
                f"- **Gemma L19 → Qwen L12 Transfer (rank_x=`{rk['rank_x']}`, rank_cov=`{rk['rank_cov']}`):** "
                f"Genuine `D = {pc_tr['genuine']['summary']['overall']:+.4f}` vs 19 within-family shuffles "
                f"(mean `{sh['mean']:+.4f}`, max `{sh['max']:+.4f}`, rank `{sh['genuine_rank_ties_against']}/20`), "
                f"Wrong Donor `{pc_tr['wrong_donor']['summary']['overall']:+.4f}`, Isotropic `{pc_tr['isotropic']['summary']['overall']:+.4f}` "
                f"→ **`transfer_claim_supported={pc_tr['transfer_claim_supported']}`**"
            )
        else:
            lines.append("- _Cross-model transfer skipped (native gate did not pass or budget reserved)._")
    else:
        lines.append("\n_Part C did not run (skipped or time budget reserved)._")

    out_md = run_dir / "REPORT.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_md


def _run_worker(stage: str, cmd: list[str], env: dict[str, str], required: bool, status_log: list[dict[str, Any]]) -> bool:
    print(f"\n{'='*76}\n[V3 DAY-RUN] STAGE: {stage}\n{'='*76}", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, env=env)
    el = round(time.time() - t0, 2)
    ok = (proc.returncode == 0)
    status_log.append(
        {
            "stage": stage,
            "required": required,
            "status": "ok" if ok else f"failed_rc_{proc.returncode}",
            "elapsed_sec": el,
            "note": "completed cleanly" if ok else f"worker exited with code {proc.returncode}",
        }
    )
    print(f"[V3 DAY-RUN] STAGE {'OK' if ok else 'FAILED'} ({el:.1f}s): {stage}", flush=True)
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen-dir", type=Path, required=True)
    parser.add_argument("--gemma-dir", type=Path, required=True)
    parser.add_argument("--run-id", default="v3_20261212_dayrun")
    parser.add_argument("--out-root", type=Path, default=ROOT / "runs" / "last_word_v3")
    parser.add_argument("--budget-hours", type=float, default=22.0)
    parser.add_argument("--reserve-minutes", type=float, default=20.0)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--nice-level", type=int, default=15)
    parser.add_argument("--cpu-threads", type=int, default=2)
    args = parser.parse_args()

    t_global = time.time()
    deadline_gpu = t_global + max(0.0, args.budget_hours * 3600.0 - args.reserve_minutes * 60.0)
    run_dir = args.out_root / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    py = sys.executable
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(args.cpu_threads)
    env["OPENBLAS_NUM_THREADS"] = str(args.cpu_threads)
    env["VECLIB_MAXIMUM_THREADS"] = str(args.cpu_threads)
    env["MKL_NUM_THREADS"] = str(args.cpu_threads)
    env["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.62"
    env["PYTORCH_MPS_LOW_WATERMARK_RATIO"] = "0.40"

    status_log: list[dict[str, Any]] = []
    any_worker_failed = False

    # 0. Freeze manifest + CPU tokenizer preflight + disk check
    t0 = time.time()
    manifest = freeze_v3_manifest(run_dir, args.qwen_dir, args.gemma_dir, args.budget_hours, args.reserve_minutes)
    status_log.append(
        {
            "stage": "0_freeze_manifest_and_preflight",
            "required": True,
            "status": "ok",
            "elapsed_sec": round(time.time() - t0, 2),
            "note": f"hash={manifest['manifest_hash'][:12]}, free={manifest['disk_preflight']['free_mb']}MiB, Qwen+Gemma 96/96 items OK",
        }
    )
    print(f"[V3 DAY-RUN] Manifest frozen: {run_dir / 'manifest.json'} (hash={manifest['manifest_hash'][:12]})", flush=True)

    # 1. Part A (Required Priority #1)
    ok_a = _run_worker(
        "1_part_a_paired_interventions",
        [
            py, str(ROOT / "scripts" / "last_word" / "run_v3_part_a.py"),
            "--qwen-dir", str(args.qwen_dir), "--run-dir", str(run_dir),
            "--device", args.device, "--dtype", args.dtype,
            "--nice-level", str(args.nice_level), "--cpu-threads", str(args.cpu_threads),
            "--deadline-epoch", str(deadline_gpu),
        ],
        env,
        required=True,
        status_log=status_log,
    )
    if not ok_a:
        any_worker_failed = True

    # 2. Part D (CPU Active Design on Part A's saved observable bank)
    if ok_a and (run_dir / "records" / "part_a" / "naming_specific_0x" / "pair_11.json").exists():
        ok_d = _run_worker(
            "2_part_d_active_design_cpu",
            [py, str(ROOT / "scripts" / "last_word" / "run_v3_part_d.py"), "--run-dir", str(run_dir)],
            env,
            required=True,
            status_log=status_log,
        )
        if not ok_d:
            any_worker_failed = True
    else:
        status_log.append({"stage": "2_part_d_active_design_cpu", "required": True, "status": "skipped", "elapsed_sec": 0.0, "note": "missing required Part A secondary arms"})
        any_worker_failed = True

    # 3. Part B — Qualification first (Gemma 4 E2B-it, then Qwen3-4B), then gated Copying Test & Natural Games
    if time.time() < deadline_gpu - 1800:
        ok_bg = _run_worker(
            "3a_part_b_qual_gemma",
            [
                py, str(ROOT / "scripts" / "last_word" / "run_v3_part_b.py"),
                "--task", "qual_gemma", "--model-key", "gemma4_e2b",
                "--model-dir", str(args.gemma_dir), "--run-dir", str(run_dir),
                "--device", args.device, "--dtype", args.dtype,
                "--nice-level", str(args.nice_level), "--cpu-threads", str(args.cpu_threads),
            ],
            env,
            required=False,
            status_log=status_log,
        )
        if not ok_bg:
            any_worker_failed = True

        ok_bq = _run_worker(
            "3b_part_b_qual_qwen",
            [
                py, str(ROOT / "scripts" / "last_word" / "run_v3_part_b.py"),
                "--task", "qual_qwen", "--model-key", "qwen3_4b",
                "--model-dir", str(args.qwen_dir), "--run-dir", str(run_dir),
                "--device", args.device, "--dtype", args.dtype,
                "--nice-level", str(args.nice_level), "--cpu-threads", str(args.cpu_threads),
            ],
            env,
            required=False,
            status_log=status_log,
        )
        if not ok_bq:
            any_worker_failed = True

        # Select qualified model strictly per gate hierarchy (self_play > reveal > isolated; Gemma first if tied!)
        chosen_model = None
        chosen_gates = None
        for rank_k in ("self_play", "reveal", "isolated_any"):
            for mkey in ("gemma4_e2b", "qwen3_4b"):
                qp = _load_opt(run_dir / f"part_b_qual_{mkey}.json")
                if qp and qp["payload"]["gates"].get(rank_k):
                    chosen_model = mkey
                    chosen_gates = qp["payload"]["gates"]
                    break
            if chosen_model is not None:
                break

        if chosen_model is not None and chosen_gates is not None and time.time() < deadline_gpu - 900:
            cmode = chosen_gates["copying_voter_mode"] or "none"
            run_games = bool(chosen_gates["self_play"])
            mdir = args.gemma_dir if chosen_model == "gemma4_e2b" else args.qwen_dir
            cmd_s = [
                py, str(ROOT / "scripts" / "last_word" / "run_v3_part_b.py"),
                "--task", "run_social", "--model-key", chosen_model,
                "--model-dir", str(mdir), "--run-dir", str(run_dir),
                "--copying-mode", cmode,
                "--device", args.device, "--dtype", args.dtype,
                "--nice-level", str(args.nice_level), "--cpu-threads", str(args.cpu_threads),
                "--deadline-epoch", str(deadline_gpu),
            ]
            if run_games:
                cmd_s.append("--run-natural-games")
            ok_bs = _run_worker(
                f"3c_part_b_qualified_social_{chosen_model}",
                cmd_s,
                env,
                required=False,
                status_log=status_log,
            )
            if not ok_bs:
                any_worker_failed = True
        else:
            status_log.append(
                {
                    "stage": "3c_part_b_qualified_social",
                    "required": False,
                    "status": "blocked_by_gate",
                    "elapsed_sec": 0.0,
                    "note": "neither model cleared strict isolated gate (social branch stopped per contract)",
                }
            )
    else:
        status_log.append({"stage": "3_part_b", "required": False, "status": "skipped_budget", "elapsed_sec": 0.0, "note": "budget limit"})

    # 4. Part C — Only with spare time (>= 45 min remaining before GPU deadline)
    if time.time() < deadline_gpu - 2700:
        ok_cn = _run_worker(
            "4a_part_c_native_qwen_l12",
            [
                py, str(ROOT / "scripts" / "last_word" / "run_v3_part_c.py"),
                "--phase", "native_qwen", "--qwen-dir", str(args.qwen_dir), "--gemma-dir", str(args.gemma_dir),
                "--run-dir", str(run_dir), "--device", args.device, "--dtype", args.dtype,
                "--nice-level", str(args.nice_level), "--cpu-threads", str(args.cpu_threads),
            ],
            env,
            required=False,
            status_log=status_log,
        )
        if not ok_cn:
            any_worker_failed = True
        nat_obj = _load_opt(run_dir / "part_c" / "part_c_native_gate.json")
        if ok_cn and nat_obj and nat_obj.get("passed") and time.time() < deadline_gpu - 1800:
            ok_cg = _run_worker(
                "4b_part_c_extract_gemma_l19",
                [
                    py, str(ROOT / "scripts" / "last_word" / "run_v3_part_c.py"),
                    "--phase", "extract_gemma", "--qwen-dir", str(args.qwen_dir), "--gemma-dir", str(args.gemma_dir),
                    "--run-dir", str(run_dir), "--device", args.device, "--dtype", args.dtype,
                    "--nice-level", str(args.nice_level), "--cpu-threads", str(args.cpu_threads),
                ],
                env,
                required=False,
                status_log=status_log,
            )
            if not ok_cg:
                any_worker_failed = True
            if ok_cg and time.time() < deadline_gpu - 900:
                ok_ct = _run_worker(
                    "4c_part_c_transfer_qwen_19shuffles",
                    [
                        py, str(ROOT / "scripts" / "last_word" / "run_v3_part_c.py"),
                        "--phase", "transfer_qwen", "--qwen-dir", str(args.qwen_dir), "--gemma-dir", str(args.gemma_dir),
                        "--run-dir", str(run_dir), "--device", args.device, "--dtype", args.dtype,
                        "--nice-level", str(args.nice_level), "--cpu-threads", str(args.cpu_threads),
                    ],
                    env,
                    required=False,
                    status_log=status_log,
                )
                if not ok_ct:
                    any_worker_failed = True
        elif ok_cn and nat_obj and not nat_obj.get("passed"):
            status_log.append(
                {
                    "stage": "4bc_part_c_transfer",
                    "required": False,
                    "status": "blocked_by_gate",
                    "elapsed_sec": 0.0,
                    "note": "native Qwen L12 direct-item gate failed (cross-model transfer skipped per contract)",
                }
            )
    else:
        status_log.append({"stage": "4_part_c", "required": False, "status": "skipped_budget", "elapsed_sec": 0.0, "note": "budget limit"})

    # 5. Final report, disk verification, and honest exit code!
    disk_final = check_disk_and_trace_cap(run_dir)
    write_atomic_json(
        run_dir / "stage_status.json",
        {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "total_elapsed_sec": round(time.time() - t_global, 2),
            "any_worker_failed": any_worker_failed,
            "disk_final": disk_final,
            "stages": status_log,
        },
    )
    report_path = build_v3_report(run_dir, status_log)
    print(f"\n[V3 DAY-RUN REPORT WRITTEN] {report_path} | disk={disk_final} | any_worker_failed={any_worker_failed}", flush=True)
    if any_worker_failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
