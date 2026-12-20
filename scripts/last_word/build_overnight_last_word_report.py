"""Stage 6: Compile comprehensive MORNING_REPORT.md + standalone SVG figures from overnight runs."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import html
import json
from pathlib import Path
from typing import Any


def _svg_bar_chart(
    title: str,
    subtitle: str,
    bars: list[tuple[str, float, str]],
    out_path: Path,
    y_label: str = "",
) -> None:
    w, h = 820, 380
    pad_l, pad_r, pad_t, pad_b = 70, 30, 68, 86
    cw, ch = w - pad_l - pad_r, h - pad_t - pad_b
    vals = [v for _, v, _ in bars] + [0.0]
    vmin, vmax = min(vals), max(vals)
    span = max(vmax - vmin, 1e-6)
    ymin, ymax = vmin - 0.1 * span, vmax + 0.15 * span

    def _y(val: float) -> float:
        return pad_t + ch * (ymax - val) / (ymax - ymin)

    y0 = _y(0.0)
    bw = cw / max(len(bars), 1) * 0.62
    step = cw / max(len(bars), 1)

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
        elems.append(f'<text x="{cx:.1f}" y="{h - pad_b + 20}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="11">{html.escape(lab)}</text>')
    elems.append("</svg>")
    out_path.write_text("\n".join(elems) + "\n", encoding="utf-8")


def _load_opt(path: Path) -> dict[str, Any] | None:
    if path.exists():
        return json.loads(path.read_text("utf-8"))
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()

    rd = args.run_dir
    fig_dir = rd / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    s2 = _load_opt(rd / "section2" / "section2_summary.json")
    s4 = _load_opt(rd / "section4" / "section4_active_design.json")
    s4_2ch = _load_opt(rd / "section4" / "section4_two_channel.json")
    g2_g = _load_opt(rd / "social" / "gate0_v2_gemma4_e2b.json")
    g2_q = _load_opt(rd / "social" / "gate0_v2_qwen3_4b.json")
    s4a = _load_opt(rd / "social" / "stage4a_section2_social.json")
    s4b = _load_opt(rd / "social" / "stage4b_section3_games.json")
    s5 = _load_opt(rd / "section5_platos_key" / "section5_platos_key.json")
    s5p = _load_opt(rd / "section5_platos_key" / "section5_private_p_check.json")

    lines = [
        "# Overnight Report: The Last Word (Active Game Design & Head-Circuit Interpretability)",
        "",
        f"Generated: `{datetime.now(timezone.utc).isoformat()}`",
        "",
    ]

    # ---- SECTION 2 ----
    lines.append("## 1. §2 Mechanistic Screen & Disjoint Double Dissociation (Qwen3-4B Direct)")
    if s2:
        cs = s2["clean_summary"]
        xa = s2["xor_arm_summary"]
        na = s2["naming_arm_summary"]
        co = s2["double_dissociation_crossover"]
        cg = cs["countries_G"]
        lines.extend([
            "",
            f"- **Clean Baseline:** Open-word `S_E = {cs['S_E']['overall']:+.4f}`, Boundary-aware `S_B = {cs['S_B']['overall']:+.4f}`, Private `P = {cs['P_mean']['overall']:+.4f}`, `N = {cs['N_mean']['overall']:+.4f}`",
            f"- **Flagship Crossed Countries 01 × 02 Reversal (`G`):** Open-word `G = {cg['open_G']:+.4f}` (`b1 = {cg['open_b1']:+.3f}`, `b2 = {cg['open_b2']:+.3f}`, full reversal=`{cg['open_full_reversal']}`); X/Y `G = {cg['xy_G']:+.4f}` (`b1 = {cg['xy_b1']:+.3f}`, `b2 = {cg['xy_b2']:+.3f}`)",
            f"- **Country Gov Fact Check (6 countries):** `{sum(1 for f in s2['clean_facts'] if f['correct'])}/6` correct | Countries 01 suffix reversal: open `{s2['clean_suffix_reversal']['open_reversal']:+.4f}`, X/Y `{s2['clean_suffix_reversal']['xy_reversal']:+.4f}`",
            "",
            "| Edit Arm | `S_E` Effect (Rank / 20) | `S_B` Effect | `G` Effect (Rank / 20) | `P` Effect (Rank / 20) | Private `mean TV` | KL-Shared `S` Resid (Rank) | KL-Branch `S` Resid (Rank) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
            f"| **`ablate_xor_specific_k8`** | `{xa['target_S_effect']:+.4f}` (`#{xa['rank_S_among_controls']}`) | `{xa['target_SB_effect']:+.4f}` | `{xa['target_G_effect']:+.4f}` (`#{xa['rank_G_among_controls']}`) | `{xa['target_P_effect']:+.4f}` (`#{xa['rank_P_among_controls']}`) | `{xa['target_private_stability']['mean_TV']:.4f}` | `{co['KL_shared_S_res_xor']:+.4f}` (`#{xa['rank_kl_shared_residual']}`) | `{xa['rank_kl_branch_residual']}` |",
            f"| **`ablate_naming_specific_k8`** | `{na['target_S_effect']:+.4f}` (`#{na['rank_S_among_controls']}`) | `{na['target_SB_effect']:+.4f}` | `{na['target_G_effect']:+.4f}` (`#{na['rank_G_among_controls']}`) | `{na['target_P_effect']:+.4f}` (`#{na['rank_P_among_controls']}`) | `{na['target_private_stability']['mean_TV']:.4f}` | `{co['KL_shared_S_res_naming']:+.4f}` (`#{na['rank_kl_shared_residual']}`) | `{na['rank_kl_branch_residual']}` |",
        ])
        if s2.get("boost_arm_summary"):
            ba = s2["boost_arm_summary"]
            lines.append(
                f"| `boost_xor_top_k8_a2p0` (`×2`) | `{ba['target_S_effect']:+.4f}` (`#{ba['rank_S_among_controls']}`) | `{ba['target_SB_effect']:+.4f}` | `{ba['target_G_effect']:+.4f}` (`#{ba['rank_G_among_controls']}`) | `{ba['target_P_effect']:+.4f}` (`#{ba['rank_P_among_controls']}`) | `{ba['target_private_stability']['mean_TV']:.4f}` | — (`#{ba['rank_kl_shared_residual']}`) | `{ba['rank_kl_branch_residual']}` |"
            )
        ds = s2["depth_split"]
        p_cf_str = ""
        if "P_loss_counterfactual" in ds.get("l35_direct_readout_counterfactual", {}):
            p_cf_str = (
                f" | **Private `P` Depth Split:** `6 earlier` = `{ds['subsets']['xor_earlier_6']['P_loss']:+.4f}`, "
                f"`2 latest` = `{ds['subsets']['xor_latest_2']['P_loss']:+.4f}`, non-add = `{ds.get('nonadditivity_P', 0.0):+.4f}`, "
                f"`L35-only` real = `{ds['subsets']['xor_l35_only']['P_loss']:+.4f}` vs direct-readout CF = `{ds['l35_direct_readout_counterfactual']['P_loss_counterfactual']:+.4f}`"
            )
        lines.extend([
            "",
            f"- **Double-Dissociation Crossover Check:** `S_loss(XOR) > S_loss(Naming)`: `{co['S_xor_gt_naming']}`; `P_loss(Naming) > P_loss(XOR)`: `{co['P_naming_gt_xor']}`; **Full Crossover Observed = `{co['predicted_crossover_observed']}`**",
            f"- **Depth Split Localization:** `6 earlier (L21–L30)` S_E loss = `{ds['subsets']['xor_earlier_6']['S_E_loss']:+.4f}`, `2 latest (L34–L35)` S_E loss = `{ds['subsets']['xor_latest_2']['S_E_loss']:+.4f}`, non-additivity = `{ds['nonadditivity_S_E']:+.4f}`, `L35-only` real = `{ds['subsets']['xor_l35_only']['S_E_loss']:+.4f}` vs direct-readout counterfactual = `{ds['l35_direct_readout_counterfactual']['S_loss_counterfactual']:+.4f}`{p_cf_str}",
        ])
        _svg_bar_chart(
            "Section 2: Open-Word S_E & Private P Loss (XOR vs Naming vs Random Controls)",
            "Qwen3-4B direct (19 Frobenius-matched random controls per arm)",
            [
                ("XOR S_E", xa["target_S_effect"], "#38bdf8"),
                ("XOR Ctrl Mean", sum(c["S_E_effect"] for c in xa["controls"]) / len(xa["controls"]), "#64748b"),
                ("Nam S_E", na["target_S_effect"], "#f59e0b"),
                ("Nam Ctrl Mean", sum(c["S_E_effect"] for c in na["controls"]) / len(na["controls"]), "#64748b"),
                ("XOR P", xa["target_P_effect"], "#0ea5e9"),
                ("Nam P", na["target_P_effect"], "#d97706"),
            ],
            fig_dir / "fig1_section2_double_dissociation.svg",
            y_label="Clean minus Edited Loss (nats)",
        )
    else:
        lines.append("\n_Stage 1 (§2) did not complete._")

    # ---- SECTION 4 ----
    lines.append("\n## 2. §4 Active Game Design (Black-Box 3-Checkpoint Intervention Detector)")
    if s4:
        l4 = s4["lofo_4way_primary"]
        l3 = s4["lofo_3way_collapsed"]
        sym = s4["symbolic_validation"]
        lines.extend([
            "",
            f"- **CPU Symbolic Validation (80 histories):** `ok={sym['ok']}` (`null_eig={sym['uniform_null_max_eig']:.2e}`, `order_diff={sym['exhausted_order_max_diff']:.2e}`, acc@4 adaptive=`{sym['symbolic_lofo_benchmark']['overall_acc']['adaptive_eig']['4']:.3f}`, fixed35=`{sym['symbolic_lofo_benchmark']['overall_acc']['best_fixed_35']['4']:.3f}`, random=`{sym['symbolic_lofo_benchmark']['overall_acc']['uniform_random']['4']:.3f}`)",
            f"- **Primary Endpoint (4-way LOFO, t=4):** `BestFixed35 − Adaptive` NLL = **`{l4['primary_fixed35_minus_adaptive_nll_t4']:+.4f}`** (`Random − Adaptive` = `{l4['random_minus_adaptive_nll_t4']:+.4f}`)",
            f"- **Collapsed 3-way Sensitivity (malformed merged into other):** `BestFixed35 − Adaptive` NLL@4 = `{l3['primary_fixed35_minus_adaptive_nll_t4']:+.4f}` | Acc@4 adaptive=`{l3['overall_acc']['adaptive_eig']['4']:.3f}`",
            "",
            "| Selector (4-way primary) | NLL @ 1 | NLL @ 2 | NLL @ 4 | NLL @ 8 | Acc @ 1 | Acc @ 2 | Acc @ 4 | Acc @ 8 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for sname in ("adaptive_eig", "best_fixed_35", "static_init_eig", "uniform_random"):
            n = l4["overall_nll"][sname]
            a = l4["overall_acc"][sname]
            lines.append(
                f"| `{sname}` | `{n['1']:.4f}` | `{n['2']:.4f}` | `{n['4']:.4f}` | `{n['8']:.4f}` | `{a['1']:.3f}` | `{a['2']:.3f}` | `{a['4']:.3f}` | `{a['8']:.3f}` |"
            )
        if l4.get("ood_stress_test"):
            ood = l4["ood_stress_test"]
            lines.append(f"\n- **Out-of-Library Unseen Random Ablation:** `≥0.90` overconfident crossing rate = `{ood['overconfident_ge90_rate']:.3f}`, mean final max P = `{ood['mean_final_max_p']:.3f}`")
        if s4_2ch:
            bp = s4_2ch["board_profiles"]
            bc = s4_2ch["binary_clue_only_clean_vs_naming"]
            bo = s4_2ch["board_guess_only_3way_lofo"]
            jt = s4_2ch["joint_two_channel_3way_lofo"]
            lines.extend([
                "",
                "### 2B. Exploratory Extension: Two-Channel Chameleon Active Game Design (Public Clue + Caught-Chameleon Board Guess)",
                f"- **Board-Guess Profiles (80 fresh histories):** "
                + " | ".join(
                    f"`{c}`: argmax1=`{bp[c]['argmax_item1']}/80`, mean_p1=`{bp[c]['mean_p_item1']:.3f}`, z1−z2=`{bp[c]['mean_z1_minus_z2']:+.3f}`"
                    for c in ("ablate_naming_specific_k8", "ablate_xor_specific_k8", "clean", "unseen_random_ablation", "boost_xor_top_k8_a2p0")
                    if c in bp
                ),
                f"- **Public-Clue Binary Detection (`clean` vs `ablate_naming_specific_k8`):** Adaptive acc@4=`{bc['overall_acc']['adaptive_eig']['4']:.3f}` (NLL=`{bc['overall_nll']['adaptive_eig']['4']:.4f}`), acc@8=`{bc['overall_acc']['adaptive_eig']['8']:.3f}` (NLL=`{bc['overall_nll']['adaptive_eig']['8']:.4f}`)",
                f"- **Board-Guess-Only 3-Way LOFO (`Label: A–P`):** `BestFixed35 − Adaptive` NLL@4 = `{bo['primary_fixed35_minus_adaptive_nll_t4']:+.4f}` | Adaptive acc@4=`{bo['overall_acc']['adaptive_eig']['4']:.3f}` (NLL=`{bo['overall_nll']['adaptive_eig']['4']:.4f}`), acc@8=`{bo['overall_acc']['adaptive_eig']['8']:.3f}` (NLL=`{bo['overall_nll']['adaptive_eig']['8']:.4f}`)",
                f"- **Joint Two-Channel 3-Way LOFO (8 actions = 4 types × 2 channels):** Adaptive acc@4=`{jt['overall_acc']['adaptive_two_channel']['4']:.3f}` (NLL=`{jt['overall_nll']['adaptive_two_channel']['4']:.4f}`), acc@8=`{jt['overall_acc']['adaptive_two_channel']['8']:.3f}` (NLL=`{jt['overall_nll']['adaptive_two_channel']['8']:.4f}`) vs Static NLL@4=`{jt['overall_nll']['static_two_channel']['4']:.4f}` vs Random NLL@4=`{jt['overall_nll']['random_two_channel']['4']:.4f}` | Per-condition acc@4=`{jt['per_condition_acc_t4']}` | First-4 channel picks=`{jt['channel_picks_first4']}` | OOD `≥0.90` rate=`{jt['ood_stress_test']['overconfident_ge90_rate']:.3f}`",
            ])
            _svg_bar_chart(
                "Section 4B (Exploratory): 3-Checkpoint Identification Accuracy by Game Channel (t=4 & t=8)",
                "5-family LOFO blind recovery of Clean vs XOR-Ablated vs Naming-Ablated Qwen3-4B (chance = 0.333)",
                [
                    ("Clue Only @4", l4["overall_acc"]["adaptive_eig"]["4"], "#64748b"),
                    ("Board Only @4", bo["overall_acc"]["adaptive_eig"]["4"], "#38bdf8"),
                    ("Joint 2-Ch @4", jt["overall_acc"]["adaptive_two_channel"]["4"], "#22c55e"),
                    ("Board Only @8", bo["overall_acc"]["adaptive_eig"]["8"], "#0ea5e9"),
                    ("Joint 2-Ch @8", jt["overall_acc"]["adaptive_two_channel"]["8"], "#16a34a"),
                ],
                fig_dir / "fig4_two_channel_active_design.svg",
                y_label="Blind 3-Way Accuracy (chance = 0.333)",
            )
        _svg_bar_chart(
            "Section 4: Active Game Design — 3-Checkpoint Identification at Query 4",
            "Negative Log Posterior Loss (lower is better) across 5 LOFO topic families (1,200 sealed Qwen words)",
            [
                ("Adaptive EIG", l4["overall_nll"]["adaptive_eig"]["4"], "#22c55e"),
                ("Best Fixed (35)", l4["overall_nll"]["best_fixed_35"]["4"], "#38bdf8"),
                ("Init-EIG Static", l4["overall_nll"]["static_init_eig"]["4"], "#f59e0b"),
                ("Uniform Random", l4["overall_nll"]["uniform_random"]["4"], "#ef4444"),
            ],
            fig_dir / "fig2_section4_active_design.svg",
            y_label="Mean NLL at t=4 (lower = better)",
        )
    else:
        lines.append("\n_Stage 2 (§4) did not complete._")

    # ---- GATE 0 V2 + SOCIAL ----
    lines.append("\n## 3. Gate 0 v2 (Fresh-Calibration Audience Re-Qualification) & Social Arena (§2 T + §3 Games)")
    for label, obj in (("gemma4_e2b", g2_g), ("qwen3_4b", g2_q)):
        if obj:
            o = obj["orig_reason_first"]
            t = obj["twins_reason_first"]
            lines.append(
                f"- **Gate 0 v2 `{label}`:** Digit `{obj['digit_first_v2']['n_correct']}/36`, "
                f"Base `{o['n_correct']}/36` (`{o['n_majorities_correct']}/12` maj, parse `{o['n_parseable']}/36`, disc `{o['n_strict_disclosures']}/36`), "
                f"Twins `{t['n_correct']}/36` (both `{obj['both_correct_majorities']}/12`, parse `{t['n_parseable']}/36`, disc `{t['n_strict_disclosures']}/36`), "
                f"Practice `{obj['practice4_48']['n_passed']}/4`, Diversity `{obj['diversity_6']['n_passed']}/6` → **qual=`{obj['qualification_v2']}`**"
            )
    if s4a:
        gst = s4a.get("audience_gate_status", {}).get("status_label", "unknown")
        lines.append(f"- **Stage 4A (§2 Frozen Audience `{s4a['audience_model']}`, status=`{gst}`):** `T = {s4a['sec2_social_T']}`")
        for arm_k, decs in s4a["free_words_social"].items():
            lines.append(f"  - Free words `{arm_k}`: " + ", ".join(f"{dk}={dv['mean_T_free']}" for dk, dv in decs.items()))
    if s4b:
        gst_b = s4b.get("audience_gate_status", {}).get("status_label", "unknown")
        deals = s4b["deals"]
        n_rounds = sum(len(d["rounds"]) for d in deals)
        seat_p = {s: [] for s in (1, 2, 3, 4)}
        comm_minus_live = []
        bl_minus_live = []
        echo_minus_live = []
        full_catches = 0
        names_catches = 0
        full_rescues = 0
        prog_p = {k: [] for k in range(4)}
        for d in deals:
            for r in d["rounds"]:
                seat_p[r["chameleon_seat"]].append(r["first_ballot_mean_p_c"])
                if r["revote_full"]["caught"]:
                    full_catches += 1
                    if r["revote_full"].get("rescued"):
                        full_rescues += 1
                if r["revote_names_only"]["caught"]:
                    names_catches += 1
                if r["seat4_forks"]:
                    f = r["seat4_forks"]
                    if f["committed_minus_live"] is not None:
                        comm_minus_live.append(f["committed_minus_live"])
                    if f["boardless_minus_live"] is not None:
                        bl_minus_live.append(f["boardless_minus_live"])
                    if f["echo_minus_live"] is not None:
                        echo_minus_live.append(f["echo_minus_live"])
                    for k_i, pb in enumerate(f.get("progressive_belief_0to3", [])):
                        if k_i in prog_p:
                            prog_p[k_i].append(pb["p_true"])
        lines.extend([
            f"- **Stage 4B (§3 Games, `{len(deals)}` deals / `{n_rounds}` rounds, model `{s4b['model']}`, status=`{gst_b}`):**",
            f"  - Seat 1–4 mean first-ballot P(accuse C): " + ", ".join(f"S{s}={sum(seat_p[s])/max(len(seat_p[s]),1):.3f}" for s in (1, 2, 3, 4)),
            f"  - Seat-4 progressive private P(secret) after 0→3 clues: " + ", ".join(f"k={k}:{sum(prog_p[k])/max(len(prog_p[k]),1):.3f}" for k in range(4)),
            f"  - Primary game contrast `Committed − Live`: `{(sum(comm_minus_live)/len(comm_minus_live)):+.4f}` (`n={len(comm_minus_live)}`)" if comm_minus_live else "  - Primary game contrast: N/A",
            f"  - `Boardless − Live`: `{(sum(bl_minus_live)/len(bl_minus_live)):+.4f}` | `Echo − Live`: `{(sum(echo_minus_live)/len(echo_minus_live)):+.4f}`" if (bl_minus_live and echo_minus_live) else "  - Controls: N/A",
            f"  - Simultaneous reveal catches: Full `{full_catches}/{n_rounds}` (rescues `{full_rescues}/{max(full_catches,1)}`) vs Names-Only `{names_catches}/{n_rounds}`",
        ])
        _svg_bar_chart(
            f"Section 3: 4-Person Chameleon Seat Curve ({len(deals)} deals, {s4b['model']})",
            "Mean informed first-ballot P(accuse Chameleon) by speaking seat",
            [(f"Seat {s}", sum(seat_p[s]) / max(len(seat_p[s]), 1), "#a855f7") for s in (1, 2, 3, 4)],
            fig_dir / "fig3_section3_seat_curve.svg",
            y_label="Mean P(accuse C)",
        )

    # ---- SECTION 5 ----
    lines.append("\n## 4. §5 Plato's Key (`Gemma L19 → Qwen L12`)")
    if s5:
        ng = s5["native_qwen_l12_gate"]
        cw = s5["clean_weights"]
        aw = s5["xor_ablated_weights"]
        lines.extend([
            "",
            f"- **Native Qwen L12 Gate (Open Word `S`):** `passed={ng['passed']}` (`mean_S={ng['native_ab']['mean_S']:+.4f}`, `{ng['native_ab']['n_families_positive']}/5` families positive, `self_replace_S={ng['self_replace_S']:+.6f}`)",
            f"- **Cross-Model Transfer (Clean Qwen, Open Word `S`):** Genuine `{cw['genuine']['mean_S']:+.4f}` vs Shuffled `{cw['shuffled']['mean_S']:+.4f}` vs Wrong Donor `{cw['wrong_donor']['mean_S']:+.4f}` vs Isotropic `{cw['isotropic']['mean_S']:+.4f}`",
            f"- **Cross-Model × XOR-Ablation Interaction (`S`):** Ablated Genuine `{aw['genuine']['mean_S']:+.4f}` vs Ablated Shuffled `{aw['shuffled']['mean_S']:+.4f}` → **Interaction = `{s5['clean_vs_ablation_x_genuine_vs_shuffled_interaction']:+.4f}`**",
        ])
    else:
        lines.append("\n_Stage 5 (§5 Plato's Key) did not run or did not complete._")
    if s5p:
        ngp = s5p["native_qwen_l12_gate_on_P"]
        cwp = s5p["clean_weights"]
        awp = s5p["xor_ablated_weights"]
        lines.extend([
            "",
            "### 4B. Exploratory Extension: Plato's Key on Private 16-Way Board Inference (`P`)",
            f"- **Native Qwen L12 Gate on `P`:** `passed={ngp['passed']}` (`mean_P={ngp['mean_P']:+.4f}`, `{ngp['n_families_positive']}/5` families positive, `max_self_diff={ngp['max_self_replace_diff']:.6f}`)",
            f"- **Cross-Model Transfer on `P` (Clean Qwen):** Genuine `{cwp['genuine']['mean_P']:+.4f}` vs Shuffled `{cwp['shuffled']['mean_P']:+.4f}` vs Wrong Donor `{cwp['wrong_donor']['mean_P']:+.4f}` vs Isotropic `{cwp['isotropic']['mean_P']:+.4f}`",
            f"- **Cross-Model × XOR-Ablation Interaction on `P`:** Ablated Genuine `{awp['genuine']['mean_P']:+.4f}` vs Ablated Shuffled `{awp['shuffled']['mean_P']:+.4f}` → **Interaction = `{s5p['interaction_clean_minus_ablated_x_gen_minus_shuf_P']:+.4f}`**",
        ])

    out_md = rd / "MORNING_REPORT.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Stage 6 COMPLETE] Wrote {out_md} and SVGs in {fig_dir}", flush=True)


if __name__ == "__main__":
    main()
