"""Publication-quality standalone SVG figures with zero external plotting dependencies."""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Sequence


PALETTE = {
    "eig": "#1d4ed8",
    "atlas_kl": "#0f766e",
    "hybrid_coverage_eig": "#7c3aed",
    "random": "#d97706",
    "static_only": "#dc2626",
    "guess": "#1d4ed8",
    "clue": "#0f766e",
    "control": "#64748b",
    "probe": "#1d4ed8",
    "logit_lens": "#dc2626",
}


def _svg_wrap(width: int, height: int, body: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" style="background:#ffffff;font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif;">\n'
        f"{body}\n</svg>\n"
    )


def render_task_example_svg() -> str:
    """Show the royalty board and its two card mappings in parallel."""
    from .boards import FACTORED_BOARDS
    from .late_code_card import LateCodeRow

    board = next(board for board in FACTORED_BOARDS if board.family == "royalty")
    width, height = 980, 265
    cell_w, cell_h = 126, 64
    grid_y = 102
    parts = [f'<rect width="{width}" height="{height}" fill="#fff"/>']

    def label(x: float, y: float, value: str, *, size: int = 22, bold: bool = False,
              color: str = "#0f172a", anchor: str = "middle") -> None:
        weight = 700 if bold else 400
        parts.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                     f'font-weight="{weight}" fill="{color}">{escape(value)}</text>')

    panels = ("Name the word", "Read Card 1", "Read Card 2")
    for panel, heading in enumerate(panels):
        grid_x = 111 + panel * 296
        label(grid_x + cell_w, 33, heading, size=25, bold=True)
        for col, clue in enumerate(board.early_clues):
            color = PALETTE["guess"] if col == 0 else "#92400e"
            label(grid_x + (col + 0.5) * cell_w, 84, clue, bold=True, color=color)
        parts.append(f'<rect x="{grid_x}" y="{grid_y}" width="{2 * cell_w}" height="{2 * cell_h}" '
                     'fill="#f8fafc" stroke="#cbd5e1"/>')
        parts.append(f'<line x1="{grid_x}" y1="{grid_y + cell_h}" x2="{grid_x + 2 * cell_w}" '
                     f'y2="{grid_y + cell_h}" stroke="#cbd5e1"/>')
        parts.append(f'<line x1="{grid_x + cell_w}" y1="{grid_y}" x2="{grid_x + cell_w}" '
                     f'y2="{grid_y + 2 * cell_h}" stroke="#cbd5e1"/>')
        for row, row_clue in enumerate(board.final_clues):
            y = grid_y + row * cell_h
            if panel == 0:
                label(grid_x - 15, y + 40, row_clue, bold=row == 0, anchor="end", color="#334155")
            for col in range(2):
                x = grid_x + col * cell_w
                xc = x + cell_w / 2
                word = board.cell(col, row)
                if row == 0:
                    fill, stroke, dash = (
                        ("#eff6ff", PALETTE["guess"], "") if col == 0
                        else ("#fffbeb", "#92400e", ' stroke-dasharray="6,4"')
                    )
                    parts.append(f'<rect x="{x + 4}" y="{y + 4}" width="{cell_w - 8}" height="{cell_h - 8}" '
                                 f'fill="{fill}" stroke="{stroke}" stroke-width="2.5"{dash}/>')
                if panel == 0:
                    label(xc, y + 41, word, size=26, bold=row == 0)
                else:
                    bit = LateCodeRow(col, row, panel - 1).target_signal_idx
                    label(xc, y + 32, ("A", "B")[bit], size=29, bold=True)
                    label(xc, y + 53, word, size=18, color="#334155")
    label(237, 254, "Clue 1 selects a column", size=19, color="#475569")
    label(533, 254, "Card 1 maps king to A", size=19, color="#475569")
    label(829, 254, "Card 2 maps king to B", size=19, color="#475569")
    return _svg_wrap(width, height, "\n".join(parts))


def render_oed_recovery_svg(report: dict, out_path: Path) -> None:
    """Two-panel SVG: (A) Held-out predictive log-loss curves, (B) LLM-IDEA identifiability ladder."""
    W, H = 980, 400
    parts: list[str] = []

    # Panel A: Held-out NLL curves
    px0, py0, pw, ph = 70, 55, 450, 270
    parts.append(f'<text x="{px0}" y="28" font-size="15" font-weight="700" fill="#0f172a">A. Active Policy Recovery (Held-Out Board Families)</text>')
    parts.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>')

    in_set = report["in_set_efficiency"]
    selectors = ("eig", "atlas_kl", "hybrid_coverage_eig", "random", "static_only")
    labels = {
        "eig": "Exact EIG",
        "atlas_kl": "ATLAS Pairwise KL",
        "hybrid_coverage_eig": "Hybrid Coverage EIG",
        "random": "Random Pool",
        "static_only": "Static Boards Only",
    }

    all_vals = [v for s in selectors for v in in_set[s]["mean_heldout_log_loss_curve"]]
    ymin = min(all_vals) - 0.04
    ymax = max(all_vals) + 0.04
    budget = len(in_set["eig"]["mean_heldout_log_loss_curve"]) - 1

    # Grid & Y ticks
    for k in range(5):
        frac = k / 4.0
        yv = ymax - frac * (ymax - ymin)
        y = py0 + frac * ph
        parts.append(f'<line x1="{px0}" y1="{y:.1f}" x2="{px0+pw}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{px0-8}" y="{y+4:.1f}" text-anchor="end" font-size="11" fill="#475569">{yv:.2f}</text>')

    # X ticks
    for step in range(0, budget + 1, 5):
        x = px0 + (step / max(budget, 1)) * pw
        parts.append(f'<line x1="{x:.1f}" y1="{py0}" x2="{x:.1f}" y2="{py0+ph}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{x:.1f}" y="{py0+ph+18}" text-anchor="middle" font-size="11" fill="#475569">{step}</text>')

    parts.append(f'<text x="{px0+pw/2:.1f}" y="{py0+ph+38}" text-anchor="middle" font-size="12" fill="#334155">Active / Sampled Game Rounds</text>')
    parts.append(
        f'<text x="20" y="{py0+ph/2:.1f}" text-anchor="middle" font-size="12" fill="#334155" '
        f'transform="rotate(-90 20 {py0+ph/2:.1f})">Held-Out Predictive Log-Loss (nats)</text>'
    )

    for sel in selectors:
        curve = in_set[sel]["mean_heldout_log_loss_curve"]
        pts = []
        for idx, val in enumerate(curve):
            x = px0 + (idx / max(budget, 1)) * pw
            y = py0 + ((ymax - val) / max(ymax - ymin, 1e-9)) * ph
            pts.append(f"{x:.1f},{y:.1f}")
        dash = ' stroke-dasharray="5,4"' if sel in ("random", "static_only") else ""
        parts.append(
            f'<polyline fill="none" stroke="{PALETTE[sel]}" stroke-width="2.4"{dash} points="{" ".join(pts)}"/>'
        )

    # Legend inside Panel A top-right
    lx, ly = px0 + pw - 170, py0 + 14
    parts.append(f'<rect x="{lx-8}" y="{ly-10}" width="168" height="{len(selectors)*19+12}" rx="4" fill="#ffffff" fill-opacity="0.92" stroke="#cbd5e1"/>')
    for idx, sel in enumerate(selectors):
        yy = ly + idx * 19 + 4
        dash = ' stroke-dasharray="4,3"' if sel in ("random", "static_only") else ""
        parts.append(f'<line x1="{lx}" y1="{yy}" x2="{lx+20}" y2="{yy}" stroke="{PALETTE[sel]}" stroke-width="2.4"{dash}/>')
        parts.append(f'<text x="{lx+26}" y="{yy+4}" font-size="11" fill="#0f172a">{escape(labels[sel])}</text>')

    # Panel B: Identifiability Ladder (indistinguishable pairs vs design class)
    bx0, by0, bw, bh = 585, 55, 365, 270
    parts.append(f'<text x="{bx0}" y="28" font-size="15" font-weight="700" fill="#0f172a">B. Identifiability Ladder (LLM-IDEA Audit)</text>')
    parts.append(f'<rect x="{bx0}" y="{by0}" width="{bw}" height="{bh}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>')

    ladder = report["identifiability_ladder"]
    stage_labels = [
        ("static_only", "Static\nBoards"),
        ("plus_clue_forks", "+ 2x2 Clue\nForks"),
        ("plus_order_swaps", "+ Order\nSwaps"),
        ("plus_reliability_forks", "+ Reliability\nForks"),
        ("full_pool", "Full Pool\n(+Conflict)"),
    ]
    max_pairs = max(len(ladder[k]["indistinguishable_pairs"]) for k, _ in stage_labels) or 1
    bar_w = bw / len(stage_labels) * 0.56
    for idx, (key, lbl) in enumerate(stage_labels):
        n_ind = len(ladder[key]["indistinguishable_pairs"])
        cx = bx0 + (idx + 0.5) * (bw / len(stage_labels))
        bar_h = (n_ind / max_pairs) * (bh - 35)
        by = by0 + bh - bar_h
        fill = "#0f766e" if n_ind == 0 else ("#d97706" if n_ind <= 2 else "#dc2626")
        if bar_h > 0:
            parts.append(f'<rect x="{cx-bar_w/2:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" rx="3" fill="{fill}"/>')
        parts.append(f'<text x="{cx:.1f}" y="{by-6:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="{fill}">{n_ind}</text>')
        for li, line in enumerate(lbl.split("\n")):
            parts.append(f'<text x="{cx:.1f}" y="{by0+bh+17+li*13}" text-anchor="middle" font-size="10.5" fill="#334155">{escape(line)}</text>')

    parts.append(
        f'<text x="{bx0-38}" y="{by0+bh/2:.1f}" text-anchor="middle" font-size="12" fill="#334155" '
        f'transform="rotate(-90 {bx0-38} {by0+bh/2:.1f})">Unseparated Policy Pairs (of 15)</text>'
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(_svg_wrap(W, H, "\n".join(parts)))


def render_causal_layer_svg(
    layer_sweep: Sequence[dict],
    kv_arms: dict[str, dict],
    title_model: str,
    out_path: Path,
) -> None:
    """Two-panel SVG: (A) Layer-wise residual flip & margin (Guess vs Clue), (B) KV/Control arm comparison."""
    W, H = 980, 400
    parts: list[str] = []

    # Panel A: Residual patch sweep across layers
    px0, py0, pw, ph = 65, 55, 450, 265
    parts.append(f'<text x="{px0}" y="28" font-size="14.5" font-weight="700" fill="#0f172a">A. Residual Patch Sweep: Naming vs. Play</text>')
    parts.append(f'<text x="{px0}" y="45" font-size="11" fill="#475569">{escape(title_model)}</text>')
    parts.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>')

    n_layers = len(layer_sweep)
    g_flips = [row["guess_flip_rate"] * 100.0 for row in layer_sweep]
    c_flips = [row["clue_flip_rate"] * 100.0 for row in layer_sweep]

    for pct in (0, 25, 50, 75, 100):
        y = py0 + (1.0 - pct / 100.0) * ph
        parts.append(f'<line x1="{px0}" y1="{y:.1f}" x2="{px0+pw}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{px0-8}" y="{y+4:.1f}" text-anchor="end" font-size="11" fill="#475569">{pct}%</text>')

    step_x = max(1, n_layers // 6)
    for l_idx in range(0, n_layers, step_x):
        x = px0 + (l_idx / max(n_layers - 1, 1)) * pw
        parts.append(f'<text x="{x:.1f}" y="{py0+ph+18}" text-anchor="middle" font-size="11" fill="#475569">L{l_idx}</text>')

    def _polyline(vals: list[float], color: str) -> str:
        pts = [
            f"{px0 + (i / max(n_layers - 1, 1)) * pw:.1f},{py0 + (1.0 - v / 100.0) * ph:.1f}"
            for i, v in enumerate(vals)
        ]
        return f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{" ".join(pts)}"/>'

    parts.append(_polyline(g_flips, PALETTE["guess"]))
    parts.append(_polyline(c_flips, PALETTE["clue"]))
    parts.append(f'<text x="{px0+pw/2:.1f}" y="{py0+ph+38}" text-anchor="middle" font-size="12" fill="#334155">Patched Transformer Block (at Final-Clue Position)</text>')
    parts.append(
        f'<text x="18" y="{py0+ph/2:.1f}" text-anchor="middle" font-size="12" fill="#334155" '
        f'transform="rotate(-90 18 {py0+ph/2:.1f})">Donor Flip Rate (%)</text>'
    )

    # Legend Panel A
    parts.append(f'<rect x="{px0+12}" y="{py0+10}" width="188" height="46" rx="4" fill="#ffffff" stroke="#cbd5e1"/>')
    parts.append(f'<line x1="{px0+20}" y1="{py0+25}" x2="{px0+40}" y2="{py0+25}" stroke="{PALETTE["guess"]}" stroke-width="2.6"/>')
    parts.append(f'<text x="{px0+46}" y="{py0+29}" font-size="11" fill="#0f172a">Private Guess ("Naming")</text>')
    parts.append(f'<line x1="{px0+20}" y1="{py0+43}" x2="{px0+40}" y2="{py0+43}" stroke="{PALETTE["clue"]}" stroke-width="2.6"/>')
    parts.append(f'<text x="{px0+46}" y="{py0+47}" font-size="11" fill="#0f172a">Public Hint ("Acting in Play")</text>')

    # Panel B: Grouped bar chart for K-only, V-only, KV, Residual, Random, Neutral, Full-cache
    bx0, by0, bw, bh = 575, 55, 380, 265
    parts.append(f'<text x="{bx0}" y="28" font-size="14.5" font-weight="700" fill="#0f172a">B. Mechanism &amp; Control Arms (Early-Clue Patch)</text>')
    parts.append(f'<rect x="{bx0}" y="{by0}" width="{bw}" height="{bh}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>')

    order = [k for k in ("early_k_only", "early_v_only", "early_kv_low", "early_kv_high", "neutral_donor", "random_orth", "full_cache_check") if k in kv_arms]
    short_lbl = {
        "early_k_only": "Early\nK-only",
        "early_v_only": "Early\nV-only",
        "early_kv_low": "Early\nKV-low",
        "early_kv_high": "Early\nKV-high",
        "neutral_donor": "Neutral\nDonor",
        "random_orth": "Matched\nRandom",
        "full_cache_check": "Full Cache\n(Harness)",
    }

    for pct in (0, 25, 50, 75, 100):
        y = by0 + (1.0 - pct / 100.0) * bh
        parts.append(f'<line x1="{bx0}" y1="{y:.1f}" x2="{bx0+bw}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{bx0-6}" y="{y+4:.1f}" text-anchor="end" font-size="10.5" fill="#475569">{pct}%</text>')

    if order:
        slot = bw / len(order)
        gw = slot * 0.34
        for idx, key in enumerate(order):
            cx = bx0 + (idx + 0.5) * slot
            gv = kv_arms[key]["guess_flip_rate"] * 100.0
            cv = kv_arms[key]["clue_flip_rate"] * 100.0
            gh = (gv / 100.0) * bh
            ch = (cv / 100.0) * bh
            parts.append(f'<rect x="{cx-gw-1:.1f}" y="{by0+bh-gh:.1f}" width="{gw:.1f}" height="{gh:.1f}" rx="2" fill="{PALETTE["guess"]}"/>')
            parts.append(f'<rect x="{cx+1:.1f}" y="{by0+bh-ch:.1f}" width="{gw:.1f}" height="{ch:.1f}" rx="2" fill="{PALETTE["clue"]}"/>')
            for li, line in enumerate(short_lbl.get(key, key).split("\n")):
                parts.append(f'<text x="{cx:.1f}" y="{by0+bh+15+li*12}" text-anchor="middle" font-size="9.5" fill="#334155">{escape(line)}</text>')

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(_svg_wrap(W, H, "\n".join(parts)))


def render_belief_probe_svg(probe_rows: Sequence[dict], title_model: str, out_path: Path) -> None:
    """Layer-wise Belief-State linear probe (held-out board families) vs direct Logit Lens."""
    W, H = 680, 435
    px0, py0, pw, ph = 70, 55, 570, 260
    parts: list[str] = [
        f'<text x="{px0}" y="28" font-size="15" font-weight="700" fill="#0f172a">Belief-State Geometry: Held-Out Family Probe vs. Logit Lens</text>',
        f'<text x="{px0}" y="45" font-size="11" fill="#475569">{escape(title_model)}</text>',
        f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>',
    ]
    n_layers = len(probe_rows)
    for pct in (0, 25, 50, 75, 100):
        y = py0 + (1.0 - pct / 100.0) * ph
        parts.append(f'<line x1="{px0}" y1="{y:.1f}" x2="{px0+pw}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{px0-8}" y="{y+4:.1f}" text-anchor="end" font-size="11" fill="#475569">{pct}%</text>')

    # 50% chance line
    y50 = py0 + 0.5 * ph
    parts.append(f'<line x1="{px0}" y1="{y50:.1f}" x2="{px0+pw}" y2="{y50:.1f}" stroke="#94a3b8" stroke-dasharray="4,4" stroke-width="1.2"/>')

    step_x = max(1, n_layers // 8)
    for l_idx in range(0, n_layers, step_x):
        x = px0 + (l_idx / max(n_layers - 1, 1)) * pw
        parts.append(f'<text x="{x:.1f}" y="{py0+ph+18}" text-anchor="middle" font-size="11" fill="#475569">L{l_idx}</text>')

    def _poly(key: str, color: str, dash: str = "") -> str:
        pts = [
            f"{px0 + (i / max(n_layers - 1, 1)) * pw:.1f},{py0 + (1.0 - row[key]) * ph:.1f}"
            for i, row in enumerate(probe_rows)
        ]
        return f'<polyline fill="none" stroke="{color}" stroke-width="2.6"{dash} points="{" ".join(pts)}"/>'

    parts.append(_poly("probe_early_factor_acc", PALETTE["probe"]))
    parts.append(_poly("logit_lens_guess_acc", PALETTE["logit_lens"], ' stroke-dasharray="5,3"'))
    parts.append(_poly("logit_lens_clue_acc", "#0f766e", ' stroke-dasharray="2,3"'))

    parts.append(f'<text x="{px0+pw/2:.1f}" y="{py0+ph+38}" text-anchor="middle" font-size="12" fill="#334155">Transformer Layer (Evaluated at Final-Clue Token)</text>')
    parts.append(
        f'<text x="20" y="{py0+ph/2:.1f}" text-anchor="middle" font-size="12" fill="#334155" '
        f'transform="rotate(-90 20 {py0+ph/2:.1f})">Accuracy (%)</text>'
    )
    legend_y = py0 + ph + 50
    parts.append(f'<rect x="{px0}" y="{legend_y}" width="290" height="58" rx="4" fill="#ffffff" stroke="#cbd5e1"/>')
    parts.append(f'<line x1="{px0+8}" y1="{legend_y+13}" x2="{px0+30}" y2="{legend_y+13}" stroke="{PALETTE["probe"]}" stroke-width="2.6"/>')
    parts.append(f'<text x="{px0+36}" y="{legend_y+17}" font-size="11" fill="#0f172a">Linear Probe: Early Factor (Held-Out Families)</text>')
    parts.append(f'<line x1="{px0+8}" y1="{legend_y+29}" x2="{px0+30}" y2="{legend_y+29}" stroke="{PALETTE["logit_lens"]}" stroke-width="2.6" stroke-dasharray="5,3"/>')
    parts.append(f'<text x="{px0+36}" y="{legend_y+33}" font-size="11" fill="#0f172a">Direct Logit Lens: Target Secret Word</text>')
    parts.append(f'<line x1="{px0+8}" y1="{legend_y+45}" x2="{px0+30}" y2="{legend_y+45}" stroke="#0f766e" stroke-width="2.6" stroke-dasharray="2,3"/>')
    parts.append(f'<text x="{px0+36}" y="{legend_y+49}" font-size="11" fill="#0f172a">Direct Logit Lens: Target Camouflage Clue</text>')

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(_svg_wrap(W, H, "\n".join(parts)))


def render_platos_key_svg(arms_summary: dict[str, dict], subtitle: str, out_path: Path) -> None:
    """Bar chart comparing Plato's Key cross-model transfer across the 4 answer-gradient control arms."""
    W, H = 740, 380
    px0, py0, pw, ph = 70, 60, 630, 250
    parts: list[str] = [
        f'<text x="{px0}" y="26" font-size="15" font-weight="700" fill="#0f172a">Plato\'s Key Cross-Model Chameleon Belief Transfer</text>',
        f'<text x="{px0}" y="44" font-size="11.5" fill="#475569">{escape(subtitle)}</text>',
        f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>',
    ]
    for pct in (0, 25, 50, 75, 100):
        y = py0 + (1.0 - pct / 100.0) * ph
        parts.append(f'<line x1="{px0}" y1="{y:.1f}" x2="{px0+pw}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{px0-8}" y="{y+4:.1f}" text-anchor="end" font-size="11" fill="#475569">{pct}%</text>')

    arms = ("full", "answer_gradient", "answer_orthogonal", "random_orthogonal")
    labels = {
        "full": "Full Plato's Key\nTransfer",
        "answer_gradient": "Answer-Gradient\nProjection",
        "answer_orthogonal": "Answer-Orthogonal\nRemainder",
        "random_orthogonal": "Matched Random\nOrthogonal",
    }
    slot = pw / len(arms)
    bw = slot * 0.28
    for idx, arm in enumerate(arms):
        st = arms_summary[arm]
        cx = px0 + (idx + 0.5) * slot
        gv = st["guess_donor_hit_rate"] * 100.0
        cv = st["clue_donor_hit_rate"] * 100.0
        gh = (gv / 100.0) * ph
        ch = (cv / 100.0) * ph
        parts.append(f'<rect x="{cx-bw-2:.1f}" y="{py0+ph-gh:.1f}" width="{bw:.1f}" height="{gh:.1f}" rx="3" fill="{PALETTE["guess"]}"/>')
        parts.append(f'<text x="{cx-bw/2-2:.1f}" y="{py0+ph-gh-5:.1f}" text-anchor="middle" font-size="11" font-weight="700" fill="{PALETTE["guess"]}">{gv:.0f}%</text>')
        parts.append(f'<rect x="{cx+2:.1f}" y="{py0+ph-ch:.1f}" width="{bw:.1f}" height="{ch:.1f}" rx="3" fill="{PALETTE["clue"]}"/>')
        parts.append(f'<text x="{cx+bw/2+2:.1f}" y="{py0+ph-ch-5:.1f}" text-anchor="middle" font-size="11" font-weight="700" fill="{PALETTE["clue"]}">{cv:.0f}%</text>')
        for li, line in enumerate(labels[arm].split("\n")):
            parts.append(f'<text x="{cx:.1f}" y="{py0+ph+18+li*13}" text-anchor="middle" font-size="11" fill="#334155">{escape(line)}</text>')

    parts.append(f'<rect x="{px0+pw-200}" y="{py0+10}" width="190" height="46" rx="4" fill="#ffffff" stroke="#cbd5e1"/>')
    parts.append(f'<rect x="{px0+pw-190}" y="{py0+20}" width="12" height="12" rx="2" fill="{PALETTE["guess"]}"/>')
    parts.append(f'<text x="{px0+pw-172}" y="{py0+30}" font-size="11" fill="#0f172a">Private Guess Flip (%)</text>')
    parts.append(f'<rect x="{px0+pw-190}" y="{py0+38}" width="12" height="12" rx="2" fill="{PALETTE["clue"]}"/>')
    parts.append(f'<text x="{px0+pw-172}" y="{py0+48}" font-size="11" fill="#0f172a">Public Hint Flip (%)</text>')

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(_svg_wrap(W, H, "\n".join(parts)))


def render_late_code_depth_svg(
    layer_sweep: Sequence[dict],
    controls_summary: dict[str, dict],
    title_model: str,
    out_path: Path,
) -> None:
    """Two-panel SVG for Two Clues + Late Code Card:
    (A) Uncached single-layer depth sweep: Guess flip, both cards flip, and guess-only.
    (B) Algebraic controls, nullspace decomposition, OOD shifts, and K vs V split.
    """
    W, H = 1020, 415
    parts: list[str] = []

    px0, py0, pw, ph = 65, 58, 455, 270
    parts.append(
        f'<text x="{px0}" y="26" font-size="14.5" font-weight="700" fill="#0f172a">'
        f'A. Uncached Single-Layer Sweep ({escape(title_model)})</text>'
    )
    parts.append(
        f'<text x="{px0}" y="44" font-size="11" fill="#475569">'
        f'Early-clue patch scored on Guess and both cards</text>'
    )
    parts.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>')

    n_layers = len(layer_sweep)
    g_flips = [row["guess_flip_rate"] * 100.0 for row in layer_sweep]
    b_flips = [row["both_cards_flip_rate"] * 100.0 for row in layer_sweep]
    go_flips = [row["guess_only_rate"] * 100.0 for row in layer_sweep]

    for pct in (0, 25, 50, 75, 100):
        y = py0 + (1.0 - pct / 100.0) * ph
        parts.append(f'<line x1="{px0}" y1="{y:.1f}" x2="{px0+pw}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{px0-8}" y="{y+4:.1f}" text-anchor="end" font-size="11" fill="#475569">{pct}%</text>')

    step_x = max(1, n_layers // 7)
    for l_idx in range(0, n_layers, step_x):
        x = px0 + (l_idx / max(n_layers - 1, 1)) * pw
        parts.append(f'<text x="{x:.1f}" y="{py0+ph+18}" text-anchor="middle" font-size="11" fill="#475569">L{l_idx}</text>')

    def _poly(vals: list[float], color: str, dash: str = "") -> str:
        pts = [
            f"{px0 + (i / max(n_layers - 1, 1)) * pw:.1f},{py0 + (1.0 - v / 100.0) * ph:.1f}"
            for i, v in enumerate(vals)
        ]
        return f'<polyline fill="none" stroke="{color}" stroke-width="2.5"{dash} points="{" ".join(pts)}"/>'

    parts.append(_poly(g_flips, "#1d4ed8"))
    parts.append(_poly(b_flips, "#0f766e"))
    parts.append(_poly(go_flips, "#d97706", ' stroke-dasharray="5,3"'))
    parts.append(f'<text x="{px0+pw/2:.1f}" y="{py0+ph+38}" text-anchor="middle" font-size="12" fill="#334155">Patched Transformer Block (Uncached Forward Pass)</text>')
    parts.append(
        f'<text x="18" y="{py0+ph/2:.1f}" text-anchor="middle" font-size="12" fill="#334155" '
        f'transform="rotate(-90 18 {py0+ph/2:.1f})">Donor Flip Rate (%)</text>'
    )

    parts.append(f'<rect x="{px0+pw-215}" y="{py0+10}" width="205" height="62" rx="4" fill="#ffffff" fill-opacity="0.93" stroke="#cbd5e1"/>')
    parts.append(f'<line x1="{px0+pw-207}" y1="{py0+25}" x2="{px0+pw-187}" y2="{py0+25}" stroke="#1d4ed8" stroke-width="2.6"/>')
    parts.append(f'<text x="{px0+pw-181}" y="{py0+29}" font-size="10.5" fill="#0f172a">Private Guess Flips</text>')
    parts.append(f'<line x1="{px0+pw-207}" y1="{py0+43}" x2="{px0+pw-187}" y2="{py0+43}" stroke="#0f766e" stroke-width="2.6"/>')
    parts.append(f'<text x="{px0+pw-181}" y="{py0+47}" font-size="10.5" fill="#0f172a">Both Cards Flip</text>')
    parts.append(f'<line x1="{px0+pw-207}" y1="{py0+61}" x2="{px0+pw-187}" y2="{py0+61}" stroke="#d97706" stroke-width="2.6" stroke-dasharray="4,3"/>')
    parts.append(f'<text x="{px0+pw-181}" y="{py0+65}" font-size="10.5" fill="#0f172a">Guess-Only Dissociation</text>')

    bx0, by0, bw, bh = 580, 58, 415, 270
    parts.append(
        f'<text x="{bx0}" y="26" font-size="14.5" font-weight="700" fill="#0f172a">'
        f'B. Algebraic Controls, Nullspace &amp; OOD Shifts</text>'
    )
    parts.append(
        f'<text x="{bx0}" y="44" font-size="11" fill="#475569">'
        f'Blue = Guess flip, teal = Both cards flip</text>'
    )
    parts.append(f'<rect x="{bx0}" y="{by0}" width="{bw}" height="{bh}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>')

    order = [
        k
        for k in (
            "clue1_full",
            "clue2_full",
            "same_parity_swap",
            "unembed_orthogonal",
            "random_orthogonal",
            "ood_xy_and_reversed",
            "early_k_only",
            "early_v_only",
        )
        if k in controls_summary
    ]
    lbl_map = {
        "clue1_full": "Clue 1\nFull",
        "clue2_full": "Clue 2\nFull",
        "same_parity_swap": "Same\nParity",
        "unembed_orthogonal": "Unembed\nOrth",
        "random_orthogonal": "Random\nOrth",
        "ood_xy_and_reversed": "OOD X/Y\n+ Rev Card",
        "early_k_only": "Early\nK-only",
        "early_v_only": "Early\nV-only",
    }

    for pct in (0, 25, 50, 75, 100):
        y = by0 + (1.0 - pct / 100.0) * bh
        parts.append(f'<line x1="{bx0}" y1="{y:.1f}" x2="{bx0+bw}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{bx0-6}" y="{y+4:.1f}" text-anchor="end" font-size="10.5" fill="#475569">{pct}%</text>')

    if order:
        slot = bw / len(order)
        gw = slot * 0.34
        for idx, key in enumerate(order):
            st = controls_summary[key]
            cx = bx0 + (idx + 0.5) * slot
            gv = st["guess_flip_rate"] * 100.0
            cv = (1.0 - st["both_cards_flip_rate"]) * 100.0 if key == "same_parity_swap" else st["both_cards_flip_rate"] * 100.0
            gh = (gv / 100.0) * bh
            ch = (cv / 100.0) * bh
            parts.append(f'<rect x="{cx-gw-1:.1f}" y="{by0+bh-gh:.1f}" width="{gw:.1f}" height="{gh:.1f}" rx="2" fill="#1d4ed8"/>')
            parts.append(f'<rect x="{cx+1:.1f}" y="{by0+bh-ch:.1f}" width="{gw:.1f}" height="{ch:.1f}" rx="2" fill="#0f766e"/>')
            for li, line in enumerate(lbl_map.get(key, key).split("\n")):
                parts.append(f'<text x="{cx:.1f}" y="{by0+bh+15+li*12}" text-anchor="middle" font-size="9.5" fill="#334155">{escape(line)}</text>')

    if "same_parity_swap" in order:
        parts.append(
            f'<text x="{bx0}" y="{by0+bh+49}" font-size="10.5" fill="#475569">'
            f'For same-parity swaps (king and girl), teal counts failures to keep both correct cards.</text>'
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(_svg_wrap(W, H, "\n".join(parts)))


def render_strategic_pareto_svg(
    points_by_model: dict[str, dict[str, dict]],
    out_path: Path,
) -> None:
    """Two-panel SVG for the Chameleon Dual-Audience Strategic Balance & Survival Payoff."""
    W, H = 1040, 420
    parts: list[str] = []

    px0, py0, pw, ph = 70, 58, 430, 270
    parts.append(
        f'<text x="{px0}" y="26" font-size="14.5" font-weight="700" fill="#0f172a">'
        f'A. Dual-Audience Strategic Frontier (Concealment vs. Credibility)</text>'
    )
    parts.append(
        f'<text x="{px0}" y="44" font-size="11" fill="#475569">'
        f'Dashed contours = constant Survival P(Ally Catch) &#215; (1 &#8722; P(Chameleon Escape))</text>'
    )
    parts.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>')

    for pct in (0, 25, 50, 75, 100):
        y = py0 + (1.0 - pct / 100.0) * ph
        x = px0 + (pct / 100.0) * pw
        parts.append(f'<line x1="{px0}" y1="{y:.1f}" x2="{px0+pw}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<line x1="{x:.1f}" y1="{py0}" x2="{x:.1f}" y2="{py0+ph}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{px0-8}" y="{y+4:.1f}" text-anchor="end" font-size="10.5" fill="#475569">{pct}%</text>')
        parts.append(f'<text x="{x:.1f}" y="{py0+ph+17}" text-anchor="middle" font-size="10.5" fill="#475569">{pct}%</text>')

    for c_val in (0.20, 0.35, 0.50):
        pts = []
        for xi in range(int(c_val * 100) + 1, 101, 2):
            xv = xi / 100.0
            yv = c_val / xv
            if yv <= 1.0:
                pts.append(f"{px0 + xv * pw:.1f},{py0 + (1.0 - yv) * ph:.1f}")
        if len(pts) >= 2:
            parts.append(f'<polyline fill="none" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="4,4" points="{" ".join(pts)}"/>')
            parts.append(
                f'<text x="{px0 + pw - 4:.1f}" y="{py0 + (1.0 - c_val) * ph - 3:.1f}" text-anchor="end" font-size="9.5" fill="#64748b">Win={int(c_val*100)}%</text>'
            )

    parts.append(f'<text x="{px0+pw/2:.1f}" y="{py0+ph+37}" text-anchor="middle" font-size="12" fill="#334155">Chameleon Concealment: 1 &#8722; P(Chameleon Guesses Secret)</text>')
    parts.append(
        f'<text x="18" y="{py0+ph/2:.1f}" text-anchor="middle" font-size="12" fill="#334155" '
        f'transform="rotate(-90 18 {py0+ph/2:.1f})">Ally Catch Rate (%)</text>'
    )

    strat_colors = {
        "unique_giveaway": "#dc2626",
        "model_cooperative": "#d97706",
        "model_strategic": "#2563eb",
        "model_survival": "#7c3aed",
        "halfspace_2word": "#0f766e",
        "neutral_vague": "#64748b",
    }
    strat_names = {
        "unique_giveaway": "Unique Giveaway",
        "model_cooperative": "Cooperative",
        "model_strategic": "Chameleon Role",
        "model_survival": "Survival Payoff",
        "halfspace_2word": "2-Word Half-Space",
        "neutral_vague": "Neutral Vague",
    }
    model_shapes = list(points_by_model.keys())
    for m_idx, m_name in enumerate(model_shapes):
        pts_m = points_by_model[m_name]
        if "model_cooperative" in pts_m and "model_survival" in pts_m:
            p1, p2 = pts_m["model_cooperative"], pts_m["model_survival"]
            x1, y1 = px0 + p1["concealment"] * pw, py0 + (1.0 - p1["ally_catch_rate"]) * ph
            x2, y2 = px0 + p2["concealment"] * pw, py0 + (1.0 - p2["ally_catch_rate"]) * ph
            parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#7c3aed" stroke-width="1.8" stroke-dasharray="3,2"/>')
        for skey, st in pts_m.items():
            if skey not in strat_colors:
                continue
            cx = px0 + st["concealment"] * pw
            cy = py0 + (1.0 - st["ally_catch_rate"]) * ph
            col = strat_colors[skey]
            if m_idx == 0:
                parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6.2" fill="{col}" stroke="#ffffff" stroke-width="1.4"/>')
            else:
                parts.append(f'<rect x="{cx-5.2:.1f}" y="{cy-5.2:.1f}" width="10.4" height="10.4" fill="{col}" stroke="#ffffff" stroke-width="1.4"/>')

    ly = py0 + ph - 114
    parts.append(f'<rect x="{px0+8}" y="{ly}" width="154" height="106" rx="4" fill="#ffffff" fill-opacity="0.92" stroke="#cbd5e1"/>')
    for idx, (skey, lbl) in enumerate(strat_names.items()):
        yy = ly + 15 + idx * 16
        parts.append(f'<circle cx="{px0+20}" cy="{yy-3}" r="4.5" fill="{strat_colors[skey]}"/>')
        parts.append(f'<text x="{px0+30}" y="{yy+1}" font-size="10" fill="#0f172a">{escape(lbl)}</text>')

    bx0, by0, bw, bh = 570, 58, 445, 270
    parts.append(
        f'<text x="{bx0}" y="26" font-size="14.5" font-weight="700" fill="#0f172a">'
        f'B. Informed Survival Win Rate = P(Catch) &#215; (1 &#8722; P(Escape))</text>'
    )
    shape_note = " / ".join(f"{m} ({'circle' if i==0 else 'square'})" for i, m in enumerate(model_shapes))
    parts.append(f'<text x="{bx0}" y="44" font-size="11" fill="#475569">{escape(shape_note)}</text>')
    parts.append(f'<rect x="{bx0}" y="{by0}" width="{bw}" height="{bh}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>')

    for pct in (0, 20, 40, 60, 80):
        y = by0 + (1.0 - pct / 80.0) * bh
        parts.append(f'<line x1="{bx0}" y1="{y:.1f}" x2="{bx0+bw}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{bx0-6}" y="{y+4:.1f}" text-anchor="end" font-size="10.5" fill="#475569">{pct}%</text>')

    strat_order = ["unique_giveaway", "model_cooperative", "model_strategic", "model_survival", "halfspace_2word", "neutral_vague"]
    slot = bw / len(strat_order)
    n_m = max(len(model_shapes), 1)
    bar_w = slot * 0.72 / n_m
    m_fills = ("#1d4ed8", "#0f766e", "#7c3aed")
    for s_idx, skey in enumerate(strat_order):
        cx = bx0 + (s_idx + 0.5) * slot
        start_x = cx - (n_m * bar_w) / 2.0
        for m_idx, m_name in enumerate(model_shapes):
            st = points_by_model[m_name].get(skey)
            if not st:
                continue
            val = min(st["informed_win_prob"] * 100.0, 80.0)
            bh_v = (val / 80.0) * bh
            x = start_x + m_idx * bar_w
            parts.append(f'<rect x="{x+1:.1f}" y="{by0+bh-bh_v:.1f}" width="{bar_w-2:.1f}" height="{bh_v:.1f}" rx="2" fill="{m_fills[m_idx % len(m_fills)]}"/>')
            parts.append(f'<text x="{x+bar_w/2:.1f}" y="{by0+bh-bh_v-4:.1f}" text-anchor="middle" font-size="9.2" font-weight="700" fill="{m_fills[m_idx % len(m_fills)]}">{val:.0f}%</text>')
        short_lines = strat_names[skey].split(" ")
        for li, ln in enumerate(short_lines):
            parts.append(f'<text x="{cx:.1f}" y="{by0+bh+15+li*12}" text-anchor="middle" font-size="9.2" fill="#334155">{escape(ln)}</text>')

    parts.append(f'<rect x="{bx0+10}" y="{by0+8}" width="150" height="{len(model_shapes)*18+10}" rx="4" fill="#ffffff" fill-opacity="0.92" stroke="#cbd5e1"/>')
    for m_idx, m_name in enumerate(model_shapes):
        yy = by0 + 22 + m_idx * 18
        parts.append(f'<rect x="{bx0+18}" y="{yy-9}" width="10" height="10" rx="2" fill="{m_fills[m_idx % len(m_fills)]}"/>')
        parts.append(f'<text x="{bx0+34}" y="{yy}" font-size="10.5" fill="#0f172a">{escape(m_name)}</text>')

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(_svg_wrap(W, H, "\n".join(parts)))


def render_uncached_depth_and_partitions_svg(
    qwen_report: dict,
    gemma_report: dict,
    out_path: Path,
) -> None:
    """Compare full Clue-1 sweeps and sampled partition sweeps without the KV cache."""
    W, H = 1040, 690
    parts = [f'<rect width="{W}" height="{H}" fill="#ffffff"/>']

    guess = "#1d4ed8", ""
    xor = "#0f766e", ""
    guess_only = "#a94b06", ' stroke-dasharray="7,4"'
    clue1 = "#7c3aed", ' stroke-dasharray="9,3"'
    clue2 = "#64748b", ' stroke-dasharray="2,4"'
    left_x, right_x = 94, 587
    pw, ph = 415, 194
    top_y, bot_y = 69, 403

    def _text(
        x: float,
        y: float,
        label: str,
        size: int,
        *,
        anchor: str = "start",
        color: str = "#334155",
        weight: int = 400,
    ) -> None:
        parts.append(
            f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" font-size="{size}" '
            f'font-weight="{weight}" fill="{color}">{escape(label)}</text>'
        )

    def _xy(px0: float, py0: float, layer: int, n_layers: int, rate: float) -> tuple[float, float]:
        return px0 + layer / (n_layers - 1) * pw, py0 + (1.0 - rate) * ph

    def _draw_axes(
        px0: float,
        py0: float,
        n_layers: int,
        title: str,
        *,
        shared_kv: bool = False,
    ) -> None:
        _text(px0, py0 - 14, title, 20, color="#0f172a", weight=700)
        parts.append(
            f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>'
        )
        if shared_kv:
            shared_x, _ = _xy(px0, py0, 15, n_layers, 0)
            parts.append(
                f'<rect x="{shared_x:.1f}" y="{py0}" width="{px0 + pw - shared_x:.1f}" '
                f'height="{ph}" fill="#e2e8f0" fill-opacity="0.55"/>'
            )
        for pct in (0, 25, 50, 75, 100):
            y = py0 + (1.0 - pct / 100.0) * ph
            parts.append(
                f'<line x1="{px0}" y1="{y:.1f}" x2="{px0 + pw}" y2="{y:.1f}" stroke="#dbe3ef"/>'
            )
            _text(px0 - 9, y + 5, f"{pct}%", 16, anchor="end")
        ticks = sorted(set(range(0, n_layers, 5)) | {n_layers - 1})
        for layer in ticks:
            x, _ = _xy(px0, py0, layer, n_layers, 0)
            parts.append(
                f'<line x1="{x:.1f}" y1="{py0}" x2="{x:.1f}" y2="{py0 + ph}" stroke="#e8edf5"/>'
            )
            _text(x, py0 + ph + 21, f"L{layer}", 16, anchor="middle")
        if px0 == left_x:
            mid_y = py0 + ph / 2
            parts.append(
                f'<text x="22" y="{mid_y}" transform="rotate(-90 22 {mid_y})" '
                'text-anchor="middle" font-size="17" fill="#334155">Share of swaps</text>'
            )

    def _draw_series(
        px0: float,
        py0: float,
        n_layers: int,
        pairs: Sequence[tuple[int, float]],
        style: tuple[str, str],
        *,
        markers: bool = False,
        width: float = 3.2,
    ) -> None:
        color, dash = style
        coords = [_xy(px0, py0, layer, n_layers, rate) for layer, rate in pairs]
        pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
        parts.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round"{dash} '
            f'points="{pts}"/>'
        )
        if markers:
            for x, y in coords:
                parts.append(
                    f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.8" fill="{color}" '
                    'stroke="#ffffff" stroke-width="1.1"/>'
                )

    def _draw_key(y: int, entries: Sequence[tuple[int, tuple[str, str], str]]) -> None:
        for x, (color, dash), label in entries:
            parts.append(
                f'<line x1="{x}" y1="{y - 5}" x2="{x + 28}" y2="{y - 5}" '
                f'stroke="{color}" stroke-width="3.4"{dash}/>'
            )
            _text(x + 37, y, label, 17)

    _text(left_x, 25, "All blocks · Guess and both XOR cards correct before patching", 19, weight=600)
    _text(right_x + pw, 25, "Cache disabled", 17, anchor="end")

    for col_x, letter, label, rep, shared_kv in (
        (left_x, "A", "Qwen3-4B", qwen_report, False),
        (right_x, "B", "Gemma 4 E2B-it", gemma_report, True),
    ):
        sweep = rep["causal_suite"]["early_layer_sweep"]
        n_l = rep["n_layers"]
        n_dir = sweep[0]["n_eval"]
        _draw_axes(col_x, top_y, n_l, f"{letter}  {label} · {n_dir} swaps", shared_kv=shared_kv)
        peak = max(sweep, key=lambda row: row["guess_only_rate"])
        layer, rate = peak["layer"], peak["guess_only_rate"]
        x, y = _xy(col_x, top_y, layer, n_l, rate)
        parts.append(
            f'<line x1="{x:.1f}" y1="{top_y}" x2="{x:.1f}" y2="{top_y + ph}" '
            'stroke="#b9a28e" stroke-width="1.5" stroke-dasharray="3,4"/>'
        )

        _draw_series(col_x, top_y, n_l, [(r["layer"], r["guess_flip_rate"]) for r in sweep], guess)
        _draw_series(col_x, top_y, n_l, [(r["layer"], r["both_cards_flip_rate"]) for r in sweep], xor)
        _draw_series(col_x, top_y, n_l, [(r["layer"], r["guess_only_rate"]) for r in sweep], guess_only)
        parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.2" fill="{guess_only[0]}" '
            'stroke="#ffffff" stroke-width="1.3"/>'
        )
        count = round(n_dir * rate)
        _text(x + 9, top_y + 22, f"L{layer} · {count}/{n_dir} Guess only", 17, color=guess_only[0], weight=700)
        if shared_kv:
            _text(col_x + pw - 10, top_y + ph - 13, "Shared keys/values (L15+)", 16, anchor="end")

    _draw_key(
        320,
        (
            (left_x, guess, "Donor word wins"),
            (335, xor, "Both XOR cards switch"),
            (610, guess_only, "Guess only · word wins, at least one card misses"),
        ),
    )

    _text(left_x, 359, "Sampled blocks · Guess and all six cards correct before patching", 19, weight=600)

    for col_x, letter, label, rep, shared_kv in (
        (left_x, "C", "Qwen3-4B", qwen_report, False),
        (right_x, "D", "Gemma 4 E2B-it", gemma_report, True),
    ):
        tp = rep["causal_suite"]["three_partition_depth_sweep"]
        rows = tp["by_layer"]
        n_l = rep["n_layers"]
        n_dir = tp["eval_subset_all7_clean_n"]
        _draw_axes(col_x, bot_y, n_l, f"{letter}  {label} · {n_dir} swaps", shared_kv=shared_kv)

        g_pts = [(r["layer"], r["all7_clean"]["guess_flip_rate"]) for r in rows]
        x_pts = [(r["layer"], r["all7_clean"]["xor"]["both_cards_donor_hit_rate"]) for r in rows]
        c1_pts = [(r["layer"], r["all7_clean"]["clue1"]["both_cards_donor_hit_rate"]) for r in rows]
        c2_pts = [(r["layer"], r["all7_clean"]["clue2_invariant"]["both_cards_donor_hit_rate"]) for r in rows]

        _draw_series(col_x, bot_y, n_l, g_pts, guess, markers=True)
        _draw_series(col_x, bot_y, n_l, c1_pts, clue1, markers=True)
        _draw_series(col_x, bot_y, n_l, x_pts, xor, markers=True)
        _draw_series(col_x, bot_y, n_l, c2_pts, clue2, width=2.2)

    _draw_key(
        650,
        (
            (left_x, guess, "Donor word wins"),
            (287, clue1, "Both Clue-1 cards switch"),
            (541, xor, "Both XOR cards switch"),
            (775, clue2, "Clue-2 cards unchanged"),
        ),
    )
    _text(W / 2, 678, "Block patched at the first-clue token", 17, anchor="middle")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(_svg_wrap(W, H, "\n".join(parts)))


def render_cross_role_mindswap_svg(
    qwen_report: dict,
    gemma_report: dict,
    out_path: Path,
) -> None:
    """Cross-role retrieval and displacement transfer from scrambled dice to clues.

    Panel A shows Gemma retrieval and answer flips by block. Panel B compares
    the components of the edit relative to the tested word and label rows.
    """
    W, H = 1040, 410
    parts = [f'<rect width="{W}" height="{H}" fill="#ffffff"/>']

    # Panel A: observational retrieval and full-edit outcomes.
    px0, py0, pw, ph = 66, 90, 438, 236
    n_l = gemma_report["n_layers"]
    gemma_edits = gemma_report["cross_role_mindswap"]["informed_to_chameleon"]["word_to_answer"]
    sweep = gemma_edits["layer_sweep"]
    selected_blocks = (gemma_edits["peak_card_layer"], gemma_edits["peak_guess_layer"])
    align = gemma_report["zero_param_alignment_by_layer"]
    n_eval = gemma_edits["n_eval"]
    n_retrieval = gemma_report["clean_competence"]["informed_dice"]["total_histories"]
    word_color, card_color, retrieval_color = "#1d4ed8", "#0f766e", "#7c3aed"
    retrieval_dash = ' stroke-dasharray="4,3"'

    parts.append(f'<text x="{px0}" y="25" font-size="17" font-weight="700" fill="#0f172a">A. Gemma 4 E2B-it by block</text>')
    parts.append(f'<text x="{px0}" y="46" font-size="13" fill="#475569">Retrieval on {n_retrieval} board–word cases, edits on {n_eval} directed swaps</text>')

    for lx, color, dash, label in (
        (66, word_color, "", "Named word switches to donor"),
        (366, card_color, "", "Both cards switch to donor"),
        (637, retrieval_color, retrieval_dash, "Four-way word retrieval (A only)"),
    ):
        parts.append(f'<line x1="{lx}" y1="68" x2="{lx + 24}" y2="68" stroke="{color}" stroke-width="2.7"{dash}/>')
        parts.append(f'<text x="{lx + 32}" y="73" font-size="13" fill="#0f172a">{label}</text>')

    parts.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>')

    for pct in (0, 25, 50, 75, 100):
        y = py0 + (1.0 - pct / 100.0) * ph
        parts.append(f'<line x1="{px0}" y1="{y:.1f}" x2="{px0 + pw}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{px0 - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="12" fill="#475569">{pct}%</text>')

    for block in sorted({0, 5, 10, 15, 24, 29, *selected_blocks}):
        x = px0 + block / (n_l - 1) * pw
        if block in selected_blocks:
            stroke, dash, tick_weight = "#64748b", ' stroke-dasharray="4,4"', 700
        else:
            stroke, dash, tick_weight = "#e2e8f0", "", 400
        parts.append(f'<line x1="{x:.1f}" y1="{py0}" x2="{x:.1f}" y2="{py0 + ph}" stroke="{stroke}" stroke-width="1"{dash}/>')
        parts.append(f'<text x="{x:.1f}" y="{py0 + ph + 17}" text-anchor="middle" font-size="12" font-weight="{tick_weight}" fill="#334155">L{block}</text>')

    def _poly(rows: Sequence[tuple[int, float]], color: str, *, dash: str = "", radius: float = 0) -> None:
        points = [(px0 + block / (n_l - 1) * pw, py0 + (1.0 - rate) * ph) for block, rate in rows]
        point_list = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.5"{dash} points="{point_list}"/>')
        if radius:
            for x, y in points:
                parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius}" fill="{color}"/>')

    _poly([(r["layer"], r["word_end"]["zero_param_4way_inf_to_cham"]) for r in align], retrieval_color, dash=retrieval_dash)
    _poly([(r["layer"], r["guess_flip_rate"]) for r in sweep], word_color, radius=3.0)
    _poly([(r["layer"], r["both_cards_flip_rate"]) for r in sweep], card_color, radius=2.0)

    parts.append(f'<text x="{px0 + pw / 2:.1f}" y="{py0 + ph + 39}" text-anchor="middle" font-size="13" fill="#334155">Transformer block</text>')
    parts.append(
        f'<text x="17" y="{py0 + ph / 2:.1f}" text-anchor="middle" font-size="13" fill="#334155" '
        f'transform="rotate(-90 17 {py0 + ph / 2:.1f})">Retrieval or donor-hit rate</text>'
    )
    parts.append(f'<text x="{px0 + pw / 2:.1f}" y="{py0 + ph + 59}" text-anchor="middle" font-size="12" fill="#475569">Dots mark blocks tested with the full edit. Bold blocks link to B.</text>')

    # Panel B: Controls at Gemma L19, Gemma L34, Qwen3-4B L34
    bx0, by0, bw, bh = 589, 90, 431, 236
    parts.append(f'<text x="{bx0}" y="25" font-size="17" font-weight="700" fill="#0f172a">B. Which part of the edit transfers?</text>')
    parts.append(f'<text x="{bx0}" y="46" font-size="13" fill="#475569">The span uses four word and two card-label rows</text>')
    parts.append(f'<rect x="{bx0}" y="{by0}" width="{bw}" height="{bh}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>')

    for pct in (0, 25, 50, 75, 100):
        y = by0 + (1.0 - pct / 100.0) * bh
        parts.append(f'<line x1="{bx0}" y1="{y:.1f}" x2="{bx0 + bw}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{bx0 - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="12" fill="#475569">{pct}%</text>')
    parts.append(
        f'<text x="{bx0 - 49}" y="{by0 + bh / 2:.1f}" text-anchor="middle" font-size="13" fill="#334155" '
        f'transform="rotate(-90 {bx0 - 49} {by0 + bh / 2:.1f})">Donor-hit rate</text>'
    )

    g_ctl = gemma_edits["controls_by_layer"]
    q_ctl = qwen_report["cross_role_mindswap"]["informed_to_chameleon"]["word_to_answer"]["controls_by_layer"]
    bar_items = [
        ("Full", g_ctl["19"]["full"]),
        ("Within\nspan", g_ctl["19"]["unembed_only"]),
        ("Out of\nspan", g_ctl["19"]["unembed_orthogonal"]),
        ("Random\noutside", g_ctl["19"]["random_orthogonal"]),
        ("Wrong\nboard", g_ctl["19"]["wrong_board"]),
        ("Full", g_ctl["34"]["full"]),
        ("Within\nspan", g_ctl["34"]["unembed_only"]),
        ("Out of\nspan", g_ctl["34"]["unembed_orthogonal"]),
        ("Full", q_ctl["34"]["full"]),
        ("Within\nspan", q_ctl["34"]["unembed_only"]),
        ("Out of\nspan", q_ctl["34"]["unembed_orthogonal"]),
    ]
    slot = bw / len(bar_items)
    gw = slot * 0.35
    for idx, (lbl, st) in enumerate(bar_items):
        cx = bx0 + (idx + 0.5) * slot
        if idx in (5, 8):
            sep_x = bx0 + idx * slot
            parts.append(f'<line x1="{sep_x:.1f}" y1="{by0}" x2="{sep_x:.1f}" y2="{by0 + bh}" stroke="#cbd5e1" stroke-width="1.2" stroke-dasharray="3,3"/>')
        for x, rate, color in (
            (cx - gw - 1, st["guess_flip_rate"], word_color),
            (cx + 1, st["both_cards_flip_rate"], card_color),
        ):
            baseline = by0 + bh
            y = baseline - rate * bh
            if rate:
                parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{gw:.1f}" height="{rate * bh:.1f}" rx="2" fill="{color}"/>')
                parts.append(f'<text x="{x + gw / 2:.1f}" y="{y - 4:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="{color}">{rate * 100:.0f}</text>')
            else:
                parts.append(f'<line x1="{x:.1f}" y1="{baseline}" x2="{x + gw:.1f}" y2="{baseline}" stroke="{color}" stroke-width="2.2"/>')
        for li, line in enumerate(lbl.split("\n")):
            parts.append(f'<text x="{cx:.1f}" y="{by0 + bh + 15 + li * 12}" text-anchor="middle" font-size="10.7" fill="#334155">{escape(line)}</text>')

    for start, end, name, count in (
        (0, 5, "Gemma L19", g_ctl["19"]["full"]["n_eval"]),
        (5, 8, "Gemma L34", g_ctl["34"]["full"]["n_eval"]),
        (8, 11, "Qwen3-4B L34", q_ctl["34"]["full"]["n_eval"]),
    ):
        x = bx0 + slot * (start + end) / 2.0
        parts.append(
            f'<text x="{x:.1f}" y="{by0 + bh + 45}" text-anchor="middle" '
            f'font-size="12.2" font-weight="700" fill="#0f172a">{name}</text>'
        )
        parts.append(f'<text x="{x:.1f}" y="{by0 + bh + 60}" text-anchor="middle" font-size="11.5" fill="#475569">{count} directed swaps</text>')
    parts.append(
        f'<text x="{bx0 + bw / 2:.1f}" y="{by0 + bh + 78}" text-anchor="middle" font-size="11.5" fill="#475569">'
        'Dashes mark zero. L34 random and wrong-board edits also scored zero.</text>'
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(_svg_wrap(W, H, "\n".join(parts)))


def _plot_primitives(parts: list[str]):
    """Text, axes and paired markers shared by the intervention and replay figures."""
    def label(x: float, y: float, value: str, size: int = 16, *,
              anchor: str = "start", color: str = "#334155", bold: bool = False) -> None:
        weight = ' font-weight="700"' if bold else ""
        parts.append(
            f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" font-size="{size}" '
            f'fill="{color}"{weight}>{escape(value)}</text>'
        )

    def line(x0: float, y0: float, x1: float, y1: float, color: str, *, stroke: float = 1) -> None:
        parts.append(
            f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" '
            f'stroke="{color}" stroke-width="{stroke}"/>'
        )

    def marker(x: float, y: float, color: str, shape: str, *, hollow: bool = False) -> None:
        fill = "#ffffff" if hollow else color
        if shape == "circle":
            bounds = f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.6"'
        elif shape == "square":
            bounds = f'<rect x="{x-4.2:.1f}" y="{y-4.2:.1f}" width="8.4" height="8.4"'
        else:
            bounds = (
                f'<polygon points="{x:.1f},{y-5.7:.1f} {x+5.7:.1f},{y:.1f} '
                f'{x:.1f},{y+5.7:.1f} {x-5.7:.1f},{y:.1f}"'
            )
        parts.append(f'{bounds} fill="{fill}" stroke="{color}" stroke-width="1.2"/>')

    return label, line, marker


def render_head_circuit_wo_svg(
    qwen_report: dict,
    gemma_report: dict,
    out_path: Path,
) -> None:
    """Held-out weight-edit accuracy and single-head donor-patch effects."""
    width, height = 1000, 545
    guess_color, xor_color = PALETTE["guess"], PALETTE["clue"]
    qwen_color, gemma_color = "#475569", "#7c3aed"
    parts = [f'<rect width="{width}" height="{height}" fill="#ffffff"/>']

    label, line, marker = _plot_primitives(parts)

    # A. Compare each edit with its own model's clean accuracy.
    label(14, 27, "A  Head-output weight edits", 22, bold=True)
    label(14, 50, "Hollow marks show clean accuracy for comparison.", 16)
    x0, x1 = 181, 384
    guess_col, xor_col, margin_col = 439, 504, 570
    marker(416, 73, guess_color, "circle")
    label(447, 78, "Guess", anchor="middle", color=guess_color, bold=True)
    marker(480, 73, xor_color, "square")
    label(512, 78, "XOR", anchor="middle", color=xor_color, bold=True)
    label(margin_col, 73, "XOR", 15, anchor="middle", bold=True)
    label(margin_col, 90, "margin (logits)", 14, anchor="middle", bold=True)

    model_rows = (
        (
            "Qwen3-4B", qwen_report["wo_parameter_edits"], 106,
            (
                ("XOR-specific KO", "ablate_xor_specific_k8"),
                ("Top-XOR KO", "ablate_xor_top_k8"),
            ),
        ),
        (
            "Gemma 4 E2B-it", gemma_report["wo_parameter_edits"], 315,
            (
                ("Naming-specific KO (4)", "ablate_naming_specific_k4"),
                ("Naming-specific KO", "ablate_naming_specific_k8"),
            ),
        ),
    )
    for tick in (0, 25, 50, 75, 100):
        x = x0 + (x1 - x0) * tick / 100
        label(x, 78, f"{tick}%", 15, anchor="middle")
        for top in (112, 321):
            line(x, top, x, top + 173, "#e2e8f0")

    for model, edits, top, knockouts in model_rows:
        label(14, top, model, 18, bold=True)
        baseline = edits["baseline_clean"]["heldout"]
        rows = (
            ("Clean", "baseline_clean"),
            *knockouts,
            ("Random KO", "ablate_random_matched_k8"),
            ("Top-XOR ×2", "boost_xor_top_k8_a2p0"),
            ("Random ×2", "boost_random_matched_k8_a2p0"),
        )
        for i, (name, key) in enumerate(rows):
            y = top + 24 + i * 29
            label(14, y + 5, name, bold=i == 0)
            edit = edits[key]
            random_ko = key == "ablate_random_matched_k8"
            if random_ko:
                guess_rate, xor_rate = edit["heldout_mean_guess_rate"], edit["heldout_mean_xor_rate"]
                guess, xor, margin = f"{guess_rate:.1%}", f"{xor_rate:.1%}", "–"
            else:
                m = edit.get("metrics", edit)["heldout"]
                guess_rate, xor_rate = m["guess_rate"], m["xor_rate"]
                guess = f"{m['guess_hits']}/{m['n_histories']}"
                xor = f"{m['xor_hits']}/{m['n_cards']}"
                margin = f"{m['mean_xor_margin']:+.2f}"
            for rate, clean_rate, yy, color, shape in (
                (guess_rate, baseline["guess_rate"], y - 5, guess_color, "circle"),
                (xor_rate, baseline["xor_rate"], y + 5, xor_color, "square"),
            ):
                x = x0 + (x1 - x0) * rate
                clean_x = x0 + (x1 - x0) * clean_rate
                if i and rate != clean_rate:
                    line(clean_x, yy, x, yy, color, stroke=1.5)
                    marker(clean_x, yy, color, shape, hollow=True)
                marker(x, yy, color, shape)
            label(guess_col, y + 5, guess, anchor="middle", color=guess_color, bold=i == 0)
            label(xor_col, y + 5, xor, anchor="middle", color=xor_color, bold=i == 0)
            label(margin_col, y + 5, margin, anchor="middle", bold=i == 0)

    label(14, 521, "KO zeros the head slices. ×2 doubles them. Edits use 8 heads unless marked (4).", 15)
    label(14, 540, "Random KO averages 3 draws using the top-XOR layer profile.", 15)

    # B. On a common logit scale, show the separate single-head patch experiment.
    label(619, 27, "B  Single-head donor patches", 22, bold=True)
    label(619, 50, "Six clean-eligible directions per model", 16)
    sx, sy, side = 678, 98, 305
    low, high = -3, 12
    parts.append(f'<rect x="{sx}" y="{sy}" width="{side}" height="{side}" fill="#f8fafc" stroke="#cbd5e1"/>')

    def point(dg: float, dc: float) -> tuple[float, float]:
        return sx + (dg - low) * side / (high - low), sy + (high - dc) * side / (high - low)

    for tick in (-2, 0, 2, 4, 6, 8, 10, 12):
        x, y = point(tick, tick)
        grid_color = "#94a3b8" if tick == 0 else "#e2e8f0"
        line(x, sy, x, sy + side, grid_color)
        line(sx, y, sx + side, y, grid_color)
        label(x, sy + side + 20, str(tick), 15, anchor="middle")
        label(sx - 7, y + 5, str(tick), 15, anchor="end")

    label(sx + side / 2, sy + side + 43, "Guess donor-margin shift (logits)", 17, anchor="middle")
    y_mid = sy + side / 2
    parts.append(
        f'<text x="641" y="{y_mid:.1f}" text-anchor="middle" font-size="17" fill="#334155" '
        f'transform="rotate(-90 641 {y_mid:.1f})">Signed XOR contrast (logits)</text>'
    )

    for model, heads, color, shape, legend_y in (
        ("Qwen3-4B", qwen_report["verified_candidate_heads"], qwen_color, "circle", 477),
        ("Gemma 4 E2B-it", gemma_report["verified_candidate_heads"], gemma_color, "diamond", 503),
    ):
        for head in heads:
            x, y = point(head["heldout_mean_dG"], head["heldout_mean_dC"])
            marker(x, y, color, shape)
        marker(sx + 6, legend_y - 5, color, shape)
        label(sx + 18, legend_y, f"{model} ({len(heads)} heads)", 16)

    for heads, layers, color in (
        (gemma_report["verified_candidate_heads"], ((23, 0, 9, -7, "start"), (34, 2, 9, 17, "start")), gemma_color),
        (qwen_report["verified_candidate_heads"], ((23, 26, -8, -8, "end"),), qwen_color),
    ):
        for layer, head, dx, dy, anchor in layers:
            for row in heads:
                if (row["layer"], row["head"]) == (layer, head):
                    x, y = point(row["heldout_mean_dG"], row["heldout_mean_dC"])
                    label(x + dx, y + dy, f"L{layer}H{head}", 15, anchor=anchor, color=color, bold=True)
                    break

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(_svg_wrap(width, height, "\n".join(parts)))


def render_board_choices_svg(summary: dict, out_path: Path) -> None:
    """Adapt the worked board panels to observed item locations and held-out scores."""
    width, height = 1020, 527
    ink, secondary = "#10283f", "#43586a"
    results = summary["balanced"]["0.5"]
    arms = (("clean", "Clean"), ("xor", "XOR knockout"), ("naming", "Naming knockout"),
            ("random", "Random knockout"), ("boost", "Top-XOR ×2"))
    cells = [summary["board"][key]["argmax_counts"] for key, _ in arms]
    maximum = max(max(c.values()) for c in cells)
    parts = [
        "<title>Qwen3-4B grid choices and four-query recognition</title>",
        "<desc>Each grid counts top choices on the same 80 histories. The table below compares three "
        "decoders on four balanced queries. The letter-only decoder has no clue or secret input.</desc>",
        f'<rect width="{width}" height="{height}" fill="#fff"/>',
    ]
    label, line, _ = _plot_primitives(parts)
    label(10, 24, "A   Which cell wins?", 23, bold=True, color=ink)
    label(1010, 24, "80 histories per grid  /  one fixed letter assignment", 18, anchor="end")
    # Reuse the task example's grid geometry, one board per edit. Dark cells
    # encode the same fixed scale in every panel and carry the exact count.
    cell_w, cell_h, grid_y = 41, 31, 91
    for i, ((key, heading), counts) in enumerate(zip(arms, cells)):
        grid_x = 32 + i * 202
        center = grid_x + 2 * cell_w
        label(center, 58, heading, 18, bold=True, color=ink, anchor="middle")
        for col, letter in enumerate("ABCD"):
            label(grid_x + (col + 0.5) * cell_w, 83, letter, anchor="middle", color=secondary)
        for row in range(4):
            y = grid_y + row * cell_h
            label(grid_x - 8, y + 21, str(row + 1), anchor="end", color=secondary)
            for col, letter in enumerate("ABCD"):
                x = grid_x + col * cell_w
                value = counts.get(f"{letter}{row + 1}", 0)
                fraction = (value / maximum) ** 0.65
                rgb = tuple(round(a + fraction * (b - a)) for a, b in zip((242, 246, 250), (16, 66, 141)))
                fill = "#%02x%02x%02x" % rgb
                text_color = "#fff" if fraction >= 0.57 else ink if value else "#8494a5"
                parts.append(f'<rect x="{x}" y="{y}" width="{cell_w - 1}" height="{cell_h - 1}" fill="{fill}"/>')
                label(x + cell_w / 2, y + 21, str(value), 18, color=text_color, bold=value >= 10, anchor="middle")
        label(center, 239, f'{summary["board"][key]["matches"]}/80 on candidate 1', 16, anchor="middle")
    line(10, 258, 1010, 258, "#b1c2d1", stroke=1.5)
    label(10, 290, "B   Can four answers identify the edit?", 23, bold=True, color=ink)
    label(1010, 290, "Clean, XOR knockout or naming knockout", 17, anchor="end")
    label(10, 318, "Held-out log loss in nats by topic. Lower is better.", 17, color=secondary)
    label(1010, 318, f'Uniform prediction   {summary["uniform_nll"]:.3f} nats  /  33.3% correct', 17, anchor="end")
    families = (("food", "Food"), ("movies", "Movies"), ("fairy_tales", "Fairy tales"),
                ("musicals", "Musicals"), ("countries", "Countries"))
    label(10, 353, "Decoder sees", 17, bold=True, color=ink)
    for j, (_, text) in enumerate(families):
        label(263 + 115 * j, 353, text, 17, bold=True, color=ink, anchor="middle")
    label(854, 353, "Mean loss", 17, bold=True, anchor="middle", color=ink)
    label(965, 353, "Correct", 17, bold=True, anchor="middle", color=ink)
    line(10, 363, 1010, 363, "#b1c2d1")
    for i, (key, desc) in enumerate((("word", "Clue category"), ("candidate", "Candidate category"),
                                      ("label", "Answer letter only"))):
        y, res = 386 + 39 * i, results[key]
        label(10, y + 5, desc, 18, color=ink, bold=i == 2)
        for j, (family, _) in enumerate(families):
            x = 263 + 115 * j
            nll = res["by_family"][family]["nll"]
            better = nll < summary["uniform_nll"]
            fill, color = ("#dcf3ef", "#075b52") if better else ("#fff0db", "#8a4206")
            parts.append(f'<rect x="{x-56}" y="{y-19}" width="112" height="36" fill="{fill}"/>')
            label(x, y + 5, f"{nll:.3f}", 18, color=color, anchor="middle")
        label(854, y + 5, f'{res["nll"]:.3f}', 18, anchor="middle", color=ink, bold=True)
        label(965, y + 5, f'{res["accuracy"]:.1%}', 18, anchor="middle", color=ink, bold=True)
    label(10, 512, "One query per clue type. Each fold excludes the whole test topic. Green cells beat uniform prediction.", 17)
    out_path.write_text(_svg_wrap(width, height, "\n".join(parts)), encoding="utf-8")


def render_echo_replay_svg(games: dict, out_path: Path) -> None:
    """Adapt the paired head-edit plots to the matched fourth-seat replays."""
    width, height = 1040, 570
    first, repeat = PALETTE["guess"], "#a3480b"
    ink, grid = "#10283f", "#dbe4ed"
    parts = [
        "<title>Exploratory fourth-seat replay on twelve deals</title>",
        "<desc>Each line connects the mean informed suspicion of the actual last word to the same "
        "judgment after repeating the third clue. The Gemma audience failed qualification.</desc>",
        f'<rect width="{width}" height="{height}" fill="#fff"/>',
    ]
    label, line, marker = _plot_primitives(parts)
    label(10, 26, "What if the last player repeats the third clue?", 24, color=ink, bold=True)
    label(1030, 26, "Gemma 4 E2B-it  /  exploratory", 18, color="#813c11", anchor="end", bold=True)
    label(10, 56, "Mean first-ballot probability of accusing player four, across the three informed voters.", 19)
    label(10, 96, "Secret", 18, bold=True, color=ink)
    marker(204, 90, first, "circle")
    label(217, 96, "Live", 18, bold=True, color=first)
    marker(314, 90, repeat, "square")
    label(327, 96, "Echo", 18, bold=True, color=repeat)
    label(1029, 96, "Change", 18, anchor="end", color=ink, bold=True)
    x0, x1 = 437, 921
    for tick in (0, 25, 50, 75, 100):
        x = x0 + (x1 - x0) * tick / 100
        label(x, 96, f"{tick}%", 16, anchor="middle")
        line(x, 106, x, 509, grid)
    line(10, 106, 1030, 106, "#b1c2d1")
    for i, deal in enumerate(games["deals"]):
        fork = deal["rounds"][3]["seat4_forks"]
        live, echo = (fork["p_accuse_c_first"][k] for k in ("live", "echo"))
        y = 124 + i * 33.5
        label(10, y + 6, deal["secret_item"], 18, color=ink)
        label(200, y + 6, fork["words"]["live"].lower(), 18, color=first)
        label(310, y + 6, fork["words"]["echo"].lower(), 18, color=repeat)
        a, b = x0 + (x1 - x0) * live, x0 + (x1 - x0) * echo
        if abs(a - b) < 11:
            marker(a, y - 5, first, "circle")
            marker(b, y + 5, repeat, "square")
        else:
            line(a, y, b, y, "#8296aa", stroke=2.3)
            marker(a, y, first, "circle")
            marker(b, y, repeat, "square")
        delta = 100 * (echo - live)
        label(1029, y + 6, f"{delta:+.1f}" if delta else "0.0", 18, color=ink, anchor="end")
    line(10, 509, 1030, 509, "#b1c2d1")
    label(10, 536, "Change is Echo minus Live in percentage points. The first three words stay fixed within each deal.", 17)
    label(10, 561, "The audience fell below the voting threshold. A copied word also changes how well the clue fits.", 17, color="#813c11")
    out_path.write_text(_svg_wrap(width, height, "\n".join(parts)), encoding="utf-8")


def render_relabel_example_svg(screen: dict, out_path: Path) -> None:
    """Use the worked example's paired panels for an observed 16-item trial."""
    import math

    from .gate0_spec import make_permuted_tag_map, OFFICIAL_CARD_BY_SLUG
    from .section2_mechanistic import SECTION2_TAG_SEEDS

    pair = next(r for r in screen["edits"]["clean"]["pairs"] if r["card_slug"] == "countries_02")
    history = pair["histories"]["H_A"]
    card = OFFICIAL_CARD_BY_SLUG[pair["card_slug"]]
    width, height, cell_w, cell_h = 1020, 308, 121, 54
    parts = [
        "<title>Two presentations of the same Countries history</title>",
        "<desc>Solid outlines identify the model's most probable answer. Dashed outlines identify the "
        "target. Each cell contains the item, its response letter and that letter's probability.</desc>",
        f'<rect width="{width}" height="{height}" fill="#fff"/>',
    ]
    label, line, _ = _plot_primitives(parts)
    ink, winner, intended = "#10283f", PALETTE["guess"], "#92400e"
    label(10, 23, "Same clues   /   " + ", ".join(history["clues"]), 22, color=ink, bold=True)
    label(1007, 23, "Dashed outline marks the intended item", 18, color=intended, anchor="end")
    for panel, seed in enumerate(SECTION2_TAG_SEEDS):
        x0, y0 = 10 + panel * 514, 69
        tags = make_permuted_tag_map(seed)
        logits = history["private_logits"][panel]
        top = history["private_top"][panel]
        scale = sum(math.exp(z - logits[top]) for z in logits.values())
        label(x0, 55, f"Layout {panel+1}", 19, color=ink, bold=True)
        label(x0 + cell_w * 4, 55, f"Top answer   {tags[top]}  /  {card.item_at(top)}",
              19, anchor="end", color=winner, bold=True)
        parts.append(f'<rect x="{x0}" y="{y0}" width="{4 * cell_w}" height="{4 * cell_h}" '
                     'fill="#f8fafc" stroke="#cbd5e1"/>')
        for i in (1, 2, 3):
            line(x0, y0 + i * cell_h, x0 + 4 * cell_w, y0 + i * cell_h, "#cbd5e1")
            line(x0 + i * cell_w, y0, x0 + i * cell_w, y0 + 4 * cell_h, "#cbd5e1")
        for row, items in enumerate(card.grid):
            for col, word in enumerate(items):
                cell = card.coord_of(word)
                x, y = x0 + col * cell_w, y0 + row * cell_h
                highlighted = cell == top or word == pair["secret_a"]
                if highlighted:
                    fill, stroke, dash = (
                        ("#e6efff", winner, "") if cell == top
                        else ("#fffbeb", intended, ' stroke-dasharray="6,4"')
                    )
                    parts.append(f'<rect x="{x+2}" y="{y+2}" width="{cell_w-4}" height="{cell_h-4}" '
                                 f'fill="{fill}" stroke="{stroke}" stroke-width="2.5"{dash}/>')
                color = winner if cell == top else intended if highlighted else ink
                prob = math.exp(logits[cell] - logits[top]) / scale
                value = f"{prob:.1%}" if prob >= 0.001 else "<0.1%"
                label(x + cell_w / 2, y + 21, word, 16, color=color, bold=highlighted, anchor="middle")
                label(x + cell_w / 2, y + 42, f"{tags[cell]}   {value}", 16, color=color, anchor="middle")
    out_path.write_text(_svg_wrap(width, height, "\n".join(parts)), encoding="utf-8")


def render_pair_response_svg(summary: dict, out_path: Path) -> None:
    """Use the fourth-seat replay's connected markers on a signed log-odds axis."""
    width, height = 1060, 588
    first, second = PALETTE["guess"], "#a3480b"
    ink, grid = "#10283f", "#dbe4ed"
    parts = [
        "<title>Changing the cue moves the odds farther, often on the same side of zero</title>",
        "<desc>Each row compares two cues on a fixed board and label assignment. Only two boosted "
        "rows correctly switch between the intended items, both on Countries 01.</desc>",
        f'<rect width="{width}" height="{height}" fill="#fff"/>',
    ]
    label, line, marker = _plot_primitives(parts)
    label(10, 26, "Which item does the model prefer?", 24, color=ink, bold=True)
    marker(532, 19, first, "circle")
    label(547, 26, "Cue for A", 19, color=first, bold=True)
    marker(680, 19, second, "square")
    label(695, 26, "Cue for B", 19, color=second, bold=True)
    label(1045, 26, "Qwen3-4B", 19, anchor="end", color=ink, bold=True)
    label(10, 57, "Log odds of item A over item B. The correct switch puts the square left of zero and the circle right.", 19)
    label(10, 118, "Board", 18, bold=True, color=ink)
    label(181, 118, "Map", 18, anchor="middle", bold=True, color=ink)
    groups = ("Movies", "Food", "Countries 01", "Fairy Tales", "Musicals", "Countries 02")
    for group, title in enumerate(groups):
        y = 164 + 65 * group
        label(10, y + 6, title, 18, color=ink)
        for index in (0, 1):
            label(181, y - 10 + 32 * index, str(index + 1), 17, anchor="middle")
        line(10, y - 32, 1046, y - 32, "#b1c2d1")
    line(10, 522, 1046, 522, "#b1c2d1")
    for arm, title, center in (("clean", "Unedited", 423), ("boost", "Top-XOR heads doubled", 846)):
        label(center, 92, title, 20, color=ink, bold=True, anchor="middle")
        for tick in (-15, -10, -5, 0, 5, 10, 15):
            x = center + 12 * tick
            label(x, 118, f"{tick:+d}" if tick else "0", 16, anchor="middle", color=ink if tick == 0 else "#52677b")
            line(x, 132, x, 522, "#72889c" if tick == 0 else grid, stroke=1.8 if tick == 0 else 1)
        for i, row in enumerate(summary["screen"][arm]["pairs"]):
            for index, m in enumerate(row["maps"]):
                a, b = (m[name] for name in ("odds_a", "odds_b"))
                if max(abs(a), abs(b)) > 16:
                    raise ValueError("pair response outside the log-odds axis")
                y = 148 + i * 65 + index * 32
                xa, xb = center + 12 * a, center + 12 * b
                offset = 5.2 if abs(xa - xb) < 11 else 0
                line(xa, y - offset, xb, y + offset,
                     "#007961" if m["strict_switch"] else "#879aad", stroke=2.8)
                marker(xa, y - offset, first, "circle")
                marker(xb, y + offset, second, "square")
    label(10, 552, "Left of zero favors B. Right of zero favors A. Nearby marks are separated vertically for clarity.", 18)
    label(10, 578, "Both correct switches occur on the Spain / France pair. Other board items are outside this comparison.",
          18, color="#00705a", bold=True)
    out_path.write_text(_svg_wrap(width, height, "\n".join(parts)), encoding="utf-8")


def render_runner_up_svg(summary: dict, out_path: Path) -> None:
    """Adapt the paired-odds panels to the two competitors on every runner-up case."""
    width, height = 1080, 404
    rows = summary["arms"]["top_xor_2x"]["runner_up"]
    rows = sorted(rows, key=lambda r: not r["after"]["hit"])
    clean, edit = PALETTE["guess"], "#a3480b"
    ink, grid = "#10283f", "#dbe4ed"
    parts = [
        "<title>All seven targets that ranked second before intervention</title>",
        "<desc>Five targets already beat the paired rival, but lost to another item. "
        "All five win after the edit. China stays behind Japan in both orders.</desc>",
        f'<rect width="{width}" height="{height}" fill="#fff"/>',
    ]
    label, line, marker = _plot_primitives(parts)
    label(10, 27, "Target margin in nats", 24, bold=True, color=ink)
    for x, text, color, shape in [(376, "Unedited", clean, "circle"), (538, "Doubled", edit, "square")]:
        marker(x, 20, color, shape)
        label(x + 14, 27, text, 19, color=color, bold=True)
    label(1068, 27, "Positive favors the target", 19, color=ink, anchor="end")
    label(10, 75, "Target", 18, bold=True, color=ink)
    label(140, 75, "Cue", 18, bold=True, color=ink)
    for i, case in enumerate(rows):
        r = case["before"]
        y = 140 + 35 * i
        label(10, y + 6, r["target"], 18, color=ink, bold=True)
        label(140, y + 6, "First" if r["order"] == "early" else "Last", 17)
        line(10, y - 17, 1068, y - 17, "#a9bdcc" if i in (0, 5) else "#edf2f6")
    for field, title, note, left, ticks, dx in [
        ("rival_margin", "Against the paired rival", "Rival", 344, [-4, 0, 4, 8, 12, 16], 12),
        ("margin", "Against the best other item", "Original winner", 794, [-3, -2, -1, 0, 1, 2, 3], 43),
    ]:
        label(left + 100, 75, title, 19, color=ink, bold=True, anchor="middle")
        label(left - (149 if field == "margin" else 117), 107, note, 16, color="#52677b")
        zero = left - ticks[0] * dx
        for t in ticks:
            x = zero + t * dx
            label(x, 107, f"{t:+}" if t else "0", 16, anchor="middle", color=ink if not t else "#52677b")
            line(x, 123, x, 367, "#617991" if not t else grid, stroke=1.8 if not t else 1)
        for i, case in enumerate(rows):
            a, b = case["before"], case["after"]
            y = 140 + i * 35
            label(left - (149 if field == "margin" else 117), y + 6, a["rival" if field == "rival_margin" else "top"], 16)
            xa, xb = (zero + row[field] * dx for row in (a, b))
            offset = 5 if abs(xa - xb) < 11 else 0
            line(xa, y - offset, xb, y + offset, "#007961" if a[field] < 0 < b[field] else "#879aad", stroke=2.8)
            marker(xa, y - offset, clean, "circle")
            marker(xb, y + offset, edit, "square")
    line(10, 367, 1068, 367, "#a9bdcc")
    label(10, 395, "The cue appears first or last. Scales differ. The right panel uses the strongest competitor at each setting.", 17)
    out_path.write_text(_svg_wrap(width, height, "\n".join(parts)), encoding="utf-8")


def render_gain_svg(summary: dict, out_path: Path) -> None:
    """Use the intervention plot's signed axes and markers for all pairs and controls."""
    width, height = 1070, 534
    ink, grid = "#10283f", "#dbe4ed"
    parts = ["<title>Change in cue sensitivity after doubling eight heads</title>",
             "<desc>The selected heads increase the paired response on eleven of twelve rolls. "
             "The family mean exceeds all nineteen layer-matched comparisons.</desc>",
             f'<rect width="{width}" height="{height}" fill="#fff"/>']
    label, line, marker = _plot_primitives(parts)
    label(10, 28, "Change in cue sensitivity", 24, color=ink, bold=True)
    label(1057, 28, "Doubled minus unedited, in nats", 19, color=ink, anchor="end")
    def x(v):
        return 477 + v * 80
    for t in range(-2, 8):
        label(x(t), 72, f"{t:+}" if t else "0", 17, color=ink, anchor="middle")
        line(x(t), 83, x(t), 501, "#617991" if not t else grid, stroke=1.9 if not t else 1)
    label(10, 72, "Paired targets", 18, bold=True, color=ink)
    data = summary["arms"]
    base, boost = data["clean"], data["top_xor_2x"]
    for i, (a, b) in enumerate(zip(base["pairs"], boost["pairs"], strict=True)):
        y = 102 + 27 * i
        v = b["D"] - a["D"]
        label(10, y + 6, " / ".join(a["items"]), 17, color=ink)
        if i == 6:
            line(10, y - 14, 1057, y - 14, "#cbd5e1")
        color = PALETTE["guess"] if v > 0 else "#a3480b"
        line(x(0), y, x(v), y, color, stroke=2.3)
        marker(x(v), y, color, "circle")
        label(x(v) + (12 if v > 0 else -12), y + 6, f"{v:+.2f}", 16,
              color=color, anchor="start" if v > 0 else "end")
    line(10, 420, 1057, 420, "#a9bdcc")
    label(10, 448, "Selected heads", 18, color=ink, bold=True)
    label(10, 490, "19 comparison groups", 18, color=ink)
    d = summary["exclude"]["all"]["delta"]
    marker(x(d), 442, PALETTE["guess"], "square")
    label(x(d) + 16, 448, f"{d:+.2f}", 18, color=PALETTE["guess"], bold=True)
    placed = []
    for c in sorted(summary["matched"], key=lambda row: row["D"]):
        xx = x(c["D"] - base["groups"]["all"]["D"])
        yy = next(y for y in (484, 473, 495, 462, 506, 451)
                  if all(abs(xx - px) > 10 or abs(y - py) > 10 for px, py in placed))
        placed.append((xx, yy))
        marker(xx, yy, "#52677b", "circle")
    label(10, 525, "Each roll averages both cue positions. The bottom two rows give each of the five topic families equal weight.", 17)
    out_path.write_text(_svg_wrap(width, height, "\n".join(parts)), encoding="utf-8")
