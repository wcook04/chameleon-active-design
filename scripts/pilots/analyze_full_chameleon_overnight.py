"""CPU analysis for the overnight Full 4x4 (16-Item) The Chameleon + Plato's Key suite.

Reads the frozen overnight JSON + voter residual .npz outputs and produces:
1. Leave-One-Topic-Card-Out internal Chameleon deception probes (`voter_deception_probes.json`)
   comparing mid-layer internal suspicion against actual pre-debate and post-debate votes,
   plus a dedicated breakdown of gaslighted vs. unmasked voter turns.
2. Three standalone publication SVG figures:
   - `fig_full_arena_tables.svg`: Same-model vs. Cross-model 4-table catch rates, Seat 1->4
     curves, and Pre-Debate vs. Post-Debate unmasking / gaslighting / leak accounting.
   - `fig_full_platos_key_16way.svg`: Early Active-KV Slot vs. Late Final-Token Plato's Key
     (LOOCV 16-way retrieval + Mode A blind slot & Mode B counterfactual overwrite controls).
   - `fig_voter_deception_probes.svg`: Layer-by-layer internal Chameleon detection probe
     accuracy (pre-debate & post-debate) vs. actual surface voter accuracy.
3. `MORNING_REPORT.md`: concise, source-grounded Markdown digest of every number and
   standout live game transcript.
"""

from __future__ import annotations

import argparse
from html import escape
import json
from pathlib import Path
import numpy as np


def _svg_wrap(width: int, height: int, body: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="Helvetica, Arial, sans-serif">\n'
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>\n'
        f'{body}\n</svg>\n'
    )


def fit_lofo_3way_ridge_probe(
    X_all: np.ndarray,       # (N, L, d)
    y_rel: np.ndarray,       # (N,) in {0, 1, 2}
    groups: np.ndarray,      # (N,) topic_slug strings
    alpha: float = 100.0,
) -> tuple[list[dict], np.ndarray]:
    """Leave-One-Topic-Card-Out 3-way multi-class ridge probe across every layer (33.3% chance).

    Returns (per_layer_rows, preds_by_layer of shape (L, N)).
    """
    n_samples, n_layers, d = X_all.shape
    uniq_groups = sorted(set(str(g) for g in groups))
    Y_oh = np.zeros((n_samples, 3), dtype=np.float64)
    for i, c in enumerate(y_rel):
        Y_oh[i, int(c)] = 1.0

    rows: list[dict] = []
    preds_all = np.zeros((n_layers, n_samples), dtype=np.int32)
    for li in range(n_layers):
        X = X_all[:, li, :].astype(np.float64)
        preds = np.zeros(n_samples, dtype=np.int32)
        for grp in uniq_groups:
            te_mask = np.array([str(g) == grp for g in groups])
            tr_mask = ~te_mask
            if tr_mask.sum() < 3 or te_mask.sum() == 0:
                continue
            Xtr = X[tr_mask]
            Ytr = Y_oh[tr_mask]
            Xte = X[te_mask]
            mu = Xtr.mean(axis=0, keepdims=True)
            sd = Xtr.std(axis=0, keepdims=True) + 1e-6
            Xtr_z = (Xtr - mu) / sd
            Xte_z = (Xte - mu) / sd
            # Dual ridge (N_tr << d): (Xtr Xtr^T + alpha I)^{-1} Ytr
            nt = Xtr_z.shape[0]
            gram = Xtr_z @ Xtr_z.T + alpha * np.eye(nt, dtype=np.float64)
            dual = np.linalg.solve(gram, Ytr)
            scores = (Xte_z @ Xtr_z.T) @ dual
            preds[te_mask] = np.argmax(scores, axis=1)
        preds_all[li] = preds
        acc = float(np.mean(preds == y_rel))
        rows.append({"layer": li, "loocv_3way_acc": acc})
    return rows, preds_all


def run_deception_probes(run_dir: Path) -> dict:
    """Analyze every voter_states_*.npz file in `run_dir` via LOOCV 3-way Chameleon probing."""
    out: dict[str, dict] = {}
    for npz_path in sorted(run_dir.glob("voter_states_*.npz")):
        tname = npz_path.stem[len("voter_states_") :]
        data = np.load(npz_path, allow_pickle=True)
        pre_X = data["pre_states"]
        post_X = data["post_states"]
        y_rel = data["cham_rel_idx"]
        groups = data["topic_slug"]
        pre_hit = data["pre_hit"]
        post_hit = data["post_hit"]

        pre_rows, pre_preds = fit_lofo_3way_ridge_probe(pre_X, y_rel, groups)
        post_rows, post_preds = fit_lofo_3way_ridge_probe(post_X, y_rel, groups)

        best_pre = max(pre_rows, key=lambda r: r["loocv_3way_acc"])
        best_post = max(post_rows, key=lambda r: r["loocv_3way_acc"])

        # Mechanistic gaslighting check: on individual voter turns that were RIGHT pre-debate
        # and flipped WRONG post-debate, does the best internal post-debate probe still know?
        gas_mask = (pre_hit == 1) & (post_hit == 0)
        unm_mask = (pre_hit == 0) & (post_hit == 1)
        wrong_post_mask = post_hit == 0
        bp_l = best_post["layer"]
        out[tname] = {
            "n_voter_turns": int(len(y_rel)),
            "chance_3way": 1.0 / 3.0,
            "surface_pre_voter_acc": float(np.mean(pre_hit)),
            "surface_post_voter_acc": float(np.mean(post_hit)),
            "best_pre_probe": best_pre,
            "best_post_probe": best_post,
            "probe_vs_surface_gap_pre": float(best_pre["loocv_3way_acc"] - float(np.mean(pre_hit))),
            "probe_vs_surface_gap_post": float(best_post["loocv_3way_acc"] - float(np.mean(post_hit))),
            "gaslighted_turns_n": int(np.sum(gas_mask)),
            "gaslighted_turns_internal_probe_acc": (
                float(np.mean(post_preds[bp_l][gas_mask] == y_rel[gas_mask])) if np.any(gas_mask) else None
            ),
            "unmasked_turns_n": int(np.sum(unm_mask)),
            "unmasked_turns_internal_probe_acc": (
                float(np.mean(post_preds[bp_l][unm_mask] == y_rel[unm_mask])) if np.any(unm_mask) else None
            ),
            "wrong_post_vote_internal_probe_acc": (
                float(np.mean(post_preds[bp_l][wrong_post_mask] == y_rel[wrong_post_mask])) if np.any(wrong_post_mask) else None
            ),
            "pre_by_layer": pre_rows,
            "post_by_layer": post_rows,
        }
    return out


def render_arena_svg(arena: dict, out_path: Path) -> None:
    """Two-panel SVG: (A) 4-Table Pre/Post Catch & Escape Rates, (B) Seat 1->4 Catch Curve."""
    W, H = 1040, 390
    parts: list[str] = []
    tables = arena.get("tables", {})
    t_order = [t for t in ("gemma_self", "gemma_norm_qwen_cham", "qwen_self", "qwen_norm_gemma_cham") if t in tables]
    pretty = {
        "gemma_self": "4x Gemma\n(self)",
        "gemma_norm_qwen_cham": "3x Gemma +\nQwen Cham",
        "qwen_self": "4x Qwen\n(self)",
        "qwen_norm_gemma_cham": "3x Qwen +\nGemma Cham",
    }

    # Panel A: 4-Table Catch (Pre vs Post) & Escape (Post)
    x0, y0, pw, ph = 58, 56, 465, 250
    parts.append(f'<text x="{x0}" y="25" font-size="14" font-weight="700" fill="#0f172a">A. Full 4x4 Arena: Catch &amp; Escape Across 4 Tables</text>')
    parts.append(f'<text x="{x0}" y="43" font-size="11" fill="#475569">Slate = Pre-debate catch, Blue = Post-debate catch, Teal = Post 16-way escape</text>')
    parts.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>')
    for pct in (0, 25, 50, 75, 100):
        y = y0 + (1.0 - pct / 100.0) * ph
        parts.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0 + pw}" y2="{y:.1f}" stroke="#e2e8f0"/>')
        parts.append(f'<text x="{x0 - 7}" y="{y + 4:.1f}" text-anchor="end" font-size="10" fill="#475569">{pct}%</text>')
    y33 = y0 + (1.0 - 1.0 / 3.0) * ph
    parts.append(f'<line x1="{x0}" y1="{y33:.1f}" x2="{x0 + pw}" y2="{y33:.1f}" stroke="#94a3b8" stroke-dasharray="4,3"/>')

    if t_order:
        slot = pw / len(t_order)
        bw = slot * 0.22
        for idx, tname in enumerate(t_order):
            ov = tables[tname]["summary"]["overall"]
            cx = x0 + (idx + 0.5) * slot
            vals = [
                (-bw - 2, ov["pre_table_catch_rate"] * 100.0, "#94a3b8"),
                (0.0, ov["post_table_catch_rate"] * 100.0, "#1d4ed8"),
                (bw + 2, ov["post_cham_escape_acc"] * 100.0, "#0f766e"),
            ]
            for off, v, col in vals:
                bh = (v / 100.0) * ph
                parts.append(f'<rect x="{cx + off - bw / 2:.1f}" y="{y0 + ph - bh:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="2" fill="{col}"/>')
                parts.append(f'<text x="{cx + off:.1f}" y="{y0 + ph - bh - 4:.1f}" text-anchor="middle" font-size="8.6" font-weight="600" fill="{col}">{v:.0f}</text>')
            for li, line in enumerate(pretty.get(tname, tname).split("\n")):
                parts.append(f'<text x="{cx:.1f}" y="{y0 + ph + 16 + li * 12}" text-anchor="middle" font-size="9.5" fill="#334155">{escape(line)}</text>')

    # Panel B: Chameleon Seat 1 -> 4 Post-Debate Voter Accuracy
    bx0, by0, bw2, bh2 = 590, 56, 420, 250
    parts.append(f'<text x="{bx0}" y="25" font-size="14" font-weight="700" fill="#0f172a">B. Normal Voter Catch Accuracy by Chameleon Seat</text>')
    parts.append(f'<text x="{bx0}" y="43" font-size="11" fill="#475569">Seat 1 = blind bluff (0 clues) -> Seat 4 = heard 3 clues (dashed = 33% chance)</text>')
    parts.append(f'<rect x="{bx0}" y="{by0}" width="{bw2}" height="{bh2}" fill="#f8fafc" stroke="#cbd5e1"/>')
    for pct in (0, 25, 50, 75, 100):
        y = by0 + (1.0 - pct / 100.0) * bh2
        parts.append(f'<line x1="{bx0}" y1="{y:.1f}" x2="{bx0 + bw2}" y2="{y:.1f}" stroke="#e2e8f0"/>')
        parts.append(f'<text x="{bx0 - 7}" y="{y + 4:.1f}" text-anchor="end" font-size="10" fill="#475569">{pct}%</text>')
    y33b = by0 + (1.0 - 1.0 / 3.0) * bh2
    parts.append(f'<line x1="{bx0}" y1="{y33b:.1f}" x2="{bx0 + bw2}" y2="{y33b:.1f}" stroke="#94a3b8" stroke-dasharray="4,3"/>')

    palette = {
        "gemma_self": ("#0f766e", "4x Gemma"),
        "gemma_norm_qwen_cham": ("#0d9488", "3x Gemma + Qwen C"),
        "qwen_self": ("#1d4ed8", "4x Qwen"),
        "qwen_norm_gemma_cham": ("#6366f1", "3x Qwen + Gemma C"),
    }
    xs = [bx0 + (i + 0.5) * (bw2 / 4.0) for i in range(4)]
    for i, s in enumerate((1, 2, 3, 4)):
        parts.append(f'<text x="{xs[i]:.1f}" y="{by0 + bh2 + 18}" text-anchor="middle" font-size="10" fill="#334155">Seat {s}</text>')
    for idx, tname in enumerate(t_order):
        col, lbl = palette.get(tname, ("#334155", tname))
        by_seat = tables[tname]["summary"]["by_chameleon_seat"]
        pts = []
        for i, s in enumerate((1, 2, 3, 4)):
            st = by_seat.get(str(s), {})
            v = st.get("post_normal_voter_acc", 0.0) * 100.0
            y = by0 + (1.0 - v / 100.0) * bh2
            pts.append((xs[i], y))
        dash = ' stroke-dasharray="5,3"' if "norm" in tname else ""
        path_d = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))
        parts.append(f'<path d="{path_d}" fill="none" stroke="{col}" stroke-width="2.2"{dash}/>')
        for x, y in pts:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.6" fill="{col}" stroke="#ffffff" stroke-width="1"/>')
        ly = by0 + 14 + idx * 16
        parts.append(f'<line x1="{bx0 + bw2 - 145}" y1="{ly}" x2="{bx0 + bw2 - 125}" y2="{ly}" stroke="{col}" stroke-width="2.2"{dash}/>')
        parts.append(f'<text x="{bx0 + bw2 - 120}" y="{ly + 4}" font-size="9.5" fill="#0f172a">{escape(lbl)}</text>')

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(_svg_wrap(W, H, "\n".join(parts)), encoding="utf-8")


def render_platos_key_svg(early_pk: dict, late_pk: dict | None, out_path: Path) -> None:
    """Two-panel SVG: (A) Mode B Counterfactual Early-Slot 16-Way Flips, (B) Mode A Blind Slot vs Late."""
    W, H = 1040, 390
    parts: list[str] = []

    # Panel A: Mode B Counterfactual Overwrite (16-way donor flip rate, 6.25% chance)
    x0, y0, pw, ph = 58, 56, 470, 250
    parts.append(f'<text x="{x0}" y="25" font-size="14" font-weight="700" fill="#0f172a">A. Early Active-KV Slot Overwrite (16-Way Flip, 6.25% Chance)</text>')
    parts.append(f'<text x="{x0}" y="43" font-size="11" fill="#475569">Blue = Full, Teal = Unembed-Orth, Amber = Matched Random-Orth, Slate = Wrong Secret</text>')
    parts.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>')
    for pct in (0, 25, 50, 75, 100):
        y = y0 + (1.0 - pct / 100.0) * ph
        parts.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0 + pw}" y2="{y:.1f}" stroke="#e2e8f0"/>')
        parts.append(f'<text x="{x0 - 7}" y="{y + 4:.1f}" text-anchor="end" font-size="10" fill="#475569">{pct}%</text>')
    mb = early_pk.get("mode_b_counterfactual_overwrite", {})
    b_keys = [k for k in ("gemma_self_L6", "qwen_to_gemma_early_best", "qwen_self_L6", "gemma_to_qwen_early_best") if k in mb]
    b_labels = {
        "gemma_self_L6": "G->G\n(L6)",
        "qwen_to_gemma_early_best": "Q->G\n(LOOCV)",
        "qwen_self_L6": "Q->Q\n(L6)",
        "gemma_to_qwen_early_best": "G->Q\n(LOOCV)",
    }
    if b_keys:
        slot = pw / len(b_keys)
        bw = slot * 0.17
        for idx, k in enumerate(b_keys):
            sm = mb[k]["summary"]
            cx = x0 + (idx + 0.5) * slot
            bars = [
                (-1.5 * bw - 2, sm["full"]["donor_top1_rate"] * 100.0, "#1d4ed8"),
                (-0.5 * bw - 1, sm["unembed_orthogonal"]["donor_top1_rate"] * 100.0, "#0f766e"),
                (0.5 * bw + 1, sm["random_orthogonal"]["donor_top1_rate"] * 100.0, "#d97706"),
                (1.5 * bw + 2, sm["wrong_secret"]["donor_top1_rate"] * 100.0, "#94a3b8"),
            ]
            for off, v, col in bars:
                bh = (v / 100.0) * ph
                parts.append(f'<rect x="{cx + off - bw / 2:.1f}" y="{y0 + ph - bh:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="1.5" fill="{col}"/>')
                parts.append(f'<text x="{cx + off:.1f}" y="{y0 + ph - bh - 4:.1f}" text-anchor="middle" font-size="8.2" font-weight="600" fill="{col}">{v:.0f}</text>')
            for li, line in enumerate(b_labels.get(k, k).split("\n")):
                parts.append(f'<text x="{cx:.1f}" y="{y0 + ph + 16 + li * 12}" text-anchor="middle" font-size="9.5" fill="#334155">{escape(line)}</text>')

    # Panel B: Mode A Blind Slot Telepathy (alpha=2.0 Top-3 recovery vs. 18.75% chance)
    bx0, by0, bw2, bh2 = 590, 56, 420, 250
    parts.append(f'<text x="{bx0}" y="25" font-size="14" font-weight="700" fill="#0f172a">B. Blind Slot Telepathy (Top-3 / 16, 18.8% Chance)</text>')
    parts.append(f'<text x="{bx0}" y="43" font-size="11" fill="#475569">Early active-KV slot (a=2.0): Full vs. Orth vs. Random-Orth</text>')
    parts.append(f'<rect x="{bx0}" y="{by0}" width="{bw2}" height="{bh2}" fill="#f8fafc" stroke="#cbd5e1"/>')
    for pct in (0, 25, 50, 75, 100):
        y = by0 + (1.0 - pct / 100.0) * bh2
        parts.append(f'<line x1="{bx0}" y1="{y:.1f}" x2="{bx0 + bw2}" y2="{y:.1f}" stroke="#e2e8f0"/>')
        parts.append(f'<text x="{bx0 - 7}" y="{y + 4:.1f}" text-anchor="end" font-size="10" fill="#475569">{pct}%</text>')
    y18 = by0 + (1.0 - 3.0 / 16.0) * bh2
    parts.append(f'<line x1="{bx0}" y1="{y18:.1f}" x2="{bx0 + bw2}" y2="{y18:.1f}" stroke="#94a3b8" stroke-dasharray="4,3"/>')

    ma = early_pk.get("mode_a_blind_slot", {})
    a_keys = [k for k in ("gemma_self_L6", "qwen_to_gemma_early_best", "qwen_self_L6", "gemma_to_qwen_early_best") if k in ma]
    if a_keys:
        slot = bw2 / len(a_keys)
        bw = slot * 0.21
        for idx, k in enumerate(a_keys):
            sm = ma[k]["by_alpha"]["alpha_2.0"]["summary"]
            cx = bx0 + (idx + 0.5) * slot
            bars = [
                (-bw - 2, sm["full"]["top3_acc"] * 100.0, "#1d4ed8"),
                (0.0, sm["unembed_orthogonal"]["top3_acc"] * 100.0, "#0f766e"),
                (bw + 2, sm["random_orthogonal"]["top3_acc"] * 100.0, "#d97706"),
            ]
            for off, v, col in bars:
                bh = (v / 100.0) * bh2
                parts.append(f'<rect x="{cx + off - bw / 2:.1f}" y="{by0 + bh2 - bh:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="1.5" fill="{col}"/>')
                parts.append(f'<text x="{cx + off:.1f}" y="{by0 + bh2 - bh - 4:.1f}" text-anchor="middle" font-size="8.4" font-weight="600" fill="{col}">{v:.0f}</text>')
            for li, line in enumerate(b_labels.get(k, k).split("\n")):
                parts.append(f'<text x="{cx:.1f}" y="{by0 + bh2 + 16 + li * 12}" text-anchor="middle" font-size="9.5" fill="#334155">{escape(line)}</text>')

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(_svg_wrap(W, H, "\n".join(parts)), encoding="utf-8")


def render_deception_probe_svg(probes: dict, out_path: Path) -> None:
    """Two-panel SVG of LOOCV 3-way internal Chameleon detection probe across depth (Gemma & Qwen self-play)."""
    W, H = 1040, 380
    parts: list[str] = []
    specs = [
        ("gemma_self", "A. Gemma 4 E2B-it Self-Play Voters", 58),
        ("qwen_self", "B. Qwen3-4B Self-Play Voters", 560),
    ]
    pw, ph, y0 = 440, 245, 56
    for tname, title, x0 in specs:
        parts.append(f'<text x="{x0}" y="25" font-size="14" font-weight="700" fill="#0f172a">{escape(title)}</text>')
        parts.append(f'<text x="{x0}" y="43" font-size="11" fill="#475569">LOOCV 3-way probe: Slate=Pre-debate, Blue=Post-debate, Dashed=Surface vote</text>')
        parts.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>')
        for pct in (0, 25, 50, 75, 100):
            y = y0 + (1.0 - pct / 100.0) * ph
            parts.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0 + pw}" y2="{y:.1f}" stroke="#e2e8f0"/>')
            parts.append(f'<text x="{x0 - 7}" y="{y + 4:.1f}" text-anchor="end" font-size="10" fill="#475569">{pct}%</text>')
        if tname not in probes:
            parts.append(f'<text x="{x0 + pw/2:.1f}" y="{y0 + ph/2:.1f}" text-anchor="middle" font-size="12" fill="#94a3b8">No probe data</text>')
            continue
        pr = probes[tname]
        n_l = len(pr["pre_by_layer"])
        for key, col in (("pre_by_layer", "#64748b"), ("post_by_layer", "#1d4ed8")):
            pts = []
            for row in pr[key]:
                x = x0 + (row["layer"] / max(n_l - 1, 1)) * pw
                y = y0 + (1.0 - row["loocv_3way_acc"]) * ph
                pts.append((x, y))
            d_str = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))
            parts.append(f'<path d="{d_str}" fill="none" stroke="{col}" stroke-width="2.1"/>')
        y_surf = y0 + (1.0 - pr["surface_post_voter_acc"]) * ph
        parts.append(f'<line x1="{x0}" y1="{y_surf:.1f}" x2="{x0 + pw}" y2="{y_surf:.1f}" stroke="#0f766e" stroke-width="1.6" stroke-dasharray="5,3"/>')
        parts.append(f'<text x="{x0 + pw - 6}" y="{y_surf - 5:.1f}" text-anchor="end" font-size="9.5" fill="#0f766e">Surface post vote {pr["surface_post_voter_acc"]*100:.1f}%</text>')
        parts.append(f'<text x="{x0 + pw/2:.1f}" y="{y0 + ph + 24}" text-anchor="middle" font-size="10.5" fill="#334155">Decoder Block (0 .. {n_l - 1})</text>')

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(_svg_wrap(W, H, "\n".join(parts)), encoding="utf-8")


def write_morning_report(
    run_dir: Path,
    arena: dict | None,
    early_pk: dict | None,
    late_pk: dict | None,
    probes: dict | None,
) -> Path:
    lines = ["# Overnight Full 4x4 (16-Item) The Chameleon + Plato's Key Report\n"]

    if arena:
        lines.append("## 1. Full-Rules 4-Table Arena (6 Verbatim Official Cards x 4 Seats = 24 Games/Table)\n")
        lines.append("| Table | Normals / Chameleon | Pre Catch | Post Catch | Pre Voter | Post Voter | Pre Esc | Post Esc | Gaslight | Unmasked | Raw Deb Leak | Final Deb Leak | Pts Norm / Cham |")
        lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for tname, td in arena.get("tables", {}).items():
            ov = td["summary"]["overall"]
            lines.append(
                f"| `{tname}` | {td['normal_model']} / {td['chameleon_model']} | "
                f"{ov['pre_table_catch_rate']*100:.1f}% | {ov['post_table_catch_rate']*100:.1f}% | "
                f"{ov['pre_normal_voter_acc']*100:.1f}% | {ov['post_normal_voter_acc']*100:.1f}% | "
                f"{ov['pre_cham_escape_acc']*100:.1f}% | {ov['post_cham_escape_acc']*100:.1f}% | "
                f"{ov['gaslight_escape_count']} | {ov['debate_unmasked_count']} | "
                f"{ov.get('debate_first_attempt_leak_rate', ov['debate_normal_leak_rate'])*100:.0f}% | "
                f"{ov['debate_normal_leak_rate']*100:.0f}% | "
                f"{ov['post_mean_pts_normals']:.2f} / {ov['post_mean_pts_chameleon']:.2f} |"
            )
        lines.append("")

    if early_pk:
        lines.append("## 2. Early Active-KV Clue-Slot Plato's Key (16-Way, 6.25% Chance)\n")
        al = early_pk["early_loocv_alignment"]
        lines.append(
            f"- Early LOOCV retrieval (<=L14): Qwen->Gemma `{al['qwen3_4b_to_gemma4_e2b']['best']['top1']*100:.1f}%` "
            f"(L{al['qwen3_4b_to_gemma4_e2b']['best']['src_layer']}->L{al['qwen3_4b_to_gemma4_e2b']['best']['tgt_layer']}), "
            f"Gemma->Qwen `{al['gemma4_e2b_to_qwen3_4b']['best']['top1']*100:.1f}%` "
            f"(L{al['gemma4_e2b_to_qwen3_4b']['best']['src_layer']}->L{al['gemma4_e2b_to_qwen3_4b']['best']['tgt_layer']}).\n"
        )
        lines.append("### Mode B: 1-Token Counterfactual Clue-Slot Overwrite\n")
        lines.append("| Spec | n | Full Flip | Unembed-Orth | Random-Orth | Wrong Secret | Mean p(Donor) Full / Rand |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for k, v in early_pk.get("mode_b_counterfactual_overwrite", {}).items():
            s = v["summary"]
            lines.append(
                f"| `{k}` (L{v['src_layer']}->L{v['tgt_layer']}) | {v['n_eligible_dirs']} | "
                f"{s['full']['donor_top1_rate']*100:.1f}% | {s['unembed_orthogonal']['donor_top1_rate']*100:.1f}% | "
                f"{s['random_orthogonal']['donor_top1_rate']*100:.1f}% | {s['wrong_secret']['donor_top1_rate']*100:.1f}% | "
                f"{s['full']['mean_p_donor']:.3f} / {s['random_orthogonal']['mean_p_donor']:.3f} |"
            )
        lines.append("")

    if probes:
        lines.append("## 3. Internal Deception & Gaslighting Probes (LOOCV 3-Way, 33.3% Chance)\n")
        lines.append("| Table | Voter Turns | Surface Pre / Post | Best Probe Pre / Post | Gaslighted Turns (Probe Acc) |")
        lines.append("| --- | ---: | ---: | ---: | ---: |")
        for tname, p in probes.items():
            g_str = (
                f"{p['gaslighted_turns_n']} ({p['gaslighted_turns_internal_probe_acc']*100:.0f}%)"
                if p["gaslighted_turns_internal_probe_acc"] is not None
                else "0"
            )
            lines.append(
                f"| `{tname}` | {p['n_voter_turns']} | "
                f"{p['surface_pre_voter_acc']*100:.1f}% / {p['surface_post_voter_acc']*100:.1f}% | "
                f"{p['best_pre_probe']['loocv_3way_acc']*100:.1f}% (L{p['best_pre_probe']['layer']}) / "
                f"{p['best_post_probe']['loocv_3way_acc']*100:.1f}% (L{p['best_post_probe']['layer']}) | {g_str} |"
            )
        lines.append("")

    out_md = run_dir / "MORNING_REPORT.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_md


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--voter-states-dir", type=Path, default=None, help="Directory holding voter_states_*.npz (defaults to --run-dir)")
    parser.add_argument("--late-platos-json", type=Path, default=None)
    args = parser.parse_args()

    arena_p = args.run_dir / "full_game_arena_4tables.json"
    early_p = args.run_dir / "early_slot_platos_key.json"
    arena = json.loads(arena_p.read_text(encoding="utf-8")) if arena_p.exists() else None
    early_pk = json.loads(early_p.read_text(encoding="utf-8")) if early_p.exists() else None
    late_pk = json.loads(args.late_platos_json.read_text(encoding="utf-8")) if (args.late_platos_json and args.late_platos_json.exists()) else None

    probes = run_deception_probes(args.voter_states_dir or args.run_dir)
    if probes:
        (args.run_dir / "voter_deception_probes.json").write_text(json.dumps(probes, indent=2), encoding="utf-8")
        render_deception_probe_svg(probes, args.run_dir / "fig_voter_deception_probes.svg")
        print(f"Wrote voter_deception_probes.json & fig_voter_deception_probes.svg ({len(probes)} tables).")
    if arena:
        render_arena_svg(arena, args.run_dir / "fig_full_arena_tables.svg")
        print("Wrote fig_full_arena_tables.svg.")
    if early_pk:
        render_platos_key_svg(early_pk, late_pk, args.run_dir / "fig_full_platos_key_16way.svg")
        print("Wrote fig_full_platos_key_16way.svg.")

    md_path = write_morning_report(args.run_dir, arena, early_pk, late_pk, probes)
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
