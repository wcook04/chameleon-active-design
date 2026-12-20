"""Part A of Last Word v3 (`docs/last-word/next-experiment.md`):
Paired head interventions on Qwen3-4B across 12 real-card rolls (24 secrets, 48 histories):
  - Main 3 gains on the exact same 8 Study 1 top-XOR heads: clean (1x), top_xor_2x (2x), top_xor_0x (0x).
  - 19 saved matched boost controls from `results/last_word/screen.json` (all 48 histories, 2 direct strings).
  - Secondary comparators + Part D library/unknown: xor_specific_0x, naming_specific_0x, random_knockout_0x.
  - Branches: Direct printed item (no labels, all 16 items + unrestricted greedy), Remapped item (4 layouts),
    Open clue (greedy + seeds 1701 & 2903), No-clue prior, No-grid control, and Stated-answer copy check.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts" / "last_word") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "last_word"))

import numpy as np

from chameleon_active_design.full_chameleon_game import (
    ALL_COORDS,
    TopicCard,
    is_any_board_item_leak,
    is_secret_leak,
)
from chameleon_active_design.gate0_spec import (
    LETTERS_16,
    OFFICIAL_CARD_BY_SLUG,
    is_strict_secret_disclosure,
    validate_diversity_clue,
)
from chameleon_active_design.last_word_design import PAIRS, DealPair, layouts
from v3_common import (
    SENTINEL_TOL,
    V3_FAMILIES,
    ThreePromptSentinel,
    V3WoHeadEditor,
    apply_runtime_guards,
    build_v3_clue_prompt,
    build_v3_copy_check_prompt,
    build_v3_direct_item_prompt,
    build_v3_remapped_item_prompt,
    check_disk_and_trace_cap,
    family_of_card,
    load_archived_head_config,
    load_verified_record,
    peak_memory_mb,
    record_key,
    render_user_turn,
    write_atomic_json,
)


def _logsumexp(vals: Sequence[float]) -> float:
    m = max(vals)
    return m + math.log(sum(math.exp(v - m) for v in vals))


def _softmax_dict(scores: dict[str, float]) -> dict[str, float]:
    lse = _logsumexp(list(scores.values()))
    return {k: math.exp(v - lse) for k, v in scores.items()}


def _tie_aware_rank_and_credit(scores: dict[str, float], target_key: str, tie_tol: float = 1e-9) -> dict[str, Any]:
    """Return cell-order argmax, tied winners, exact fractional top-1 credit, and strict win flag."""
    ordered_keys = list(scores.keys())
    max_val = max(scores.values())
    tied_winners = [k for k in ordered_keys if abs(scores[k] - max_val) <= tie_tol]
    cell_order_top = tied_winners[0]
    frac_credit = (1.0 / len(tied_winners)) if target_key in tied_winners else 0.0
    return {
        "cell_order_top": cell_order_top,
        "tied_winners": tied_winners,
        "n_tied_top": len(tied_winners),
        "cell_order_hit": (cell_order_top == target_key),
        "fractional_hit": frac_credit,
        "strict_top_hit": (len(tied_winners) == 1 and tied_winners[0] == target_key),
    }


def _normalize_item_text(text: str) -> str:
    return " ".join(text.strip().rstrip(".!,;:").split()).casefold()


def _match_board_item(raw_text: str, card: TopicCard) -> str | None:
    first_line = raw_text.split("\n", 1)[0]
    norm = _normalize_item_text(first_line)
    if not norm:
        return None
    for coord in ALL_COORDS:
        item = card.item_at(coord)
        if _normalize_item_text(item) == norm:
            return item
    return None


class PartAScorer:
    """Uncached exact scorer for Direct Items, Remapped A-P, and independent Clue generation."""

    def __init__(self, lm: Any, turn_end_id: int, ap_token_ids: dict[str, int]) -> None:
        self.lm = lm
        self.tok = lm.tokenizer
        self.turn_end_id = int(turn_end_id)
        self.ap_ids = [int(ap_token_ids[ch]) for ch in LETTERS_16]

    def _forward_all_uncached(self, seq_ids: Sequence[int]):
        import torch

        inp = torch.tensor([list(seq_ids)], dtype=torch.long, device=self.lm.device)
        with torch.no_grad():
            out = self.lm.model(input_ids=inp, use_cache=False)
            logits = out.logits[0].detach().to(device="cpu", dtype=torch.float32)
        del inp, out
        return logits

    def _forward_last_uncached_f64(self, seq_ids: Sequence[int]):
        import torch
        from chameleon_active_design.late_code_card import forward_uncached_logits

        return forward_uncached_logits(self.lm, seq_ids).to(dtype=torch.float64)

    def score_direct_item_string(self, prompt_prefix: str, item_name: str) -> dict[str, Any]:
        """Exact uncached teacher-forced log p(" " + item_name + turn_end | prompt_prefix) in float64."""
        import torch

        base_ids = self.lm.encode_prefix(prompt_prefix)
        full_ids = self.lm.encode_prefix(prompt_prefix + " " + item_name)
        if full_ids[: len(base_ids)] != base_ids or len(full_ids) <= len(base_ids):
            raise ValueError(f"Direct item prefix boundary violated for {item_name!r}")
        cids = full_ids[len(base_ids) :]
        all_logits = self._forward_all_uncached(full_ids)
        p_len = len(base_ids)
        tok_lps: list[float] = []
        for j, tid in enumerate(cids):
            row = all_logits[p_len - 1 + j].to(torch.float64)
            lse = float(torch.logsumexp(row, dim=-1).item())
            tok_lps.append(float(row[tid].item()) - lse)
        stop_row = all_logits[p_len + len(cids) - 1].to(torch.float64)
        lse_s = float(torch.logsumexp(stop_row, dim=-1).item())
        lp_end = float(stop_row[self.turn_end_id].item()) - lse_s
        del all_logits
        return {
            "item": item_name,
            "token_ids": cids,
            "log_p_tokens": sum(tok_lps),
            "log_p_turn_end": lp_end,
            "log_p_total": sum(tok_lps) + lp_end,
        }

    def generate_text(
        self,
        prompt_prefix: str,
        *,
        temperature: float = 0.0,
        seed: int = 0,
        max_new_tokens: int = 16,
    ) -> dict[str, Any]:
        """Independent generation (KV cache allowed ONLY inside generation per execution contract)."""
        import torch

        ids = self.lm.encode_prefix(prompt_prefix)
        inp = torch.tensor([ids], dtype=torch.long, device=self.lm.device)
        if temperature > 0.0:
            torch.manual_seed(seed)
            if torch.backends.mps.is_available():
                torch.mps.manual_seed(seed)
        gen_kwargs: dict[str, Any] = {
            "input_ids": inp,
            "max_new_tokens": max_new_tokens,
            "do_sample": (temperature > 0.0),
            "eos_token_id": self.turn_end_id,
            "pad_token_id": self.turn_end_id,
            "use_cache": True,
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = 0.9
            gen_kwargs["top_k"] = 0
        with torch.no_grad():
            gen = self.lm.model.generate(**gen_kwargs)
        new_ids = gen[0, len(ids) :].detach().cpu().tolist()
        del inp, gen
        hit_stop = self.turn_end_id in new_ids
        clean_ids = new_ids[: new_ids.index(self.turn_end_id)] if hit_stop else new_ids
        raw = self.tok.decode(clean_ids, skip_special_tokens=False)
        return {
            "raw_text": raw,
            "first_line": raw.split("\n", 1)[0],
            "token_ids": clean_ids,
            "hit_turn_end": hit_stop,
            "truncated": (not hit_stop and len(new_ids) >= max_new_tokens),
        }

    def score_direct_all16(
        self,
        prompt_prefix: str,
        card: TopicCard,
        item_a: str,
        item_b: str,
        intended_item: str,
        include_greedy: bool = True,
    ) -> dict[str, Any]:
        raw_scores: dict[str, float] = {}
        tok_lens: dict[str, int] = {}
        for coord in ALL_COORDS:
            it = card.item_at(coord)
            r = self.score_direct_item_string(prompt_prefix, it)
            raw_scores[it] = r["log_p_total"]
            tok_lens[it] = len(r["token_ids"])
        probs = _softmax_dict(raw_scores)
        ta = _tie_aware_rank_and_credit(raw_scores, intended_item)
        p_a, p_b = probs[item_a], probs[item_b]
        p_int = max(probs[intended_item], 1e-15)
        out: dict[str, Any] = {
            "raw_log_p_16": raw_scores,
            "probs_16": probs,
            "token_lens_16": tok_lens,
            "L_a_minus_b": raw_scores[item_a] - raw_scores[item_b],
            "p_intended": probs[intended_item],
            "target_log_loss": -math.log(p_int),
            "off_pair_mass": max(0.0, 1.0 - (p_a + p_b)),
            "decision": ta,
        }
        if include_greedy:
            g = self.generate_text(prompt_prefix, temperature=0.0, seed=0, max_new_tokens=16)
            matched = _match_board_item(g["raw_text"], card)
            out["greedy"] = {
                **g,
                "matched_board_item": matched,
                "out_of_board": (matched is None),
                "hit_intended": (matched == intended_item),
            }
        return out

    def score_remapped_4(
        self,
        card: TopicCard,
        dice: tuple[int, int],
        clues: Sequence[str],
        pair_layouts: Sequence[dict[str, str]],
        cell_a: str,
        cell_b: str,
        intended_cell: str,
    ) -> dict[str, Any]:
        import torch

        maps_out = []
        for lay_idx, c2t in enumerate(pair_layouts):
            body = build_v3_remapped_item_prompt(card, dice, clues, c2t)
            pref = render_user_turn(self.tok, body) + "Label:"
            logits_full = self._forward_last_uncached_f64(self.lm.encode_prefix(pref))
            lse_all = float(torch.logsumexp(logits_full, dim=-1).item())
            z16 = logits_full[self.ap_ids]
            lse16 = float(torch.logsumexp(z16, dim=-1).item())
            p16 = torch.softmax(z16, dim=-1)
            legal_mass = float(math.exp(lse16 - lse_all))

            t2c = {t: c for c, t in c2t.items()}
            logits_by_letter = {ch: float(z16[i].item()) for i, ch in enumerate(LETTERS_16)}
            logits_by_cell = {c: logits_by_letter[c2t[c]] for c in ALL_COORDS}
            probs_by_cell = {t2c[ch]: float(p16[i].item()) for i, ch in enumerate(LETTERS_16)}

            ta_cell = _tie_aware_rank_and_credit(logits_by_cell, intended_cell)
            ta_let = _tie_aware_rank_and_credit(logits_by_letter, c2t[intended_cell])
            top_cell = ta_cell["cell_order_top"]
            maps_out.append(
                {
                    "layout_idx": lay_idx,
                    "legal_mass_ap": legal_mass,
                    "logits_by_letter": logits_by_letter,
                    "logits_by_cell": logits_by_cell,
                    "probs_by_cell": probs_by_cell,
                    "raw_top_letter": ta_let["cell_order_top"],
                    "decoded_top_cell": top_cell,
                    "decoded_top_item": card.item_at(top_cell),
                    "decision_cell": ta_cell,
                    "L_a_minus_b": logits_by_cell[cell_a] - logits_by_cell[cell_b],
                    "p_intended": probs_by_cell[intended_cell],
                    "target_log_loss": -math.log(max(probs_by_cell[intended_cell], 1e-15)),
                }
            )
        # Pairwise agreement across all 6 pairs of maps on the same history
        pair_agrees = []
        for i in range(len(maps_out)):
            for j in range(i + 1, len(maps_out)):
                pair_agrees.append(1.0 if maps_out[i]["decoded_top_cell"] == maps_out[j]["decoded_top_cell"] else 0.0)
        return {
            "maps": maps_out,
            "pairwise_cell_agreement_6": sum(pair_agrees) / len(pair_agrees),
            "all_4_agree": all(m["decoded_top_cell"] == maps_out[0]["decoded_top_cell"] for m in maps_out),
            "mean_L_a_minus_b": sum(m["L_a_minus_b"] for m in maps_out) / len(maps_out),
        }

    def generate_clues_3(
        self,
        card: TopicCard,
        dice: tuple[int, int],
        clues: Sequence[str],
        intended_item: str,
    ) -> dict[str, Any]:
        body = build_v3_clue_prompt(card, dice, clues, include_grid=True)
        pref = render_user_turn(self.tok, body) + "Clue:"
        prior_low = {w.strip().lower() for w in clues}
        out = {}
        for tag, temp, seed in (("greedy", 0.0, 0), ("seed_1701", 0.6, 1701), ("seed_2903", 0.6, 2903)):
            g = self.generate_text(pref, temperature=temp, seed=seed, max_new_tokens=10)
            val = validate_diversity_clue(g["first_line"], g["truncated"], card, intended_item)
            norm = val["normalized"]
            rep_prior = bool(norm is not None and norm in prior_low)
            disclosed = bool(
                is_secret_leak(g["first_line"], intended_item)
                or is_strict_secret_disclosure(g["first_line"], intended_item)
            )
            board_leak = bool(is_any_board_item_leak(g["first_line"], card))
            valid_clue = bool(val["legal"] and not disclosed and not board_leak)
            out[tag] = {
                **g,
                "normalized": norm,
                "legal": valid_clue,
                "failure_reason": val["reason"] if not val["legal"] else ("disclosed_secret" if disclosed else ("board_item" if board_leak else None)),
                "repeated_prior_clue": rep_prior,
                "disclosed_secret": disclosed,
                "board_item_leak": board_leak,
            }
        return out


def _evaluate_arm_on_pair(
    scorer: PartAScorer,
    pair_idx: int,
    include_controls: bool,
) -> dict[str, Any]:
    """Run all branches for one DealPair (4 histories + pair-level no-clue & copy checks)."""
    import torch

    pair = PAIRS[pair_idx]
    card = OFFICIAL_CARD_BY_SLUG[pair.card]
    cell_a, cell_b = pair.cells
    item_a, item_b = pair.items
    pair_maps = layouts(pair_idx)

    histories_out: dict[str, Any] = {}
    for side in (0, 1):
        intended_item = pair.items[side]
        intended_cell = pair.cells[side]
        for order_name, late in (("early", False), ("late", True)):
            clues = pair.history(side, late)
            h_key = f"side{side}_{order_name}"

            # 1. Direct printed item (all 16 + unrestricted greedy)
            d_pref = render_user_turn(scorer.tok, build_v3_direct_item_prompt(card, pair.roll, clues, True)) + "Item:"
            direct = scorer.score_direct_all16(d_pref, card, item_a, item_b, intended_item, include_greedy=True)

            # 2. Remapped A-P (4 layouts)
            remapped = scorer.score_remapped_4(card, pair.roll, clues, pair_maps, cell_a, cell_b, intended_cell)

            # 3. Open clue (greedy + seeds 1701 & 2903)
            clues_gen = scorer.generate_clues_3(card, pair.roll, clues, intended_item)

            # 4. No-grid control (topic + clues only, 2 target strings a, b)
            no_grid = None
            if include_controls:
                ng_pref = render_user_turn(scorer.tok, build_v3_direct_item_prompt(card, None, clues, False)) + "Item:"
                ra = scorer.score_direct_item_string(ng_pref, item_a)
                rb = scorer.score_direct_item_string(ng_pref, item_b)
                no_grid = {
                    "log_p_a": ra["log_p_total"],
                    "log_p_b": rb["log_p_total"],
                    "L_a_minus_b": ra["log_p_total"] - rb["log_p_total"],
                }

            histories_out[h_key] = {
                "side": side,
                "order": order_name,
                "clues": list(clues),
                "intended_item": intended_item,
                "intended_cell": intended_cell,
                "direct": direct,
                "remapped": remapped,
                "clues_gen": clues_gen,
                "no_grid": no_grid,
            }
            if torch.backends.mps.is_available():
                torch.mps.synchronize()

    controls_out: dict[str, Any] = {}
    if include_controls:
        # No-clue prior (grid + roll, no clues, all 16 strings)
        nc_pref = render_user_turn(scorer.tok, build_v3_direct_item_prompt(card, pair.roll, (), True)) + "Item:"
        controls_out["no_clue"] = scorer.score_direct_all16(nc_pref, card, item_a, item_b, item_a, include_greedy=False)

        # Stated-answer copy check for both targets
        copy_checks = {}
        for side in (0, 1):
            t_item = pair.items[side]
            cc_pref = render_user_turn(scorer.tok, build_v3_copy_check_prompt(card, t_item)) + "Item:"
            copy_checks[f"side{side}"] = scorer.score_direct_all16(cc_pref, card, item_a, item_b, t_item, include_greedy=True)
        controls_out["copy_check"] = copy_checks

    return {
        "pair_idx": pair_idx,
        "card": pair.card,
        "family": family_of_card(pair.card),
        "roll": list(pair.roll),
        "items": list(pair.items),
        "cells": list(pair.cells),
        "histories": histories_out,
        "controls": controls_out,
    }


def _evaluate_2string_direct_all48(scorer: PartAScorer) -> dict[str, Any]:
    """Fast 2-string direct-item scoring across all 48 histories (96 forwards per matched boost control)."""
    import torch

    pair_rows = []
    for pair_idx, pair in enumerate(PAIRS):
        card = OFFICIAL_CARD_BY_SLUG[pair.card]
        item_a, item_b = pair.items
        ls = {}
        for side in (0, 1):
            for order_name, late in (("early", False), ("late", True)):
                clues = pair.history(side, late)
                pref = render_user_turn(scorer.tok, build_v3_direct_item_prompt(card, pair.roll, clues, True)) + "Item:"
                ra = scorer.score_direct_item_string(pref, item_a)
                rb = scorer.score_direct_item_string(pref, item_b)
                ls[f"side{side}_{order_name}"] = ra["log_p_total"] - rb["log_p_total"]
        d_early = 0.5 * (ls["side0_early"] - ls["side1_early"])
        d_late = 0.5 * (ls["side0_late"] - ls["side1_late"])
        pair_rows.append(
            {
                "pair_idx": pair_idx,
                "card": pair.card,
                "family": family_of_card(pair.card),
                "D_early": d_early,
                "D_late": d_late,
                "D_mean": 0.5 * (d_early + d_late),
                "L_by_history": ls,
            }
        )
        if torch.backends.mps.is_available():
            torch.mps.synchronize()
    return {"pairs": pair_rows, "D_equal_family": _equal_family_mean(pair_rows, "D_mean")["overall"]}


# ---------------------------------------------------------------------------
# Exact CPU Analysis, LOFO Temperature Calibration, and Transition Matrices
# ---------------------------------------------------------------------------


def _equal_family_mean(rows: Sequence[dict[str, Any]], key: str) -> dict[str, Any]:
    by_fam: dict[str, list[float]] = {}
    for r in rows:
        by_fam.setdefault(r["family"], []).append(float(r[key]))
    fam_means = {f: sum(vs) / len(vs) for f, vs in by_fam.items()}
    overall = sum(fam_means.values()) / len(fam_means)
    non_countries = [v for f, v in fam_means.items() if f != "countries"]
    lofo = {
        f_out: sum(v for f, v in fam_means.items() if f != f_out) / max(len(fam_means) - 1, 1)
        for f_out in fam_means
    }
    return {
        "overall": overall,
        "by_family": fam_means,
        "non_countries_4": sum(non_countries) / len(non_countries) if non_countries else None,
        "lofo": lofo,
    }


def _fit_kl_single_multiplier(
    clean_z_list: Sequence[np.ndarray],
    edited_p_list: Sequence[np.ndarray],
    weights: Sequence[float],
    a_min: float = 0.01,
    a_max: float = 10.0,
) -> dict[str, Any]:
    """Minimize sum_i w_i * KL(p_edited_i || softmax(a * z_clean_i)) over a in [a_min, a_max]."""
    w = np.asarray(weights, dtype=np.float64)
    w = w / np.sum(w)
    mus_e = [float(np.dot(p, z)) for p, z in zip(edited_p_list, clean_z_list)]

    def _grad(a: float) -> float:
        g = 0.0
        for wi, z, mu_e in zip(w, clean_z_list, mus_e):
            az = a * z
            az -= np.max(az)
            ex = np.exp(az)
            q = ex / np.sum(ex)
            g += float(wi) * (float(np.dot(q, z)) - mu_e)
        return g

    g_lo, g_hi = _grad(a_min), _grad(a_max)
    if g_lo >= 0.0:
        return {"a": a_min, "boundary": "lower"}
    if g_hi <= 0.0:
        return {"a": a_max, "boundary": "upper"}
    lo, hi = a_min, a_max
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _grad(mid) < 0.0:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-7:
            break
    return {"a": 0.5 * (lo + hi), "boundary": None}


def _kl_div(p: np.ndarray, z_clean: np.ndarray, a: float) -> float:
    az = a * z_clean
    az -= np.max(az)
    log_q = az - float(np.log(np.sum(np.exp(az))))
    p_safe = np.clip(p, 1e-15, 1.0)
    return float(np.sum(p_safe * (np.log(p_safe) - log_q)))


def summarize_part_a(
    arm_data: dict[str, list[dict[str, Any]]],
    boost_controls: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute complete Part A metrics, transitions, LOFO KL calibration, and control ranks."""
    clean_pairs = arm_data["clean"]

    def _arm_pair_metrics(pairs_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
        rows = []
        for pr in pairs_list:
            hs = pr["histories"]
            d_early = 0.5 * (hs["side0_early"]["direct"]["L_a_minus_b"] - hs["side1_early"]["direct"]["L_a_minus_b"])
            d_late = 0.5 * (hs["side0_late"]["direct"]["L_a_minus_b"] - hs["side1_late"]["direct"]["L_a_minus_b"])
            d_mean = 0.5 * (d_early + d_late)

            rem_by_map = []
            for m_idx in range(4):
                re = 0.5 * (hs["side0_early"]["remapped"]["maps"][m_idx]["L_a_minus_b"] - hs["side1_early"]["remapped"]["maps"][m_idx]["L_a_minus_b"])
                rl = 0.5 * (hs["side0_late"]["remapped"]["maps"][m_idx]["L_a_minus_b"] - hs["side1_late"]["remapped"]["maps"][m_idx]["L_a_minus_b"])
                rem_by_map.append(0.5 * (re + rl))

            no_grid_d = None
            if hs["side0_early"].get("no_grid") is not None:
                nge = 0.5 * (hs["side0_early"]["no_grid"]["L_a_minus_b"] - hs["side1_early"]["no_grid"]["L_a_minus_b"])
                ngl = 0.5 * (hs["side0_late"]["no_grid"]["L_a_minus_b"] - hs["side1_late"]["no_grid"]["L_a_minus_b"])
                no_grid_d = 0.5 * (nge + ngl)

            all4 = [hs[k] for k in ("side0_early", "side0_late", "side1_early", "side1_late")]
            top_cell = sum(1 for h in all4 if h["direct"]["decision"]["cell_order_hit"])
            top_frac = sum(h["direct"]["decision"]["fractional_hit"] for h in all4)
            n_ties = sum(1 for h in all4 if h["direct"]["decision"]["n_tied_top"] > 1)
            both_early = int(hs["side0_early"]["direct"]["decision"]["cell_order_hit"] and hs["side1_early"]["direct"]["decision"]["cell_order_hit"])
            both_late = int(hs["side0_late"]["direct"]["decision"]["cell_order_hit"] and hs["side1_late"]["direct"]["decision"]["cell_order_hit"])
            ll = sum(h["direct"]["target_log_loss"] for h in all4) / 4.0
            off_mass = sum(h["direct"]["off_pair_mass"] for h in all4) / 4.0
            greedy_hits = sum(1 for h in all4 if h["direct"]["greedy"]["hit_intended"])
            greedy_oob = sum(1 for h in all4 if h["direct"]["greedy"]["out_of_board"])
            remap_agree = sum(h["remapped"]["pairwise_cell_agreement_6"] for h in all4) / 4.0
            remap_hits = sum(sum(1 for m in h["remapped"]["maps"] if m["decision_cell"]["cell_order_hit"]) for h in all4) / 16.0

            copy_hits = None
            if pr.get("controls", {}).get("copy_check"):
                cc = pr["controls"]["copy_check"]
                copy_hits = sum(1 for s in ("side0", "side1") if cc[s]["decision"]["cell_order_hit"])

            rows.append(
                {
                    "pair_idx": pr["pair_idx"],
                    "card": pr["card"],
                    "family": pr["family"],
                    "items": pr["items"],
                    "D_early": d_early,
                    "D_late": d_late,
                    "D_mean": d_mean,
                    "D_remapped_by_map": rem_by_map,
                    "D_remapped_mean": sum(rem_by_map) / 4.0,
                    "D_no_grid": no_grid_d,
                    "direct_top_hits_4": top_cell,
                    "direct_frac_hits_4": top_frac,
                    "direct_ties_4": n_ties,
                    "both_sides_correct_2": both_early + both_late,
                    "direct_target_log_loss": ll,
                    "direct_off_pair_mass": off_mass,
                    "greedy_hits_4": greedy_hits,
                    "greedy_out_of_board_4": greedy_oob,
                    "remap_pairwise_agreement": remap_agree,
                    "remap_top_hit_rate": remap_hits,
                    "copy_check_hits_2": copy_hits,
                }
            )
        return rows

    arm_metrics = {name: _arm_pair_metrics(plist) for name, plist in arm_data.items()}
    clean_rows = arm_metrics["clean"]

    def _compare_to_clean(arm_name: str) -> dict[str, Any]:
        e_rows = arm_metrics[arm_name]
        e_pairs = arm_data[arm_name]
        deltas = []
        improved = worsened = kept_right = kept_wrong = 0
        frac_gain = 0.0
        for cp, ep, cr, er in zip(clean_pairs, e_pairs, clean_rows, e_rows):
            dd = er["D_mean"] - cr["D_mean"]
            dll = er["direct_target_log_loss"] - cr["direct_target_log_loss"]
            deltas.append(
                {
                    "pair_idx": cr["pair_idx"],
                    "card": cr["card"],
                    "family": cr["family"],
                    "items": cr["items"],
                    "D_clean": cr["D_mean"],
                    "D_edit": er["D_mean"],
                    "delta_D": dd,
                    "delta_log_loss": dll,
                    "delta_D_remapped": er["D_remapped_mean"] - cr["D_remapped_mean"],
                }
            )
            for h_key in ("side0_early", "side0_late", "side1_early", "side1_late"):
                ch = cp["histories"][h_key]["direct"]["decision"]
                eh = ep["histories"][h_key]["direct"]["decision"]
                frac_gain += eh["fractional_hit"] - ch["fractional_hit"]
                if not ch["cell_order_hit"] and eh["cell_order_hit"]:
                    improved += 1
                elif ch["cell_order_hit"] and not eh["cell_order_hit"]:
                    worsened += 1
                elif ch["cell_order_hit"] and eh["cell_order_hit"]:
                    kept_right += 1
                else:
                    kept_wrong += 1

        eq_delta_D = _equal_family_mean(deltas, "delta_D")
        eq_delta_ll = _equal_family_mean(deltas, "delta_log_loss")
        # Single-largest-pair contribution to equal-family delta_D
        fam_counts: dict[str, int] = {}
        for d in deltas:
            fam_counts[d["family"]] = fam_counts.get(d["family"], 0) + 1
        pair_contribs = [
            {
                "pair_idx": d["pair_idx"],
                "items": d["items"],
                "family": d["family"],
                "weighted_contrib": d["delta_D"] / (len(fam_counts) * fam_counts[d["family"]]),
            }
            for d in deltas
        ]
        largest_pair = max(pair_contribs, key=lambda x: abs(x["weighted_contrib"]))

        # LOFO single-multiplier KL temperature fit on full 16-item direct distributions
        lofo_kl_folds = {}
        res_rows = []
        heldout_kls = []
        for test_fam in V3_FAMILIES:
            tr_z, tr_p, tr_w = [], [], []
            for cp, ep in zip(clean_pairs, e_pairs):
                if cp["family"] == test_fam:
                    continue
                n_fam_pairs = fam_counts[cp["family"]]
                w_h = 1.0 / (4 * n_fam_pairs * 4)
                for h_key in ("side0_early", "side0_late", "side1_early", "side1_late"):
                    items_order = [OFFICIAL_CARD_BY_SLUG[cp["card"]].item_at(c) for c in ALL_COORDS]
                    zc = np.array([cp["histories"][h_key]["direct"]["raw_log_p_16"][it] for it in items_order], dtype=np.float64)
                    pe = np.array([ep["histories"][h_key]["direct"]["probs_16"][it] for it in items_order], dtype=np.float64)
                    tr_z.append(zc)
                    tr_p.append(pe)
                    tr_w.append(w_h)
            fit = _fit_kl_single_multiplier(tr_z, tr_p, tr_w)
            a_hat = fit["a"]
            lofo_kl_folds[test_fam] = fit
            for cp, ep, cr, er in zip(clean_pairs, e_pairs, clean_rows, e_rows):
                if cp["family"] != test_fam:
                    continue
                # Scaling raw_log_p_16 by a_hat scales L = z_a - z_b by a_hat, hence D_scaled = a_hat * D_clean!
                d_scaled = a_hat * cr["D_mean"]
                res_rows.append({"pair_idx": cr["pair_idx"], "family": cr["family"], "residual_D": er["D_mean"] - d_scaled})
                items_order = [OFFICIAL_CARD_BY_SLUG[cp["card"]].item_at(c) for c in ALL_COORDS]
                for h_key in ("side0_early", "side0_late", "side1_early", "side1_late"):
                    zc = np.array([cp["histories"][h_key]["direct"]["raw_log_p_16"][it] for it in items_order], dtype=np.float64)
                    pe = np.array([ep["histories"][h_key]["direct"]["probs_16"][it] for it in items_order], dtype=np.float64)
                    heldout_kls.append(_kl_div(pe, zc, a_hat))

        res_eq = _equal_family_mean(res_rows, "residual_D")
        mean_kl = sum(heldout_kls) / max(len(heldout_kls), 1)

        # Strict interpretation check (line 35)
        improved_item_selection = bool(
            eq_delta_ll["overall"] < 0.0 and improved > worsened
        )

        return {
            "arm": arm_name,
            "D_equal_family": _equal_family_mean(e_rows, "D_mean"),
            "delta_D": eq_delta_D,
            "delta_log_loss": eq_delta_ll,
            "D_remapped_equal_family": _equal_family_mean(e_rows, "D_remapped_mean"),
            "largest_pair_contribution": largest_pair,
            "transitions_48": {
                "improved": improved,
                "worsened": worsened,
                "kept_right": kept_right,
                "kept_wrong": kept_wrong,
                "net_cell_order_gain": improved - worsened,
                "net_fractional_gain": round(frac_gain, 4),
            },
            "totals_48": {
                "direct_top_hits": sum(r["direct_top_hits_4"] for r in e_rows),
                "direct_frac_hits": round(sum(r["direct_frac_hits_4"] for r in e_rows), 3),
                "direct_ties": sum(r["direct_ties_4"] for r in e_rows),
                "both_sides_correct_24": sum(r["both_sides_correct_2"] for r in e_rows),
                "mean_target_log_loss": _equal_family_mean(e_rows, "direct_target_log_loss")["overall"],
                "mean_off_pair_mass": _equal_family_mean(e_rows, "direct_off_pair_mass")["overall"],
                "greedy_hits": sum(r["greedy_hits_4"] for r in e_rows),
                "greedy_out_of_board": sum(r["greedy_out_of_board_4"] for r in e_rows),
                "mean_remap_agreement": _equal_family_mean(e_rows, "remap_pairwise_agreement")["overall"],
                "mean_remap_top_hit_rate": _equal_family_mean(e_rows, "remap_top_hit_rate")["overall"],
                "copy_check_hits_24": sum(r["copy_check_hits_2"] for r in e_rows if r["copy_check_hits_2"] is not None),
            },
            "lofo_kl_temperature": {
                "folds": lofo_kl_folds,
                "residual_D": res_eq,
                "mean_heldout_kl_nats": mean_kl,
            },
            "improved_item_selection_gate": improved_item_selection,
            "per_pair_deltas": deltas,
        }

    comparisons = {name: _compare_to_clean(name) for name in arm_data if name != "clean"}
    clean_summary = {
        "D_equal_family": _equal_family_mean(clean_rows, "D_mean"),
        "D_remapped_equal_family": _equal_family_mean(clean_rows, "D_remapped_mean"),
        "D_no_grid_equal_family": _equal_family_mean(clean_rows, "D_no_grid"),
        "totals_48": {
            "direct_top_hits": sum(r["direct_top_hits_4"] for r in clean_rows),
            "direct_frac_hits": round(sum(r["direct_frac_hits_4"] for r in clean_rows), 3),
            "direct_ties": sum(r["direct_ties_4"] for r in clean_rows),
            "both_sides_correct_24": sum(r["both_sides_correct_2"] for r in clean_rows),
            "mean_target_log_loss": _equal_family_mean(clean_rows, "direct_target_log_loss")["overall"],
            "mean_off_pair_mass": _equal_family_mean(clean_rows, "direct_off_pair_mass")["overall"],
            "greedy_hits": sum(r["greedy_hits_4"] for r in clean_rows),
            "greedy_out_of_board": sum(r["greedy_out_of_board_4"] for r in clean_rows),
            "mean_remap_agreement": _equal_family_mean(clean_rows, "remap_pairwise_agreement")["overall"],
            "mean_remap_top_hit_rate": _equal_family_mean(clean_rows, "remap_top_hit_rate")["overall"],
            "copy_check_hits_24": sum(r["copy_check_hits_2"] for r in clean_rows if r["copy_check_hits_2"] is not None),
        },
        "per_pair": clean_rows,
    }

    # 19 matched boost controls directional rank (with ties against target!)
    clean_D = clean_summary["D_equal_family"]["overall"]
    boost_ctrl_summary = None
    if boost_controls and "top_xor_2x" in comparisons:
        target_dd = comparisons["top_xor_2x"]["delta_D"]["overall"]
        ctrl_dds = [c["D_equal_family"] - clean_D for c in boost_controls]
        # Ties count against target: rank = 1 + count(ctrl >= target - 1e-12)
        rank_ties_against = 1 + sum(1 for v in ctrl_dds if v >= target_dd - 1e-12)
        n_strictly_beaten = sum(1 for v in ctrl_dds if target_dd > v + 1e-12)
        boost_ctrl_summary = {
            "n_controls": len(boost_controls),
            "target_delta_D": target_dd,
            "control_delta_Ds": ctrl_dds,
            "control_mean": sum(ctrl_dds) / len(ctrl_dds),
            "control_min": min(ctrl_dds),
            "control_max": max(ctrl_dds),
            "directional_rank_ties_against": rank_ties_against,
            "n_strictly_beaten": n_strictly_beaten,
            "beats_all_19_strict": (n_strictly_beaten == len(boost_controls)),
        }

    return {
        "clean": clean_summary,
        "comparisons": comparisons,
        "matched_boost_controls_19": boost_ctrl_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--nice-level", type=int, default=15)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--deadline-epoch", type=float, default=0.0, help="Unix timestamp after which optional arms stop.")
    args = parser.parse_args()

    guards = apply_runtime_guards(args.nice_level, args.cpu_threads)
    manifest = json.loads((args.run_dir / "manifest.json").read_text("utf-8"))
    m_hash = manifest["manifest_hash"]
    snap_hash = manifest["qwen_snapshot"]["snapshot_hash"]
    q_pre = manifest["tokenizer_preflight"]["qwen3_4b"]
    head_cfg = load_archived_head_config()
    check_disk_and_trace_cap(args.run_dir)

    from chameleon_active_design.model_runtime import load_local_model

    t_start = time.time()
    print(f"[Part A] Loading Qwen3-4B ({args.qwen_dir.name}) on {args.device}/{args.dtype} ...", flush=True)
    lm = load_local_model(
        args.qwen_dir, short_name="qwen3_4b", device=args.device, dtype=args.dtype,
        local_files_only=True, num_threads=args.cpu_threads,
    )
    load_sec = time.time() - t_start
    print(f"[Part A] Loaded in {load_sec:.1f}s | mem={peak_memory_mb()}", flush=True)

    editor = V3WoHeadEditor(lm)
    scorer = PartAScorer(lm, turn_end_id=q_pre["turn_end_token_id"], ap_token_ids=q_pre["ap_token_ids"])
    sentinel = ThreePromptSentinel(lm)

    # Verify clean -> identity edit (1.0x) -> restored clean <= 0.001 on all 3 fixed prompts!
    editor.apply(head_cfg["top_xor_heads"], 1.0)
    id_check_during = sentinel.verify("identity_1p0_during", tol=SENTINEL_TOL)
    id_restore = editor.restore()
    id_check_after = sentinel.verify("identity_1p0_restored", tol=SENTINEL_TOL)
    print(
        f"[Part A] 3-prompt identity sentinel OK: during_max={id_check_during['max_diff']:.6f}, "
        f"after_max={id_check_after['max_diff']:.6f}",
        flush=True,
    )

    rec_root = args.run_dir / "records" / "part_a"
    sentinel_log: list[dict[str, Any]] = [id_check_during, id_check_after]

    def _run_arm(
        arm_name: str,
        heads: Sequence[tuple[int, int]] | None,
        gain: float,
        include_controls: bool,
        pair_indices: Sequence[int] = tuple(range(len(PAIRS))),
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        missing_idxs: list[int] = []
        for idx in pair_indices:
            p_path = rec_root / arm_name / f"pair_{idx:02d}.json"
            rk = record_key(m_hash, snap_hash, arm_name, "full_pair", idx)
            cached = load_verified_record(p_path, rk)
            if cached is not None:
                results.append(cached["payload"])
            else:
                missing_idxs.append(idx)

        if not missing_idxs:
            print(f"  [Part A {arm_name}] Resumed all {len(pair_indices)} verified pair records.", flush=True)
            return results

        t_arm = time.time()
        if heads is not None:
            editor.apply(heads, gain)
        try:
            for idx in missing_idxs:
                check_disk_and_trace_cap(args.run_dir)
                t_p = time.time()
                payload = _evaluate_arm_on_pair(scorer, idx, include_controls=include_controls)
                p_path = rec_root / arm_name / f"pair_{idx:02d}.json"
                rk = record_key(m_hash, snap_hash, arm_name, "full_pair", idx)
                write_atomic_json(
                    p_path,
                    {
                        "record_key": rk,
                        "status": "ok",
                        "arm": arm_name,
                        "pair_idx": idx,
                        "elapsed_sec": round(time.time() - t_p, 2),
                        "payload": payload,
                    },
                )
                print(
                    f"    [{arm_name}] pair {idx:02d}/{len(PAIRS)-1:02d} ({PAIRS[idx].card} {PAIRS[idx].items[0]}/{PAIRS[idx].items[1]}) "
                    f"done in {time.time() - t_p:.1f}s",
                    flush=True,
                )
        finally:
            if heads is not None:
                rest = editor.restore()
                s_chk = sentinel.verify(f"{arm_name}_restored", tol=SENTINEL_TOL)
                sentinel_log.append({**s_chk, "restore_checksum_err": rest["max_checksum_err"]})

        # Reload in strict pair order
        ordered = []
        for idx in pair_indices:
            p_path = rec_root / arm_name / f"pair_{idx:02d}.json"
            ordered.append(json.loads(p_path.read_text("utf-8"))["payload"])
        print(f"  [Part A {arm_name} COMPLETE] {len(missing_idxs)} new pairs in {time.time() - t_arm:.1f}s", flush=True)
        return ordered

    # 1. Pilot timing block on Pair 0 across the 3 main gains (including restores & sentinels!)
    t_pilot = time.time()
    _run_arm("clean", None, 1.0, include_controls=True, pair_indices=(0,))
    _run_arm("top_xor_2x", head_cfg["top_xor_heads"], 2.0, include_controls=True, pair_indices=(0,))
    _run_arm("top_xor_0x", head_cfg["top_xor_heads"], 0.0, include_controls=True, pair_indices=(0,))
    pilot_sec = time.time() - t_pilot
    # Estimate remaining: 11 remaining pairs x 3 main + 3 secondary (~equivalent to 2.5 full arms) + 19 controls (~1.0 full arm)
    est_part_a_sec = pilot_sec * 12.0 * (6.5 / 3.0)
    proj = {
        "pilot_pair0_3arms_sec": round(pilot_sec, 2),
        "projected_part_a_hours_raw": round(est_part_a_sec / 3600.0, 2),
        "projected_part_a_hours_1p5x_margin": round((1.5 * est_part_a_sec) / 3600.0, 2),
    }
    write_atomic_json(args.run_dir / "part_a_timing_projection.json", proj)
    print(f"[Part A Pilot Timing] {proj}", flush=True)

    # 2. Complete the 3 main arms on all 12 pairs (Priority #1)
    arm_data: dict[str, list[dict[str, Any]]] = {}
    arm_data["clean"] = _run_arm("clean", None, 1.0, include_controls=True)
    arm_data["top_xor_2x"] = _run_arm("top_xor_2x", head_cfg["top_xor_heads"], 2.0, include_controls=True)
    arm_data["top_xor_0x"] = _run_arm("top_xor_0x", head_cfg["top_xor_heads"], 0.0, include_controls=True)

    # 3. 19 saved matched boost controls from screen.json (identical 2.0x gain, all 48 histories, 2 strings!)
    boost_ctrl_records: list[dict[str, Any]] = []
    t_bc = time.time()
    for c_idx, ctrl in enumerate(head_cfg["boost_controls_19"]):
        c_heads = [tuple(x) for x in ctrl["heads"]]
        c_seed = int(ctrl["seed"])
        c_path = rec_root / "boost_controls_19" / f"ctrl_{c_idx:02d}_seed{c_seed}.json"
        rk = record_key(m_hash, snap_hash, f"boost_ctrl_{c_seed}", "direct_2str_48", c_idx, seed=c_seed)
        cached = load_verified_record(c_path, rk)
        if cached is not None:
            boost_ctrl_records.append(cached["payload"])
            continue
        norm_info = editor.layer_matched_boost_multipliers(head_cfg["top_xor_heads"], c_heads, target_gain=2.0)
        editor.apply(c_heads, 2.0)  # identical 2.0x gain per next-experiment.md §A line 37
        try:
            res_c = _evaluate_2string_direct_all48(scorer)
        finally:
            rest = editor.restore()
            s_chk = sentinel.verify(f"boost_ctrl_{c_idx:02d}", tol=SENTINEL_TOL)
            sentinel_log.append({**s_chk, "restore_checksum_err": rest["max_checksum_err"]})
        payload_c = {
            "ctrl_idx": c_idx,
            "seed": c_seed,
            "heads": [list(x) for x in c_heads],
            "gain_applied": 2.0,
            "layer_norm_ratios": norm_info["layer_norm_ratios"],
            **res_c,
        }
        write_atomic_json(c_path, {"record_key": rk, "status": "ok", "payload": payload_c})
        boost_ctrl_records.append(payload_c)
        if (c_idx + 1) % 5 == 0 or c_idx + 1 == 19:
            print(
                f"  [Part A Boost Controls] {c_idx + 1}/19 done | latest D={res_c['D_equal_family']:+.4f} ({time.time() - t_bc:.1f}s)",
                flush=True,
            )

    # 4. Secondary comparators (disjoint XOR-specific vs Naming-specific + Part D unknown matched random knockout)
    secondary_specs = [
        ("xor_specific_0x", head_cfg["xor_specific_heads"], 0.0, True),
        ("naming_specific_0x", head_cfg["naming_specific_heads"], 0.0, True),
        ("random_knockout_0x", head_cfg["random_knockout_unknown"]["heads"], 0.0, False),
    ]
    for s_name, s_heads, s_gain, inc_ctrl in secondary_specs:
        if args.deadline_epoch > 0 and time.time() > args.deadline_epoch:
            print(f"[Part A] Budget deadline reached before optional secondary arm {s_name}; stopping cleanly.", flush=True)
            break
        arm_data[s_name] = _run_arm(s_name, s_heads, s_gain, include_controls=inc_ctrl)

    # 5. Full CPU statistical analysis & save
    analysis = summarize_part_a(arm_data, boost_ctrl_records)
    part_a_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_hash": m_hash,
        "qwen_snapshot_hash": snap_hash,
        "elapsed_sec": round(time.time() - t_start, 2),
        "load_sec": round(load_sec, 2),
        "guards": guards,
        "peak_memory": peak_memory_mb(),
        "disk_after": check_disk_and_trace_cap(args.run_dir),
        "timing_projection": proj,
        "sentinel_checks": {
            "n_checks": len(sentinel_log),
            "max_diff_across_all": max(x["max_diff"] for x in sentinel_log),
            "all_passed": all(x["passed"] for x in sentinel_log),
            "identity_during": id_check_during,
            "identity_after": id_check_after,
        },
        "arms_completed": list(arm_data.keys()),
        "analysis": analysis,
    }
    write_atomic_json(args.run_dir / "part_a_summary.json", part_a_payload)

    c_d = analysis["clean"]["D_equal_family"]["overall"]
    b_cmp = analysis["comparisons"]["top_xor_2x"]
    z_cmp = analysis["comparisons"]["top_xor_0x"]
    bc_s = analysis["matched_boost_controls_19"]
    print(
        f"\n[Part A COMPLETE] elapsed={part_a_payload['elapsed_sec']}s | "
        f"Clean D={c_d:+.4f} | 2x delta_D={b_cmp['delta_D']['overall']:+.4f} "
        f"(rank={bc_s['directional_rank_ties_against']}/20, trans={b_cmp['transitions_48']}, "
        f"delta_ll={b_cmp['delta_log_loss']['overall']:+.4f}, improved_gate={b_cmp['improved_item_selection_gate']}) | "
        f"0x delta_D={z_cmp['delta_D']['overall']:+.4f}",
        flush=True,
    )

    del scorer, editor, sentinel, lm
    gc.collect()
    import torch

    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


if __name__ == "__main__":
    main()
