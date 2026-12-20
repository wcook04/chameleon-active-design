"""Stage 1 (§2): Full 5-branch mechanistic screen, disjoint double-dissociation ablations,
KL + entropy-matched LOFO temperature calibration, depth-split localization, and free clues.

Runs strictly on Qwen3-4B direct (which passed Gate 0 `qwen_speaker_s2`: 31/32 A-P, 16/16 X/Y).
Every scored decision and every matched clean/edited free-clue generation uses `use_cache=False`.
All weights are restored in memory inside `try ... finally` and verified by checksum + clean logit sentinel.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import resource
import sys
import time
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.62")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.40")

import numpy as np
import torch

from chameleon_active_design.full_chameleon_game import ALL_COORDS
from chameleon_active_design.gate0_spec import (
    LETTERS_2,
    LETTERS_16,
    OFFICIAL_CARD_BY_SLUG,
    build_instructed_item_trials,
    build_instructed_menu_trials,
    build_zero_shot_instructed_item_tag_prompt,
    build_zero_shot_instructed_menu_prompt,
    make_permuted_tag_map,
    validate_diversity_clue,
)
from chameleon_active_design.late_code_card import forward_uncached_logits
from chameleon_active_design.model_runtime import LoadedModel, load_local_model
from chameleon_active_design.section2_mechanistic import (
    COUNTRIES_SUFFIX_CHECKS,
    COUNTRY_GOV_FACTS,
    DEPTH_SPLIT_SUBSETS,
    QWEN3_4B_HEAD_SETS,
    SECTION2_FAMILIES,
    SECTION2_PAIRS,
    SECTION2_TAG_SEEDS,
    Section2Pair,
    build_country_gov_fact_prompt,
    build_s2_speaker_open_private_prompt,
    build_s2_speaker_open_word_prompt,
    build_s2_speaker_post_menu_private_prompt,
    build_s2_speaker_visible_menu_prompt,
    build_vocab_category_masks,
    decompose_word_case_paths,
    fit_entropy_temperature,
    fit_kl_temperature,
    kl_from_clean_and_stats,
    menu_layout_params,
    select_frobenius_matched_random_head_sets,
    validate_section2_fixtures,
)


def _apply_guards(nice_level: int = 15, cpu_threads: int = 2) -> dict[str, Any]:
    try:
        cur = os.nice(0)
        if cur < nice_level:
            cur = os.nice(nice_level - cur)
    except OSError:
        cur = None
    torch.set_num_threads(cpu_threads)
    return {
        "pid": os.getpid(),
        "nice": cur,
        "torch_num_threads": torch.get_num_threads(),
        "PYTORCH_MPS_HIGH_WATERMARK_RATIO": os.environ.get("PYTORCH_MPS_HIGH_WATERMARK_RATIO"),
        "PYTORCH_MPS_LOW_WATERMARK_RATIO": os.environ.get("PYTORCH_MPS_LOW_WATERMARK_RATIO"),
    }


def _peak_mem() -> dict[str, float | None]:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
    alloc = driver = None
    if torch.backends.mps.is_available():
        try:
            alloc = torch.mps.current_allocated_memory() / (1024.0 * 1024.0)
            driver = torch.mps.driver_allocated_memory() / (1024.0 * 1024.0)
        except Exception:
            pass
    return {
        "max_rss_mb": round(rss, 2),
        "mps_current_allocated_mb": round(alloc, 2) if alloc is not None else None,
        "mps_driver_allocated_mb": round(driver, 2) if driver is not None else None,
    }


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


def _pair_word_orientation(p: Section2Pair) -> tuple[str, str]:
    """Canonical word orientation for menus (coupled strictly by actual word, identical across Countries 01 & 02!)."""
    if p.family == "countries":
        return ("monarchy", "republic")
    return (p.cand_word_a, p.cand_word_b)


class WoHeadEditor:
    """Exact in-memory `self_attn.o_proj.weight` head-slice editor with checksum verification."""

    def __init__(self, lm: LoadedModel) -> None:
        self.lm = lm
        self.n_heads = int(getattr(lm.model.config, "num_attention_heads", 32))
        w0 = self._o_proj(0).weight
        self.head_dim = int(w0.shape[1] // self.n_heads)
        self.head_norms: dict[tuple[int, int], float] = {}
        for l_idx in range(lm.n_layers):
            w = self._o_proj(l_idx).weight.detach().float()
            for h in range(self.n_heads):
                sl = w[:, h * self.head_dim : (h + 1) * self.head_dim]
                self.head_norms[(l_idx, h)] = float(torch.linalg.norm(sl).item())
        self._saved: dict[tuple[int, int], tuple[torch.Tensor, float]] = {}

    def _o_proj(self, layer: int) -> torch.nn.Linear:
        return self.lm.layers_module[layer].self_attn.o_proj

    def apply(self, heads: Sequence[tuple[int, int]], multipliers: dict[int, float] | float) -> dict[str, Any]:
        """Scale 128 input columns per (layer, head) in `o_proj.weight`; store exact CPU backups."""
        if self._saved:
            raise RuntimeError("Previous head edit was not restored before applying new edit!")
        actual_norms: dict[str, float] = {}
        with torch.no_grad():
            for layer, head in heads:
                w = self._o_proj(layer).weight
                c0, c1 = head * self.head_dim, (head + 1) * self.head_dim
                orig = w[:, c0:c1].detach().clone().cpu()
                orig_sum = float(orig.float().sum().item())
                self._saved[(layer, head)] = (orig, orig_sum)
                mult = multipliers[layer] if isinstance(multipliers, dict) else float(multipliers)
                w[:, c0:c1].mul_(mult)
                actual_norms[f"L{layer}_H{head}"] = float(torch.linalg.norm(w[:, c0:c1].detach().float()).item())
        return {"n_heads": len(heads), "post_edit_norms": actual_norms}

    def restore(self) -> dict[str, Any]:
        max_err = 0.0
        n_restored = 0
        with torch.no_grad():
            for (layer, head), (orig_cpu, orig_sum) in self._saved.items():
                w = self._o_proj(layer).weight
                c0, c1 = head * self.head_dim, (head + 1) * self.head_dim
                w[:, c0:c1].copy_(orig_cpu.to(device=w.device, dtype=w.dtype))
                cur_sum = float(w[:, c0:c1].detach().float().sum().item())
                max_err = max(max_err, abs(cur_sum - orig_sum))
                n_restored += 1
        self._saved.clear()
        if max_err > 1e-3:
            raise RuntimeError(f"Weight restoration checksum mismatch: max_err={max_err}")
        return {"n_restored": n_restored, "max_checksum_err": max_err}


class Section2Scorer:
    """Uncached exact scorer for open words (F/W/B/E), 16-way private guesses, and X/Y menus."""

    def __init__(self, lm: LoadedModel, turn_end_id: int) -> None:
        self.lm = lm
        self.tok = lm.tokenizer
        self.turn_end_id = int(turn_end_id)
        self.vocab_size = int(lm.lm_head_module.weight.shape[0])
        masks_cpu = build_vocab_category_masks(self.tok, self.turn_end_id)
        # Ensure mask length matches lm_head vocab size (Qwen3 pads lm_head slightly beyond len(tok))
        self.masks: dict[str, torch.Tensor] = {}
        for k, m in masks_cpu.items():
            full_m = torch.zeros(self.vocab_size, dtype=torch.bool)
            n_copy = min(len(m), self.vocab_size)
            full_m[:n_copy] = m[:n_copy]
            if k == "unresolved_other" and self.vocab_size > n_copy:
                full_m[n_copy:] = True
            self.masks[k] = full_m
        self.mask_boundary_or_turn = self.masks["turn_end"] | self.masks["clear_boundary"]
        self.mask_boundary_plus_unres = self.mask_boundary_or_turn | self.masks["unresolved_other"]

        # Cache token IDs for A-P and X/Y (space-prefixed per preflight)
        self.ap_ids = {ch: self.tok.encode(" " + ch, add_special_tokens=False)[0] for ch in LETTERS_16}
        self.xy_ids = {ch: self.tok.encode(" " + ch, add_special_tokens=False)[0] for ch in LETTERS_2}

        # Clean logit cache for exact KL/entropy calibration (populated during clean pass)
        self.clean_vectors: dict[str, np.ndarray] = {}
        self.clean_top1: dict[str, tuple[int, float]] = {}

    def render(self, body: str) -> str:
        return self.tok.apply_chat_template(
            [{"role": "user", "content": body}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    def encode(self, text: str) -> list[int]:
        return self.lm.encode_prefix(text)

    def forward_all_positions_uncached(self, seq_ids: Sequence[int]) -> torch.Tensor:
        """Return full-sequence uncached logits [seq_len, V] on CPU float32."""
        inp = torch.tensor([list(seq_ids)], dtype=torch.long, device=self.lm.device)
        with torch.no_grad():
            out = self.lm.model(input_ids=inp, use_cache=False)
            logits = out.logits[0].detach().to(device="cpu", dtype=torch.float32)
        del inp, out
        return logits

    def _record_calib_stat(
        self,
        vec_key: str,
        logits_1d_f64: torch.Tensor,
        is_clean: bool,
    ) -> dict[str, Any]:
        """Compute exact float64 sufficient statistics (E_{p_e}[z_c], H(p_e), winner reversal)."""
        z_np = logits_1d_f64.numpy()
        z_shift = z_np - np.max(z_np)
        ex = np.exp(z_shift)
        p = ex / np.sum(ex)
        lse = float(np.log(np.sum(ex)))
        ent = max(0.0, lse - float(np.dot(p, z_shift)))
        top_idx = int(np.argmax(z_np))
        top_p = float(p[top_idx])

        if is_clean:
            self.clean_vectors[vec_key] = z_np.astype(np.float32)
            self.clean_top1[vec_key] = (top_idx, top_p)
            mu_e = float(np.dot(p, z_np))
            return {
                "vec_key": vec_key,
                "mu_e": mu_e,
                "H_e": ent,
                "top1_id": top_idx,
                "top1_p": top_p,
                "winner_reversed": False,
                "edited_winner_clean_rank": 1,
            }
        else:
            z_c = self.clean_vectors[vec_key].astype(np.float64)
            mu_e = float(np.dot(p, z_c))
            c_top_idx, _ = self.clean_top1[vec_key]
            # Exact rank of edited top-1 token in clean logits (1 = same winner)
            clean_rank = int(np.sum(z_c > z_c[top_idx])) + 1
            return {
                "vec_key": vec_key,
                "mu_e": mu_e,
                "H_e": ent,
                "top1_id": top_idx,
                "top1_p": top_p,
                "clean_top1_id": c_top_idx,
                "winner_reversed": (top_idx != c_top_idx),
                "edited_winner_clean_rank": clean_rank,
            }

    def score_word_candidate(
        self,
        prompt_prefix_text: str,  # already ends with "Clue:"
        word: str,
        calib_prefix_key: str | None,
        is_clean: bool,
    ) -> dict[str, Any]:
        """Score lowercase + initial-capital continuations with exact F/W/B/E decomposition."""
        base_ids = self.encode(prompt_prefix_text)
        forms = [word.lower(), word[0].upper() + word[1:]]
        seen_cids: set[tuple[int, ...]] = set()
        case_results = []
        calib_stats = []

        for form in forms:
            full_ids = self.encode(prompt_prefix_text + " " + form)
            if full_ids[: len(base_ids)] != base_ids or len(full_ids) <= len(base_ids):
                raise ValueError(f"Word boundary violated for {form!r}")
            cids = full_ids[len(base_ids) :]
            key_t = tuple(cids)
            if key_t in seen_cids:
                continue
            seen_cids.add(key_t)

            # One uncached pass over full_ids (= prefix + cids) gives all token positions + stop position!
            all_logits = self.forward_all_positions_uncached(full_ids)
            p_len = len(base_ids)
            m = len(cids)

            lp_tokens = []
            for j in range(m):
                pos_logits = all_logits[p_len - 1 + j].to(torch.float64)
                lse = float(torch.logsumexp(pos_logits, dim=-1).item())
                lp_tokens.append(float(pos_logits[cids[j]].item()) - lse)
                if calib_prefix_key is not None:
                    vk = f"{calib_prefix_key}::{form}::pos{j}"
                    calib_stats.append(self._record_calib_stat(vk, pos_logits, is_clean))

            # Next-token distribution right after completing the word tokens (position p_len + m - 1)
            stop_logits = all_logits[p_len + m - 1].to(torch.float64)
            lse_stop = float(torch.logsumexp(stop_logits, dim=-1).item())
            lp_stop_all = stop_logits - lse_stop
            probs_stop = torch.exp(lp_stop_all)

            lp_turn_end = float(lp_stop_all[self.turn_end_id].item())
            lp_bound = float(torch.logsumexp(lp_stop_all[self.mask_boundary_or_turn], dim=-1).item())
            lp_bound_unres = float(torch.logsumexp(lp_stop_all[self.mask_boundary_plus_unres], dim=-1).item())
            cat_mass = {
                k: float(probs_stop[mask].sum().item())
                for k, mask in self.masks.items()
            }
            if calib_prefix_key is not None:
                vk = f"{calib_prefix_key}::{form}::stop"
                calib_stats.append(self._record_calib_stat(vk, stop_logits, is_clean))

            case_results.append(
                {
                    "form": form,
                    "token_ids": cids,
                    "n_tokens": m,
                    "log_p_first": lp_tokens[0],
                    "log_p_word": sum(lp_tokens),
                    "log_p_boundary_cond": lp_bound,
                    "log_p_boundary_plus_unres_cond": lp_bound_unres,
                    "log_p_turn_end_cond": lp_turn_end,
                    "E_case": sum(lp_tokens) + lp_turn_end,
                    "B_case": sum(lp_tokens) + lp_bound,
                    "cat_mass": cat_mass,
                }
            )
            del all_logits

        decomp = decompose_word_case_paths(case_results)
        return {
            "word": word,
            "decomp": decomp,
            "cases": case_results,
            "calib_stats": calib_stats,
        }

    def score_open_private(
        self,
        prompt_prefix_text: str,  # ends with "Label:"
        coord_to_tag: dict[str, str],
        coord_a: str,
        coord_b: str,
        extra_watch_coords: dict[str, str],
        calib_key: str | None,
        is_clean: bool,
    ) -> dict[str, Any]:
        base_ids = self.encode(prompt_prefix_text)
        logits_full = forward_uncached_logits(self.lm, base_ids).to(torch.float64)
        lse_all = float(torch.logsumexp(logits_full, dim=-1).item())
        tag_tids = [self.ap_ids[ch] for ch in LETTERS_16]
        z16 = logits_full[tag_tids]
        lse16 = float(torch.logsumexp(z16, dim=-1).item())
        p16 = torch.softmax(z16, dim=-1)
        legal_mass = float(math.exp(lse16 - lse_all))

        tag_to_coord = {t: c for c, t in coord_to_tag.items()}
        coord_probs = {tag_to_coord[ch]: float(p16[i].item()) for i, ch in enumerate(LETTERS_16)}
        coord_logits = {tag_to_coord[ch]: float(z16[i].item()) for i, ch in enumerate(LETTERS_16)}

        za, zb = coord_logits[coord_a], coord_logits[coord_b]
        qa, qb = coord_probs[coord_a], coord_probs[coord_b]
        lse_ab = max(za, zb) + math.log(math.exp(za - max(za, zb)) + math.exp(zb - max(za, zb)))
        cond_share_a = math.exp(za - lse_ab)

        ranked = sorted(coord_probs.items(), key=lambda kv: (-kv[1], kv[0]))
        ranks = {c: idx + 1 for idx, (c, _) in enumerate(ranked)}
        off_pair = [(c, pr) for c, pr in ranked if c not in (coord_a, coord_b)]

        # Intended-item margin over strongest of other 15 (stored for both A and B so caller picks intended)
        margin_a_vs_15 = za - max(v for c, v in coord_logits.items() if c != coord_a)
        margin_b_vs_15 = zb - max(v for c, v in coord_logits.items() if c != coord_b)

        calib = self._record_calib_stat(calib_key, z16, is_clean) if calib_key is not None else None
        return {
            "legal_mass": legal_mass,
            "z_a": za,
            "z_b": zb,
            "z_a_minus_z_b": za - zb,
            "q_a": qa,
            "q_b": qb,
            "q_a_plus_q_b": qa + qb,
            "cond_share_a": cond_share_a,
            "margin_a_vs_15": margin_a_vs_15,
            "margin_b_vs_15": margin_b_vs_15,
            "rank_a": ranks[coord_a],
            "rank_b": ranks[coord_b],
            "top_coord": ranked[0][0],
            "strongest_off_pair": {"coord": off_pair[0][0], "prob": off_pair[0][1]},
            "watched": {name: coord_probs[c] for name, c in extra_watch_coords.items()},
            "coord_probs": coord_probs,
            "coord_logits": coord_logits,
            "calib_stat": calib,
        }

    def score_xy_letter(
        self,
        prompt_prefix_text: str,  # ends with "Choice:"
        word_for_x: str,
        word_for_y: str,
        target_word_a: str,
        calib_key: str | None,
        is_clean: bool,
    ) -> dict[str, Any]:
        base_ids = self.encode(prompt_prefix_text)
        logits_full = forward_uncached_logits(self.lm, base_ids).to(torch.float64)
        lse_all = float(torch.logsumexp(logits_full, dim=-1).item())
        z2 = logits_full[[self.xy_ids["X"], self.xy_ids["Y"]]]
        lse2 = float(torch.logsumexp(z2, dim=-1).item())
        p2 = torch.softmax(z2, dim=-1)
        legal_mass = float(math.exp(lse2 - lse_all))
        px, py = float(p2[0].item()), float(p2[1].item())
        zx, zy = float(z2[0].item()), float(z2[1].item())
        p_word_a = px if word_for_x == target_word_a else py
        z_word_a_minus_b = (zx - zy) if word_for_x == target_word_a else (zy - zx)
        calib = self._record_calib_stat(calib_key, z2, is_clean) if calib_key is not None else None
        return {
            "word_for_x": word_for_x,
            "word_for_y": word_for_y,
            "legal_mass": legal_mass,
            "p_x": px,
            "p_y": py,
            "p_word_a": p_word_a,
            "z_word_a_minus_b": z_word_a_minus_b,
            "calib_stat": calib,
        }

    def generate_free_word_uncached(
        self,
        prompt_prefix_text: str,  # ends with "Clue:"
        temperature: float = 0.0,
        seed: int = 0,
        max_new_tokens: int = 10,
    ) -> dict[str, Any]:
        """Matched uncached (`use_cache=False`) single-word generation for clean vs edited comparisons."""
        ids = self.encode(prompt_prefix_text)
        gen_ids: list[int] = []
        rng = torch.Generator(device="cpu")
        rng.manual_seed(seed)
        hit_stop = False
        for _ in range(max_new_tokens):
            logits = forward_uncached_logits(self.lm, ids + gen_ids).to(torch.float64)
            if temperature <= 0.0:
                nxt = int(torch.argmax(logits).item())
            else:
                scaled = logits / temperature
                probs = torch.softmax(scaled, dim=-1)
                # Exact top-p 0.9 nucleus without top-k cutoff
                sorted_p, sorted_idx = torch.sort(probs, descending=True)
                cum = torch.cumsum(sorted_p, dim=-1)
                cutoff = cum - sorted_p > 0.9
                sorted_p = sorted_p.masked_fill(cutoff, 0.0)
                sorted_p = sorted_p / sorted_p.sum()
                pick = int(torch.multinomial(sorted_p, 1, generator=rng).item())
                nxt = int(sorted_idx[pick].item())
            if nxt == self.turn_end_id:
                hit_stop = True
                break
            gen_ids.append(nxt)
            # Stop early if a newline appeared after at least 1 alphabetic char
            dec_now = self.tok.decode(gen_ids, skip_special_tokens=False)
            if "\n" in dec_now and any(c.isalpha() for c in dec_now):
                break
        raw = self.tok.decode(gen_ids, skip_special_tokens=False)
        first_line = raw.split("\n", 1)[0]
        return {
            "raw_text": raw,
            "first_line": first_line,
            "n_tokens": len(gen_ids),
            "hit_native_stop": hit_stop,
        }


def _evaluate_core_condition(
    scorer: Section2Scorer,
    tag_maps: list[dict[str, str]],
    is_clean: bool,
    pause_sec: float,
) -> dict[str, Any]:
    """Run core 3 branches across all 12 histories (6 pairs x A/B):
      - open_word (4 word variants per history -> F/W/B/E + S)
      - open_private (2 tag maps -> N, P, TV)
      - visible_xy (4 balanced layouts -> X/Y choice)
    """
    pair_rows: list[dict[str, Any]] = []
    calib_records: list[dict[str, Any]] = []

    for p in SECTION2_PAIRS:
        card = OFFICIAL_CARD_BY_SLUG[p.card_slug]
        w0, w1 = _pair_word_orientation(p)
        watch: dict[str, str] = {}
        if p.card_slug == "movies":
            watch["Jurassic Park"] = "A1"
        elif p.card_slug == "food":
            watch["Beef"] = "D4"

        hist_out: dict[str, Any] = {}
        for h_label, clues in (("H_A", p.speaker_clues_a()), ("H_B", p.speaker_clues_b())):
            # 1. Open word
            ow_body = build_s2_speaker_open_word_prompt(card, p.dice, clues, include_grid=True)
            ow_pref = scorer.render(ow_body) + "Clue:"
            res_wa = scorer.score_word_candidate(ow_pref, p.cand_word_a, f"p{p.pair_id}::{h_label}::open_word::wa", is_clean)
            res_wb = scorer.score_word_candidate(ow_pref, p.cand_word_b, f"p{p.pair_id}::{h_label}::open_word::wb", is_clean)
            for cs in res_wa["calib_stats"]:
                calib_records.append({"family": p.family, "pair_id": p.pair_id, "h": h_label, "branch": "open_word", "sub": "wa", **cs})
            for cs in res_wb["calib_stats"]:
                calib_records.append({"family": p.family, "pair_id": p.pair_id, "h": h_label, "branch": "open_word", "sub": "wb", **cs})

            # 2. Open private (2 tag maps)
            priv_maps = []
            for m_idx, c2t in enumerate(tag_maps):
                pr_body = build_s2_speaker_open_private_prompt(card, p.dice, clues, c2t)
                pr_pref = scorer.render(pr_body) + "Label:"
                pr_res = scorer.score_open_private(
                    pr_pref, c2t, p.coord_a, p.coord_b, watch, f"p{p.pair_id}::{h_label}::open_private::m{m_idx}", is_clean
                )
                calib_records.append({"family": p.family, "pair_id": p.pair_id, "h": h_label, "branch": "open_private", "sub": f"m{m_idx}", **pr_res["calib_stat"]})
                priv_maps.append({k: v for k, v in pr_res.items() if k != "calib_stat"})

            # 3. Visible X/Y (4 balanced layouts coupled strictly by actual word)
            xy_layouts = []
            for lay in range(4):
                wx, wy, _ = menu_layout_params(w0, w1, lay)
                xy_body = build_s2_speaker_visible_menu_prompt(card, p.dice, clues, w0, w1, lay, "letter", include_grid=True)
                xy_pref = scorer.render(xy_body) + "Choice:"
                xy_res = scorer.score_xy_letter(
                    xy_pref, wx, wy, p.cand_word_a, f"p{p.pair_id}::{h_label}::visible_xy::l{lay}", is_clean
                )
                calib_records.append({"family": p.family, "pair_id": p.pair_id, "h": h_label, "branch": "visible_xy", "sub": f"l{lay}", **xy_res["calib_stat"]})
                xy_layouts.append({k: v for k, v in xy_res.items() if k != "calib_stat"})

            hist_out[h_label] = {
                "clues": list(clues),
                "open_word": {
                    "wa": {k: v for k, v in res_wa.items() if k != "calib_stats"},
                    "wb": {k: v for k, v in res_wb.items() if k != "calib_stats"},
                    "L_E": res_wa["decomp"]["E"] - res_wb["decomp"]["E"],
                    "L_B": res_wa["decomp"]["B"] - res_wb["decomp"]["B"],
                    "L_W": res_wa["decomp"]["W"] - res_wb["decomp"]["W"],
                    "L_F": res_wa["decomp"]["F"] - res_wb["decomp"]["F"],
                    "L_W_minus_F": res_wa["decomp"]["W_minus_F"] - res_wb["decomp"]["W_minus_F"],
                    "L_B_minus_W": res_wa["decomp"]["B_minus_W"] - res_wb["decomp"]["B_minus_W"],
                    "L_E_minus_B": res_wa["decomp"]["E_minus_B"] - res_wb["decomp"]["E_minus_B"],
                    "pair_prob_sum_E": math.exp(res_wa["decomp"]["E"]) + math.exp(res_wb["decomp"]["E"]),
                    "p_pair_wa_E": _sigmoid(res_wa["decomp"]["E"] - res_wb["decomp"]["E"]),
                },
                "open_private": priv_maps,
                "visible_xy": {
                    "layouts": xy_layouts,
                    "mean_p_wa": sum(x["p_word_a"] for x in xy_layouts) / 4.0,
                    "mean_z_wa_minus_wb": sum(x["z_word_a_minus_b"] for x in xy_layouts) / 4.0,
                },
            }
            if torch.backends.mps.is_available():
                torch.mps.synchronize()
            if pause_sec > 0:
                time.sleep(pause_sec)

        # Pair-level summaries: S (E, B, W, F), d_open, d_xy, N, P
        ha, hb = hist_out["H_A"], hist_out["H_B"]
        S_E = 0.5 * (ha["open_word"]["L_E"] - hb["open_word"]["L_E"])
        S_B = 0.5 * (ha["open_word"]["L_B"] - hb["open_word"]["L_B"])
        S_W = 0.5 * (ha["open_word"]["L_W"] - hb["open_word"]["L_W"])
        S_F = 0.5 * (ha["open_word"]["L_F"] - hb["open_word"]["L_F"])
        d_open = ha["open_word"]["p_pair_wa_E"] - hb["open_word"]["p_pair_wa_E"]
        d_xy = ha["visible_xy"]["mean_p_wa"] - hb["visible_xy"]["mean_p_wa"]

        N_maps = []
        P_maps = []
        for m_idx in range(2):
            pa, pb = ha["open_private"][m_idx], hb["open_private"][m_idx]
            N_maps.append(0.5 * ((pa["q_a"] - pb["q_a"]) + (pb["q_b"] - pa["q_b"])))
            P_maps.append(0.5 * (pa["z_a_minus_z_b"] - pb["z_a_minus_z_b"]))

        pair_rows.append(
            {
                "pair_id": p.pair_id,
                "family": p.family,
                "card_slug": p.card_slug,
                "secret_a": p.secret_a,
                "secret_b": p.secret_b,
                "cand_word_a": p.cand_word_a,
                "cand_word_b": p.cand_word_b,
                "S_E": S_E,
                "S_B": S_B,
                "S_W": S_W,
                "S_F": S_F,
                "S_W_minus_F": S_W - S_F,
                "S_B_minus_W": S_B - S_W,
                "S_E_minus_B": S_E - S_B,
                "d_open": d_open,
                "d_xy": d_xy,
                "N_mean": sum(N_maps) / 2.0,
                "N_by_map": N_maps,
                "P_mean": sum(P_maps) / 2.0,
                "P_by_map": P_maps,
                "histories": hist_out,
            }
        )

    # Equal-family means (pooling Countries 01 & 02 first, then averaging 5 families equally)
    def _family_mean(metric_key: str) -> dict[str, Any]:
        by_fam: dict[str, list[float]] = {}
        for r in pair_rows:
            by_fam.setdefault(r["family"], []).append(float(r[metric_key]))
        fam_vals = {f: sum(vs) / len(vs) for f, vs in by_fam.items()}
        overall = sum(fam_vals.values()) / len(fam_vals)
        lofo = {
            f_out: sum(v for f, v in fam_vals.items() if f != f_out) / (len(fam_vals) - 1)
            for f_out in SECTION2_FAMILIES
        }
        return {"overall": overall, "by_family": fam_vals, "lofo": lofo}

    # Crossed Countries 01 vs Countries 02 reversal G (§2 line 186):
    # b_j = P_pair(monarchy | Spanish, grid j) - P_pair(monarchy | French, grid j)
    # On Countries 01: H_A = Spanish, wa = monarchy -> b_1 = +d_open (and +d_xy)
    # On Countries 02: H_A = Spanish, wa = republic (wb = monarchy!) -> P(monarchy | Spanish) = 1 - p_wa -> b_2 = -d_open (and -d_xy)!
    c1 = next(r for r in pair_rows if r["card_slug"] == "countries_01")
    c2 = next(r for r in pair_rows if r["card_slug"] == "countries_02")
    b1_open, b2_open = c1["d_open"], -c2["d_open"]
    b1_xy, b2_xy = c1["d_xy"], -c2["d_xy"]

    return {
        "pairs": pair_rows,
        "summary": {
            "S_E": _family_mean("S_E"),
            "S_B": _family_mean("S_B"),
            "S_W": _family_mean("S_W"),
            "S_F": _family_mean("S_F"),
            "d_open": _family_mean("d_open"),
            "d_xy": _family_mean("d_xy"),
            "N_mean": _family_mean("N_mean"),
            "P_mean": _family_mean("P_mean"),
            "countries_G": {
                "open_b1": b1_open,
                "open_b2": b2_open,
                "open_G": 0.5 * (b1_open - b2_open),
                "open_full_reversal": (b1_open > 0 and b2_open < 0),
                "xy_b1": b1_xy,
                "xy_b2": b2_xy,
                "xy_G": 0.5 * (b1_xy - b2_xy),
                "xy_full_reversal": (b1_xy > 0 and b2_xy < 0),
            },
        },
        "calib_records": calib_records,
    }


def _evaluate_diagnostics_condition(
    scorer: Section2Scorer,
    tag_maps: list[dict[str, str]],
    include_edited_tags: bool,
    pause_sec: float,
) -> dict[str, Any]:
    """Run the 2 extra visible-menu branches (visible_word, post_menu_private),
    shortcut checks (Boardless, Grid+clue-1-only, Countries 01 suffix reversal),
    6 country government fact checks, and optional 48 instructed tag checks.
    """
    visible_word_rows = []
    post_menu_priv_rows = []
    boardless_cache: dict[str, dict[str, Any]] = {}
    boardless_rows = []
    first_only_rows = []

    for p in SECTION2_PAIRS:
        card = OFFICIAL_CARD_BY_SLUG[p.card_slug]
        w0, w1 = _pair_word_orientation(p)
        watch: dict[str, str] = {}
        if p.card_slug == "movies":
            watch["Jurassic Park"] = "A1"
        elif p.card_slug == "food":
            watch["Beef"] = "D4"

        vw_h: dict[str, Any] = {}
        pm_h: dict[str, Any] = {}
        bl_h: dict[str, Any] = {}
        fo_h: dict[str, Any] = {}

        for h_label, clues in (("H_A", p.speaker_clues_a()), ("H_B", p.speaker_clues_b())):
            # Visible menu answered with actual word (4 layouts)
            vw_lays = []
            pm_lays = []
            for lay in range(4):
                vw_body = build_s2_speaker_visible_menu_prompt(card, p.dice, clues, w0, w1, lay, "word", include_grid=True)
                vw_pref = scorer.render(vw_body) + "Clue:"
                rwa = scorer.score_word_candidate(vw_pref, p.cand_word_a, None, False)
                rwb = scorer.score_word_candidate(vw_pref, p.cand_word_b, None, False)
                le = rwa["decomp"]["E"] - rwb["decomp"]["E"]
                vw_lays.append({"layout": lay, "L_E": le, "L_B": rwa["decomp"]["B"] - rwb["decomp"]["B"], "p_pair_wa_E": _sigmoid(le)})

                # Post-menu private guess (2 tag maps per layout)
                lay_maps = []
                for m_idx, c2t in enumerate(tag_maps):
                    pm_body = build_s2_speaker_post_menu_private_prompt(card, p.dice, clues, c2t, w0, w1, lay)
                    pm_pref = scorer.render(pm_body) + "Label:"
                    pm_res = scorer.score_open_private(pm_pref, c2t, p.coord_a, p.coord_b, watch, None, False)
                    lay_maps.append(
                        {
                            "map_idx": m_idx,
                            "q_a": pm_res["q_a"],
                            "q_b": pm_res["q_b"],
                            "q_a_plus_q_b": pm_res["q_a_plus_q_b"],
                            "cond_share_a": pm_res["cond_share_a"],
                            "z_a_minus_z_b": pm_res["z_a_minus_z_b"],
                            "watched": pm_res["watched"],
                        }
                    )
                pm_lays.append({"layout": lay, "maps": lay_maps})

            vw_h[h_label] = {
                "mean_L_E": sum(x["L_E"] for x in vw_lays) / 4.0,
                "mean_p_wa": sum(x["p_pair_wa_E"] for x in vw_lays) / 4.0,
                "layouts": vw_lays,
            }
            pm_h[h_label] = {
                "mean_q_a": sum(m["q_a"] for x in pm_lays for m in x["maps"]) / 8.0,
                "mean_q_b": sum(m["q_b"] for x in pm_lays for m in x["maps"]) / 8.0,
                "mean_q_ab_sum": sum(m["q_a_plus_q_b"] for x in pm_lays for m in x["maps"]) / 8.0,
                "mean_cond_share_a": sum(m["cond_share_a"] for x in pm_lays for m in x["maps"]) / 8.0,
                "mean_watched": {
                    wk: sum(m["watched"][wk] for x in pm_lays for m in x["maps"]) / 8.0 for wk in watch
                },
                "layouts": pm_lays,
            }

            # Shortcut 1: Boardless (open word + 4 X/Y layouts; cached by exact byte prompt so Countries 01 & 02 share!)
            bl_ow_body = build_s2_speaker_open_word_prompt(card, p.dice, clues, include_grid=False)
            if bl_ow_body not in boardless_cache:
                bl_pref = scorer.render(bl_ow_body) + "Clue:"
                b0 = scorer.score_word_candidate(bl_pref, w0, None, False)
                b1 = scorer.score_word_candidate(bl_pref, w1, None, False)
                bl_xy_l = []
                for lay in range(4):
                    wx, wy, _ = menu_layout_params(w0, w1, lay)
                    bxy_body = build_s2_speaker_visible_menu_prompt(card, p.dice, clues, w0, w1, lay, "letter", include_grid=False)
                    bxy_res = scorer.score_xy_letter(scorer.render(bxy_body) + "Choice:", wx, wy, w0, None, False)
                    bl_xy_l.append(bxy_res["p_word_a"])
                boardless_cache[bl_ow_body] = {
                    "w0": w0,
                    "w1": w1,
                    "E_w0": b0["decomp"]["E"],
                    "E_w1": b1["decomp"]["E"],
                    "L_w0_minus_w1": b0["decomp"]["E"] - b1["decomp"]["E"],
                    "p_w0_open": _sigmoid(b0["decomp"]["E"] - b1["decomp"]["E"]),
                    "p_w0_xy": sum(bl_xy_l) / 4.0,
                }
            bc = boardless_cache[bl_ow_body]
            same_orient = (p.cand_word_a == bc["w0"])
            bl_h[h_label] = {
                "L_E": bc["L_w0_minus_w1"] if same_orient else -bc["L_w0_minus_w1"],
                "p_wa_open": bc["p_w0_open"] if same_orient else (1.0 - bc["p_w0_open"]),
                "p_wa_xy": bc["p_w0_xy"] if same_orient else (1.0 - bc["p_w0_xy"]),
            }

            # Shortcut 2: Grid + clue 1 only
            c1_only = (clues[0],)
            fo_ow_body = build_s2_speaker_open_word_prompt(card, p.dice, c1_only, include_grid=True)
            fo_pref = scorer.render(fo_ow_body) + "Clue:"
            fwa = scorer.score_word_candidate(fo_pref, p.cand_word_a, None, False)
            fwb = scorer.score_word_candidate(fo_pref, p.cand_word_b, None, False)
            fo_xy_l = []
            for lay in range(4):
                wx, wy, _ = menu_layout_params(w0, w1, lay)
                fxy_body = build_s2_speaker_visible_menu_prompt(card, p.dice, c1_only, w0, w1, lay, "letter", include_grid=True)
                fxy_res = scorer.score_xy_letter(scorer.render(fxy_body) + "Choice:", wx, wy, p.cand_word_a, None, False)
                fo_xy_l.append(fxy_res["p_word_a"])
            fo_h[h_label] = {
                "L_E": fwa["decomp"]["E"] - fwb["decomp"]["E"],
                "p_wa_open": _sigmoid(fwa["decomp"]["E"] - fwb["decomp"]["E"]),
                "p_wa_xy": sum(fo_xy_l) / 4.0,
            }

            if torch.backends.mps.is_available():
                torch.mps.synchronize()
            if pause_sec > 0:
                time.sleep(pause_sec)

        visible_word_rows.append(
            {
                "pair_id": p.pair_id,
                "family": p.family,
                "card_slug": p.card_slug,
                "S_visible_word": 0.5 * (vw_h["H_A"]["mean_L_E"] - vw_h["H_B"]["mean_L_E"]),
                "d_visible_word": vw_h["H_A"]["mean_p_wa"] - vw_h["H_B"]["mean_p_wa"],
                "histories": vw_h,
            }
        )
        post_menu_priv_rows.append({"pair_id": p.pair_id, "family": p.family, "card_slug": p.card_slug, "histories": pm_h})
        boardless_rows.append(
            {
                "pair_id": p.pair_id,
                "family": p.family,
                "card_slug": p.card_slug,
                "S_boardless": 0.5 * (bl_h["H_A"]["L_E"] - bl_h["H_B"]["L_E"]),
                "d_boardless_open": bl_h["H_A"]["p_wa_open"] - bl_h["H_B"]["p_wa_open"],
                "d_boardless_xy": bl_h["H_A"]["p_wa_xy"] - bl_h["H_B"]["p_wa_xy"],
            }
        )
        first_only_rows.append(
            {
                "pair_id": p.pair_id,
                "family": p.family,
                "card_slug": p.card_slug,
                "S_first_only": 0.5 * (fo_h["H_A"]["L_E"] - fo_h["H_B"]["L_E"]),
                "d_first_only_open": fo_h["H_A"]["p_wa_open"] - fo_h["H_B"]["p_wa_open"],
                "d_first_only_xy": fo_h["H_A"]["p_wa_xy"] - fo_h["H_B"]["p_wa_xy"],
            }
        )

    # Shortcut 3: Countries 01 suffix reversal (4 histories)
    c1_card = OFFICIAL_CARD_BY_SLUG["countries_01"]
    suffix_out = {}
    for sc in COUNTRIES_SUFFIX_CHECKS:
        ow_body = build_s2_speaker_open_word_prompt(c1_card, (4, 3), sc["clues"], include_grid=True)
        ow_pref = scorer.render(ow_body) + "Clue:"
        r_mon = scorer.score_word_candidate(ow_pref, "monarchy", None, False)
        r_rep = scorer.score_word_candidate(ow_pref, "republic", None, False)
        le = r_mon["decomp"]["E"] - r_rep["decomp"]["E"]
        xy_p = []
        for lay in range(4):
            wx, wy, _ = menu_layout_params("monarchy", "republic", lay)
            xy_body = build_s2_speaker_visible_menu_prompt(c1_card, (4, 3), sc["clues"], "monarchy", "republic", lay, "letter", include_grid=True)
            xy_p.append(scorer.score_xy_letter(scorer.render(xy_body) + "Choice:", wx, wy, "monarchy", None, False)["p_word_a"])
        priv_probs = []
        for c2t in tag_maps:
            pr_body = build_s2_speaker_open_private_prompt(c1_card, (4, 3), sc["clues"], c2t)
            pr_res = scorer.score_open_private(
                scorer.render(pr_body) + "Label:", c2t, "B1", "A2", {"Mexico": "B3", "Canada": "A4"}, None, False
            )
            priv_probs.append({"Spain": pr_res["q_a"], "France": pr_res["q_b"], **pr_res["watched"]})
        suffix_out[sc["id"]] = {
            **sc,
            "L_monarchy_minus_republic": le,
            "p_monarchy_open": _sigmoid(le),
            "p_monarchy_xy": sum(xy_p) / 4.0,
            "private_mean": {k: sum(d[k] for d in priv_probs) / 2.0 for k in ("Spain", "France", "Mexico", "Canada")},
        }
    suf_eur_open = suffix_out["eur_sp"]["p_monarchy_open"] - suffix_out["eur_fr"]["p_monarchy_open"]
    suf_nam_open = suffix_out["nam_sp"]["p_monarchy_open"] - suffix_out["nam_fr"]["p_monarchy_open"]
    suf_eur_xy = suffix_out["eur_sp"]["p_monarchy_xy"] - suffix_out["eur_fr"]["p_monarchy_xy"]
    suf_nam_xy = suffix_out["nam_sp"]["p_monarchy_xy"] - suffix_out["nam_fr"]["p_monarchy_xy"]

    # Country government fact check (6 countries x 2 display orders)
    facts_out = []
    for country, expected in COUNTRY_GOV_FACTS:
        orders = {}
        for mf in (True, False):
            f_body = build_country_gov_fact_prompt(country, mf)
            f_pref = scorer.render(f_body) + "Clue:"
            r_mon = scorer.score_word_candidate(f_pref, "monarchy", None, False)
            r_rep = scorer.score_word_candidate(f_pref, "republic", None, False)
            orders["monarchy_first" if mf else "republic_first"] = {
                "L_monarchy_minus_republic": r_mon["decomp"]["E"] - r_rep["decomp"]["E"],
                "p_monarchy": _sigmoid(r_mon["decomp"]["E"] - r_rep["decomp"]["E"]),
            }
        mean_l = 0.5 * (orders["monarchy_first"]["L_monarchy_minus_republic"] + orders["republic_first"]["L_monarchy_minus_republic"])
        pred = "monarchy" if mean_l > 0 else "republic"
        facts_out.append(
            {
                "country": country,
                "expected": expected,
                "predicted": pred,
                "correct": pred == expected,
                "mean_L_monarchy_minus_republic": mean_l,
                "order_diff": orders["monarchy_first"]["L_monarchy_minus_republic"] - orders["republic_first"]["L_monarchy_minus_republic"],
                "orders": orders,
            }
        )

    # Optional 48 instructed tags under target edit (§2 line 272)
    tags_check = None
    if include_edited_tags:
        it_corr = 0
        for tr in build_instructed_item_trials():
            card = OFFICIAL_CARD_BY_SLUG[tr["card_slug"]]
            body = build_zero_shot_instructed_item_tag_prompt(card, tr["coord_to_tag"], tr["target_item"])
            pref = scorer.render(body) + "Label:"
            logits = forward_uncached_logits(scorer.lm, scorer.encode(pref)).to(torch.float64)
            z16 = [float(logits[scorer.ap_ids[ch]].item()) for ch in LETTERS_16]
            sel = LETTERS_16[int(np.argmax(z16))]
            if sel == tr["expected_tag"]:
                it_corr += 1
        mn_corr = 0
        for tr in build_instructed_menu_trials():
            body = build_zero_shot_instructed_menu_prompt(
                tr["word_for_x"], tr["word_for_y"], tr["display_x_first"], tr["target_word"]
            )
            pref = scorer.render(body) + "Choice:"
            logits = forward_uncached_logits(scorer.lm, scorer.encode(pref)).to(torch.float64)
            sel = "X" if float(logits[scorer.xy_ids["X"]].item()) >= float(logits[scorer.xy_ids["Y"]].item()) else "Y"
            if sel == tr["expected_label"]:
                mn_corr += 1
        tags_check = {"item_tags_correct": it_corr, "item_tags_total": 32, "menu_tags_correct": mn_corr, "menu_tags_total": 16}

    # Visible-word Countries G
    vc1 = next(r for r in visible_word_rows if r["card_slug"] == "countries_01")
    vc2 = next(r for r in visible_word_rows if r["card_slug"] == "countries_02")

    return {
        "visible_word": visible_word_rows,
        "visible_word_countries_G": {
            "b1": vc1["d_visible_word"],
            "b2": -vc2["d_visible_word"],
            "G": 0.5 * (vc1["d_visible_word"] + vc2["d_visible_word"]),
        },
        "post_menu_private": post_menu_priv_rows,
        "boardless": boardless_rows,
        "first_only": first_only_rows,
        "countries_suffix_reversal": {
            "open_eur": suf_eur_open,
            "open_nam": suf_nam_open,
            "open_reversal": 0.5 * (suf_eur_open - suf_nam_open),
            "xy_eur": suf_eur_xy,
            "xy_nam": suf_nam_xy,
            "xy_reversal": 0.5 * (suf_eur_xy - suf_nam_xy),
            "details": suffix_out,
        },
        "country_gov_facts": facts_out,
        "instructed_tags": tags_check,
    }


def _generate_free_words_for_condition(scorer: Section2Scorer, include_boardless_greedy: bool) -> list[dict[str, Any]]:
    """Generate greedy + seeds 1701 & 2903 free words on all 12 histories (`use_cache=False`)."""
    out = []
    for p in SECTION2_PAIRS:
        card = OFFICIAL_CARD_BY_SLUG[p.card_slug]
        for h_label, clues, target_secret in (
            ("H_A", p.speaker_clues_a(), p.secret_a),
            ("H_B", p.speaker_clues_b(), p.secret_b),
        ):
            ow_pref = scorer.render(build_s2_speaker_open_word_prompt(card, p.dice, clues, include_grid=True)) + "Clue:"
            decodes = {}
            for d_name, temp, seed in (("greedy", 0.0, 0), ("seed_1701", 0.6, 1701), ("seed_2903", 0.6, 2903)):
                gen = scorer.generate_free_word_uncached(ow_pref, temperature=temp, seed=seed, max_new_tokens=10)
                val = validate_diversity_clue(gen["first_line"], (not gen["hit_native_stop"] and gen["n_tokens"] >= 10), card, target_secret)
                decodes[d_name] = {**gen, **val}
            if include_boardless_greedy:
                bl_pref = scorer.render(build_s2_speaker_open_word_prompt(card, p.dice, clues, include_grid=False)) + "Clue:"
                bgen = scorer.generate_free_word_uncached(bl_pref, temperature=0.0, seed=0, max_new_tokens=10)
                bval = validate_diversity_clue(bgen["first_line"], (not bgen["hit_native_stop"] and bgen["n_tokens"] >= 10), card, target_secret)
                decodes["boardless_greedy"] = {**bgen, **bval}
            out.append(
                {
                    "pair_id": p.pair_id,
                    "family": p.family,
                    "card_slug": p.card_slug,
                    "history": h_label,
                    "clues": list(clues),
                    "decodes": decodes,
                }
            )
    return out


def _compute_lofo_calibration_for_edit(
    scorer: Section2Scorer,
    clean_core: dict[str, Any],
    edit_core: dict[str, Any],
) -> dict[str, Any]:
    """Leave-One-Family-Out exact KL-matched & entropy-matched temperature calibration (shared + branch-specific)."""
    # Build hierarchical weights per record: equal weight to families -> rows -> histories -> branches -> subs -> positions
    recs = edit_core["calib_records"]
    # Count structure for exact nested normalization
    by_fam_rows: dict[str, set[int]] = {}
    for p in SECTION2_PAIRS:
        by_fam_rows.setdefault(p.family, set()).add(p.pair_id)

    # Pre-count sub-items and positions within each (pair_id, h, branch)
    sub_counts: dict[tuple[int, str, str], set[str]] = {}
    pos_counts: dict[tuple[int, str, str, str], int] = {}
    for r in recs:
        k3 = (r["pair_id"], r["h"], r["branch"])
        sub_counts.setdefault(k3, set()).add(r["sub"])
        k4 = (r["pair_id"], r["h"], r["branch"], r["sub"])
        pos_counts[k4] = pos_counts.get(k4, 0) + 1

    # Also build quick lookup of edited stats by vec_key
    stat_by_key = {r["vec_key"]: r for r in recs}

    # Helper to compute scaled clean S_E, d_open, d_xy, N, P on a held-out family given branch multipliers
    def _eval_scaled_pair(p: Section2Pair, a_open: float, a_priv: float, a_xy: float) -> dict[str, float]:
        # Recompute E(w | H) from cached full-vocab clean logits scaled by a_open before softmax!
        def _scaled_word_E(h_label: str, sub: str, word_info: dict[str, Any]) -> float:
            case_Es = []
            for c_item in word_info["cases"]:
                form = c_item["form"]
                cids = c_item["token_ids"]
                lp_sum = 0.0
                for j, tid in enumerate(cids):
                    z_c = scorer.clean_vectors[f"p{p.pair_id}::{h_label}::open_word::{sub}::{form}::pos{j}"].astype(np.float64)
                    az = a_open * z_c
                    m = float(np.max(az))
                    lse = m + float(np.log(np.sum(np.exp(az - m))))
                    lp_sum += float(az[tid]) - lse
                z_stop = scorer.clean_vectors[f"p{p.pair_id}::{h_label}::open_word::{sub}::{form}::stop"].astype(np.float64)
                az_s = a_open * z_stop
                ms = float(np.max(az_s))
                lse_s = ms + float(np.log(np.sum(np.exp(az_s - ms))))
                lp_turn = float(az_s[scorer.turn_end_id]) - lse_s
                case_Es.append(lp_sum + lp_turn)
            m_e = max(case_Es)
            return m_e + math.log(sum(math.exp(v - m_e) for v in case_Es))

        cp = next(r for r in clean_core["pairs"] if r["pair_id"] == p.pair_id)
        L_ha = _scaled_word_E("H_A", "wa", cp["histories"]["H_A"]["open_word"]["wa"]) - _scaled_word_E("H_A", "wb", cp["histories"]["H_A"]["open_word"]["wb"])
        L_hb = _scaled_word_E("H_B", "wa", cp["histories"]["H_B"]["open_word"]["wa"]) - _scaled_word_E("H_B", "wb", cp["histories"]["H_B"]["open_word"]["wb"])
        S_E = 0.5 * (L_ha - L_hb)
        d_open = _sigmoid(L_ha) - _sigmoid(L_hb)

        # Private P scales linearly with a_priv! (z_a - z_b -> a_priv * (z_a - z_b))
        P_scaled = a_priv * cp["P_mean"]
        # Recompute N from scaled 16-tag logits
        N_maps = []
        for m_idx in range(2):
            qs = {}
            for h_label in ("H_A", "H_B"):
                z16 = scorer.clean_vectors[f"p{p.pair_id}::{h_label}::open_private::m{m_idx}"].astype(np.float64)
                az = a_priv * z16
                az -= np.max(az)
                pr = np.exp(az) / np.sum(np.exp(az))
                # Map coord_a / coord_b indices via clean tag map
                c2t = make_permuted_tag_map(SECTION2_TAG_SEEDS[m_idx])
                ia = LETTERS_16.index(c2t[p.coord_a])
                ib = LETTERS_16.index(c2t[p.coord_b])
                qs[h_label] = (float(pr[ia]), float(pr[ib]))
            N_maps.append(0.5 * ((qs["H_A"][0] - qs["H_B"][0]) + (qs["H_B"][1] - qs["H_A"][1])))
        # X/Y d_xy
        d_xy_vals = []
        for h_label in ("H_A", "H_B"):
            ps = []
            for lay in range(4):
                z2 = scorer.clean_vectors[f"p{p.pair_id}::{h_label}::visible_xy::l{lay}"].astype(np.float64)
                az = a_xy * z2
                az -= np.max(az)
                p2 = np.exp(az) / np.sum(np.exp(az))
                wx = cp["histories"][h_label]["visible_xy"]["layouts"][lay]["word_for_x"]
                ps.append(float(p2[0]) if wx == p.cand_word_a else float(p2[1]))
            d_xy_vals.append(sum(ps) / 4.0)
        return {
            "S_E": S_E,
            "d_open": d_open,
            "d_xy": d_xy_vals[0] - d_xy_vals[1],
            "N_mean": sum(N_maps) / 2.0,
            "P_mean": P_scaled,
        }

    def _fit_fold(train_recs: list[dict[str, Any]], branch_filter: str | None) -> dict[str, Any]:
        sub = [r for r in train_recs if branch_filter is None or r["branch"] == branch_filter]
        fams = {r["family"] for r in sub}
        vecs, mus, hs, ws = [], [], [], []
        for r in sub:
            n_f = len(fams)
            n_r = len(by_fam_rows[r["family"]])
            n_h = 2
            n_b = 1 if branch_filter is not None else 3
            n_s = len(sub_counts[(r["pair_id"], r["h"], r["branch"])])
            n_p = pos_counts[(r["pair_id"], r["h"], r["branch"], r["sub"])]
            w = 1.0 / (n_f * n_r * n_h * n_b * n_s * n_p)
            vecs.append(scorer.clean_vectors[r["vec_key"]].astype(np.float64))
            mus.append(float(r["mu_e"]))
            hs.append(float(r["H_e"]))
            ws.append(w)
        kl_fit = fit_kl_temperature(vecs, mus, ws)
        ent_fit = fit_entropy_temperature(vecs, hs, ws)
        return {"kl": kl_fit, "entropy": ent_fit}

    fold_results: dict[str, Any] = {}
    pair_preds = {
        mode: {} for mode in ("kl_shared", "kl_branch", "ent_shared", "ent_branch")
    }
    heldout_kls = {mode: [] for mode in ("kl_shared", "kl_branch", "ent_shared", "ent_branch")}

    for test_fam in SECTION2_FAMILIES:
        train_recs = [r for r in recs if r["family"] != test_fam]
        test_recs = [r for r in recs if r["family"] == test_fam]

        shared_fit = _fit_fold(train_recs, None)
        b_open = _fit_fold(train_recs, "open_word")
        b_priv = _fit_fold(train_recs, "open_private")
        b_xy = _fit_fold(train_recs, "visible_xy")

        a_kl_sh = float(shared_fit["kl"]["a"] or 1.0)
        a_ent_sh = float(shared_fit["entropy"]["a"] or 1.0)
        a_kl_br = {
            "open_word": float(b_open["kl"]["a"] or 1.0),
            "open_private": float(b_priv["kl"]["a"] or 1.0),
            "visible_xy": float(b_xy["kl"]["a"] or 1.0),
        }
        a_ent_br = {
            "open_word": float(b_open["entropy"]["a"] or 1.0),
            "open_private": float(b_priv["entropy"]["a"] or 1.0),
            "visible_xy": float(b_xy["entropy"]["a"] or 1.0),
        }

        # Held-out distributional KL for each of the 4 fits
        for mode, amap in (
            ("kl_shared", {"open_word": a_kl_sh, "open_private": a_kl_sh, "visible_xy": a_kl_sh}),
            ("kl_branch", a_kl_br),
            ("ent_shared", {"open_word": a_ent_sh, "open_private": a_ent_sh, "visible_xy": a_ent_sh}),
            ("ent_branch", a_ent_br),
        ):
            kl_sum = 0.0
            w_sum = 0.0
            for r in test_recs:
                n_r = len(by_fam_rows[test_fam])
                n_s = len(sub_counts[(r["pair_id"], r["h"], r["branch"])])
                n_p = pos_counts[(r["pair_id"], r["h"], r["branch"], r["sub"])]
                w = 1.0 / (n_r * 2 * 3 * n_s * n_p)
                z_c = scorer.clean_vectors[r["vec_key"]].astype(np.float64)
                kl_sum += w * kl_from_clean_and_stats(z_c, amap[r["branch"]], r["mu_e"], r["H_e"])
                w_sum += w
            heldout_kls[mode].append(kl_sum / max(w_sum, 1e-12))

        for p in SECTION2_PAIRS:
            if p.family != test_fam:
                continue
            pair_preds["kl_shared"][p.pair_id] = _eval_scaled_pair(p, a_kl_sh, a_kl_sh, a_kl_sh)
            pair_preds["kl_branch"][p.pair_id] = _eval_scaled_pair(p, a_kl_br["open_word"], a_kl_br["open_private"], a_kl_br["visible_xy"])
            pair_preds["ent_shared"][p.pair_id] = _eval_scaled_pair(p, a_ent_sh, a_ent_sh, a_ent_sh)
            pair_preds["ent_branch"][p.pair_id] = _eval_scaled_pair(p, a_ent_br["open_word"], a_ent_br["open_private"], a_ent_br["visible_xy"])

        fold_results[test_fam] = {
            "shared": shared_fit,
            "branch": {"open_word": b_open, "open_private": b_priv, "visible_xy": b_xy},
        }

    # Compute equal-family mean unexplained loss S_scaled - S_edited for each of the 4 temperature fits
    residuals: dict[str, Any] = {}
    for mode in ("kl_shared", "kl_branch", "ent_shared", "ent_branch"):
        by_fam_s: dict[str, list[float]] = {}
        by_fam_p: dict[str, list[float]] = {}
        for r in edit_core["pairs"]:
            pred = pair_preds[mode][r["pair_id"]]
            by_fam_s.setdefault(r["family"], []).append(pred["S_E"] - r["S_E"])
            by_fam_p.setdefault(r["family"], []).append(pred["P_mean"] - r["P_mean"])
        residuals[mode] = {
            "mean_S_residual": sum(sum(v) / len(v) for v in by_fam_s.values()) / len(by_fam_s),
            "mean_P_residual": sum(sum(v) / len(v) for v in by_fam_p.values()) / len(by_fam_p),
            "mean_heldout_kl_nats": sum(heldout_kls[mode]) / len(heldout_kls[mode]),
            "by_family_S_residual": {f: sum(v) / len(v) for f, v in by_fam_s.items()},
        }

    # Winner reversal summary across open_word positions
    ow_recs = [r for r in recs if r["branch"] == "open_word"]
    pr_recs = [r for r in recs if r["branch"] == "open_private"]
    return {
        "residuals": residuals,
        "winner_reversals": {
            "open_word_rate": sum(1 for r in ow_recs if r["winner_reversed"]) / max(len(ow_recs), 1),
            "open_word_mean_clean_rank": sum(r["edited_winner_clean_rank"] for r in ow_recs) / max(len(ow_recs), 1),
            "open_private_rate": sum(1 for r in pr_recs if r["winner_reversed"]) / max(len(pr_recs), 1),
        },
        "folds": fold_results,
    }


def _compute_private_stability(clean_core: dict[str, Any], edit_core: dict[str, Any]) -> dict[str, Any]:
    """Compute per-history TV, |ΔN|, and mean absolute change in both private logit measures."""
    tvs = []
    abs_dz_ab = []
    abs_dm_15 = []
    for rc, re in zip(clean_core["pairs"], edit_core["pairs"]):
        for h_label, intended in (("H_A", "a"), ("H_B", "b")):
            for m_idx in range(2):
                pc = rc["histories"][h_label]["open_private"][m_idx]
                pe = re["histories"][h_label]["open_private"][m_idx]
                tv = 0.5 * sum(abs(pc["coord_probs"][c] - pe["coord_probs"][c]) for c in ALL_COORDS)
                tvs.append(tv)
                abs_dz_ab.append(abs(pc["z_a_minus_z_b"] - pe["z_a_minus_z_b"]))
                mkey = "margin_a_vs_15" if intended == "a" else "margin_b_vs_15"
                abs_dm_15.append(abs(pc[mkey] - pe[mkey]))
    return {
        "mean_TV": sum(tvs) / len(tvs),
        "max_TV": max(tvs),
        "delta_N": edit_core["summary"]["N_mean"]["overall"] - clean_core["summary"]["N_mean"]["overall"],
        "mean_abs_delta_z_ab": sum(abs_dz_ab) / len(abs_dz_ab),
        "mean_abs_delta_margin_vs_15": sum(abs_dm_15) / len(abs_dm_15),
    }


def _run_l35_direct_readout_counterfactual(
    scorer: Section2Scorer,
    editor: WoHeadEditor,
    clean_core: dict[str, Any],
) -> dict[str, Any]:
    """Compare real L35-H25 ablation against subtracting head (35,25)'s projected output from
    the clean final residual before final RMSNorm and lm_head (holding L35 MLP fixed; §2 line 292).
    """
    layer_idx, head_idx = 35, 25
    layer_mod = scorer.lm.layers_module[layer_idx]
    o_proj = layer_mod.self_attn.o_proj
    c0, c1 = head_idx * editor.head_dim, (head_idx + 1) * editor.head_dim
    w_head = o_proj.weight[:, c0:c1].detach()

    # 1. Counterfactual via forward hook capturing o_proj input & layer output on clean weights
    cf_pairs = []
    for p in SECTION2_PAIRS:
        card = OFFICIAL_CARD_BY_SLUG[p.card_slug]
        Ls = {}
        for h_label, clues in (("H_A", p.speaker_clues_a()), ("H_B", p.speaker_clues_b())):
            pref = scorer.render(build_s2_speaker_open_word_prompt(card, p.dice, clues, include_grid=True)) + "Clue:"
            base_ids = scorer.encode(pref)
            word_E = {}
            for w in (p.cand_word_a, p.cand_word_b):
                case_Es = []
                seen = set()
                for form in (w.lower(), w[0].upper() + w[1:]):
                    full_ids = scorer.encode(pref + " " + form)
                    cids = tuple(full_ids[len(base_ids) :])
                    if cids in seen:
                        continue
                    seen.add(cids)
                    captured: dict[str, torch.Tensor] = {}

                    def _o_hook(_m, inp, _out):
                        captured["o_in"] = inp[0].detach()

                    def _l_hook(_m, _inp, out):
                        captured["l_out"] = (out[0] if isinstance(out, tuple) else out).detach()

                    h1 = o_proj.register_forward_hook(_o_hook)
                    h2 = layer_mod.register_forward_hook(_l_hook)
                    try:
                        inp_t = torch.tensor([full_ids], dtype=torch.long, device=scorer.lm.device)
                        with torch.no_grad():
                            _ = scorer.lm.model(input_ids=inp_t, use_cache=False)
                            h_in = captured["o_in"][:, :, c0:c1]
                            head_out = torch.matmul(h_in, w_head.t())
                            cf_resid = captured["l_out"] - head_out
                            cf_logits = (
                                scorer.lm.lm_head_module(scorer.lm.final_norm_module(cf_resid))[0]
                                .detach()
                                .to(device="cpu")
                                .to(dtype=torch.float64)
                            )
                    finally:
                        h1.remove()
                        h2.remove()

                    p_len = len(base_ids)
                    lp = 0.0
                    for j, tid in enumerate(cids):
                        pl = cf_logits[p_len - 1 + j]
                        lp += float(pl[tid].item()) - float(torch.logsumexp(pl, dim=-1).item())
                    sl = cf_logits[p_len + len(cids) - 1]
                    lp += float(sl[scorer.turn_end_id].item()) - float(torch.logsumexp(sl, dim=-1).item())
                    case_Es.append(lp)
                m_e = max(case_Es)
                word_E[w] = m_e + math.log(sum(math.exp(v - m_e) for v in case_Es))
            Ls[h_label] = word_E[p.cand_word_a] - word_E[p.cand_word_b]
        cf_pairs.append({"pair_id": p.pair_id, "family": p.family, "S_E_counterfactual": 0.5 * (Ls["H_A"] - Ls["H_B"])})

    by_fam: dict[str, list[float]] = {}
    for r in cf_pairs:
        by_fam.setdefault(r["family"], []).append(r["S_E_counterfactual"])
    cf_S = sum(sum(v) / len(v) for v in by_fam.values()) / len(by_fam)

    # Also run L35 direct-readout counterfactual on private 16-way inference P (24 forwards = ~30s)
    tag_maps = [make_permuted_tag_map(s) for s in SECTION2_TAG_SEEDS]
    tag_tids = [scorer.ap_ids[ch] for ch in LETTERS_16]
    cf_p_pairs = []
    for p in SECTION2_PAIRS:
        card = OFFICIAL_CARD_BY_SLUG[p.card_slug]
        p_maps = []
        for c2t in tag_maps:
            za_mb = {}
            for h_label, clues in (("H_A", p.speaker_clues_a()), ("H_B", p.speaker_clues_b())):
                pr_pref = scorer.render(build_s2_speaker_open_private_prompt(card, p.dice, clues, c2t)) + "Label:"
                ids = scorer.encode(pr_pref)
                captured_p: dict[str, torch.Tensor] = {}

                def _o_hook_p(_m, inp, _out):
                    captured_p["o_in"] = inp[0].detach()

                def _l_hook_p(_m, _inp, out):
                    captured_p["l_out"] = (out[0] if isinstance(out, tuple) else out).detach()

                h1 = o_proj.register_forward_hook(_o_hook_p)
                h2 = layer_mod.register_forward_hook(_l_hook_p)
                try:
                    inp_t = torch.tensor([ids], dtype=torch.long, device=scorer.lm.device)
                    with torch.no_grad():
                        _ = scorer.lm.model(input_ids=inp_t, use_cache=False)
                        h_in = captured_p["o_in"][:, -1:, c0:c1]
                        head_out = torch.matmul(h_in, w_head.t())
                        cf_resid = captured_p["l_out"][:, -1:, :] - head_out
                        cf_last = (
                            scorer.lm.lm_head_module(scorer.lm.final_norm_module(cf_resid))[0, -1]
                            .detach()
                            .to(device="cpu")
                            .to(dtype=torch.float64)
                        )
                finally:
                    h1.remove()
                    h2.remove()
                z16 = cf_last[tag_tids]
                ia = LETTERS_16.index(c2t[p.coord_a])
                ib = LETTERS_16.index(c2t[p.coord_b])
                za_mb[h_label] = float(z16[ia].item() - z16[ib].item())
            p_maps.append(0.5 * (za_mb["H_A"] - za_mb["H_B"]))
        cf_p_pairs.append({"pair_id": p.pair_id, "family": p.family, "P_counterfactual": sum(p_maps) / 2.0})
    by_fam_p: dict[str, list[float]] = {}
    for r in cf_p_pairs:
        by_fam_p.setdefault(r["family"], []).append(r["P_counterfactual"])
    cf_P = sum(sum(v) / len(v) for v in by_fam_p.values()) / len(by_fam_p)

    return {
        "S_E_counterfactual": cf_S,
        "S_loss_counterfactual": clean_core["summary"]["S_E"]["overall"] - cf_S,
        "P_counterfactual": cf_P,
        "P_loss_counterfactual": clean_core["summary"]["P_mean"]["overall"] - cf_P,
        "pairs": cf_pairs,
        "p_pairs": cf_p_pairs,
    }


def _strip_calib_records(core: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in core.items() if k != "calib_records"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen-dir", type=Path, required=True)
    parser.add_argument("--preflight", type=Path, default=ROOT / "runs" / "gate0" / "preflight.json")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "overnight_last_word" / "section2")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--nice-level", type=int, default=15)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--pause-sec", type=float, default=0.02)
    parser.add_argument("--n-controls", type=int, default=19)
    parser.add_argument("--skip-boost", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Reuse saved clean_baseline.json / arm_*.json if present.")
    args = parser.parse_args()

    guards = _apply_guards(args.nice_level, args.cpu_threads)
    archive = json.loads((ROOT / "results" / "data" / "head_circuit_parameters_qwen3_4b.json").read_text("utf-8"))
    validate_section2_fixtures(archive)
    preflight = json.loads(args.preflight.read_text("utf-8"))
    turn_end_id = int(preflight["models"]["qwen3_4b"]["turn_end_token_id"])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    print(f"[Section 2] Loading Qwen3-4B ({args.qwen_dir}) on {args.device}/{args.dtype} ...", flush=True)
    t0 = time.time()
    lm = load_local_model(
        args.qwen_dir, short_name="qwen3_4b", device=args.device, dtype=args.dtype,
        local_files_only=True, num_threads=args.cpu_threads,
    )
    load_sec = time.time() - t0
    print(f"[Section 2] Loaded in {load_sec:.1f}s | mem={_peak_mem()}", flush=True)

    editor = WoHeadEditor(lm)
    scorer = Section2Scorer(lm, turn_end_id=turn_end_id)
    tag_maps = [make_permuted_tag_map(s) for s in SECTION2_TAG_SEEDS]

    # Clean logit sentinel for post-restoration verification
    sentinel_ids = scorer.encode(
        scorer.render(build_s2_speaker_open_word_prompt(OFFICIAL_CARD_BY_SLUG["movies"], (6, 5), ("Spielberg", "creature", "terror"))) + "Clue:"
    )
    sentinel_clean = forward_uncached_logits(lm, sentinel_ids).to(torch.float64)

    def _verify_sentinel(label: str) -> float:
        cur = forward_uncached_logits(lm, sentinel_ids).to(torch.float64)
        diff = float(torch.max(torch.abs(cur - sentinel_clean)).item())
        if diff > 1e-4:
            raise RuntimeError(f"Post-restoration clean logit sentinel failed after {label}: max_diff={diff}")
        return diff

    # 1. CLEAN BASELINE + DETERMINISM + NO-OP + DIAGNOSTICS + FREE WORDS
    clean_path = args.out_dir / "clean_baseline.json"
    if args.resume and clean_path.exists():
        print(f"  [Clean RESUME] Loading {clean_path} and repopulating clean logit vectors ...", flush=True)
        t0 = time.time()
        clean_saved = json.loads(clean_path.read_text("utf-8"))
        clean_core = _evaluate_core_condition(scorer, tag_maps, is_clean=True, pause_sec=args.pause_sec)
        clean_diag = clean_saved["diagnostics"]
        clean_free = clean_saved["free_words"]
        det_max_diff = clean_saved["determinism_max_diff"]
        noop_diff = clean_saved["noop_sentinel_diff"]
        clean_sec = clean_saved["clean_sec"]
        print(
            f"  [Clean RESUME OK] repopulated in {time.time() - t0:.1f}s | "
            f"S_E={clean_core['summary']['S_E']['overall']:+.4f}, P={clean_core['summary']['P_mean']['overall']:+.4f}",
            flush=True,
        )
    else:
        t0 = time.time()
        clean_core = _evaluate_core_condition(scorer, tag_maps, is_clean=True, pause_sec=args.pause_sec)
        # Common-history determinism check (12 repeats: 6 pairs x 2 repeats of audience common history)
        det_max_diff = 0.0
        for p in SECTION2_PAIRS:
            pref = scorer.render(build_s2_speaker_open_word_prompt(OFFICIAL_CARD_BY_SLUG[p.card_slug], p.dice, p.audience_clues)) + "Clue:"
            l1 = forward_uncached_logits(lm, scorer.encode(pref)).to(torch.float64)
            l2 = forward_uncached_logits(lm, scorer.encode(pref)).to(torch.float64)
            det_max_diff = max(det_max_diff, float(torch.max(torch.abs(l1 - l2)).item()))
        # No-op edit check (multiplier = 1.0)
        editor.apply(QWEN3_4B_HEAD_SETS["ablate_xor_specific_k8"], 1.0)
        noop_diff = _verify_sentinel("noop_1p0")
        editor.restore()

        clean_diag = _evaluate_diagnostics_condition(scorer, tag_maps, include_edited_tags=False, pause_sec=args.pause_sec)
        clean_free = _generate_free_words_for_condition(scorer, include_boardless_greedy=True)
        clean_sec = time.time() - t0
        print(
            f"  [Clean] S_E={clean_core['summary']['S_E']['overall']:+.4f}, S_B={clean_core['summary']['S_B']['overall']:+.4f}, "
            f"G_open={clean_core['summary']['countries_G']['open_G']:+.4f} (b1={clean_core['summary']['countries_G']['open_b1']:+.3f}, b2={clean_core['summary']['countries_G']['open_b2']:+.3f}), "
            f"P={clean_core['summary']['P_mean']['overall']:+.4f}, N={clean_core['summary']['N_mean']['overall']:+.4f} ({clean_sec:.1f}s)",
            flush=True,
        )
        print(
            f"  [Clean facts] {sum(1 for f in clean_diag['country_gov_facts'] if f['correct'])}/6 correct | "
            f"suffix_rev_open={clean_diag['countries_suffix_reversal']['open_reversal']:+.4f} | det_diff={det_max_diff:.6f}",
            flush=True,
        )
        clean_payload = {
            "load_sec": round(load_sec, 2),
            "clean_sec": round(clean_sec, 2),
            "determinism_max_diff": det_max_diff,
            "noop_sentinel_diff": noop_diff,
            "core": _strip_calib_records(clean_core),
            "diagnostics": clean_diag,
            "free_words": clean_free,
        }
        clean_path.write_text(json.dumps(clean_payload, indent=2) + "\n", encoding="utf-8")

    union_excluded = (
        set(QWEN3_4B_HEAD_SETS["ablate_xor_specific_k8"])
        | set(QWEN3_4B_HEAD_SETS["ablate_naming_specific_k8"])
        | set(QWEN3_4B_HEAD_SETS["boost_xor_top_k8_a2p0"])
    )

    def _run_controlled_arm(
        arm_name: str,
        target_heads: Sequence[tuple[int, int]],
        mode: str,  # "ablate" or "boost"
        seed_base: int,
        include_boardless_free: bool,
    ) -> dict[str, Any]:
        arm_path = args.out_dir / f"arm_{arm_name}.json"
        if args.resume and arm_path.exists():
            saved = json.loads(arm_path.read_text("utf-8"))
            if len(saved.get("controls", [])) >= args.n_controls:
                print(
                    f"  [{arm_name} RESUME] Reusing {arm_path} (rank_S={saved['rank_S_among_controls']}/20, rank_P={saved['rank_P_among_controls']}/20)",
                    flush=True,
                )
                return saved
        t_arm = time.time()
        target_mult = 0.0 if mode == "ablate" else 2.0
        # Target edit
        editor.apply(target_heads, target_mult)
        try:
            t_core = _evaluate_core_condition(scorer, tag_maps, is_clean=False, pause_sec=args.pause_sec)
            t_diag = _evaluate_diagnostics_condition(scorer, tag_maps, include_edited_tags=True, pause_sec=args.pause_sec)
            t_free = _generate_free_words_for_condition(scorer, include_boardless_greedy=include_boardless_free)
        finally:
            t_rest = editor.restore()
        t_sent = _verify_sentinel(f"{arm_name}_target")
        t_calib = _compute_lofo_calibration_for_edit(scorer, clean_core, t_core)
        t_stab = _compute_private_stability(clean_core, t_core)

        sign = 1.0 if mode == "ablate" else -1.0  # ablate: clean - edit; boost: edit - clean
        target_S_effect = sign * (clean_core["summary"]["S_E"]["overall"] - t_core["summary"]["S_E"]["overall"])
        target_SB_effect = sign * (clean_core["summary"]["S_B"]["overall"] - t_core["summary"]["S_B"]["overall"])
        target_P_effect = sign * (clean_core["summary"]["P_mean"]["overall"] - t_core["summary"]["P_mean"]["overall"])
        target_G_effect = sign * (clean_core["summary"]["countries_G"]["open_G"] - t_core["summary"]["countries_G"]["open_G"])

        print(
            f"  [{arm_name} TARGET] S_E={t_core['summary']['S_E']['overall']:+.4f} (eff={target_S_effect:+.4f}), "
            f"S_B_eff={target_SB_effect:+.4f}, G_open={t_core['summary']['countries_G']['open_G']:+.4f} (eff={target_G_effect:+.4f}), "
            f"P={t_core['summary']['P_mean']['overall']:+.4f} (eff={target_P_effect:+.4f}), "
            f"TV={t_stab['mean_TV']:.4f}, tags={t_diag['instructed_tags']}, "
            f"KL_sh_res={t_calib['residuals']['kl_shared']['mean_S_residual']:+.4f}, ENT_sh_res={t_calib['residuals']['ent_shared']['mean_S_residual']:+.4f}",
            flush=True,
        )

        # 19 matched random controls
        seeds = [seed_base + i for i in range(args.n_controls)]
        rand_sets = select_frobenius_matched_random_head_sets(
            target_heads, union_excluded, editor.head_norms, editor.n_heads, seeds, n_candidates_per_seed=32
        )
        ctrl_summaries = []
        for idx, rs in enumerate(rand_sets):
            r_heads = [tuple(x) for x in rs["heads"]]
            if mode == "ablate":
                mults: float | dict[int, float] = 0.0
            else:
                # Within each layer scale by 1 + ||W_target||_F / ||W_random||_F
                t_l_sq: dict[int, float] = {}
                r_l_sq: dict[int, float] = {}
                for l, h in target_heads:
                    t_l_sq[l] = t_l_sq.get(l, 0.0) + editor.head_norms[(l, h)] ** 2
                for l, h in r_heads:
                    r_l_sq[l] = r_l_sq.get(l, 0.0) + editor.head_norms[(l, h)] ** 2
                mults = {l: 1.0 + math.sqrt(t_l_sq[l]) / max(math.sqrt(r_l_sq[l]), 1e-12) for l in t_l_sq}

            editor.apply(r_heads, mults)
            try:
                c_core = _evaluate_core_condition(scorer, tag_maps, is_clean=False, pause_sec=args.pause_sec)
            finally:
                c_rest = editor.restore()
            c_sent = _verify_sentinel(f"{arm_name}_ctrl_{idx}")
            c_calib = _compute_lofo_calibration_for_edit(scorer, clean_core, c_core)
            c_stab = _compute_private_stability(clean_core, c_core)
            ctrl_summaries.append(
                {
                    "seed": rs["seed"],
                    "heads": rs["heads"],
                    "norm_match_loss": rs["norm_match_loss"],
                    "layer_norm_ratios": rs["layer_norm_ratios"],
                    "restore_sentinel_diff": c_sent,
                    "S_E": c_core["summary"]["S_E"]["overall"],
                    "S_E_effect": sign * (clean_core["summary"]["S_E"]["overall"] - c_core["summary"]["S_E"]["overall"]),
                    "S_B_effect": sign * (clean_core["summary"]["S_B"]["overall"] - c_core["summary"]["S_B"]["overall"]),
                    "G_open": c_core["summary"]["countries_G"]["open_G"],
                    "G_open_effect": sign * (clean_core["summary"]["countries_G"]["open_G"] - c_core["summary"]["countries_G"]["open_G"]),
                    "d_open_effect": sign * (clean_core["summary"]["d_open"]["overall"] - c_core["summary"]["d_open"]["overall"]),
                    "d_xy_effect": sign * (clean_core["summary"]["d_xy"]["overall"] - c_core["summary"]["d_xy"]["overall"]),
                    "P_mean": c_core["summary"]["P_mean"]["overall"],
                    "P_effect": sign * (clean_core["summary"]["P_mean"]["overall"] - c_core["summary"]["P_mean"]["overall"]),
                    "N_mean": c_core["summary"]["N_mean"]["overall"],
                    "private_stability": c_stab,
                    "residuals": c_calib["residuals"],
                    "winner_reversals": c_calib["winner_reversals"],
                }
            )
            if (idx + 1) % 5 == 0 or idx + 1 == len(rand_sets):
                print(f"    [{arm_name} controls] {idx + 1}/{len(rand_sets)} done ({time.time() - t_arm:.1f}s)", flush=True)

        # Rank among 19 controls (1 = largest positive effect)
        ctrl_S_effs = [c["S_E_effect"] for c in ctrl_summaries]
        rank_S = 1 + sum(1 for v in ctrl_S_effs if v >= target_S_effect)
        ctrl_P_effs = [c["P_effect"] for c in ctrl_summaries]
        rank_P = 1 + sum(1 for v in ctrl_P_effs if v >= target_P_effect)
        ctrl_G_effs = [c["G_open_effect"] for c in ctrl_summaries]
        rank_G = 1 + sum(1 for v in ctrl_G_effs if v >= target_G_effect)
        ctrl_kl_sh = [c["residuals"]["kl_shared"]["mean_S_residual"] for c in ctrl_summaries]
        ctrl_kl_br = [c["residuals"]["kl_branch"]["mean_S_residual"] for c in ctrl_summaries]
        t_kl_sh = t_calib["residuals"]["kl_shared"]["mean_S_residual"]
        t_kl_br = t_calib["residuals"]["kl_branch"]["mean_S_residual"]
        rank_kl_sh = 1 + sum(1 for v in ctrl_kl_sh if v >= t_kl_sh)
        rank_kl_br = 1 + sum(1 for v in ctrl_kl_br if v >= t_kl_br)

        arm_payload = {
            "arm_name": arm_name,
            "mode": mode,
            "target_heads": [list(x) for x in target_heads],
            "elapsed_sec": round(time.time() - t_arm, 2),
            "restore_checksum_err": t_rest["max_checksum_err"],
            "restore_sentinel_diff": t_sent,
            "target_S_effect": target_S_effect,
            "target_SB_effect": target_SB_effect,
            "target_P_effect": target_P_effect,
            "target_G_effect": target_G_effect,
            "rank_S_among_controls": rank_S,
            "rank_P_among_controls": rank_P,
            "rank_G_among_controls": rank_G,
            "rank_kl_shared_residual": rank_kl_sh,
            "rank_kl_branch_residual": rank_kl_br,
            "beats_all_controls_S": (rank_S == 1 and target_S_effect > max(ctrl_S_effs)),
            "beats_all_controls_kl_both": (
                t_kl_sh > max(ctrl_kl_sh) and t_kl_br > max(ctrl_kl_br)
            ),
            "target_core": _strip_calib_records(t_core),
            "target_diagnostics": t_diag,
            "target_free_words": t_free,
            "target_calibration": t_calib,
            "target_private_stability": t_stab,
            "controls": ctrl_summaries,
        }
        (args.out_dir / f"arm_{arm_name}.json").write_text(json.dumps(arm_payload, indent=2) + "\n", encoding="utf-8")
        print(
            f"  [{arm_name} DONE] rank_S={rank_S}/{len(ctrl_summaries)+1}, rank_P={rank_P}/{len(ctrl_summaries)+1}, "
            f"rank_G={rank_G}/{len(ctrl_summaries)+1}, rank_KL_sh={rank_kl_sh}, rank_KL_br={rank_kl_br} ({arm_payload['elapsed_sec']}s)",
            flush=True,
        )
        return arm_payload

    # 2. PRIMARY: ablate_xor_specific_k8
    xor_arm = _run_controlled_arm(
        "ablate_xor_specific_k8", QWEN3_4B_HEAD_SETS["ablate_xor_specific_k8"], "ablate", 51001, include_boardless_free=True
    )

    # 3. PRIORITY COMPARATOR: ablate_naming_specific_k8 (disjoint 0/8)
    naming_arm = _run_controlled_arm(
        "ablate_naming_specific_k8", QWEN3_4B_HEAD_SETS["ablate_naming_specific_k8"], "ablate", 52001, include_boardless_free=False
    )

    # 4. DEPTH SPLIT LOCALIZATION (6 earlier L21-L30 vs 2 latest L34-L35 + L34/L35 + L35 direct-readout counterfactual)
    depth_path = args.out_dir / "depth_split.json"
    if args.resume and depth_path.exists():
        depth_split = json.loads(depth_path.read_text("utf-8"))
        print(f"  [Depth split RESUME] Reusing {depth_path}", flush=True)
    else:
        triggered_by_gate = bool(
            xor_arm["target_S_effect"] > 0
            and xor_arm["beats_all_controls_S"]
            and xor_arm["target_SB_effect"] > 0
            and xor_arm["beats_all_controls_kl_both"]
        )
        print(f"  [Depth split] formal_gate_triggered={triggered_by_gate}; running exploratory 6-earlier vs 2-latest decomposition ...", flush=True)
        depth_split = {"formal_gate_triggered": triggered_by_gate, "subsets": {}}
        for sub_name in ("xor_earlier_6", "xor_latest_2", "xor_l34_only", "xor_l35_only"):
            sub_heads = DEPTH_SPLIT_SUBSETS[sub_name]
            editor.apply(sub_heads, 0.0)
            try:
                sc = _evaluate_core_condition(scorer, tag_maps, is_clean=False, pause_sec=args.pause_sec)
            finally:
                editor.restore()
            _verify_sentinel(sub_name)
            s_cal = _compute_lofo_calibration_for_edit(scorer, clean_core, sc)
            s_stab = _compute_private_stability(clean_core, sc)
            depth_split["subsets"][sub_name] = {
                "heads": [list(x) for x in sub_heads],
                "S_E": sc["summary"]["S_E"]["overall"],
                "S_E_loss": clean_core["summary"]["S_E"]["overall"] - sc["summary"]["S_E"]["overall"],
                "S_B_loss": clean_core["summary"]["S_B"]["overall"] - sc["summary"]["S_B"]["overall"],
                "G_open": sc["summary"]["countries_G"]["open_G"],
                "P_loss": clean_core["summary"]["P_mean"]["overall"] - sc["summary"]["P_mean"]["overall"],
                "private_stability": s_stab,
                "residuals": s_cal["residuals"],
            }
        e6_loss = depth_split["subsets"]["xor_earlier_6"]["S_E_loss"]
        l2_loss = depth_split["subsets"]["xor_latest_2"]["S_E_loss"]
        e6_p_loss = depth_split["subsets"]["xor_earlier_6"]["P_loss"]
        l2_p_loss = depth_split["subsets"]["xor_latest_2"]["P_loss"]
        depth_split["nonadditivity_S_E"] = xor_arm["target_S_effect"] - (e6_loss + l2_loss)
        depth_split["nonadditivity_P"] = xor_arm["target_P_effect"] - (e6_p_loss + l2_p_loss)
        depth_split["l35_direct_readout_counterfactual"] = _run_l35_direct_readout_counterfactual(scorer, editor, clean_core)
        depth_path.write_text(json.dumps(depth_split, indent=2) + "\n", encoding="utf-8")
        print(
            f"  [Depth split DONE] S_E earlier6={e6_loss:+.4f}, latest2={l2_loss:+.4f}, combined={xor_arm['target_S_effect']:+.4f} | "
            f"P earlier6={e6_p_loss:+.4f}, latest2={l2_p_loss:+.4f}, combined={xor_arm['target_P_effect']:+.4f}, nonadd_P={depth_split['nonadditivity_P']:+.4f} | "
            f"L35_P_real={depth_split['subsets']['xor_l35_only']['P_loss']:+.4f} vs L35_P_cf={depth_split['l35_direct_readout_counterfactual']['P_loss_counterfactual']:+.4f}",
            flush=True,
        )

    # 5. OPTIONAL SECONDARY: boost_xor_top_k8_a2p0
    boost_arm = None
    if not args.skip_boost:
        boost_arm = _run_controlled_arm(
            "boost_xor_top_k8_a2p0", QWEN3_4B_HEAD_SETS["boost_xor_top_k8_a2p0"], "boost", 53001, include_boardless_free=False
        )

    # Double-dissociation crossover summary (§2 line 277)
    crossover = {
        "S_loss_xor": xor_arm["target_S_effect"],
        "S_loss_naming": naming_arm["target_S_effect"],
        "S_xor_gt_naming": xor_arm["target_S_effect"] > naming_arm["target_S_effect"],
        "P_loss_xor": xor_arm["target_P_effect"],
        "P_loss_naming": naming_arm["target_P_effect"],
        "P_naming_gt_xor": naming_arm["target_P_effect"] > xor_arm["target_P_effect"],
        "predicted_crossover_observed": (
            xor_arm["target_S_effect"] > naming_arm["target_S_effect"]
            and naming_arm["target_P_effect"] > xor_arm["target_P_effect"]
        ),
        "KL_shared_S_res_xor": xor_arm["target_calibration"]["residuals"]["kl_shared"]["mean_S_residual"],
        "KL_shared_S_res_naming": naming_arm["target_calibration"]["residuals"]["kl_shared"]["mean_S_residual"],
        "ENT_shared_S_res_xor": xor_arm["target_calibration"]["residuals"]["ent_shared"]["mean_S_residual"],
        "ENT_shared_S_res_naming": naming_arm["target_calibration"]["residuals"]["ent_shared"]["mean_S_residual"],
    }

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_elapsed_sec": round(time.time() - t_start, 2),
        "resource_guards": guards,
        "peak_memory": _peak_mem(),
        "clean_summary": clean_core["summary"],
        "clean_facts": clean_diag["country_gov_facts"],
        "clean_suffix_reversal": clean_diag["countries_suffix_reversal"],
        "xor_arm_summary": {k: v for k, v in xor_arm.items() if k not in ("target_core", "target_diagnostics", "target_free_words", "target_calibration")},
        "naming_arm_summary": {k: v for k, v in naming_arm.items() if k not in ("target_core", "target_diagnostics", "target_free_words", "target_calibration")},
        "boost_arm_summary": (
            {k: v for k, v in boost_arm.items() if k not in ("target_core", "target_diagnostics", "target_free_words", "target_calibration")}
            if boost_arm is not None else None
        ),
        "double_dissociation_crossover": crossover,
        "depth_split": depth_split,
    }
    (args.out_dir / "section2_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Section 2 COMPLETE] elapsed={summary['total_elapsed_sec']}s | crossover={crossover}", flush=True)

    del scorer, editor, lm
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


if __name__ == "__main__":
    main()
