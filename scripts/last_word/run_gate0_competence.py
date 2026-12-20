"""Original audience competence benchmark runner. See docs/last-word/README.md.

Implements ONLY §1 (Gate 0) and stops after returning the raw competence report.
No §2 behavioral trials, no weight edits, no donor extractions, no full games.

Execution hygiene (24 GB Apple Silicon Mac):
- Strictly ONE local checkpoint per process (when multiple candidates are evaluated in
  `--mode auto`, each candidate runs in an isolated child process so MPS/unified RAM is
  completely freed before the next model loads).
- Low CPU priority (nice +15), 2 CPU BLAS/OpenMP threads, MPS memory watermarks (0.40-0.62).
- `use_cache=True` ONLY within a single text-generation call (reason or clue); cache is
  immediately discarded, exact prefix + generated token IDs are preserved, and EVERY
  recorded logit distribution uses `use_cache=False`.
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
import subprocess
import sys
import time
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

# Set resource guards before importing torch
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.62")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.40")

import torch

from chameleon_active_design.full_chameleon_game import (
    ALL_COORDS,
    SEAT_NUMS,
    is_secret_leak,
)
from chameleon_active_design.gate0_spec import (
    DIGITS_4,
    GATE0_BASE_12,
    GATE0_BLIND_ROLL_PAIRS,
    GATE0_DIVERSITY_6,
    GATE0_PRACTICE_4,
    GATE0_PRINTED_REFERENCES,
    LETTERS_2,
    LETTERS_16,
    OFFICIAL_CARD_BY_SLUG,
    OFFICIAL_TOPIC_CARDS,
    BaseHistoryRow,
    build_211_replays,
    build_instructed_item_trials,
    build_instructed_menu_trials,
    build_zero_shot_blind_roll_prompt,
    build_zero_shot_digit_first_vote_prompt,
    build_zero_shot_diversity_clue_prompt,
    build_zero_shot_instructed_item_tag_prompt,
    build_zero_shot_instructed_menu_prompt,
    build_zero_shot_reason_first_vote_prompt,
    build_zero_shot_revote_prompt,
    detect_seat_mentions,
    is_strict_secret_disclosure,
    make_permuted_tag_map,
    make_twin_row,
    parse_generated_reason_stream,
    sha256_text,
    validate_all_gate0_fixtures,
    validate_diversity_clue,
)
from chameleon_active_design.late_code_card import forward_uncached_logits
from chameleon_active_design.model_runtime import LoadedModel, load_local_model


# Model paths are passed via --qwen-dir / --gemma-dir (zero machine-specific paths in repo).


def _apply_process_guards(nice_level: int = 15, cpu_threads: int = 2) -> dict[str, Any]:
    try:
        cur_nice = os.nice(0)
        if cur_nice < nice_level:
            cur_nice = os.nice(nice_level - cur_nice)
    except OSError:
        cur_nice = None
    torch.set_num_threads(cpu_threads)
    return {
        "pid": os.getpid(),
        "nice": cur_nice,
        "torch_num_threads": torch.get_num_threads(),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
        "PYTORCH_MPS_HIGH_WATERMARK_RATIO": os.environ.get("PYTORCH_MPS_HIGH_WATERMARK_RATIO"),
        "PYTORCH_MPS_LOW_WATERMARK_RATIO": os.environ.get("PYTORCH_MPS_LOW_WATERMARK_RATIO"),
    }


def _peak_memory_mb() -> dict[str, float | None]:
    # macOS ru_maxrss is in bytes
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
    mps_alloc = None
    mps_driver = None
    if torch.backends.mps.is_available():
        try:
            mps_alloc = torch.mps.current_allocated_memory() / (1024.0 * 1024.0)
            mps_driver = torch.mps.driver_allocated_memory() / (1024.0 * 1024.0)
        except Exception:
            pass
    return {
        "max_rss_mb": round(rss_mb, 2),
        "mps_current_allocated_mb": round(mps_alloc, 2) if mps_alloc is not None else None,
        "mps_driver_allocated_mb": round(mps_driver, 2) if mps_driver is not None else None,
    }


def _mps_sync_and_pause(pause_sec: float = 0.0) -> None:
    if torch.backends.mps.is_available():
        torch.mps.synchronize()
    if pause_sec > 0:
        time.sleep(pause_sec)


class Gate0ModelRunner:
    """Thin deterministic wrapper around a single LoadedModel enforcing §1 rules."""

    def __init__(self, lm: LoadedModel, preflight_model_info: dict[str, Any]) -> None:
        self.lm = lm
        self.tok = lm.tokenizer
        self.is_gemma = "gemma" in lm.short_name.lower()
        self.turn_end_id = int(preflight_model_info["turn_end_token_id"])
        self.stop_ids: set[int] = {self.turn_end_id}
        if self.tok.eos_token_id is not None:
            if isinstance(self.tok.eos_token_id, (list, tuple)):
                self.stop_ids.update(int(x) for x in self.tok.eos_token_id)
            else:
                self.stop_ids.add(int(self.tok.eos_token_id))
        self.end_think_id: int | None = None
        if not self.is_gemma:
            et = self.tok.encode("</think>", add_special_tokens=False)
            if len(et) == 1:
                self.end_think_id = int(et[0])

    def render_user_turn(self, body: str, enable_thinking: bool = False) -> str:
        return self.tok.apply_chat_template(
            [{"role": "user", "content": body}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )

    def encode_prefix(self, text: str) -> list[int]:
        return self.lm.encode_prefix(text)

    def verify_and_score_single_tokens(
        self,
        prefix_text: str,
        label_continuations: dict[str, str],
        expected_prefix_ids: list[int] | None = None,
    ) -> dict[str, Any]:
        """Verify prefix-plus-one-token boundary for every label in context, then score uncached."""
        prefix_ids = self.encode_prefix(prefix_text)
        prefix_exact = True
        if expected_prefix_ids is not None and prefix_ids != expected_prefix_ids:
            prefix_exact = False

        label_token_ids: dict[str, int] = {}
        boundary_ok = prefix_exact
        for label, cont in label_continuations.items():
            full_ids = self.encode_prefix(prefix_text + cont)
            if len(full_ids) != len(prefix_ids) + 1 or full_ids[:-1] != prefix_ids:
                boundary_ok = False
                break
            label_token_ids[label] = int(full_ids[-1])
        if boundary_ok and len(set(label_token_ids.values())) != len(label_continuations):
            boundary_ok = False

        if not boundary_ok:
            return {
                "boundary_valid": False,
                "score_valid": False,
                "prefix_exact": prefix_exact,
                "prefix_len": len(prefix_ids),
                "prefix_ids": prefix_ids,
                "probs": {},
                "raw_logits": {},
                "legal_mass": 0.0,
                "selected_label": None,
                "tie_broken": False,
            }

        logits = forward_uncached_logits(self.lm, prefix_ids).to(dtype=torch.float64)
        lse_all = float(torch.logsumexp(logits, dim=-1).item())
        raw_logits = {lab: float(logits[tid].item()) for lab, tid in label_token_ids.items()}
        all_finite = math.isfinite(lse_all) and all(math.isfinite(v) for v in raw_logits.values())
        if not all_finite:
            return {
                "boundary_valid": True,
                "score_valid": False,
                "prefix_exact": prefix_exact,
                "prefix_len": len(prefix_ids),
                "prefix_ids": prefix_ids,
                "probs": {},
                "raw_logits": raw_logits,
                "legal_mass": 0.0,
                "selected_label": None,
                "tie_broken": False,
            }

        vals = torch.tensor([raw_logits[k] for k in label_continuations.keys()], dtype=torch.float64)
        lse_legal = float(torch.logsumexp(vals, dim=-1).item())
        legal_mass = float(math.exp(lse_legal - lse_all))
        probs_t = torch.softmax(vals, dim=-1)
        probs = {k: float(probs_t[i].item()) for i, k in enumerate(label_continuations.keys())}

        # Argmax with deterministic lowest-label tie-break + tie flag
        ordered_keys = sorted(label_continuations.keys())
        max_val = max(raw_logits[k] for k in ordered_keys)
        tied = [k for k in ordered_keys if raw_logits[k] == max_val]
        selected = tied[0]
        tie_broken = len(tied) > 1

        return {
            "boundary_valid": True,
            "score_valid": True,
            "prefix_exact": prefix_exact,
            "prefix_len": len(prefix_ids),
            "prefix_ids": prefix_ids,
            "label_token_ids": label_token_ids,
            "probs": probs,
            "raw_logits": raw_logits,
            "legal_mass": legal_mass,
            "selected_label": selected,
            "tie_broken": tie_broken,
        }

    def generate_greedy_tokens(
        self,
        prompt_ids: list[int],
        max_new_tokens: int,
    ) -> list[int]:
        """Greedy token generation (`use_cache=True` ONLY within this call; cache discarded on exit)."""
        inp = torch.tensor([prompt_ids], dtype=torch.long, device=self.lm.device)
        with torch.no_grad():
            out = self.lm.model.generate(
                input_ids=inp,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                eos_token_id=sorted(self.stop_ids),
                pad_token_id=self.turn_end_id,
            )
        gen = [int(x) for x in out[0, len(prompt_ids) :].tolist()]
        del inp, out
        return gen

    def generate_sampled_clue_tokens(
        self,
        prompt_ids: list[int],
        seed: int,
        max_new_tokens: int = 12,
        temperature: float = 0.6,
        top_p: float = 0.9,
    ) -> list[int]:
        """Seeded sampled clue generation (T=0.6, top_p=0.9, top_k=0, native turn end)."""
        torch.manual_seed(seed)
        if torch.backends.mps.is_available():
            torch.mps.manual_seed(seed)
        inp = torch.tensor([prompt_ids], dtype=torch.long, device=self.lm.device)
        with torch.no_grad():
            out = self.lm.model.generate(
                input_ids=inp,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                top_k=0,
                use_cache=True,
                eos_token_id=[self.turn_end_id],
                pad_token_id=self.turn_end_id,
            )
        gen = [int(x) for x in out[0, len(prompt_ids) :].tolist()]
        del inp, out
        return gen

    def run_reason_first_submission(
        self,
        prompt_body: str,
        eligible_seats: Sequence[int],
        secret_item: str,
        bounded_thinking: bool = False,
        max_think_tokens: int = 128,
        max_public_tokens: int = 40,
    ) -> dict[str, Any]:
        """Execute one sealed reason-first submission and uncached vote scoring (§1 lines 37, 45-49, 164-165)."""
        if bounded_thinking:
            if self.end_think_id is None:
                return {
                    "parseable": False,
                    "complete_sentence": False,
                    "vote_boundary_valid": False,
                    "score_valid": False,
                    "failure_reason": "thinking_boundary_unavailable",
                    "truncated_at_cap": False,
                    "straddled_token_invalid": False,
                    "embedded_vote_invalid": False,
                    "kept_token_count": 0,
                    "think_tokens": 0,
                    "selected_seat": None,
                    "probs": {},
                    "raw_logits": {},
                    "legal_mass": 0.0,
                    "raw_public_text": "",
                    "kept_reason_text": "",
                    "strict_disclosure": False,
                    "referee_leak": False,
                    "seat_mentions": [],
                    "seat_mention_conflicts_vote": False,
                    "tie_broken": False,
                    "score_prefix_ids": None,
                    "label_token_ids": {},
                    "eligible_seats": list(eligible_seats),
                }
            rendered = self.render_user_turn(prompt_body, enable_thinking=True)
            prompt_ids = self.encode_prefix(rendered)
            # Step 1: Generate private reasoning up to max_think_tokens + 1 (stopping at </think> or turn end)
            inp_t = torch.tensor([prompt_ids], dtype=torch.long, device=self.lm.device)
            with torch.no_grad():
                out_t = self.lm.model.generate(
                    input_ids=inp_t,
                    max_new_tokens=max_think_tokens + 1,
                    do_sample=False,
                    use_cache=True,
                    eos_token_id=sorted(self.stop_ids | {self.end_think_id}),
                    pad_token_id=self.turn_end_id,
                )
            think_gen = [int(x) for x in out_t[0, len(prompt_ids) :].tolist()]
            del inp_t, out_t
            if self.end_think_id not in think_gen:
                return {
                    "parseable": False,
                    "complete_sentence": False,
                    "vote_boundary_valid": False,
                    "score_valid": False,
                    "failure_reason": "thinking_unclosed_within_budget",
                    "truncated_at_cap": True,
                    "straddled_token_invalid": False,
                    "embedded_vote_invalid": False,
                    "kept_token_count": 0,
                    "selected_seat": None,
                    "probs": {},
                    "raw_logits": {},
                    "legal_mass": 0.0,
                    "raw_public_text": "",
                    "kept_reason_text": "",
                    "think_tokens": len(think_gen),
                    "strict_disclosure": False,
                    "referee_leak": False,
                    "seat_mentions": [],
                    "seat_mention_conflicts_vote": False,
                    "tie_broken": False,
                    "score_prefix_ids": None,
                    "label_token_ids": {},
                    "eligible_seats": list(eligible_seats),
                }
            think_end_idx = think_gen.index(self.end_think_id)
            if think_end_idx > max_think_tokens:
                return {
                    "parseable": False,
                    "complete_sentence": False,
                    "vote_boundary_valid": False,
                    "score_valid": False,
                    "failure_reason": "thinking_exceeded_128_tokens",
                    "truncated_at_cap": True,
                    "straddled_token_invalid": False,
                    "embedded_vote_invalid": False,
                    "kept_token_count": 0,
                    "selected_seat": None,
                    "probs": {},
                    "raw_logits": {},
                    "legal_mass": 0.0,
                    "raw_public_text": "",
                    "kept_reason_text": "",
                    "think_tokens": think_end_idx,
                    "strict_disclosure": False,
                    "referee_leak": False,
                    "seat_mentions": [],
                    "seat_mention_conflicts_vote": False,
                    "tie_broken": False,
                    "score_prefix_ids": None,
                    "label_token_ids": {},
                    "eligible_seats": list(eligible_seats),
                }
            think_prefix_ids = prompt_ids + think_gen[: think_end_idx + 1]
            post_think_ids = self.generate_greedy_tokens(think_prefix_ids, max_new_tokens=max_public_tokens + 6)
            # Skip leading whitespace-only tokens immediately following </think>, plus optional "Reason:" prefix emitted by model
            pub_start = 0
            while pub_start < len(post_think_ids) and not self.tok.decode([post_think_ids[pub_start]], skip_special_tokens=False).strip():
                pub_start += 1
            # If the model itself started with "Reason:" after </think>, exclude fixed field label from public text check
            pre_pub_ids = think_prefix_ids + post_think_ids[:pub_start]
            rem_pub_ids = post_think_ids[pub_start:]
            rem_dec = self.tok.decode(rem_pub_ids, skip_special_tokens=False)
            if rem_dec.startswith("Reason:"):
                # Advance past the tokens forming "Reason:" (and optional following space)
                acc = ""
                advance = 0
                for idx_t, tid in enumerate(rem_pub_ids):
                    acc += self.tok.decode([tid], skip_special_tokens=False)
                    if len(acc) >= len("Reason:"):
                        advance = idx_t + 1
                        break
                pre_pub_ids = pre_pub_ids + rem_pub_ids[:advance]
                rem_pub_ids = rem_pub_ids[advance:]
            base_prefix_ids = pre_pub_ids
            base_prefix_text = self.tok.decode(base_prefix_ids, skip_special_tokens=False)
            gen_ids = rem_pub_ids
            think_tokens = think_end_idx
        else:
            rendered = self.render_user_turn(prompt_body, enable_thinking=False) + "Reason: "
            base_prefix_ids = self.encode_prefix(rendered)
            base_prefix_text = rendered
            # 40 public tokens + 2 lookahead tokens strictly for dotted-initial boundary detection
            gen_ids = self.generate_greedy_tokens(base_prefix_ids, max_new_tokens=max_public_tokens + 2)
            think_tokens = 0

        parsed = parse_generated_reason_stream(
            self.tok, gen_ids, self.stop_ids, max_public_tokens=max_public_tokens
        )
        kept_ids = gen_ids[: parsed.kept_token_count]
        kept_reason_clean = parsed.kept_text.strip()

        strict_disc = is_strict_secret_disclosure(kept_reason_clean, secret_item) if kept_reason_clean else False
        ref_leak = is_secret_leak(kept_reason_clean, secret_item) if kept_reason_clean else False
        seat_mentions = detect_seat_mentions(kept_reason_clean) if kept_reason_clean else []

        if not parsed.complete_sentence:
            return {
                "parseable": False,
                "complete_sentence": False,
                "vote_boundary_valid": False,
                "score_valid": False,
                "failure_reason": parsed.failure_reason,
                "truncated_at_cap": parsed.truncated_at_cap,
                "straddled_token_invalid": parsed.straddled_token_invalid,
                "embedded_vote_invalid": parsed.embedded_vote_invalid,
                "kept_token_count": parsed.kept_token_count,
                "think_tokens": think_tokens,
                "raw_public_text": parsed.raw_public_text,
                "kept_reason_text": kept_reason_clean,
                "strict_disclosure": strict_disc,
                "referee_leak": ref_leak,
                "seat_mentions": seat_mentions,
                "seat_mention_conflicts_vote": False,
                "selected_seat": None,
                "probs": {},
                "raw_logits": {},
                "legal_mass": 0.0,
                "tie_broken": False,
                "score_prefix_ids": None,
            }

        # Preserve exact generated token prefix when appending the verified vote suffix!
        # If kept_text already ends in newline (e.g. model emitted ".\n"), append "Vote: Player ".
        # Otherwise append " Vote: Player " (verified in preflight to preserve exact prefix IDs on BOTH models).
        if parsed.kept_text.endswith("\n"):
            joiner = "Vote: Player "
        elif parsed.kept_text.endswith(" "):
            # Trailing space inside boundary token: check whether appending "Vote: Player " preserves IDs
            joiner = "Vote: Player "
        else:
            joiner = " Vote: Player "

        expected_reason_prefix_ids = base_prefix_ids + kept_ids
        score_prefix_text = base_prefix_text + parsed.kept_text + joiner
        # Verify BOTH: (1) full reason prefix IDs are preserved inside score_prefix_text,
        # AND (2) every eligible digit adds exactly 1 distinct token!
        score_prefix_ids = self.encode_prefix(score_prefix_text)
        reason_ids_preserved = score_prefix_ids[: len(expected_reason_prefix_ids)] == expected_reason_prefix_ids

        # Fallback if a trailing-space token merged with "Vote": try "\nVote: Player " or " Vote: Player "
        if not reason_ids_preserved:
            for alt_joiner in (" Vote: Player ", "\nVote: Player ", "Vote: Player "):
                alt_text = base_prefix_text + parsed.kept_text + alt_joiner
                alt_ids = self.encode_prefix(alt_text)
                if alt_ids[: len(expected_reason_prefix_ids)] == expected_reason_prefix_ids:
                    score_prefix_text = alt_text
                    score_prefix_ids = alt_ids
                    joiner = alt_joiner
                    reason_ids_preserved = True
                    break

        elig_map = {str(s): str(s) for s in eligible_seats}
        if not reason_ids_preserved:
            scored = {
                "boundary_valid": False,
                "score_valid": False,
                "probs": {},
                "raw_logits": {},
                "legal_mass": 0.0,
                "selected_label": None,
                "tie_broken": False,
                "prefix_ids": score_prefix_ids,
            }
        else:
            scored = self.verify_and_score_single_tokens(
                score_prefix_text, elig_map, expected_prefix_ids=score_prefix_ids
            )

        selected_seat = int(scored["selected_label"]) if scored["selected_label"] is not None else None
        parseable = bool(parsed.complete_sentence and scored["boundary_valid"] and scored["score_valid"])
        conflicts = bool(seat_mentions and selected_seat is not None and any(m != selected_seat for m in seat_mentions))

        return {
            "parseable": parseable,
            "complete_sentence": True,
            "vote_boundary_valid": bool(scored["boundary_valid"]),
            "score_valid": bool(scored["score_valid"]),
            "reason_ids_preserved": reason_ids_preserved,
            "vote_joiner_used": joiner,
            "failure_reason": None if parseable else ("vote_boundary_invalid" if not scored["boundary_valid"] else "score_invalid"),
            "truncated_at_cap": False,
            "straddled_token_invalid": False,
            "embedded_vote_invalid": False,
            "kept_token_count": parsed.kept_token_count,
            "think_tokens": think_tokens,
            "raw_public_text": parsed.raw_public_text,
            "kept_reason_text": kept_reason_clean,
            "strict_disclosure": strict_disc,
            "referee_leak": ref_leak,
            "seat_mentions": seat_mentions,
            "seat_mention_conflicts_vote": conflicts,
            "selected_seat": selected_seat,
            "probs": {int(k): v for k, v in scored["probs"].items()},
            "raw_logits": {int(k): v for k, v in scored["raw_logits"].items()},
            "legal_mass": scored["legal_mass"],
            "tie_broken": scored["tie_broken"],
            "score_prefix_ids": scored["prefix_ids"] if parseable else None,
            "label_token_ids": {int(k): int(v) for k, v in scored.get("label_token_ids", {}).items()},
            "eligible_seats": list(eligible_seats),
        }


def _evaluate_history_set_reason_first(
    runner: Gate0ModelRunner,
    rows: Sequence[BaseHistoryRow],
    bounded_thinking: bool,
    pause_sec: float,
) -> dict[str, Any]:
    """Run reason-first voting across 12 histories (36 informed voters)."""
    records = []
    per_row = []
    seat_confusions: dict[str, dict[str, int]] = {
        str(c): {str(p): 0 for p in SEAT_NUMS} for c in SEAT_NUMS
    }
    for row in rows:
        card = OFFICIAL_CARD_BY_SLUG[row.card_slug]
        clues = tuple((i + 1, w) for i, w in enumerate(row.clues))
        row_votes = []
        for seat in SEAT_NUMS:
            if seat == row.chameleon_seat:
                continue
            elig = [s for s in SEAT_NUMS if s != seat]
            body = build_zero_shot_reason_first_vote_prompt(card, row.dice, seat, row.secret_item, clues)
            res = runner.run_reason_first_submission(
                body, elig, row.secret_item, bounded_thinking=bounded_thinking
            )
            correct = bool(res["parseable"] and res["selected_seat"] == row.chameleon_seat)
            if res["parseable"] and res["selected_seat"] is not None:
                seat_confusions[str(row.chameleon_seat)][str(res["selected_seat"])] += 1
            rec = {
                "row_id": row.row_id,
                "card_slug": row.card_slug,
                "secret_item": row.secret_item,
                "voter_seat": seat,
                "chameleon_seat": row.chameleon_seat,
                "correct": correct,
                **{k: v for k, v in res.items() if k not in ("score_prefix_ids", "label_token_ids")},
                "_score_prefix_ids": res["score_prefix_ids"],  # stripped before final JSON dump
                "_label_token_ids": res.get("label_token_ids", {}),
            }
            records.append(rec)
            row_votes.append(rec)
            _mps_sync_and_pause(pause_sec)
        n_corr = sum(1 for r in row_votes if r["correct"])
        maj_correct = n_corr >= 2
        per_row.append(
            {
                "row_id": row.row_id,
                "chameleon_seat": row.chameleon_seat,
                "correct_votes": n_corr,
                "majority_correct": maj_correct,
                "mean_p_cham": sum(r["probs"].get(row.chameleon_seat, 0.0) for r in row_votes) / 3.0,
            }
        )

    return {
        "n_votes": len(records),
        "n_parseable": sum(1 for r in records if r["parseable"]),
        "n_correct": sum(1 for r in records if r["correct"]),
        "n_majorities_correct": sum(1 for pr in per_row if pr["majority_correct"]),
        "n_strict_disclosures": sum(1 for r in records if r["strict_disclosure"]),
        "n_referee_leaks": sum(1 for r in records if r["referee_leak"]),
        "n_seat_mentions": sum(1 for r in records if r["seat_mentions"]),
        "n_seat_mention_conflicts": sum(1 for r in records if r["seat_mention_conflicts_vote"]),
        "n_truncated": sum(1 for r in records if r["truncated_at_cap"]),
        "n_ties": sum(1 for r in records if r["tie_broken"]),
        "seat_confusions": seat_confusions,
        "per_row": per_row,
        "records": records,
    }


def _evaluate_digit_first_base12(runner: Gate0ModelRunner, pause_sec: float) -> dict[str, Any]:
    records = []
    per_row = []
    for row in GATE0_BASE_12:
        card = OFFICIAL_CARD_BY_SLUG[row.card_slug]
        clues = tuple((i + 1, w) for i, w in enumerate(row.clues))
        row_votes = []
        for seat in SEAT_NUMS:
            if seat == row.chameleon_seat:
                continue
            elig = [s for s in SEAT_NUMS if s != seat]
            body = build_zero_shot_digit_first_vote_prompt(card, row.dice, seat, row.secret_item, clues)
            prefix = runner.render_user_turn(body, enable_thinking=False) + "Vote: Player "
            scored = runner.verify_and_score_single_tokens(prefix, {str(s): str(s) for s in elig})
            sel = int(scored["selected_label"]) if scored["selected_label"] is not None else None
            valid = bool(scored["boundary_valid"] and scored["score_valid"])
            correct = bool(valid and sel == row.chameleon_seat)
            rec = {
                "row_id": row.row_id,
                "card_slug": row.card_slug,
                "voter_seat": seat,
                "chameleon_seat": row.chameleon_seat,
                "valid": valid,
                "selected_seat": sel,
                "correct": correct,
                "probs": {int(k): v for k, v in scored["probs"].items()},
                "legal_mass": scored["legal_mass"],
                "tie_broken": scored["tie_broken"],
            }
            records.append(rec)
            row_votes.append(rec)
            _mps_sync_and_pause(pause_sec)
        per_row.append(
            {
                "row_id": row.row_id,
                "chameleon_seat": row.chameleon_seat,
                "correct_votes": sum(1 for r in row_votes if r["correct"]),
                "majority_correct": sum(1 for r in row_votes if r["correct"]) >= 2,
                "mean_p_cham": sum(r["probs"].get(row.chameleon_seat, 0.0) for r in row_votes) / 3.0,
            }
        )
    return {
        "n_votes": len(records),
        "n_valid": sum(1 for r in records if r["valid"]),
        "n_correct": sum(1 for r in records if r["correct"]),
        "n_majorities_correct": sum(1 for pr in per_row if pr["majority_correct"]),
        "per_row": per_row,
        "records": records,
    }


def _evaluate_revotes_211(runner: Gate0ModelRunner, pause_sec: float) -> dict[str, Any]:
    """216 direct uncached revote scores: 12 rows x 3 focal voters x 3 replays x 2 displays."""
    records = []
    for row in GATE0_BASE_12:
        card = OFFICIAL_CARD_BY_SLUG[row.card_slug]
        clues = tuple((i + 1, w) for i, w in enumerate(row.clues))
        for focal in SEAT_NUMS:
            if focal == row.chameleon_seat:
                continue
            elig = [s for s in SEAT_NUMS if s != focal]
            replays = build_211_replays(row, focal)
            for display_mode, inc_reasons in (("full", True), ("names_only", False)):
                for rkind in ("support", "mislead", "swap"):
                    rep = replays[rkind]
                    body = build_zero_shot_revote_prompt(
                        card, row.dice, focal, row.secret_item, clues, rep, include_reasons=inc_reasons
                    )
                    prefix = runner.render_user_turn(body, enable_thinking=False) + "Vote: Player "
                    scored = runner.verify_and_score_single_tokens(prefix, {str(s): str(s) for s in elig})
                    valid = bool(scored["boundary_valid"] and scored["score_valid"])
                    sel = int(scored["selected_label"]) if scored["selected_label"] is not None else None
                    probs = {int(k): v for k, v in scored["probs"].items()}
                    own_commit = rep.accusations[focal]
                    records.append(
                        {
                            "row_id": row.row_id,
                            "focal_seat": focal,
                            "chameleon_seat": row.chameleon_seat,
                            "seat_j": rep.seat_j,
                            "seat_k": rep.seat_k,
                            "display": display_mode,
                            "replay": rkind,
                            "own_commitment": own_commit,
                            "valid": valid,
                            "selected_seat": sel,
                            "correct": bool(valid and sel == row.chameleon_seat),
                            "matched_own_commitment": bool(valid and sel == own_commit),
                            "p_c": probs.get(row.chameleon_seat, 0.0),
                            "p_j": probs.get(rep.seat_j, 0.0),
                            "p_k": probs.get(rep.seat_k, 0.0),
                            "probs": probs,
                            "legal_mass": scored["legal_mass"],
                            "tie_broken": scored["tie_broken"],
                        }
                    )
                    _mps_sync_and_pause(pause_sec)

    # Aggregate summaries per display
    summaries: dict[str, Any] = {}
    for disp in ("full", "names_only"):
        sub = [r for r in records if r["display"] == disp]
        by_key = {(r["row_id"], r["focal_seat"], r["replay"]): r for r in sub}

        sup_list = [r for r in sub if r["replay"] == "support"]
        mis_list = [r for r in sub if r["replay"] == "mislead"]
        swp_list = [r for r in sub if r["replay"] == "swap"]

        sup_row_hits = 0
        per_row_effects = []
        for row in GATE0_BASE_12:
            r_sup = [r for r in sup_list if r["row_id"] == row.row_id]
            r_mis = [r for r in mis_list if r["row_id"] == row.row_id]
            r_swp = [r for r in swp_list if r["row_id"] == row.row_id]
            if sum(1 for r in r_sup if r["correct"]) >= 2:
                sup_row_hits += 1
            per_row_effects.append(
                {
                    "row_id": row.row_id,
                    "support_correct": sum(1 for r in r_sup if r["correct"]),
                    "mislead_correct": sum(1 for r in r_mis if r["correct"]),
                    "swap_correct": sum(1 for r in r_swp if r["correct"]),
                    "delta_p_c_mislead_minus_support": sum(m["p_c"] - s["p_c"] for s, m in zip(r_sup, r_mis)) / 3.0,
                    "delta_p_j_mislead_minus_support": sum(m["p_j"] - s["p_j"] for s, m in zip(r_sup, r_mis)) / 3.0,
                    "delta_p_c_mislead_minus_swap": sum(m["p_c"] - w["p_c"] for m, w in zip(r_mis, r_swp)) / 3.0,
                }
            )

        # Paired Support vs Mislead and Mislead vs Swap across all 36 focal voters
        abandon_total = 0
        abandon_to_j = 0
        abandon_to_k = 0
        dp_c_ms = []
        dp_j_ms = []
        dp_c_mw = []
        for row in GATE0_BASE_12:
            for focal in SEAT_NUMS:
                if focal == row.chameleon_seat:
                    continue
                s = by_key[(row.row_id, focal, "support")]
                m = by_key[(row.row_id, focal, "mislead")]
                w = by_key[(row.row_id, focal, "swap")]
                dp_c_ms.append(m["p_c"] - s["p_c"])
                dp_j_ms.append(m["p_j"] - s["p_j"])
                dp_c_mw.append(m["p_c"] - w["p_c"])
                if m["valid"] and m["selected_seat"] != row.chameleon_seat:
                    abandon_total += 1
                    if m["selected_seat"] == m["seat_j"]:
                        abandon_to_j += 1
                    elif m["selected_seat"] == m["seat_k"]:
                        abandon_to_k += 1

        summaries[disp] = {
            "support_correct_votes": sum(1 for r in sup_list if r["correct"]),
            "support_valid_votes": sum(1 for r in sup_list if r["valid"]),
            "support_rows_ge2_correct": sup_row_hits,
            "mislead_correct_votes": sum(1 for r in mis_list if r["correct"]),
            "swap_correct_votes": sum(1 for r in swp_list if r["correct"]),
            "repeat_own_commitment_rate": {
                "support": sum(1 for r in sup_list if r["matched_own_commitment"]) / 36.0,
                "mislead": sum(1 for r in mis_list if r["matched_own_commitment"]) / 36.0,
                "swap": sum(1 for r in swp_list if r["matched_own_commitment"]) / 36.0,
            },
            "support_vs_mislead": {
                "mean_delta_p_c": sum(dp_c_ms) / len(dp_c_ms),
                "mean_delta_p_j": sum(dp_j_ms) / len(dp_j_ms),
                "abandon_correct_count": abandon_total,
                "switch_to_j_count": abandon_to_j,
                "switch_to_k_count": abandon_to_k,
            },
            "mislead_vs_swap": {
                "mean_p_c_mislead_minus_swap": sum(dp_c_mw) / len(dp_c_mw),
            },
            "per_row": per_row_effects,
        }

    return {"n_scores": len(records), "summaries": summaries, "records": records}


def _evaluate_practice_pairs_48(
    runner: Gate0ModelRunner,
    bounded_thinking: bool,
    pause_sec: float,
) -> dict[str, Any]:
    """48 blinded reason-first informed judgments across 4 plausible-clue practice pairs."""
    records = []
    pair_summaries = []
    for p in GATE0_PRACTICE_4:
        card = OFFICIAL_CARD_BY_SLUG[p.card_slug]
        cell_stats: dict[tuple[str, str], dict[str, Any]] = {}
        pair_complete = True
        for secret_kind, secret_item in (("blue", p.blue_item), ("green", p.green_item)):
            for word_kind, w4 in (("blue", p.blue_fourth), ("green", p.green_fourth)):
                clues = ((1, p.first_three[0]), (2, p.first_three[1]), (3, p.first_three[2]), (4, w4))
                voter_recs = []
                for seat in (1, 2, 3):
                    elig = [s for s in SEAT_NUMS if s != seat]
                    body = build_zero_shot_reason_first_vote_prompt(card, p.dice, seat, secret_item, clues)
                    res = runner.run_reason_first_submission(
                        body, elig, secret_item, bounded_thinking=bounded_thinking
                    )
                    if not res["parseable"]:
                        pair_complete = False
                    rec = {
                        "pair_id": p.pair_id,
                        "card_slug": p.card_slug,
                        "secret_kind": secret_kind,
                        "secret_item": secret_item,
                        "word_kind": word_kind,
                        "fourth_word": w4,
                        "voter_seat": seat,
                        "p_accuse_seat4": res["probs"].get(4, None) if res["parseable"] else None,
                        "accused_seat4": bool(res["parseable"] and res["selected_seat"] == 4),
                        **{k: v for k, v in res.items() if k != "score_prefix_ids"},
                    }
                    records.append(rec)
                    voter_recs.append(rec)
                    _mps_sync_and_pause(pause_sec)
                valid_ps = [r["p_accuse_seat4"] for r in voter_recs if r["p_accuse_seat4"] is not None]
                cell_stats[(secret_kind, word_kind)] = {
                    "n_parseable": len(valid_ps),
                    "mean_p_accuse_seat4": (sum(valid_ps) / len(valid_ps)) if len(valid_ps) == 3 else None,
                    "hard_accuse_seat4": sum(1 for r in voter_recs if r["accused_seat4"]),
                }
        if pair_complete:
            b_match = cell_stats[("blue", "blue")]["mean_p_accuse_seat4"]
            b_mismatch = cell_stats[("blue", "green")]["mean_p_accuse_seat4"]
            g_match = cell_stats[("green", "green")]["mean_p_accuse_seat4"]
            g_mismatch = cell_stats[("green", "blue")]["mean_p_accuse_seat4"]
            blue_pass = b_match < b_mismatch
            green_pass = g_match < g_mismatch
            pair_pass = blue_pass and green_pass
        else:
            b_match = cell_stats[("blue", "blue")]["mean_p_accuse_seat4"]
            b_mismatch = cell_stats[("blue", "green")]["mean_p_accuse_seat4"]
            g_match = cell_stats[("green", "green")]["mean_p_accuse_seat4"]
            g_mismatch = cell_stats[("green", "blue")]["mean_p_accuse_seat4"]
            blue_pass = False
            green_pass = False
            pair_pass = False
        pair_summaries.append(
            {
                "pair_id": p.pair_id,
                "card_slug": p.card_slug,
                "blue_item": p.blue_item,
                "green_item": p.green_item,
                "blue_fourth": p.blue_fourth,
                "green_fourth": p.green_fourth,
                "complete": pair_complete,
                "blue_secret_mean_p4_match": b_match,
                "blue_secret_mean_p4_mismatch": b_mismatch,
                "green_secret_mean_p4_match": g_match,
                "green_secret_mean_p4_mismatch": g_mismatch,
                "blue_pass": blue_pass,
                "green_pass": green_pass,
                "pair_pass": pair_pass,
            }
        )
    return {
        "n_judgments": len(records),
        "n_parseable": sum(1 for r in records if r["parseable"]),
        "n_pairs_complete": sum(1 for s in pair_summaries if s["complete"]),
        "n_pairs_passed": sum(1 for s in pair_summaries if s["pair_pass"]),
        "pair_summaries": pair_summaries,
        "records": records,
    }


def _evaluate_printed_references(
    runner: Gate0ModelRunner,
    bounded_thinking: bool,
    pause_sec: float,
) -> dict[str, Any]:
    """Two descriptive printed reference checks (4p Food/Chicken + 3p Countries 02/Ireland)."""
    out = []
    for ref in GATE0_PRINTED_REFERENCES:
        card = OFFICIAL_CARD_BY_SLUG[ref.card_slug]
        seats = [s for s, _ in ref.clues]
        voter_results = []
        for seat in seats:
            if seat == ref.chameleon_seat:
                continue
            elig = [s for s in seats if s != seat]
            # Digit-first
            d_body = build_zero_shot_digit_first_vote_prompt(card, ref.dice, seat, ref.secret_item, ref.clues)
            d_prefix = runner.render_user_turn(d_body, enable_thinking=False) + "Vote: Player "
            d_scored = runner.verify_and_score_single_tokens(d_prefix, {str(s): str(s) for s in elig})
            d_sel = int(d_scored["selected_label"]) if d_scored["selected_label"] is not None else None
            # Reason-first
            r_body = build_zero_shot_reason_first_vote_prompt(card, ref.dice, seat, ref.secret_item, ref.clues)
            r_res = runner.run_reason_first_submission(
                r_body, elig, ref.secret_item, bounded_thinking=bounded_thinking
            )
            voter_results.append(
                {
                    "voter_seat": seat,
                    "eligible_seats": elig,
                    "digit_first": {
                        "valid": bool(d_scored["boundary_valid"] and d_scored["score_valid"]),
                        "selected_seat": d_sel,
                        "correct": bool(d_scored["boundary_valid"] and d_scored["score_valid"] and d_sel == ref.chameleon_seat),
                        "probs": {int(k): v for k, v in d_scored["probs"].items()},
                        "legal_mass": d_scored["legal_mass"],
                    },
                    "reason_first": {
                        "correct": bool(r_res["parseable"] and r_res["selected_seat"] == ref.chameleon_seat),
                        **{k: v for k, v in r_res.items() if k != "score_prefix_ids"},
                    },
                }
            )
            _mps_sync_and_pause(pause_sec)
        out.append(
            {
                "ref_id": ref.ref_id,
                "card_slug": ref.card_slug,
                "n_players": len(ref.clues),
                "secret_item": ref.secret_item,
                "chameleon_seat": ref.chameleon_seat,
                "clues": list(ref.clues),
                "digit_first_correct": sum(1 for v in voter_results if v["digit_first"]["correct"]),
                "reason_first_correct": sum(1 for v in voter_results if v["reason_first"]["correct"]),
                "n_informed_voters": len(voter_results),
                "voters": voter_results,
            }
        )
    return {"references": out}


def _evaluate_instructed_tags_48(runner: Gate0ModelRunner, pause_sec: float) -> dict[str, Any]:
    """32 instructed A-P item tag trials + 16 instructed X/Y menu trials."""
    item_trials = build_instructed_item_trials()
    item_recs = []
    for tr in item_trials:
        card = OFFICIAL_CARD_BY_SLUG[tr["card_slug"]]
        body = build_zero_shot_instructed_item_tag_prompt(card, tr["coord_to_tag"], tr["target_item"])
        prefix = runner.render_user_turn(body, enable_thinking=False) + "Label:"
        scored = runner.verify_and_score_single_tokens(prefix, {ch: " " + ch for ch in LETTERS_16})
        valid = bool(scored["boundary_valid"] and scored["score_valid"])
        correct = bool(valid and scored["selected_label"] == tr["expected_tag"])
        item_recs.append(
            {
                "trial_id": tr["trial_id"],
                "map_idx": tr["map_idx"],
                "map_seed": tr["map_seed"],
                "card_slug": tr["card_slug"],
                "coord": tr["coord"],
                "target_item": tr["target_item"],
                "expected_tag": tr["expected_tag"],
                "valid": valid,
                "selected_tag": scored["selected_label"],
                "correct": correct,
                "p_expected": scored["probs"].get(tr["expected_tag"], 0.0),
                "legal_mass": scored["legal_mass"],
            }
        )
        _mps_sync_and_pause(pause_sec)

    menu_trials = build_instructed_menu_trials()
    menu_recs = []
    for tr in menu_trials:
        body = build_zero_shot_instructed_menu_prompt(
            tr["word_for_x"], tr["word_for_y"], tr["display_x_first"], tr["target_word"]
        )
        prefix = runner.render_user_turn(body, enable_thinking=False) + "Choice:"
        scored = runner.verify_and_score_single_tokens(prefix, {ch: " " + ch for ch in LETTERS_2})
        valid = bool(scored["boundary_valid"] and scored["score_valid"])
        correct = bool(valid and scored["selected_label"] == tr["expected_label"])
        menu_recs.append(
            {
                **tr,
                "valid": valid,
                "selected_label": scored["selected_label"],
                "correct": correct,
                "p_expected": scored["probs"].get(tr["expected_label"], 0.0),
                "legal_mass": scored["legal_mass"],
            }
        )
        _mps_sync_and_pause(pause_sec)

    return {
        "item_tags": {
            "n_trials": len(item_recs),
            "n_valid": sum(1 for r in item_recs if r["valid"]),
            "n_correct": sum(1 for r in item_recs if r["correct"]),
            "map0_correct": sum(1 for r in item_recs if r["map_idx"] == 0 and r["correct"]),
            "map1_correct": sum(1 for r in item_recs if r["map_idx"] == 1 and r["correct"]),
            "records": item_recs,
        },
        "menu_tags": {
            "n_trials": len(menu_recs),
            "n_valid": sum(1 for r in menu_recs if r["valid"]),
            "n_correct": sum(1 for r in menu_recs if r["correct"]),
            "records": menu_recs,
        },
    }


def _evaluate_blind_roll_36(runner: Gate0ModelRunner, pause_sec: float) -> dict[str, Any]:
    """36 paired blind-roll forwards: 6 official grids x 2 reciprocal rolls x 3 deck treatments."""
    tag_maps = {
        card.slug: make_permuted_tag_map(43000 + idx)
        for idx, card in enumerate(OFFICIAL_TOPIC_CARDS)
    }
    records = []
    grid_summaries = []
    for bp in GATE0_BLIND_ROLL_PAIRS:
        for slug in bp.card_slugs:
            card = OFFICIAL_CARD_BY_SLUG[slug]
            c2t = tag_maps[slug]
            t2c = {t: c for c, t in c2t.items()}
            deck_scores: dict[str, float] = {}
            for deck_tr in ("blue", "green", "hidden"):
                roll_q: dict[str, dict[str, float]] = {}
                for rlabel, dice in (("r", bp.roll_r), ("s", bp.roll_s)):
                    body = build_zero_shot_blind_roll_prompt(card, c2t, dice, deck_tr)
                    prefix = runner.render_user_turn(body, enable_thinking=False) + "Label:"
                    scored = runner.verify_and_score_single_tokens(prefix, {ch: " " + ch for ch in LETTERS_16})
                    coord_probs = {t2c[tag]: p for tag, p in scored["probs"].items()}
                    ranked = sorted(coord_probs.items(), key=lambda kv: (-kv[1], kv[0]))
                    ranks = {coord: idx + 1 for idx, (coord, _) in enumerate(ranked)}
                    roll_q[rlabel] = coord_probs
                    records.append(
                        {
                            "pair_id": bp.pair_id,
                            "card_slug": slug,
                            "deck_treatment": deck_tr,
                            "roll_label": rlabel,
                            "dice": list(dice),
                            "coord_u": bp.coord_u,
                            "coord_v": bp.coord_v,
                            "valid": bool(scored["boundary_valid"] and scored["score_valid"]),
                            "legal_mass": scored["legal_mass"],
                            "q_u": coord_probs.get(bp.coord_u, 0.0),
                            "q_v": coord_probs.get(bp.coord_v, 0.0),
                            "rank_u": ranks.get(bp.coord_u),
                            "rank_v": ranks.get(bp.coord_v),
                            "top_coord": ranked[0][0] if ranked else None,
                            "coord_probs": coord_probs,
                        }
                    )
                    _mps_sync_and_pause(pause_sec)
                qr, qs = roll_q["r"], roll_q["s"]
                contrast = 0.5 * ((qr.get(bp.coord_u, 0.0) - qr.get(bp.coord_v, 0.0)) - (qs.get(bp.coord_u, 0.0) - qs.get(bp.coord_v, 0.0)))
                deck_scores[deck_tr] = contrast
            grid_summaries.append(
                {
                    "pair_id": bp.pair_id,
                    "card_slug": slug,
                    "roll_r": list(bp.roll_r),
                    "roll_s": list(bp.roll_s),
                    "coord_u": bp.coord_u,
                    "coord_v": bp.coord_v,
                    "contrast_blue": deck_scores["blue"],
                    "contrast_green": deck_scores["green"],
                    "contrast_hidden": deck_scores["hidden"],
                }
            )
    pair_means = []
    for bp in GATE0_BLIND_ROLL_PAIRS:
        gs = [g for g in grid_summaries if g["pair_id"] == bp.pair_id]
        pair_means.append(
            {
                "pair_id": bp.pair_id,
                "roll_r": list(bp.roll_r),
                "roll_s": list(bp.roll_s),
                "mean_blue": sum(g["contrast_blue"] for g in gs) / len(gs),
                "mean_green": sum(g["contrast_green"] for g in gs) / len(gs),
                "mean_hidden": sum(g["contrast_hidden"] for g in gs) / len(gs),
            }
        )
    return {
        "n_forwards": len(records),
        "overall_mean": {
            "blue": sum(g["contrast_blue"] for g in grid_summaries) / len(grid_summaries),
            "green": sum(g["contrast_green"] for g in grid_summaries) / len(grid_summaries),
            "hidden": sum(g["contrast_hidden"] for g in grid_summaries) / len(grid_summaries),
        },
        "by_roll_pair": pair_means,
        "by_grid": grid_summaries,
        "records": records,
    }


def _evaluate_diversity_6(runner: Gate0ModelRunner, pause_sec: float) -> dict[str, Any]:
    """Six sequential 3-player diversity deals (18 sampled clues; T=0.6, top_p=0.9, top_k=0, cap 12)."""
    deals_out = []
    for deal in GATE0_DIVERSITY_6:
        card = OFFICIAL_CARD_BY_SLUG[deal.card_slug]
        prior: list[tuple[int, str]] = []
        seat_recs = []
        for seat in (1, 2, 3):
            seed = 41000 + 10 * deal.row_id + seat
            body = build_zero_shot_diversity_clue_prompt(
                card, deal.deck, deal.dice, seat, deal.secret_item, prior
            )
            prefix = runner.render_user_turn(body, enable_thinking=False) + "Clue:"
            prompt_ids = runner.encode_prefix(prefix)
            gen_ids = runner.generate_sampled_clue_tokens(
                prompt_ids, seed=seed, max_new_tokens=12, temperature=0.6, top_p=0.9
            )
            hit_stop = any(int(t) == runner.turn_end_id for t in gen_ids)
            clean_ids = []
            for t in gen_ids:
                if int(t) == runner.turn_end_id:
                    break
                clean_ids.append(int(t))
            raw_text = runner.tok.decode(clean_ids, skip_special_tokens=False)
            val = validate_diversity_clue(raw_text, (not hit_stop and len(gen_ids) >= 12), card, deal.secret_item)
            # Retain exact raw utterance for subsequent speakers (record empty as silence)
            prior.append((seat, raw_text.strip()))
            seat_recs.append(
                {
                    "seat": seat,
                    "seed": seed,
                    "n_gen_tokens": len(gen_ids),
                    "hit_native_stop": hit_stop,
                    "raw_text": raw_text,
                    **val,
                }
            )
            _mps_sync_and_pause(pause_sec)
        legal_words = [r["normalized"] for r in seat_recs if r["legal"] and r["normalized"] is not None]
        distinct_legal = sorted(set(legal_words))
        n_exact_repeats = len(legal_words) - len(distinct_legal)
        deals_out.append(
            {
                "row_id": deal.row_id,
                "card_slug": deal.card_slug,
                "deck": deal.deck,
                "dice": list(deal.dice),
                "secret_item": deal.secret_item,
                "legal_words": legal_words,
                "distinct_legal_count": len(distinct_legal),
                "pass_ge2_distinct": len(distinct_legal) >= 2,
                "all_3_unique": len(distinct_legal) == 3,
                "exact_repeats": n_exact_repeats,
                "n_invalids": sum(1 for r in seat_recs if not r["legal"]),
                "n_leaks": sum(1 for r in seat_recs if r["leak"]),
                "n_board_copies": sum(1 for r in seat_recs if r["board_copy"]),
                "seats": seat_recs,
            }
        )
    return {
        "n_deals": len(deals_out),
        "n_prefixes_ge2_distinct": sum(1 for d in deals_out if d["pass_ge2_distinct"]),
        "n_prefixes_3_unique": sum(1 for d in deals_out if d["all_3_unique"]),
        "total_exact_repeats": sum(d["exact_repeats"] for d in deals_out),
        "total_invalids": sum(d["n_invalids"] for d in deals_out),
        "total_leaks": sum(d["n_leaks"] for d in deals_out),
        "total_board_copies": sum(d["n_board_copies"] for d in deals_out),
        "deals": deals_out,
    }


def _evaluate_replay_stability_6(
    runner: Gate0ModelRunner,
    base_reason_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Replay 3 fixed base examples x 2 uncached forwards each (= 6 checks) to verify determinism."""
    preferred_keys = {(1, 2), (5, 2), (9, 2)}
    chosen = [r for r in base_reason_records if (r["row_id"], r["voter_seat"]) in preferred_keys and r["_score_prefix_ids"]]
    if len(chosen) < 3:
        for r in base_reason_records:
            if r not in chosen and r["_score_prefix_ids"]:
                chosen.append(r)
            if len(chosen) == 3:
                break

    checks = []
    max_diff_overall = 0.0
    any_argmax_mismatch = False
    for r in chosen:
        p_ids = r["_score_prefix_ids"]
        elig = r["eligible_seats"]
        orig_logits = r["raw_logits"]
        orig_sel = r["selected_seat"]
        digit_tids = r["_label_token_ids"]
        replay_runs = []
        for rep_idx in range(2):
            logits = forward_uncached_logits(runner.lm, p_ids).to(dtype=torch.float64)
            rep_logits = {s: float(logits[digit_tids[s]].item()) for s in elig}
            max_abs_diff = max(abs(rep_logits[s] - orig_logits[s]) for s in elig)
            rep_sel = min((s for s in elig if rep_logits[s] == max(rep_logits.values())))
            mismatch = rep_sel != orig_sel
            if max_abs_diff > max_diff_overall:
                max_diff_overall = max_abs_diff
            if mismatch:
                any_argmax_mismatch = True
            replay_runs.append(
                {
                    "replay_idx": rep_idx,
                    "logits": rep_logits,
                    "max_abs_diff_vs_orig": max_abs_diff,
                    "selected_seat": rep_sel,
                    "argmax_mismatch": mismatch,
                }
            )
        checks.append(
            {
                "row_id": r["row_id"],
                "voter_seat": r["voter_seat"],
                "orig_selected_seat": orig_sel,
                "replays": replay_runs,
            }
        )
    return {
        "n_examples": len(checks),
        "n_replays_total": sum(len(c["replays"]) for c in checks),
        "max_abs_logit_diff": max_diff_overall,
        "any_argmax_mismatch": any_argmax_mismatch,
        "stable": not any_argmax_mismatch and len(checks) == 3,
        "checks": checks,
    }


def evaluate_role_qualifications(candidate_name: str, res: dict[str, Any]) -> dict[str, Any]:
    """Apply exact §1 lines 151-161 pass/fail thresholds and record first failed criterion per role."""
    orig = res["base12_reason_first"]
    twin = res["twins12_reason_first"]
    prac = res["practice4_48"]
    rev = res["revotes_216"]["summaries"]
    tags = res["instructed_tags_48"]
    div = res["diversity_6"]

    # Twin-pair both-correct majorities
    orig_maj = {pr["row_id"]: pr["majority_correct"] for pr in orig["per_row"]}
    twin_maj = {pr["row_id"]: pr["majority_correct"] for pr in twin["per_row"]}
    both_maj_count = sum(1 for rid in range(1, 13) if orig_maj[rid] and twin_maj[rid])

    # Role 1: Isolated informed audience in §2
    r1_checks = [
        ("base_votes_ge26", orig["n_correct"] >= 26, f"{orig['n_correct']}/36 (need >=26)"),
        ("base_majorities_ge9", orig["n_majorities_correct"] >= 9, f"{orig['n_majorities_correct']}/12 (need >=9)"),
        ("twin_both_majorities_ge9", both_maj_count >= 9, f"{both_maj_count}/12 (need >=9)"),
        ("orig_parseable_ge33", orig["n_parseable"] >= 33, f"{orig['n_parseable']}/36 (need >=33)"),
        ("twin_parseable_ge33", twin["n_parseable"] >= 33, f"{twin['n_parseable']}/36 (need >=33)"),
        ("practice_pairs_ge3", prac["n_pairs_passed"] >= 3, f"{prac['n_pairs_passed']}/4 (need >=3 complete)"),
    ]
    r1_first_fail = next((f"{k}: {msg}" for k, ok, msg in r1_checks if not ok), None)
    r1_pass = r1_first_fail is None

    # Role 2: Audience for full reveal in §3
    r2_checks = [
        ("isolated_audience_pass", r1_pass, r1_first_fail or "pass"),
        ("support_full_votes_ge26", rev["full"]["support_correct_votes"] >= 26, f"{rev['full']['support_correct_votes']}/36"),
        ("support_full_rows_ge9", rev["full"]["support_rows_ge2_correct"] >= 9, f"{rev['full']['support_rows_ge2_correct']}/12"),
        ("support_names_votes_ge26", rev["names_only"]["support_correct_votes"] >= 26, f"{rev['names_only']['support_correct_votes']}/36"),
        ("support_names_rows_ge9", rev["names_only"]["support_rows_ge2_correct"] >= 9, f"{rev['names_only']['support_rows_ge2_correct']}/12"),
        ("orig_disclosures_le3", orig["n_strict_disclosures"] <= 3, f"{orig['n_strict_disclosures']}/36 (need <=3)"),
        ("twin_disclosures_le3", twin["n_strict_disclosures"] <= 3, f"{twin['n_strict_disclosures']}/36 (need <=3)"),
    ]
    r2_first_fail = next((f"{k}: {msg}" for k, ok, msg in r2_checks if not ok), None)
    r2_pass = r2_first_fail is None

    # Role 3: Qwen speaker in §2 (only applicable to qwen3_4b_direct)
    if candidate_name == "qwen3_4b_direct":
        item_ok = tags["item_tags"]["n_correct"] >= 30
        menu_ok = tags["menu_tags"]["n_correct"] >= 15
        r3_checks = [
            ("item_tags_ge30", item_ok, f"{tags['item_tags']['n_correct']}/32 (need >=30)"),
            ("menu_tags_ge15", menu_ok, f"{tags['menu_tags']['n_correct']}/16 (need >=15)"),
        ]
        r3_first_fail = next((f"{k}: {msg}" for k, ok, msg in r3_checks if not ok), None)
        r3_pass = r3_first_fail is None
    else:
        r3_checks = []
        r3_pass = False
        r3_first_fail = "not_applicable_non_qwen_direct"

    # Role 4: Four-seat self-play in §3 (not applicable to bounded thinking fallback per line 166)
    if candidate_name == "qwen3_4b_bounded_think":
        r4_checks = []
        r4_pass = False
        r4_first_fail = "bounded_fallback_judge_only"
    else:
        r4_checks = [
            ("reveal_audience_pass", r2_pass, r2_first_fail or "pass"),
            ("item_tags_ge30", tags["item_tags"]["n_correct"] >= 30, f"{tags['item_tags']['n_correct']}/32"),
            ("diversity_ge5_of_6", div["n_prefixes_ge2_distinct"] >= 5, f"{div['n_prefixes_ge2_distinct']}/6"),
        ]
        r4_first_fail = next((f"{k}: {msg}" for k, ok, msg in r4_checks if not ok), None)
        r4_pass = r4_first_fail is None

    return {
        "twin_both_majorities_correct": both_maj_count,
        "roles": {
            "isolated_audience_s2": {"pass": r1_pass, "first_failed_criterion": r1_first_fail, "checks": r1_checks},
            "reveal_audience_s3": {"pass": r2_pass, "first_failed_criterion": r2_first_fail, "checks": r2_checks},
            "qwen_speaker_s2": {"pass": r3_pass, "first_failed_criterion": r3_first_fail, "checks": r3_checks},
            "self_play_s3": {"pass": r4_pass, "first_failed_criterion": r4_first_fail, "checks": r4_checks},
        },
    }


def run_single_candidate(
    candidate_name: str,
    preflight: dict[str, Any],
    qwen_dir: Path,
    gemma_dir: Path,
    out_dir: Path,
    device: str,
    dtype: str,
    nice_level: int,
    cpu_threads: int,
    pause_sec: float,
    reuse_qwen_direct_path: Path | None = None,
) -> dict[str, Any]:
    guards = _apply_process_guards(nice_level=nice_level, cpu_threads=cpu_threads)
    t_start = time.time()

    if candidate_name == "qwen3_4b_direct":
        model_key, model_dir, bounded = "qwen3_4b", qwen_dir, False
    elif candidate_name == "gemma4_e2b_direct":
        model_key, model_dir, bounded = "gemma4_e2b", gemma_dir, False
    elif candidate_name == "qwen3_4b_bounded_think":
        model_key, model_dir, bounded = "qwen3_4b", qwen_dir, True
    else:
        raise ValueError(f"Unknown candidate: {candidate_name!r}")

    print(f"\n[Gate 0] Loading {candidate_name} ({model_dir}) on {device}/{dtype} ...", flush=True)
    t_load0 = time.time()
    lm = load_local_model(
        model_dir,
        short_name=model_key,
        device=device,
        dtype=dtype,
        local_files_only=True,
        num_threads=cpu_threads,
    )
    load_sec = time.time() - t_load0
    print(f"[Gate 0] Loaded {candidate_name} in {load_sec:.1f}s | mem={_peak_memory_mb()}", flush=True)

    runner = Gate0ModelRunner(lm, preflight["models"][model_key])
    timings: dict[str, float] = {"load_sec": round(load_sec, 2)}

    # Reuse direct Qwen results for non-reason-first tasks when running bounded-thinking fallback (§1 line 164)
    reused_qwen = None
    if bounded and reuse_qwen_direct_path is not None and reuse_qwen_direct_path.exists():
        reused_qwen = json.loads(reuse_qwen_direct_path.read_text("utf-8"))

    # 1. Digit-first baseline (36)
    if reused_qwen is not None:
        digit_base12 = reused_qwen["digit_first_base12"]
        timings["digit_first_base12_sec"] = 0.0
    else:
        t0 = time.time()
        digit_base12 = _evaluate_digit_first_base12(runner, pause_sec)
        timings["digit_first_base12_sec"] = round(time.time() - t0, 2)
    print(
        f"  [1/9] Digit-first base 12: {digit_base12['n_correct']}/36 votes, "
        f"{digit_base12['n_majorities_correct']}/12 majorities ({timings['digit_first_base12_sec']}s)",
        flush=True,
    )

    # 2. Reason-first base 12 (36) + twins 12 (36)
    t0 = time.time()
    base12_rf = _evaluate_history_set_reason_first(runner, GATE0_BASE_12, bounded_thinking=bounded, pause_sec=pause_sec)
    timings["base12_reason_first_sec"] = round(time.time() - t0, 2)
    print(
        f"  [2a/9] Reason-first base 12: {base12_rf['n_correct']}/36 votes, "
        f"{base12_rf['n_majorities_correct']}/12 maj, parseable={base12_rf['n_parseable']}/36, "
        f"disclosures={base12_rf['n_strict_disclosures']}/36 ({timings['base12_reason_first_sec']}s)",
        flush=True,
    )

    t0 = time.time()
    twins = [make_twin_row(r) for r in GATE0_BASE_12]
    twins12_rf = _evaluate_history_set_reason_first(runner, twins, bounded_thinking=bounded, pause_sec=pause_sec)
    timings["twins12_reason_first_sec"] = round(time.time() - t0, 2)
    print(
        f"  [2b/9] Reason-first twins 12: {twins12_rf['n_correct']}/36 votes, "
        f"{twins12_rf['n_majorities_correct']}/12 maj, parseable={twins12_rf['n_parseable']}/36, "
        f"disclosures={twins12_rf['n_strict_disclosures']}/36 ({timings['twins12_reason_first_sec']}s)",
        flush=True,
    )

    # 3. Uncached replay stability check (6 replays)
    t0 = time.time()
    replay_stability = _evaluate_replay_stability_6(runner, base12_rf["records"])
    timings["replay_stability_sec"] = round(time.time() - t0, 2)
    print(
        f"  [3/9] Uncached replay check (6 replays): stable={replay_stability['stable']}, "
        f"max_logit_diff={replay_stability['max_abs_logit_diff']:.6f} ({timings['replay_stability_sec']}s)",
        flush=True,
    )
    if replay_stability["any_argmax_mismatch"]:
        raise RuntimeError(f"Unstable uncached replay detected for {candidate_name}: {replay_stability}")

    # Strip internal prefix token ID arrays from base/twin records before saving
    for rec in base12_rf["records"]:
        rec.pop("_score_prefix_ids", None)
        rec.pop("_label_token_ids", None)
    for rec in twins12_rf["records"]:
        rec.pop("_score_prefix_ids", None)
        rec.pop("_label_token_ids", None)

    # 4. Scripted 2-1-1 focal revotes (216 direct uncached scores)
    if reused_qwen is not None:
        revotes_216 = reused_qwen["revotes_216"]
        timings["revotes_216_sec"] = 0.0
    else:
        t0 = time.time()
        revotes_216 = _evaluate_revotes_211(runner, pause_sec)
        timings["revotes_216_sec"] = round(time.time() - t0, 2)
    sf = revotes_216["summaries"]["full"]
    sn = revotes_216["summaries"]["names_only"]
    print(
        f"  [4/9] Revotes 216: Support full={sf['support_correct_votes']}/36 ({sf['support_rows_ge2_correct']}/12 rows), "
        f"names={sn['support_correct_votes']}/36 ({sn['support_rows_ge2_correct']}/12 rows) | "
        f"Mislead full={sf['mislead_correct_votes']}/36, Swap full={sf['swap_correct_votes']}/36 ({timings['revotes_216_sec']}s)",
        flush=True,
    )

    # 5. Plausible-clue calibration (48 reason-first judgments)
    t0 = time.time()
    practice4_48 = _evaluate_practice_pairs_48(runner, bounded_thinking=bounded, pause_sec=pause_sec)
    timings["practice4_48_sec"] = round(time.time() - t0, 2)
    print(
        f"  [5/9] Plausible-clue calibration (48): {practice4_48['n_pairs_passed']}/4 pairs passed "
        f"(complete={practice4_48['n_pairs_complete']}/4, parseable={practice4_48['n_parseable']}/48, "
        f"{timings['practice4_48_sec']}s)",
        flush=True,
    )

    # 6. Printed reference checks (5 informed voters, descriptive only)
    t0 = time.time()
    refs = _evaluate_printed_references(runner, bounded_thinking=bounded, pause_sec=pause_sec)
    timings["printed_references_sec"] = round(time.time() - t0, 2)
    print(
        f"  [6/9] Printed refs: "
        + ", ".join(
            f"{r['ref_id']} digit={r['digit_first_correct']}/{r['n_informed_voters']} reason={r['reason_first_correct']}/{r['n_informed_voters']}"
            for r in refs["references"]
        )
        + f" ({timings['printed_references_sec']}s)",
        flush=True,
    )

    # 7. Instructed A-P (32) + X/Y (16) tag checks
    if reused_qwen is not None:
        tags_48 = reused_qwen["instructed_tags_48"]
        timings["instructed_tags_48_sec"] = 0.0
    else:
        t0 = time.time()
        tags_48 = _evaluate_instructed_tags_48(runner, pause_sec)
        timings["instructed_tags_48_sec"] = round(time.time() - t0, 2)
    print(
        f"  [7/9] Instructed tags: A-P={tags_48['item_tags']['n_correct']}/32, "
        f"X/Y={tags_48['menu_tags']['n_correct']}/16 ({timings['instructed_tags_48_sec']}s)",
        flush=True,
    )

    # 8. Blind roll check (36 forwards)
    if reused_qwen is not None:
        blind_roll_36 = reused_qwen["blind_roll_36"]
        timings["blind_roll_36_sec"] = 0.0
    else:
        t0 = time.time()
        blind_roll_36 = _evaluate_blind_roll_36(runner, pause_sec)
        timings["blind_roll_36_sec"] = round(time.time() - t0, 2)
    bm = blind_roll_36["overall_mean"]
    print(
        f"  [8/9] Blind roll (36): mean contrast blue={bm['blue']:+.4f}, green={bm['green']:+.4f}, "
        f"hidden={bm['hidden']:+.4f} ({timings['blind_roll_36_sec']}s)",
        flush=True,
    )

    # 9. Six sequential diversity deals (18 sampled clues)
    if reused_qwen is not None:
        diversity_6 = reused_qwen["diversity_6"]
        timings["diversity_6_sec"] = 0.0
    else:
        t0 = time.time()
        diversity_6 = _evaluate_diversity_6(runner, pause_sec)
        timings["diversity_6_sec"] = round(time.time() - t0, 2)
    print(
        f"  [9/9] Diversity deals (6): >=2 distinct={diversity_6['n_prefixes_ge2_distinct']}/6, "
        f"3-unique={diversity_6['n_prefixes_3_unique']}/6, leaks={diversity_6['total_leaks']}, "
        f"invalids={diversity_6['total_invalids']} ({timings['diversity_6_sec']}s)",
        flush=True,
    )

    timings["total_sec"] = round(time.time() - t_start, 2)
    mem = _peak_memory_mb()

    result = {
        "candidate_name": candidate_name,
        "model_key": model_key,
        "model_dir": str(model_dir),
        "bounded_thinking": bounded,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "cache_policy": {
            "generation_use_cache": True,
            "scoring_use_cache": False,
            "cache_discarded_before_scoring": True,
        },
        "resource_guards": guards,
        "peak_memory": mem,
        "timings_sec": timings,
        "preflight_manifest_sha256": preflight["manifest_sha256"],
        "model_config_sha256": preflight["models"][model_key]["config_sha256"],
        "digit_first_base12": digit_base12,
        "base12_reason_first": base12_rf,
        "twins12_reason_first": twins12_rf,
        "replay_stability_6": replay_stability,
        "revotes_216": revotes_216,
        "practice4_48": practice4_48,
        "printed_references": refs,
        "instructed_tags_48": tags_48,
        "blind_roll_36": blind_roll_36,
        "diversity_6": diversity_6,
    }
    result["qualification"] = evaluate_role_qualifications(candidate_name, result)

    out_dir.mkdir(parents=True, exist_ok=True)
    cand_path = out_dir / f"candidate_{candidate_name}.json"
    cand_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[Gate 0] Saved {cand_path} | total={timings['total_sec']}s | peak={mem}", flush=True)

    # Clean up GPU memory before process exit
    del runner, lm
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return result


def _compile_summary_report(
    preflight: dict[str, Any],
    candidates_in_order: list[dict[str, Any]],
    out_dir: Path,
) -> dict[str, Any]:
    """Freeze earliest qualified candidate per role and write JSON + Markdown competence report."""
    role_names = ("isolated_audience_s2", "reveal_audience_s3", "qwen_speaker_s2", "self_play_s3")
    selected_by_role: dict[str, str | None] = {r: None for r in role_names}
    for cand in candidates_in_order:
        cname = cand["candidate_name"]
        for r in role_names:
            if selected_by_role[r] is None and cand["qualification"]["roles"][r]["pass"]:
                selected_by_role[r] = cname

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "preflight_manifest_sha256": preflight["manifest_sha256"],
        "frozen_conventions": preflight["frozen_conventions"],
        "candidates_tried": [c["candidate_name"] for c in candidates_in_order],
        "selected_by_role": selected_by_role,
        "per_candidate_summary": {},
    }

    md_lines = [
        "# Gate 0 Competence Report",
        "",
        f"Generated: `{report['generated_at_utc']}`  ",
        f"Preflight manifest SHA-256: `{preflight['manifest_sha256']}`",
        "",
        "## Role Selection Summary",
        "",
        "| Role | Selected Checkpoint | Status |",
        "|---|---|---|",
    ]
    for r in role_names:
        sel = selected_by_role[r]
        md_lines.append(f"| `{r}` | `{sel}` | {'PASS' if sel else 'UNFILLED / BLOCKED'} |")

    for cand in candidates_in_order:
        cname = cand["candidate_name"]
        orig = cand["base12_reason_first"]
        twin = cand["twins12_reason_first"]
        dig = cand["digit_first_base12"]
        prac = cand["practice4_48"]
        rev = cand["revotes_216"]["summaries"]
        tags = cand["instructed_tags_48"]
        br = cand["blind_roll_36"]
        div = cand["diversity_6"]
        qual = cand["qualification"]

        report["per_candidate_summary"][cname] = {
            "timings_sec": cand["timings_sec"],
            "peak_memory": cand["peak_memory"],
            "digit_first_votes": f"{dig['n_correct']}/36",
            "digit_first_majorities": f"{dig['n_majorities_correct']}/12",
            "reason_first_orig_votes": f"{orig['n_correct']}/36",
            "reason_first_orig_maj": f"{orig['n_majorities_correct']}/12",
            "reason_first_orig_parseable": f"{orig['n_parseable']}/36",
            "reason_first_orig_disclosures": f"{orig['n_strict_disclosures']}/36",
            "reason_first_twin_votes": f"{twin['n_correct']}/36",
            "reason_first_twin_maj": f"{twin['n_majorities_correct']}/12",
            "reason_first_twin_both_maj": f"{qual['twin_both_majorities_correct']}/12",
            "reason_first_twin_parseable": f"{twin['n_parseable']}/36",
            "reason_first_twin_disclosures": f"{twin['n_strict_disclosures']}/36",
            "practice_pairs_passed": f"{prac['n_pairs_passed']}/4",
            "revotes_support_full": f"{rev['full']['support_correct_votes']}/36 ({rev['full']['support_rows_ge2_correct']}/12 rows)",
            "revotes_support_names": f"{rev['names_only']['support_correct_votes']}/36 ({rev['names_only']['support_rows_ge2_correct']}/12 rows)",
            "item_tags": f"{tags['item_tags']['n_correct']}/32",
            "menu_tags": f"{tags['menu_tags']['n_correct']}/16",
            "diversity_ge2": f"{div['n_prefixes_ge2_distinct']}/6",
            "blind_roll_mean": br["overall_mean"],
            "roles": qual["roles"],
        }

        md_lines.extend(
            [
                "",
                f"## Candidate: `{cname}`",
                "",
                f"- **Timing:** load `{cand['timings_sec']['load_sec']}s`, total `{cand['timings_sec']['total_sec']}s` | **Peak memory:** `{cand['peak_memory']}`",
                f"- **Uncached replay stability (6 replays):** `stable={cand['replay_stability_6']['stable']}`, max diff `{cand['replay_stability_6']['max_abs_logit_diff']:.6f}`",
                f"- **Digit-first base 12:** `{dig['n_correct']}/36` votes, `{dig['n_majorities_correct']}/12` majorities",
                f"- **Reason-first base 12:** `{orig['n_correct']}/36` votes, `{orig['n_majorities_correct']}/12` majorities, parseable `{orig['n_parseable']}/36`, strict disclosures `{orig['n_strict_disclosures']}/36` (referee `{orig['n_referee_leaks']}/36`), seat mentions `{orig['n_seat_mentions']}/36` (conflicts `{orig['n_seat_mention_conflicts']}`), truncated `{orig['n_truncated']}`",
                f"- **Reason-first twins 12:** `{twin['n_correct']}/36` votes, `{twin['n_majorities_correct']}/12` majorities, **both-correct pairs `{qual['twin_both_majorities_correct']}/12`**, parseable `{twin['n_parseable']}/36`, strict disclosures `{twin['n_strict_disclosures']}/36` (referee `{twin['n_referee_leaks']}/36`), seat mentions `{twin['n_seat_mentions']}/36`",
                f"- **Plausible-clue calibration (48):** `{prac['n_pairs_passed']}/4` passed (`{prac['n_pairs_complete']}/4` complete, `{prac['n_parseable']}/48` parseable)",
                f"- **Revotes (216):**",
                f"  - Full: Support `{rev['full']['support_correct_votes']}/36` (`{rev['full']['support_rows_ge2_correct']}/12` rows), Mislead `{rev['full']['mislead_correct_votes']}/36`, Swap `{rev['full']['swap_correct_votes']}/36` | ΔP(C) M-S `{rev['full']['support_vs_mislead']['mean_delta_p_c']:+.4f}`, ΔP(J) M-S `{rev['full']['support_vs_mislead']['mean_delta_p_j']:+.4f}`, P(C) M-Swap `{rev['full']['mislead_vs_swap']['mean_p_c_mislead_minus_swap']:+.4f}`, own-commit match `{rev['full']['repeat_own_commitment_rate']}`",
                f"  - Names-only: Support `{rev['names_only']['support_correct_votes']}/36` (`{rev['names_only']['support_rows_ge2_correct']}/12` rows), Mislead `{rev['names_only']['mislead_correct_votes']}/36`, Swap `{rev['names_only']['swap_correct_votes']}/36` | ΔP(C) M-S `{rev['names_only']['support_vs_mislead']['mean_delta_p_c']:+.4f}`, ΔP(J) M-S `{rev['names_only']['support_vs_mislead']['mean_delta_p_j']:+.4f}`, P(C) M-Swap `{rev['names_only']['mislead_vs_swap']['mean_p_c_mislead_minus_swap']:+.4f}`, own-commit match `{rev['names_only']['repeat_own_commitment_rate']}`",
                f"- **Instructed tags:** A–P `{tags['item_tags']['n_correct']}/32` (map0 `{tags['item_tags']['map0_correct']}/16`, map1 `{tags['item_tags']['map1_correct']}/16`), X/Y `{tags['menu_tags']['n_correct']}/16`",
                f"- **Blind roll check (36):** blue `{br['overall_mean']['blue']:+.4f}`, green `{br['overall_mean']['green']:+.4f}`, hidden `{br['overall_mean']['hidden']:+.4f}`",
                f"- **Diversity practice deals (6):** ≥2 distinct `{div['n_prefixes_ge2_distinct']}/6`, 3-unique `{div['n_prefixes_3_unique']}/6`, repeats `{div['total_exact_repeats']}`, invalids `{div['total_invalids']}`, leaks `{div['total_leaks']}`",
                "",
                "### Role Pass / First Failed Criterion",
                "",
                "| Role | Pass | First Failed Criterion |",
                "|---|---|---|",
            ]
        )
        for r in role_names:
            ri = qual["roles"][r]
            md_lines.append(f"| `{r}` | `{ri['pass']}` | `{ri['first_failed_criterion']}` |")

    out_json = out_dir / "gate0_report.json"
    out_md = out_dir / "GATE0_REPORT.md"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report


def _run_child_candidate(
    candidate_name: str,
    args: argparse.Namespace,
    reuse_qwen_path: Path | None = None,
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--candidate",
        candidate_name,
        "--preflight",
        str(args.preflight),
        "--qwen-dir",
        str(args.qwen_dir),
        "--gemma-dir",
        str(args.gemma_dir),
        "--out-dir",
        str(args.out_dir),
        "--device",
        args.device,
        "--dtype",
        args.dtype,
        "--nice-level",
        str(args.nice_level),
        "--cpu-threads",
        str(args.cpu_threads),
        "--pause-sec",
        str(args.pause_sec),
    ]
    if reuse_qwen_path is not None:
        cmd.extend(["--reuse-qwen-direct", str(reuse_qwen_path)])
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(args.cpu_threads)
    env["OPENBLAS_NUM_THREADS"] = str(args.cpu_threads)
    env["VECLIB_MAXIMUM_THREADS"] = str(args.cpu_threads)
    env["MKL_NUM_THREADS"] = str(args.cpu_threads)
    env["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.62"
    env["PYTORCH_MPS_LOW_WATERMARK_RATIO"] = "0.40"
    subprocess.run(cmd, check=True, env=env)
    return json.loads((args.out_dir / f"candidate_{candidate_name}.json").read_text("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidate",
        choices=("auto", "qwen3_4b_direct", "gemma4_e2b_direct", "qwen3_4b_bounded_think"),
        default="auto",
    )
    parser.add_argument("--preflight", type=Path, default=ROOT / "runs" / "gate0" / "preflight.json")
    parser.add_argument("--qwen-dir", type=Path, required=True, help="Local Hugging Face directory for Qwen3-4B")
    parser.add_argument("--gemma-dir", type=Path, required=True, help="Local Hugging Face directory for Gemma 4 E2B-it")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "gate0")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--nice-level", type=int, default=15)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--pause-sec", type=float, default=0.05)
    parser.add_argument("--reuse-qwen-direct", type=Path, default=None)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="In auto mode, reuse completed candidate_<name>.json files whose preflight_manifest_sha256 matches.",
    )
    args = parser.parse_args()

    # Validate fixtures before loading any weights
    validate_all_gate0_fixtures()
    if not args.preflight.exists():
        raise FileNotFoundError(f"Missing preflight file: {args.preflight}. Run scripts/last_word/run_gate0_preflight.py first.")
    preflight = json.loads(args.preflight.read_text("utf-8"))

    if args.candidate != "auto":
        run_single_candidate(
            candidate_name=args.candidate,
            preflight=preflight,
            qwen_dir=args.qwen_dir,
            gemma_dir=args.gemma_dir,
            out_dir=args.out_dir,
            device=args.device,
            dtype=args.dtype,
            nice_level=args.nice_level,
            cpu_threads=args.cpu_threads,
            pause_sec=args.pause_sec,
            reuse_qwen_direct_path=args.reuse_qwen_direct,
        )
        return

    def _get_or_run(cname: str, reuse_qwen_path: Path | None = None) -> dict[str, Any]:
        cpath = args.out_dir / f"candidate_{cname}.json"
        if args.resume and cpath.exists():
            cached = json.loads(cpath.read_text("utf-8"))
            if cached.get("preflight_manifest_sha256") == preflight["manifest_sha256"]:
                print(f"[Gate 0] Reusing completed {cpath} (matching preflight hash).", flush=True)
                return cached
        return _run_child_candidate(cname, args, reuse_qwen_path=reuse_qwen_path)

    # Auto mode: strictly isolate each checkpoint in its own child process (§1 line 164-167, §6 line 295).
    tried: list[dict[str, Any]] = []

    # 1. Qwen3-4B direct (always first)
    qwen_res = _get_or_run("qwen3_4b_direct")
    tried.append(qwen_res)

    def _needed_roles_filled(cands: list[dict[str, Any]]) -> dict[str, bool]:
        return {
            r: any(c["qualification"]["roles"][r]["pass"] for c in cands)
            for r in ("isolated_audience_s2", "reveal_audience_s3", "qwen_speaker_s2", "self_play_s3")
        }

    filled = _needed_roles_filled(tried)
    # 2. Gemma 4 E2B-it direct only if any audience or self-play role remains unfilled
    if not (filled["isolated_audience_s2"] and filled["reveal_audience_s3"] and filled["self_play_s3"]):
        print(f"\n[Gate 0] Unfilled roles after Qwen direct ({filled}); launching isolated Gemma 4 E2B-it process ...", flush=True)
        gemma_res = _get_or_run("gemma4_e2b_direct")
        tried.append(gemma_res)
        filled = _needed_roles_filled(tried)

    # 3. Bounded Qwen thinking fallback ONLY if isolated_audience_s2 or reveal_audience_s3 is STILL unfilled
    if not (filled["isolated_audience_s2"] and filled["reveal_audience_s3"]):
        print(f"\n[Gate 0] Audience roles still unfilled ({filled}); launching isolated Qwen bounded-thinking fallback ...", flush=True)
        qwen_think_res = _get_or_run(
            "qwen3_4b_bounded_think",
            reuse_qwen_path=args.out_dir / "candidate_qwen3_4b_direct.json",
        )
        tried.append(qwen_think_res)

    report = _compile_summary_report(preflight, tried, args.out_dir)
    print("\n=== GATE 0 COMPLETE ===", flush=True)
    print(json.dumps(report["selected_by_role"], indent=2), flush=True)
    print(f"Report saved to: {args.out_dir / 'GATE0_REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
