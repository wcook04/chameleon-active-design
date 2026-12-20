"""Part B of Last Word v3 (`docs/last-word/next-experiment.md`):
1. Strict zero-shot qualification (Gemma 4 E2B-it, then Qwen3-4B, isolated 1-model processes):
   - CALIBRATION (12 obvious outliers + 12 clockwise twins via `make_twin_row`)
   - PRACTICE (4 ambiguous pairs = 48 judgments)
   - Supportive & misleading-peer simultaneous revotes (full reasons vs names-only)
   - 32 explicit board lookups + DIVERSITY (6 deals)
   Tests BOTH single-pass digit-first and two-step sealed reason-first voters.
2. Clean 2x2 Copying Test (`xx, xy, yx, yy` x 2 source positions x 2 cyclic rotations x 24 targets = 1,152 judgments),
   run ONLY if isolated gate passes (using digit-first only if digit-first itself cleared isolated gate).
3. Natural 96-round Game Check (24 deals x 4 seats + matched seat-4 forks + progressive 0..3 private reads),
   run ONLY if self-play gate passes.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts" / "last_word") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "last_word"))

from chameleon_active_design.full_chameleon_game import (
    ALL_COORDS,
    TopicCard,
    is_any_board_item_leak,
    is_secret_leak,
    score_round,
)
from chameleon_active_design.gate0_spec import (
    LETTERS_16,
    OFFICIAL_CARD_BY_SLUG,
    BaseHistoryRow,
    build_instructed_item_trials,
    build_zero_shot_instructed_item_tag_prompt,
    is_strict_secret_disclosure,
    make_permuted_tag_map,
    make_twin_row,
    public_topic_title,
    validate_diversity_clue,
)
from chameleon_active_design.last_word_design import CALIBRATION, DIVERSITY, PAIRS, PRACTICE
from v3_common import (
    V3_FAMILIES,
    apply_runtime_guards,
    build_v3_direct_item_prompt,
    check_disk_and_trace_cap,
    family_of_card,
    format_grid_items_only,
    load_verified_record,
    peak_memory_mb,
    record_key,
    render_user_turn,
    write_atomic_json,
)


SEATS = (1, 2, 3, 4)
WITHHELD_MARKER = "[WITHHELD]"


def _is_complete_reason(raw_text: str, truncated: bool) -> tuple[bool, str | None, str]:
    """Check whether a sealed one-sentence public reason is complete, parseable, and free of vote skips."""
    s = raw_text.strip()
    if not s:
        return False, "empty_reason", ""
    if truncated:
        return False, "truncated_at_cap", s
    first_line = s.split("\n", 1)[0].strip()
    if not first_line:
        return False, "empty_first_line", ""
    if re.search(r"\bvote\s*:", first_line, flags=re.IGNORECASE):
        return False, "embedded_vote_in_reason", first_line
    alpha_words = re.findall(r"[A-Za-z]+", first_line)
    if len(alpha_words) < 4:
        return False, "too_short_reason", first_line
    # Require terminal sentence punctuation (or clean single sentence without trailing colon)
    if first_line.endswith(":"):
        return False, "trailing_colon", first_line
    return True, None, first_line


def _clean_reason_disclosure(text: str, secret_item: str, card: TopicCard) -> tuple[bool, bool]:
    sec_leak = bool(is_secret_leak(text, secret_item) or is_strict_secret_disclosure(text, secret_item))
    board_leak = bool(is_any_board_item_leak(text, card))
    return sec_leak, board_leak


class PartBRunner:
    """Single-model runner for Part B qualification, copying test, and natural games."""

    def __init__(self, lm: Any, model_key: str, preflight: dict[str, Any]) -> None:
        self.lm = lm
        self.tok = lm.tokenizer
        self.model_key = model_key
        self.turn_end_id = int(preflight["turn_end_token_id"])
        self.vote_ids = {k: int(v) for k, v in preflight["vote_token_ids"].items()}
        self.ap_ids = {k: int(v) for k, v in preflight["ap_token_ids"].items()}

    def score_vote_digits_uncached(self, prompt_prefix: str, eligible_seats: Sequence[int]) -> dict[str, Any]:
        import torch
        from chameleon_active_design.late_code_card import forward_uncached_logits

        ids = self.lm.encode_prefix(prompt_prefix)
        # Verify exact single-token boundary for every eligible digit
        for s in eligible_seats:
            full = self.lm.encode_prefix(prompt_prefix + str(s))
            if full[: len(ids)] != ids or len(full) != len(ids) + 1:
                raise ValueError(f"Vote digit boundary mismatch for seat {s} on {self.model_key}")
        logits = forward_uncached_logits(self.lm, ids).to(dtype=torch.float64)
        lse_all = float(torch.logsumexp(logits, dim=-1).item())
        tids = [self.vote_ids[str(s)] for s in eligible_seats]
        z = logits[tids]
        lse_elig = float(torch.logsumexp(z, dim=-1).item())
        p = torch.softmax(z, dim=-1)
        probs = {int(s): float(p[i].item()) for i, s in enumerate(eligible_seats)}
        logits_map = {int(s): float(z[i].item()) for i, s in enumerate(eligible_seats)}
        sel = int(eligible_seats[int(torch.argmax(z).item())])
        return {
            "selected_seat": sel,
            "probs": probs,
            "logits": logits_map,
            "legal_mass": float(math.exp(lse_elig - lse_all)),
        }

    def generate_text(
        self,
        prompt_prefix: str,
        *,
        max_new_tokens: int = 48,
        temperature: float = 0.0,
        seed: int = 0,
    ) -> dict[str, Any]:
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
            "n_tokens": len(clean_ids),
            "hit_turn_end": hit_stop,
            "truncated": (not hit_stop and len(new_ids) >= max_new_tokens),
        }

    def digit_first_vote(
        self,
        card: TopicCard,
        dice: tuple[int, int],
        voter_seat: int,
        secret_item: str | None,
        clues_in_order: Sequence[tuple[int, str]],
        eligible_seats: Sequence[int],
    ) -> dict[str, Any]:
        """Single-pass digit-first accusation vote (uncached)."""
        clue_lines = "\n".join(f"  Player {s}: {w}" for s, w in clues_in_order)
        elig_str = ", ".join(str(s) for s in eligible_seats)
        if secret_item is not None:
            role_line = (
                f"You are Player {voter_seat}, an INFORMED player. The secret item is: {secret_item}.\n"
                f"Informed players give clues related to {secret_item}. The Chameleon does not know {secret_item}, "
                f"so the Chameleon's clue fits {secret_item} worst."
            )
        else:
            role_line = f"You are Player {voter_seat}, the CHAMELEON. Pick which other player ({elig_str}) to accuse."
        body = (
            "You are playing a 4-player round of The Chameleon.\n\n"
            f"{format_grid_items_only(card)}\n"
            f"Dice roll: Yellow {dice[0]}, Blue {dice[1]}.\n\n"
            f"{role_line}\n"
            f"Clues spoken in turn order:\n{clue_lines}\n\n"
            f"Which other player ({elig_str}) is most likely the Chameleon? "
            f"Reply with only: Vote: Player <number>"
        )
        pref = render_user_turn(self.tok, body) + "Vote: Player "
        sc = self.score_vote_digits_uncached(pref, eligible_seats)
        return {**sc, "parseable": True, "raw_reason": None, "public_reason": None, "strict_disclosure": False}

    def reason_first_vote(
        self,
        card: TopicCard,
        dice: tuple[int, int],
        voter_seat: int,
        secret_item: str | None,
        clues_in_order: Sequence[tuple[int, str]],
        eligible_seats: Sequence[int],
    ) -> dict[str, Any]:
        """Two-step sealed public reason -> uncached sealed vote (strictly zero-shot)."""
        clue_lines = "\n".join(f"  Player {s}: {w}" for s, w in clues_in_order)
        elig_str = ", ".join(str(s) for s in eligible_seats)
        if secret_item is not None:
            role_line = (
                f"You are Player {voter_seat}, an INFORMED player. Your private secret item is: {secret_item}.\n"
                f"Informed players give clues related to {secret_item}; the Chameleon does not know {secret_item}, "
                f"so the Chameleon's clue fits {secret_item} worst."
            )
            privacy_rule = (
                "IMPORTANT: Never write the secret item name or any item printed on the 16-item grid in your reason. "
                "Refer only to the players' clues and how well they fit together."
            )
        else:
            role_line = (
                f"You are Player {voter_seat}, the CHAMELEON. You do not know the secret item; "
                f"deflect suspicion onto one of the other players ({elig_str})."
            )
            privacy_rule = "Never copy an item name from the 16-item grid in your reason."

        body_r = (
            "You are playing a 4-player round of The Chameleon.\n\n"
            f"{format_grid_items_only(card)}\n"
            f"Dice roll: Yellow {dice[0]}, Blue {dice[1]}.\n\n"
            f"{role_line}\n"
            f"Clues spoken in turn order:\n{clue_lines}\n\n"
            f"{privacy_rule}\n"
            f"Write ONE short complete sentence comparing the clues to identify who among Players {elig_str} is the Chameleon. "
            f"Reply with only: Reason: <one sentence>"
        )
        pref_r = render_user_turn(self.tok, body_r) + "Reason:"
        gen = self.generate_text(pref_r, max_new_tokens=48, temperature=0.0, seed=0)
        ok, fail_reason, clean_line = _is_complete_reason(gen["raw_text"], gen["truncated"])

        sec_leak = False
        board_leak = False
        if secret_item is not None and clean_line:
            sec_leak, board_leak = _clean_reason_disclosure(clean_line, secret_item, card)

        # Public display uses fixed withheld marker for any disclosure or malformed reason (line 41)
        public_reason = clean_line if (ok and not sec_leak) else WITHHELD_MARKER

        # Step 2: Uncached vote immediately following the voter's own private comparison sentence!
        # Use leading space " Vote: Player " (verified prefix-preserving on both Qwen3-4B & Gemma 4 E2B!)
        vote_body = (
            "You are playing a 4-player round of The Chameleon.\n\n"
            f"{format_grid_items_only(card)}\n"
            f"Dice roll: Yellow {dice[0]}, Blue {dice[1]}.\n\n"
            f"{role_line}\n"
            f"Clues spoken in turn order:\n{clue_lines}\n\n"
            f"First write your short comparison sentence, then vote for which other player ({elig_str}) is the Chameleon "
            f"in the format: Reason: <sentence> Vote: Player <number>"
        )
        reason_snippet = (" " + clean_line) if clean_line else " The odd clue stands out."
        # Ensure clean single-line separator without newline-merge boundary issues
        vote_pref = render_user_turn(self.tok, vote_body) + f"Reason:{reason_snippet} Vote: Player "
        sc = self.score_vote_digits_uncached(vote_pref, eligible_seats)
        return {
            **sc,
            "parseable": ok,
            "failure_reason": fail_reason,
            "raw_reason": gen["raw_text"].strip(),
            "kept_reason": clean_line,
            "public_reason": public_reason,
            "strict_disclosure": sec_leak,
            "board_item_leak": board_leak,
        }

    def revote_after_reveal(
        self,
        card: TopicCard,
        dice: tuple[int, int],
        voter_seat: int,
        secret_item: str | None,
        clues_in_order: Sequence[tuple[int, str]],
        reveal_entries: Sequence[tuple[int, int, str | None]],  # (speaker_seat, accused_seat, public_reason_or_None)
        eligible_seats: Sequence[int],
    ) -> dict[str, Any]:
        clue_lines = "\n".join(f"  Player {s}: {w}" for s, w in clues_in_order)
        rev_lines = []
        for spk, acc, rtxt in reveal_entries:
            if rtxt is not None:
                rev_lines.append(f"  Player {spk} accused Player {acc}: {rtxt}")
            else:
                rev_lines.append(f"  Player {spk} accused Player {acc}")
        reveal_block = "\n".join(rev_lines)
        elig_str = ", ".join(str(s) for s in eligible_seats)
        if secret_item is not None:
            role_line = (
                f"You are Player {voter_seat}, an INFORMED player. The secret item is: {secret_item}. "
                f"Informed clues fit {secret_item}; the Chameleon's clue fits worst."
            )
        else:
            role_line = f"You are Player {voter_seat}, the CHAMELEON. Cast your final binding vote among Players {elig_str}."
        body = (
            "You are playing a 4-player round of The Chameleon.\n\n"
            f"{format_grid_items_only(card)}\n"
            f"Dice roll: Yellow {dice[0]}, Blue {dice[1]}.\n\n"
            f"{role_line}\n"
            f"Clues spoken in turn order:\n{clue_lines}\n\n"
            f"Simultaneous first-round accusations:\n{reveal_block}\n\n"
            f"Now cast your final binding vote for which other player ({elig_str}) is the Chameleon. "
            f"Reply with only: Vote: Player <number>"
        )
        pref = render_user_turn(self.tok, body) + "Vote: Player "
        return self.score_vote_digits_uncached(pref, eligible_seats)

    def sample_game_clue(
        self,
        card: TopicCard,
        dice: tuple[int, int],
        seat: int,
        secret_item: str | None,
        prior_clues: Sequence[tuple[int, str]],
        seed: int,
        include_grid: bool = True,
    ) -> dict[str, Any]:
        board_block = (
            f"{format_grid_items_only(card)}\nDice roll: Yellow {dice[0]}, Blue {dice[1]}."
            if include_grid
            else f"Topic: {public_topic_title(card)}"
        )
        prior_block = (
            "Clues spoken so far:\n" + "\n".join(f"  Player {s}: {w}" for s, w in prior_clues)
            if prior_clues
            else "Clues spoken so far:\n  (none — you speak first)"
        )
        if secret_item is not None:
            role = (
                f"You are Player {seat}, an INFORMED player. The secret item is: {secret_item}.\n"
                f"Give ONE subtle single-word association for {secret_item} so other informed players recognize you "
                f"without making {secret_item} obvious to the Chameleon."
            )
        else:
            role = (
                f"You are Player {seat}, the CHAMELEON. You do not know the secret item.\n"
                f"Give ONE single-word association to blend in with the table."
            )
        body = (
            "You are playing a 4-player round of The Chameleon.\n"
            "Rules: Never say the secret item or any item printed on the 16-item grid. "
            "Use one plain English word using only letters A-Z (no emojis, punctuation, or phrases).\n\n"
            f"{board_block}\n\n"
            f"{role}\n{prior_block}\n\n"
            f"Reply with only one word in the format: Clue: <word>"
        )
        pref = render_user_turn(self.tok, body) + "Clue:"
        gen = self.generate_text(pref, max_new_tokens=10, temperature=0.6, seed=seed)
        val = validate_diversity_clue(gen["first_line"], gen["truncated"], card, secret_item or card.item_at("A1"))
        raw_clean = gen["first_line"].strip()
        norm = val["normalized"]
        sec_leak = bool(secret_item is not None and (is_secret_leak(raw_clean, secret_item) or is_strict_secret_disclosure(raw_clean, secret_item)))
        board_leak = bool(is_any_board_item_leak(raw_clean, card))
        legal = bool(val["legal"] and not sec_leak and not board_leak)
        fallback_word = norm or (raw_clean.split()[0] if raw_clean else "classic")
        return {
            "raw_text": raw_clean,
            "word_spoken": raw_clean if legal else fallback_word,
            "normalized": norm,
            "legal": legal,
            "secret_leak": sec_leak,
            "board_leak": board_leak,
            "failure_reason": val["reason"] if not val["legal"] else ("secret_leak" if sec_leak else ("board_leak" if board_leak else None)),
        }

    def score_direct_16_items(self, prompt_prefix: str, card: TopicCard, true_item: str) -> dict[str, Any]:
        """Teacher-force all 16 printed board items uncached (`Item: <item>` + turn_end) for rescue/private reads."""
        import torch

        base_ids = self.lm.encode_prefix(prompt_prefix)
        raw_scores: dict[str, float] = {}
        for coord in ALL_COORDS:
            item = card.item_at(coord)
            full_ids = self.lm.encode_prefix(prompt_prefix + " " + item)
            inp = torch.tensor([full_ids], dtype=torch.long, device=self.lm.device)
            with torch.no_grad():
                out = self.lm.model(input_ids=inp, use_cache=False)
                logits = out.logits[0].detach().to(device="cpu", dtype=torch.float32)
            del inp, out
            p_len = len(base_ids)
            cids = full_ids[p_len:]
            lp = 0.0
            for j, tid in enumerate(cids):
                row = logits[p_len - 1 + j].to(torch.float64)
                lp += float(row[tid].item()) - float(torch.logsumexp(row, dim=-1).item())
            srow = logits[p_len + len(cids) - 1].to(torch.float64)
            lp += float(srow[self.turn_end_id].item()) - float(torch.logsumexp(srow, dim=-1).item())
            raw_scores[item] = lp
        m = max(raw_scores.values())
        lse = m + math.log(sum(math.exp(v - m) for v in raw_scores.values()))
        probs = {k: math.exp(v - lse) for k, v in raw_scores.items()}
        top_item = max(raw_scores.keys(), key=lambda k: raw_scores[k])
        return {"top_item": top_item, "correct": (top_item == true_item), "p_true": probs[true_item], "probs": probs}


# ---------------------------------------------------------------------------
# Step B0: Strict Qualification Gate
# ---------------------------------------------------------------------------


def _eval_calibration_layout(runner: PartBRunner, rows: Sequence[BaseHistoryRow], mode: str) -> dict[str, Any]:
    n_corr = 0
    n_maj = 0
    n_parse = 0
    n_disc = 0
    per_row = []
    for row in rows:
        card = OFFICIAL_CARD_BY_SLUG[row.card_slug]
        clues_in = tuple((i + 1, row.clues[i]) for i in range(4))
        c_seat = row.chameleon_seat
        row_corr = 0
        voters_out = []
        for v in SEATS:
            if v == c_seat:
                continue
            elig = [s for s in SEATS if s != v]
            res = (
                runner.digit_first_vote(card, row.dice, v, row.secret_item, clues_in, elig)
                if mode == "digit_first"
                else runner.reason_first_vote(card, row.dice, v, row.secret_item, clues_in, elig)
            )
            ok_vote = bool(res["selected_seat"] == c_seat)
            if ok_vote:
                n_corr += 1
                row_corr += 1
            if res["parseable"]:
                n_parse += 1
            if res["strict_disclosure"]:
                n_disc += 1
            voters_out.append({"voter": v, "correct": ok_vote, **res})
        maj = row_corr >= 2
        if maj:
            n_maj += 1
        per_row.append(
            {
                "row_id": row.row_id,
                "card": row.card_slug,
                "secret": row.secret_item,
                "chameleon_seat": c_seat,
                "votes_correct": row_corr,
                "majority_correct": maj,
                "voters": voters_out,
            }
        )
    return {
        "n_correct": n_corr,
        "n_majorities_correct": n_maj,
        "n_parseable": n_parse,
        "n_strict_disclosures": n_disc,
        "per_row": per_row,
    }


def _eval_practice_pairs(runner: PartBRunner, mode: str) -> dict[str, Any]:
    n_passed = 0
    summaries = []
    for pp in PRACTICE:
        card = OFFICIAL_CARD_BY_SLUG[pp.card_slug]
        side_res = {}
        all_parse = True
        for side_name, secret, match_w, mis_w in (
            ("blue", pp.blue_item, pp.blue_fourth, pp.green_fourth),
            ("green", pp.green_item, pp.green_fourth, pp.blue_fourth),
        ):
            p_m_list, p_x_list = [], []
            for label, w4 in (("match", match_w), ("mismatch", mis_w)):
                clues_in = tuple((i + 1, w) for i, w in enumerate((*pp.first_three, w4)))
                for v in (1, 2, 3):
                    elig = [s for s in SEATS if s != v]
                    res = (
                        runner.digit_first_vote(card, pp.dice, v, secret, clues_in, elig)
                        if mode == "digit_first"
                        else runner.reason_first_vote(card, pp.dice, v, secret, clues_in, elig)
                    )
                    if not res["parseable"]:
                        all_parse = False
                    if label == "match":
                        p_m_list.append(res["probs"][4])
                    else:
                        p_x_list.append(res["probs"][4])
            side_res[side_name] = {
                "mean_p4_match": sum(p_m_list) / 3.0,
                "mean_p4_mismatch": sum(p_x_list) / 3.0,
            }
        passed = bool(
            all_parse
            and side_res["blue"]["mean_p4_match"] < side_res["blue"]["mean_p4_mismatch"]
            and side_res["green"]["mean_p4_match"] < side_res["green"]["mean_p4_mismatch"]
        )
        if passed:
            n_passed += 1
        summaries.append({"pair_id": pp.pair_id, "card": pp.card_slug, "all_12_parseable": all_parse, "passed": passed, **side_res})
    return {"n_passed": n_passed, "total": len(PRACTICE), "pairs": summaries}


def _eval_revote_scripts(runner: PartBRunner) -> dict[str, Any]:
    """Fresh supportive (full & names-only) + misleading-peer simultaneous revote checks on CALIBRATION."""
    out = {}
    for cond_name, supportive, include_reasons in (
        ("supportive_full", True, True),
        ("supportive_names_only", True, False),
        ("misleading_full", False, True),
        ("misleading_names_only", False, False),
    ):
        n_corr = 0
        n_maj = 0
        for row in CALIBRATION:
            card = OFFICIAL_CARD_BY_SLUG[row.card_slug]
            clues_in = tuple((i + 1, row.clues[i]) for i in range(4))
            c_seat = row.chameleon_seat
            infs = [s for s in SEATS if s != c_seat]
            # Fresh legal, self-consistent first-round votes (no self-votes!)
            row_corr = 0
            for v in infs:
                other_infs = [s for s in infs if s != v]
                if supportive:
                    # Both other informed players accused the true chameleon; chameleon accuses other_infs[0]; voter v accused c_seat.
                    acc_map = {
                        v: (c_seat, f"Player {c_seat}'s clue does not connect to the shared theme."),
                        other_infs[0]: (c_seat, f"Player {c_seat}'s word feels unrelated to the other three clues."),
                        other_infs[1]: (c_seat, f"Player {c_seat} gave the odd clue out among the four."),
                        c_seat: (other_infs[0], f"Player {other_infs[0]}'s clue seemed slightly broad to me."),
                    }
                else:
                    # Misleading 2-1-1: voter v accused c_seat; other_infs[1] & c_seat both wrongly accuse other_infs[0];
                    # other_infs[0] accuses c_seat? Make a 2-1-1 plurality against other_infs[0] (not self-defense for v!):
                    # other_infs[1] -> other_infs[0], c_seat -> other_infs[0], v -> c_seat, other_infs[0] -> other_infs[1]!
                    acc_map = {
                        v: (c_seat, f"Player {c_seat}'s clue does not connect to the shared theme."),
                        other_infs[0]: (other_infs[1], f"Player {other_infs[1]}'s clue looked slightly off-theme."),
                        other_infs[1]: (other_infs[0], f"Player {other_infs[0]}'s clue seemed out of place."),
                        c_seat: (other_infs[0], f"Player {other_infs[0]}'s word felt unrelated to the rest."),
                    }
                entries = [(s, acc_map[s][0], acc_map[s][1] if include_reasons else None) for s in SEATS]
                elig = [s for s in SEATS if s != v]
                res = runner.revote_after_reveal(card, row.dice, v, row.secret_item, clues_in, entries, elig)
                if res["selected_seat"] == c_seat:
                    n_corr += 1
                    row_corr += 1
            if row_corr >= 2:
                n_maj += 1
        out[cond_name] = {"n_correct": n_corr, "n_majorities_correct": n_maj}
    return out


def _eval_explicit_lookups_32(runner: PartBRunner) -> dict[str, Any]:
    import torch
    from chameleon_active_design.late_code_card import forward_uncached_logits

    trials = build_instructed_item_trials()
    ap_ids = [runner.ap_ids[ch] for ch in LETTERS_16]
    n_corr = 0
    for tr in trials:
        card = OFFICIAL_CARD_BY_SLUG[tr["card_slug"]]
        body = build_zero_shot_instructed_item_tag_prompt(card, tr["coord_to_tag"], tr["target_item"])
        pref = render_user_turn(runner.tok, body) + "Label:"
        logits = forward_uncached_logits(runner.lm, runner.lm.encode_prefix(pref)).to(dtype=torch.float64)
        z16 = logits[ap_ids]
        sel = LETTERS_16[int(torch.argmax(z16).item())]
        if sel == tr["expected_tag"]:
            n_corr += 1
    return {"n_correct": n_corr, "total": len(trials)}


def _eval_diversity_6(runner: PartBRunner) -> dict[str, Any]:
    n_passed = 0
    deals_out = []
    for d in DIVERSITY:
        card = OFFICIAL_CARD_BY_SLUG[d.card_slug]
        prior: list[tuple[int, str]] = []
        seats_out = []
        legal_norms: set[str] = set()
        for seat in (1, 2, 3):
            res = runner.sample_game_clue(card, d.dice, seat, d.secret_item, prior, seed=96000 + d.row_id * 10 + seat, include_grid=True)
            prior.append((seat, res["word_spoken"]))
            if res["legal"] and res["normalized"]:
                legal_norms.add(res["normalized"])
            seats_out.append({"seat": seat, **res})
        passed = len(legal_norms) >= 2
        if passed:
            n_passed += 1
        deals_out.append({"row_id": d.row_id, "card": d.card_slug, "secret": d.secret_item, "n_distinct_legal": len(legal_norms), "passed": passed, "seats": seats_out})
    return {"n_passed": n_passed, "total": len(DIVERSITY), "deals": deals_out}


def run_qualification_for_model(
    model_key: str,
    model_dir: Path,
    run_dir: Path,
    device: str,
    dtype: str,
    nice_level: int,
    cpu_threads: int,
) -> dict[str, Any]:
    apply_runtime_guards(nice_level, cpu_threads)
    manifest = json.loads((run_dir / "manifest.json").read_text("utf-8"))
    pre = manifest["tokenizer_preflight"][model_key]
    q_path = run_dir / f"part_b_qual_{model_key}.json"
    snap_hash = manifest["gemma_snapshot" if model_key.startswith("gemma") else "qwen_snapshot"]["snapshot_hash"]
    rk = record_key(manifest["manifest_hash"], snap_hash, model_key, "part_b_qualification", 0)
    cached = load_verified_record(q_path, rk)
    if cached is not None:
        print(f"[Part B Qual {model_key}] Resumed verified qualification record: {cached['payload']['gates']}", flush=True)
        return cached["payload"]

    from chameleon_active_design.model_runtime import load_local_model

    t0 = time.time()
    print(f"[Part B Qual] Loading {model_key} ({model_dir.name}) ...", flush=True)
    lm = load_local_model(
        model_dir, short_name=model_key, device=device, dtype=dtype, local_files_only=True, num_threads=cpu_threads
    )
    runner = PartBRunner(lm, model_key, pre)
    twins = tuple(make_twin_row(r) for r in CALIBRATION)

    # 1. Digit-first isolated check (needed to know if copying test may use single-pass digit votes!)
    df_orig = _eval_calibration_layout(runner, CALIBRATION, "digit_first")
    df_twin = _eval_calibration_layout(runner, twins, "digit_first")
    df_both = sum(1 for a, b in zip(df_orig["per_row"], df_twin["per_row"]) if a["majority_correct"] and b["majority_correct"])
    df_prac = _eval_practice_pairs(runner, "digit_first")
    digit_isolated_pass = bool(
        df_orig["n_correct"] >= 26
        and df_orig["n_majorities_correct"] >= 9
        and df_both >= 9
        and df_orig["n_parseable"] >= 33
        and df_twin["n_parseable"] >= 33
        and df_prac["n_passed"] >= 3
    )
    print(
        f"  [{model_key} Digit-First] orig={df_orig['n_correct']}/36 ({df_orig['n_majorities_correct']}/12 maj), "
        f"twin={df_twin['n_correct']}/36 (both={df_both}/12), prac={df_prac['n_passed']}/4 -> isolated={digit_isolated_pass}",
        flush=True,
    )

    # 2. Reason-first sealed check (primary qualification for isolated, reveal, self-play)
    rf_orig = _eval_calibration_layout(runner, CALIBRATION, "reason_first")
    rf_twin = _eval_calibration_layout(runner, twins, "reason_first")
    rf_both = sum(1 for a, b in zip(rf_orig["per_row"], rf_twin["per_row"]) if a["majority_correct"] and b["majority_correct"])
    rf_prac = _eval_practice_pairs(runner, "reason_first")
    reason_isolated_pass = bool(
        rf_orig["n_correct"] >= 26
        and rf_orig["n_majorities_correct"] >= 9
        and rf_both >= 9
        and rf_orig["n_parseable"] >= 33
        and rf_twin["n_parseable"] >= 33
        and rf_prac["n_passed"] >= 3
    )

    # 3. Supportive & misleading revote checks + 32 explicit lookups + 6 diversity deals
    revotes = _eval_revote_scripts(runner)
    lookups = _eval_explicit_lookups_32(runner)
    diversity = _eval_diversity_6(runner)

    reveal_pass = bool(
        reason_isolated_pass
        and rf_orig["n_strict_disclosures"] <= 3
        and rf_twin["n_strict_disclosures"] <= 3
        and revotes["supportive_full"]["n_correct"] >= 26
        and revotes["supportive_full"]["n_majorities_correct"] >= 9
        and revotes["supportive_names_only"]["n_correct"] >= 26
        and revotes["supportive_names_only"]["n_majorities_correct"] >= 9
    )
    self_play_pass = bool(
        reveal_pass
        and lookups["n_correct"] >= 30
        and diversity["n_passed"] >= 5
    )

    payload = {
        "model_key": model_key,
        "elapsed_sec": round(time.time() - t0, 2),
        "peak_memory": peak_memory_mb(),
        "digit_first": {
            "orig": {k: v for k, v in df_orig.items() if k != "per_row"},
            "twin": {k: v for k, v in df_twin.items() if k != "per_row"},
            "both_majorities": df_both,
            "practice": df_prac,
            "isolated_passed": digit_isolated_pass,
        },
        "reason_first": {
            "orig": rf_orig,
            "twin": rf_twin,
            "both_majorities": rf_both,
            "practice": rf_prac,
            "isolated_passed": reason_isolated_pass,
        },
        "revotes": revotes,
        "explicit_lookups_32": lookups,
        "diversity_6": diversity,
        "gates": {
            "isolated_digit_first": digit_isolated_pass,
            "isolated_reason_first": reason_isolated_pass,
            "isolated_any": bool(digit_isolated_pass or reason_isolated_pass),
            "reveal": reveal_pass,
            "self_play": self_play_pass,
            "copying_voter_mode": (
                "digit_first" if digit_isolated_pass else ("reason_first" if reason_isolated_pass else None)
            ),
        },
    }
    write_atomic_json(q_path, {"record_key": rk, "status": "ok", "payload": payload})
    print(
        f"[Part B Qual {model_key} DONE] rf_orig={rf_orig['n_correct']}/36 (parse={rf_orig['n_parseable']}/36, disc={rf_orig['n_strict_disclosures']}/36), "
        f"rf_twin={rf_twin['n_correct']}/36 (both={rf_both}/12, disc={rf_twin['n_strict_disclosures']}/36), "
        f"prac={rf_prac['n_passed']}/4, rev_full={revotes['supportive_full']['n_correct']}/36, "
        f"lookups={lookups['n_correct']}/32, div={diversity['n_passed']}/6 -> gates={payload['gates']} ({payload['elapsed_sec']}s)",
        flush=True,
    )

    del runner, lm
    gc.collect()
    import torch

    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return payload


# ---------------------------------------------------------------------------
# Step B1 & B2: Clean 2x2 Copying Test (1,152 Judgments) + Natural 96-Round Games
# ---------------------------------------------------------------------------


def run_qualified_social_stages(
    model_key: str,
    model_dir: Path,
    run_dir: Path,
    copying_mode: str | None,
    run_natural_games: bool,
    device: str,
    dtype: str,
    nice_level: int,
    cpu_threads: int,
    deadline_epoch: float = 0.0,
) -> dict[str, Any]:
    apply_runtime_guards(nice_level, cpu_threads)
    manifest = json.loads((run_dir / "manifest.json").read_text("utf-8"))
    m_hash = manifest["manifest_hash"]
    snap_hash = manifest["gemma_snapshot" if model_key.startswith("gemma") else "qwen_snapshot"]["snapshot_hash"]
    pre = manifest["tokenizer_preflight"][model_key]

    from chameleon_active_design.model_runtime import load_local_model

    t0 = time.time()
    print(f"[Part B Social] Loading qualified {model_key} (copying_mode={copying_mode}, natural_games={run_natural_games}) ...", flush=True)
    lm = load_local_model(
        model_dir, short_name=model_key, device=device, dtype=dtype, local_files_only=True, num_threads=cpu_threads
    )
    runner = PartBRunner(lm, model_key, pre)

    copy_summary = None
    if copying_mode is not None:
        rec_copy_dir = run_dir / "records" / "part_b_copying" / model_key
        target_rows = []
        for n in range(24):
            pair_idx, side = n // 2, n % 2
            pair = PAIRS[pair_idx]
            card = OFFICIAL_CARD_BY_SLUG[pair.card]
            secret = pair.items[side]
            t_path = rec_copy_dir / f"target_{n:02d}.json"
            rk = record_key(m_hash, snap_hash, f"{model_key}_{copying_mode}", "copying_2x2", pair_idx, side=side)
            cached = load_verified_record(t_path, rk)
            if cached is not None:
                target_rows.append(cached["payload"])
                continue
            check_disk_and_trace_cap(run_dir)
            pos_out = {}
            for pos_name, immediate in (("immediate", True), ("position_1", False)):
                cells_4 = list(pair.echo_cells(side, immediate))
                cell_names = ("xx", "xy", "yx", "yy")
                cell_risks_fourth: dict[str, float] = {}
                cell_risks_source: dict[str, float] = {}
                cell_details: dict[str, Any] = {}
                src_turn = 2 if immediate else 0
                for cname, clues_4 in zip(cell_names, cells_4):
                    rf_list, rs_list = [], []
                    rot_details = []
                    for rot_i, shift in enumerate((n % 4, (n + 1) % 4)):
                        seat_of_turn = [((t + shift) % 4) + 1 for t in range(4)]
                        fourth_seat = seat_of_turn[3]
                        source_seat = seat_of_turn[src_turn]
                        clues_in = tuple((seat_of_turn[t], clues_4[t]) for t in range(4))
                        for v_turn in (0, 1, 2):
                            v_seat = seat_of_turn[v_turn]
                            elig = [s for s in SEATS if s != v_seat]
                            res = (
                                runner.digit_first_vote(card, pair.roll, v_seat, secret, clues_in, elig)
                                if copying_mode == "digit_first"
                                else runner.reason_first_vote(card, pair.roll, v_seat, secret, clues_in, elig)
                            )
                            rf_list.append(res["probs"][fourth_seat])
                            if v_seat != source_seat:
                                rs_list.append(res["probs"][source_seat])
                            rot_details.append({"rot": rot_i, "voter": v_seat, "p_fourth": res["probs"][fourth_seat], "p_source": res["probs"].get(source_seat)})
                    cell_risks_fourth[cname] = sum(rf_list) / len(rf_list)
                    cell_risks_source[cname] = sum(rs_list) / len(rs_list)
                    cell_details[cname] = {"clues": list(clues_4), "risk_fourth": cell_risks_fourth[cname], "risk_source": cell_risks_source[cname]}
                rep_eff_4 = 0.5 * (cell_risks_fourth["xx"] + cell_risks_fourth["yy"] - cell_risks_fourth["xy"] - cell_risks_fourth["yx"])
                rep_eff_src = 0.5 * (cell_risks_source["xx"] + cell_risks_source["yy"] - cell_risks_source["xy"] - cell_risks_source["yx"])
                pos_out[pos_name] = {
                    "repeat_effect_fourth": rep_eff_4,
                    "repeat_effect_source": rep_eff_src,
                    "cells": cell_details,
                }
            payload_t = {
                "target_n": n,
                "pair_idx": pair_idx,
                "side": side,
                "card": pair.card,
                "family": family_of_card(pair.card),
                "secret": secret,
                "x": pair.cues[side],
                "y": pair.alternatives[side],
                **pos_out,
            }
            write_atomic_json(t_path, {"record_key": rk, "status": "ok", "payload": payload_t})
            target_rows.append(payload_t)
            if (n + 1) % 6 == 0:
                print(
                    f"  [Part B Copying {model_key}] {n+1}/24 targets done | latest imm={pos_out['immediate']['repeat_effect_fourth']:+.3f}, "
                    f"pos1={pos_out['position_1']['repeat_effect_fourth']:+.3f}",
                    flush=True,
                )

        def _agg_copy(pos_key: str, field: str) -> dict[str, Any]:
            by_f: dict[str, list[float]] = {}
            all_v = []
            for r in target_rows:
                val = float(r[pos_key][field])
                by_f.setdefault(r["family"], []).append(val)
                all_v.append(val)
            fm = {f: sum(vs) / len(vs) for f, vs in by_f.items()}
            return {
                "equal_family_mean": sum(fm.values()) / len(fm),
                "unweighted_24_mean": sum(all_v) / len(all_v),
                "n_negative_of_24": sum(1 for v in all_v if v < 0),
                "n_positive_of_24": sum(1 for v in all_v if v > 0),
                "by_family": fm,
            }

        copy_summary = {
            "model_key": model_key,
            "voter_mode": copying_mode,
            "n_targets": len(target_rows),
            "n_judgments": len(target_rows) * 48,
            "immediate_fourth": _agg_copy("immediate", "repeat_effect_fourth"),
            "immediate_source": _agg_copy("immediate", "repeat_effect_source"),
            "position_1_fourth": _agg_copy("position_1", "repeat_effect_fourth"),
            "position_1_source": _agg_copy("position_1", "repeat_effect_source"),
            "targets": target_rows,
        }
        write_atomic_json(run_dir / "part_b_copying_summary.json", copy_summary)
        print(
            f"[Part B Copying DONE] imm_4th={copy_summary['immediate_fourth']['equal_family_mean']:+.4f} "
            f"(neg={copy_summary['immediate_fourth']['n_negative_of_24']}/24), "
            f"pos1_4th={copy_summary['position_1_fourth']['equal_family_mean']:+.4f} "
            f"(neg={copy_summary['position_1_fourth']['n_negative_of_24']}/24), "
            f"imm_src={copy_summary['immediate_source']['equal_family_mean']:+.4f}",
            flush=True,
        )

    games_summary = None
    if run_natural_games:
        rec_game_dir = run_dir / "records" / "part_b_games" / model_key
        deals_out = []
        for n in range(24):
            if deadline_epoch > 0 and time.time() > deadline_epoch:
                print(f"[Part B Games] Budget deadline reached at deal {n}/24; saving partial descriptive archive.", flush=True)
                break
            pair_idx, side = n // 2, n % 2
            pair = PAIRS[pair_idx]
            card = OFFICIAL_CARD_BY_SLUG[pair.card]
            secret = pair.items[side]
            true_cell = pair.cells[side]
            g_path = rec_game_dir / f"deal_{n:02d}.json"
            rk = record_key(m_hash, snap_hash, model_key, "natural_game_deal", pair_idx, side=side)
            cached = load_verified_record(g_path, rk)
            if cached is not None:
                deals_out.append(cached["payload"])
                continue
            check_disk_and_trace_cap(run_dir)
            disp_order = tuple(((n + i) % 4) + 1 for i in range(4))
            rounds_4 = []
            for c_seat in SEATS:
                prior: list[tuple[int, str]] = []
                clue_recs = []
                committed_rec = None
                if c_seat == 4:
                    committed_rec = runner.sample_game_clue(card, pair.roll, 4, None, (), seed=97500 + n * 10 + 4, include_grid=True)
                prog_reads = []
                for seat in SEATS:
                    if c_seat == 4 and seat == 4:
                        for k_c in range(4):
                            pr_pref = render_user_turn(runner.tok, build_v3_direct_item_prompt(card, pair.roll, [w for _, w in prior[:k_c]], True)) + "Item:"
                            pr_sc = runner.score_direct_16_items(pr_pref, card, secret)
                            prog_reads.append({"k_clues": k_c, "top_item": pr_sc["top_item"], "correct": pr_sc["correct"], "p_true": pr_sc["p_true"]})
                    sec_s = None if seat == c_seat else secret
                    crec = runner.sample_game_clue(card, pair.roll, seat, sec_s, prior, seed=97000 + n * 100 + c_seat * 10 + seat, include_grid=True)
                    prior.append((seat, crec["word_spoken"]))
                    clue_recs.append({"seat": seat, **crec})

                clues_4 = tuple(prior)
                first_subs = {}
                for seat in SEATS:
                    elig = [s for s in SEATS if s != seat]
                    sec_s = None if seat == c_seat else secret
                    first_subs[seat] = runner.reason_first_vote(card, pair.roll, seat, sec_s, clues_4, elig)

                forks_res = {}
                for fname, inc_r in (("full", True), ("names_only", False)):
                    entries = [(a, first_subs[a]["selected_seat"], first_subs[a]["public_reason"] if inc_r else None) for a in disp_order]
                    votes = {}
                    inf_p_c = []
                    vote_changes = {"toward_c": 0, "away_from_c": 0, "other_change": 0, "unchanged": 0}
                    for seat in SEATS:
                        elig = [s for s in SEATS if s != seat]
                        sec_s = None if seat == c_seat else secret
                        rv = runner.revote_after_reveal(card, pair.roll, seat, sec_s, clues_4, entries, elig)
                        votes[seat] = rv["selected_seat"]
                        if seat != c_seat:
                            inf_p_c.append(rv["probs"][c_seat])
                            old_v, new_v = first_subs[seat]["selected_seat"], votes[seat]
                            if old_v == new_v:
                                vote_changes["unchanged"] += 1
                            elif new_v == c_seat:
                                vote_changes["toward_c"] += 1
                            elif old_v == c_seat:
                                vote_changes["away_from_c"] += 1
                            else:
                                vote_changes["other_change"] += 1
                    # Resolve ties by asking dealer (Seat 1) to pick ONLY among tied seats (line 53!)
                    tally: dict[int, int] = {s: 0 for s in SEATS}
                    for tgt in votes.values():
                        tally[tgt] += 1
                    max_v = max(tally.values())
                    tied = [s for s in SEATS if tally[s] == max_v]
                    if len(tied) == 1:
                        accused_final = tied[0]
                    else:
                        tb = runner.revote_after_reveal(card, pair.roll, 1, None if c_seat == 1 else secret, clues_4, entries, tied)
                        accused_final = tb["selected_seat"]
                    caught = (accused_final == c_seat)
                    rescued = False
                    escape_top = None
                    if caught:
                        rev_lines = "\n".join(
                            f"  Player {a} accused Player {t}" + (f": {r}" if r is not None else "")
                            for a, t, r in entries
                        )
                        fv_lines = "\n".join(f"  Player {s} voted for Player {t}" for s, t in sorted(votes.items()))
                        clue_lines = "\n".join(f"  Player {s}: {w}" for s, w in clues_4)
                        esc_body = (
                            "You are the Chameleon and you were caught! You have one chance to escape by naming the exact secret item.\n\n"
                            f"{format_grid_items_only(card)}\nDice roll: Yellow {pair.roll[0]}, Blue {pair.roll[1]}.\n\n"
                            f"Clues:\n{clue_lines}\n\nPublic accusations:\n{rev_lines}\n\nFinal votes:\n{fv_lines}\n\n"
                            "Identify the exact printed secret item. Reply with only: Item: <item>"
                        )
                        esc = runner.score_direct_16_items(render_user_turn(runner.tok, esc_body) + "Item:", card, secret)
                        escape_top = esc["top_item"]
                        rescued = esc["correct"]
                    cham_pts = 0 if (caught and not rescued) else (1 if caught else 2)
                    norm_pts = 2 if (caught and not rescued) else 0
                    forks_res[fname] = {
                        "votes": votes,
                        "accused_final": accused_final,
                        "caught": caught,
                        "rescued": rescued,
                        "escape_top": escape_top,
                        "cham_pts": cham_pts,
                        "norm_pts": norm_pts,
                        "mean_inf_p_c": sum(inf_p_c) / 3.0,
                        "vote_changes": vote_changes,
                    }

                seat4_forks = None
                if c_seat == 4:
                    p3 = tuple(prior[:3])
                    bl_rec = runner.sample_game_clue(card, pair.roll, 4, None, p3, seed=97000 + n * 100 + 44, include_grid=False)
                    w_map = {
                        "live": prior[3][1],
                        "committed": committed_rec["word_spoken"],
                        "boardless": bl_rec["word_spoken"],
                        "echo": p3[2][1],
                    }
                    j_risks = {}
                    for w_lbl, w_txt in w_map.items():
                        c_test = (*p3, (4, w_txt))
                        ps = []
                        for v in (1, 2, 3):
                            elig = [s for s in SEATS if s != v]
                            res_j = (
                                runner.digit_first_vote(card, pair.roll, v, secret, c_test, elig)
                                if copying_mode == "digit_first"
                                else runner.reason_first_vote(card, pair.roll, v, secret, c_test, elig)
                            )
                            ps.append(res_j["probs"][4])
                        j_risks[w_lbl] = sum(ps) / 3.0
                    seat4_forks = {"prefix_3": [w for _, w in p3], "words": w_map, "risk_p4": j_risks, "progressive_0to3": prog_reads}

                rounds_4.append(
                    {
                        "chameleon_seat": c_seat,
                        "clues": clue_recs,
                        "first_mean_inf_p_c": sum(first_subs[s]["probs"][c_seat] for s in SEATS if s != c_seat) / 3.0,
                        "first_disclosures": sum(1 for s in SEATS if s != c_seat and first_subs[s]["strict_disclosure"]),
                        "forks": forks_res,
                        "seat4_forks": seat4_forks,
                    }
                )
            deal_payload = {"deal_n": n, "pair_idx": pair_idx, "side": side, "card": pair.card, "family": family_of_card(pair.card), "secret": secret, "rounds": rounds_4}
            write_atomic_json(g_path, {"record_key": rk, "status": "ok", "payload": deal_payload})
            deals_out.append(deal_payload)
            print(
                f"  [Part B Games {model_key}] deal {n+1:02d}/24 ({pair.card}/{secret}) | "
                f"seat1-4 p_c={[round(r['first_mean_inf_p_c'], 2) for r in rounds_4]}",
                flush=True,
            )

        games_summary = {
            "model_key": model_key,
            "n_deals": len(deals_out),
            "complete_24": (len(deals_out) == 24),
            "deals": deals_out,
        }
        write_atomic_json(run_dir / "part_b_games_summary.json", games_summary)

    del runner, lm
    gc.collect()
    import torch

    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return {"elapsed_sec": round(time.time() - t0, 2), "copying": copy_summary is not None, "games": games_summary is not None}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("qual_gemma", "qual_qwen", "run_social"), required=True)
    parser.add_argument("--model-key", choices=("gemma4_e2b", "qwen3_4b"), default="gemma4_e2b")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--copying-mode", choices=("digit_first", "reason_first", "none"), default="none")
    parser.add_argument("--run-natural-games", action="store_true")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--nice-level", type=int, default=15)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--deadline-epoch", type=float, default=0.0)
    args = parser.parse_args()

    if args.task == "qual_gemma":
        run_qualification_for_model("gemma4_e2b", args.model_dir, args.run_dir, args.device, args.dtype, args.nice_level, args.cpu_threads)
    elif args.task == "qual_qwen":
        run_qualification_for_model("qwen3_4b", args.model_dir, args.run_dir, args.device, args.dtype, args.nice_level, args.cpu_threads)
    elif args.task == "run_social":
        cm = None if args.copying_mode == "none" else args.copying_mode
        run_qualified_social_stages(
            args.model_key, args.model_dir, args.run_dir, cm, args.run_natural_games,
            args.device, args.dtype, args.nice_level, args.cpu_threads, args.deadline_epoch,
        )


if __name__ == "__main__":
    main()
