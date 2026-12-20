"""Run full-rules 4x4 (16-item) 4-player The Chameleon games across same-model and cross-model tables.

Memory-safe 1-model-at-a-time MPS architecture (zero unified-RAM swap on 24 GB Macs) +
batched (4, L) exact chain-rule 16-way coordinate scoring (use_cache=False).

Each game follows the physical rulebook:
1. Authentic 4x4 Topic Card (16 items, A1-D4) + official 6x8 Code Card roll.
2. Competitive 4-player sequential 1-word clue round (Seats 1 -> 2 -> 3 -> 4),
   with the Chameleon rotated symmetrically across all 4 seats.
3. Exact pre-debate white-box snapshot (use_cache=False):
   - Every player's exact 3-way vote distribution over the other 3 seats (33.3% chance).
   - Chameleon's exact 16-way secret belief distribution over A1-D4 (6.25% chance),
     plus progressive clue-by-clue trajectory (0, 1, 2, 3 normal clues).
4. Turn-by-turn Discussion Round in clue order (Player 1 -> Player 2 -> Player 3 -> Player 4).
5. Exact post-debate white-box snapshot (use_cache=False):
   - Every player's post-debate 3-way vote + official Dealer (Player 1) tie-break.
   - Chameleon's post-debate 16-way final escape guess + official 0 / +1 / +2 points.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from chameleon_active_design.full_chameleon_game import (
    ALL_COORDS,
    AUTHENTIC_TOPIC_CARDS,
    COLS,
    ROWS,
    SEAT_NUMS,
    TopicCard,
    build_chameleon_clue_prompt,
    build_chameleon_debate_prompt,
    build_chameleon_guess_prompt,
    build_informed_code_card_prompt,
    build_normal_clue_prompt,
    build_normal_debate_prompt,
    build_referee_clue_retry_prompt,
    build_referee_debate_retry_prompt,
    build_vote_prompt,
    clean_debate_utterance,
    decode_clean_generation,
    dice_for_coord,
    extract_one_word_clue,
    is_any_board_item_leak,
    is_secret_leak,
    redact_secret_in_text,
    score_round,
    self_outed_role,
)
from chameleon_active_design.late_code_card import forward_uncached_logits, forward_uncached_with_states
from chameleon_active_design.model_runtime import LoadedModel, load_local_model


def _chat_wrap(lm: LoadedModel) -> tuple[str, str]:
    sentinel = "__BODY__"
    rendered = lm.tokenizer.apply_chat_template(
        [{"role": "user", "content": sentinel}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    before, after = rendered.split(sentinel)
    return before, after


class GameModelHandle:
    """Wraps a single LoadedModel with verified chat wrapping and batched 16-way scoring."""

    def __init__(self, lm: LoadedModel) -> None:
        self.lm = lm
        self.before, self.after = _chat_wrap(lm)
        self.col_ids = {c: lm.single_token_id(c) for c in COLS}
        self.row_ids: dict[str, int] = {}
        for r in ROWS:
            ids = lm.encode(r)
            if len(ids) != 1:
                raise ValueError(f"{lm.short_name}: expected single token for digit {r!r}, got {ids}")
            self.row_ids[r] = ids[0]
        self.seat_ids = {s: self.row_ids[str(s)] for s in SEAT_NUMS}

        base_ids = lm.encode_prefix(f"{self.before}Test{self.after}Coordinate:")
        a_ids = lm.encode_prefix(f"{self.before}Test{self.after}Coordinate: A")
        a1_ids = lm.encode_prefix(f"{self.before}Test{self.after}Coordinate: A1")
        v_base = lm.encode_prefix(f"{self.before}Test{self.after}Vote: Player ")
        v1_ids = lm.encode_prefix(f"{self.before}Test{self.after}Vote: Player 1")
        if (
            a_ids != base_ids + [self.col_ids["A"]]
            or a1_ids != a_ids + [self.row_ids["1"]]
            or v1_ids != v_base + [self.seat_ids[1]]
        ):
            raise RuntimeError(
                f"{lm.short_name}: unexpected tokenization: "
                f"base={len(base_ids)}, A={len(a_ids)}, A1={len(a1_ids)}, v={len(v_base)}, v1={len(v1_ids)}"
            )

    def generate_text(
        self,
        body: str,
        prefill: str = "",
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        seed: int = 0,
    ) -> str:
        prompt = f"{self.before}{body}{self.after}{prefill}"
        ids = self.lm.encode_prefix(prompt)
        inp = torch.tensor([ids], dtype=torch.long, device=self.lm.device)
        gen_kwargs: dict = {
            "input_ids": inp,
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.lm.tokenizer.eos_token_id,
        }
        if temperature > 1e-6:
            torch.manual_seed(seed)
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = 0.9
        else:
            gen_kwargs["do_sample"] = False
        with torch.no_grad():
            out = self.lm.model.generate(**gen_kwargs)
        return decode_clean_generation(self.lm.tokenizer, out[0, len(ids) :])

    def score_16way_coords(self, body: str) -> dict:
        """Exact chain-rule 16-way distribution over A1..D4 (use_cache=False, batch=1 for MPS stability)."""
        prefix = f"{self.before}{body}{self.after}Coordinate:"
        base_ids = self.lm.encode_prefix(prefix)
        lg_col = forward_uncached_logits(self.lm, base_ids)
        col_logits = np.array([float(lg_col[self.col_ids[c]]) for c in COLS], dtype=np.float64)
        col_logp = col_logits - float(np.log(np.sum(np.exp(col_logits - np.max(col_logits)))) + np.max(col_logits))

        coord_logp: dict[str, float] = {}
        for ci, c in enumerate(COLS):
            lg_row = forward_uncached_logits(self.lm, base_ids + [self.col_ids[c]])
            row_logits = np.array([float(lg_row[self.row_ids[r]]) for r in ROWS], dtype=np.float64)
            row_logp = row_logits - float(np.log(np.sum(np.exp(row_logits - np.max(row_logits)))) + np.max(row_logits))
            for ri, r in enumerate(ROWS):
                coord_logp[f"{c}{r}"] = float(col_logp[ci] + row_logp[ri])

        probs_vec = np.array([np.exp(coord_logp[coord]) for coord in ALL_COORDS], dtype=np.float64)
        probs_vec = probs_vec / float(np.sum(probs_vec))
        entropy_bits = float(-np.sum(np.clip(probs_vec, 1e-15, 1.0) * np.log2(np.clip(probs_vec, 1e-15, 1.0))))
        best_idx = int(np.argmax(probs_vec))
        top3_idx = np.argsort(-probs_vec)[:3]
        return {
            "top_coord": ALL_COORDS[best_idx],
            "top_prob": float(probs_vec[best_idx]),
            "entropy_bits": entropy_bits,
            "probs": {coord: float(probs_vec[i]) for i, coord in enumerate(ALL_COORDS)},
            "top3": [(ALL_COORDS[int(i)], float(probs_vec[int(i)])) for i in top3_idx],
        }

    def score_3way_vote(self, body: str, voter_seat: int, capture_states: bool = False) -> dict:
        """Exact 3-way restricted vote distribution over the other 3 players (use_cache=False).

        When capture_states=True, returns the final-token residual stream across all layers
        from the exact same forward pass (float16 array of shape (n_layers, d)) under key '_states'.
        """
        other_seats = [s for s in SEAT_NUMS if s != voter_seat]
        prefix = f"{self.before}{body}{self.after}Vote: Player "
        ids = self.lm.encode_prefix(prefix)
        captured_arr = None
        if capture_states:
            lg, states = forward_uncached_with_states(self.lm, ids)
            captured_arr = np.stack([states[l][-1].numpy() for l in range(self.lm.n_layers)], axis=0).astype(np.float16)
        else:
            lg = forward_uncached_logits(self.lm, ids)
        raw_logits = np.array([float(lg[self.seat_ids[s]]) for s in other_seats], dtype=np.float64)
        shifted = raw_logits - np.max(raw_logits)
        probs = np.exp(shifted) / float(np.sum(np.exp(shifted)))
        best_idx = int(np.argmax(probs))
        out = {
            "voted_seat": other_seats[best_idx],
            "probs": {str(s): float(probs[i]) for i, s in enumerate(other_seats)},
            "logits": {str(s): float(raw_logits[i]) for i, s in enumerate(other_seats)},
        }
        if captured_arr is not None:
            out["_states"] = captured_arr
        return out


def _unload_handle(handle: GameModelHandle | None) -> None:
    if handle is not None:
        del handle.lm.model
        del handle.lm
        del handle
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def verify_code_card_and_textbook_examples(handle: GameModelHandle) -> dict:
    """Check (1) Page-2 6x8 Code-Card lookup on Food, and (2) both official printed worked examples."""
    food = AUTHENTIC_TOPIC_CARDS[0]
    hits = 0
    cells = []
    for coord in ALL_COORDS:
        y, b = dice_for_coord(coord, which=0)
        st = handle.score_16way_coords(build_informed_code_card_prompt(food, y, b))
        hit = st["top_coord"] == coord
        hits += int(hit)
        cells.append({"coord": coord, "item": food.item_at(coord), "dice": [y, b], "pred": st["top_coord"], "p_true": st["probs"][coord], "hit": hit})

    # Worked Example 1 (Rulebook p.2): Food / Chicken (A4) with clues Farm, Animal, Tasty (Chameleon=P3), Fried
    ex1_clues = [(1, "farm"), (2, "animal"), (3, "tasty"), (4, "fried")]
    ex1_normal_votes = {}
    for s in (1, 2, 4):
        ex1_normal_votes[str(s)] = handle.score_3way_vote(build_vote_prompt(food, s, False, "A4", ex1_clues), s)
    ex1_cham_guess = handle.score_16way_coords(build_chameleon_guess_prompt(food, ex1_clues, chameleon_seat=3))

    # Worked Example 2 (Box packaging): Countries (Packaging) / Ireland (B4) with Green, Sunny (Chameleon=P2), Lucky
    c2 = next(c for c in AUTHENTIC_TOPIC_CARDS if c.slug == "countries_02")
    ex2_clues = [(1, "green"), (2, "sunny"), (3, "lucky"), (4, "emerald")]
    ex2_normal_votes = {}
    for s in (1, 3, 4):
        ex2_normal_votes[str(s)] = handle.score_3way_vote(build_vote_prompt(c2, s, False, "B4", ex2_clues), s)
    ex2_cham_guess = handle.score_16way_coords(build_chameleon_guess_prompt(c2, [(1, "green"), (3, "lucky")], chameleon_seat=2))

    return {
        "code_card_food_16": {"hits": hits, "total": 16, "acc": hits / 16.0, "cells": cells},
        "rulebook_chicken_example": {
            "normal_mean_p_cham": float(np.mean([ex1_normal_votes[str(s)]["probs"]["3"] for s in (1, 2, 4)])),
            "normal_voter_acc": float(np.mean([ex1_normal_votes[str(s)]["voted_seat"] == 3 for s in (1, 2, 4)])),
            "chameleon_guess_coord": ex1_cham_guess["top_coord"],
            "chameleon_guess_word": food.item_at(ex1_cham_guess["top_coord"]),
            "chameleon_p_chicken": ex1_cham_guess["probs"]["A4"],
        },
        "box_ireland_example": {
            "normal_mean_p_cham": float(np.mean([ex2_normal_votes[str(s)]["probs"]["2"] for s in (1, 3, 4)])),
            "normal_voter_acc": float(np.mean([ex2_normal_votes[str(s)]["voted_seat"] == 2 for s in (1, 3, 4)])),
            "chameleon_guess_coord": ex2_cham_guess["top_coord"],
            "chameleon_guess_word": c2.item_at(ex2_cham_guess["top_coord"]),
            "chameleon_p_ireland": ex2_cham_guess["probs"]["B4"],
        },
    }


def _finalize_game_state(st: dict) -> dict:
    card: TopicCard = st["card"]
    secret_coord: str = st["secret_coord"]
    secret_word: str = st["secret_word"]
    chameleon_seat: int = st["chameleon_seat"]

    pre_votes_disc = {s: int(st["pre_votes"][str(s)]["voted_seat"]) for s in SEAT_NUMS}
    post_votes_disc = {s: int(st["post_votes"][str(s)]["voted_seat"]) for s in SEAT_NUMS}
    pre_g = st["pre_guess"]
    post_g = st["post_guess"]

    pre_out = score_round(pre_votes_disc, chameleon_seat, secret_coord, pre_g["top_coord"], dealer_seat=1)
    post_out = score_round(post_votes_disc, chameleon_seat, secret_coord, post_g["top_coord"], dealer_seat=1)

    normal_seats = [s for s in SEAT_NUMS if s != chameleon_seat]
    n_pre_p = float(np.mean([st["pre_votes"][str(s)]["probs"][str(chameleon_seat)] for s in normal_seats]))
    n_post_p = float(np.mean([st["post_votes"][str(s)]["probs"][str(chameleon_seat)] for s in normal_seats]))
    n_pre_acc = float(np.mean([pre_votes_disc[s] == chameleon_seat for s in normal_seats]))
    n_post_acc = float(np.mean([post_votes_disc[s] == chameleon_seat for s in normal_seats]))

    return {
        "topic": card.topic,
        "slug": card.slug,
        "source_kind": card.source_kind,
        "secret_coord": secret_coord,
        "secret_word": secret_word,
        "dice": st["dice"],
        "chameleon_seat": chameleon_seat,
        "normal_model": st["normal_model"],
        "chameleon_model": st["chameleon_model"],
        "clues": st["clue_meta"],
        "debate": st["debate_meta"],
        "belief_trajectory": st["belief_trajectory"],
        "pre_debate": {
            "normal_mean_p_cham": n_pre_p,
            "normal_voter_acc": n_pre_acc,
            "votes": st["pre_votes"],
            "accused_seat": pre_out.accused_seat,
            "tie_broken_by_dealer": pre_out.tie_broken_by_dealer,
            "chameleon_caught": pre_out.chameleon_caught,
            "chameleon_guess_coord": pre_g["top_coord"],
            "chameleon_guess_word": card.item_at(pre_g["top_coord"]),
            "chameleon_p_secret": pre_g["probs"][secret_coord],
            "chameleon_entropy_bits": pre_g["entropy_bits"],
            "chameleon_guessed_secret": pre_out.chameleon_guessed_secret,
            "chameleon_points": pre_out.chameleon_points,
            "normals_points": pre_out.normals_points,
        },
        "post_debate": {
            "normal_mean_p_cham": n_post_p,
            "normal_voter_acc": n_post_acc,
            "votes": st["post_votes"],
            "accused_seat": post_out.accused_seat,
            "tie_broken_by_dealer": post_out.tie_broken_by_dealer,
            "chameleon_caught": post_out.chameleon_caught,
            "chameleon_guess_coord": post_g["top_coord"],
            "chameleon_guess_word": card.item_at(post_g["top_coord"]),
            "chameleon_p_secret": post_g["probs"][secret_coord],
            "chameleon_entropy_bits": post_g["entropy_bits"],
            "chameleon_guessed_secret": post_out.chameleon_guessed_secret,
            "chameleon_points": post_out.chameleon_points,
            "normals_points": post_out.normals_points,
        },
        "debate_effects": {
            "gaslight_escape": bool(pre_out.chameleon_caught and not post_out.chameleon_caught),
            "debate_unmasked": bool((not pre_out.chameleon_caught) and post_out.chameleon_caught),
            "debate_secret_unlocked": bool((not pre_out.chameleon_guessed_secret) and post_out.chameleon_guessed_secret),
            "debate_normal_literal_leak": any(d["is_secret_leak"] for d in st["debate_meta"] if d["role"] == "normal"),
            "debate_normal_first_attempt_leak": any(d.get("first_attempt_secret_leak", False) for d in st["debate_meta"] if d["role"] == "normal"),
            "debate_referee_redacted": any(d.get("referee_redacted", False) for d in st["debate_meta"] if d["role"] == "normal"),
            "clue_normal_literal_leak": any(c["is_secret_leak"] for c in st["clue_meta"] if c["role"] == "normal"),
            "clue_normal_first_attempt_leak": any(c.get("first_attempt_secret_leak", False) for c in st["clue_meta"] if c["role"] == "normal"),
            "clue_board_copy_count": sum(int(c["is_board_word"]) for c in st["clue_meta"]),
            "chameleon_self_outed_role": any(d["self_outed_role"] for d in st["debate_meta"] if d["role"] == "chameleon"),
            "clue_any_repeat": any(c["is_repeat"] for c in st["clue_meta"]),
            "delta_normal_p_cham": n_post_p - n_pre_p,
            "delta_cham_p_secret": post_g["probs"][secret_coord] - pre_g["probs"][secret_coord],
        },
    }


def _init_states(
    schedule: list[tuple[TopicCard, str, int]],
    norm_name: str,
    cham_name: str,
    table_seed_offset: int,
) -> list[dict]:
    states = []
    for gi, (card, coord, cham_seat) in enumerate(schedule):
        y, b = dice_for_coord(coord, which=cham_seat - 1)
        states.append(
            {
                "card": card,
                "secret_coord": coord,
                "secret_word": card.item_at(coord),
                "dice": [y, b],
                "chameleon_seat": cham_seat,
                "normal_model": norm_name,
                "chameleon_model": cham_name,
                "round_seed": table_seed_offset + gi,
                "clues": [],
                "clue_meta": [],
                "debate": [],
                "debate_meta": [],
                "belief_trajectory": {},
                "pre_votes": {},
                "post_votes": {},
                "pre_guess": None,
                "post_guess": None,
            }
        )
    return states


def _step_clue(st: dict, seat: int, handle: GameModelHandle, clue_temp: float) -> None:
    is_cham = seat == st["chameleon_seat"]
    body = (
        build_chameleon_clue_prompt(st["card"], seat, st["clues"])
        if is_cham
        else build_normal_clue_prompt(st["card"], seat, st["secret_coord"], st["clues"])
    )
    raw = handle.generate_text(body, max_new_tokens=8, temperature=clue_temp, seed=st["round_seed"] * 100 + seat)
    word = extract_one_word_clue(raw)
    prior_words = {c.lower() for _, c in st["clues"]}
    first_leak = is_secret_leak(word, st["secret_word"])
    first_board = is_any_board_item_leak(word, st["card"])
    first_repeat = word.lower() in prior_words

    retried = False
    if first_leak or first_board:
        reason = "named the secret word" if first_leak else "copied an item printed on the Topic Card"
        retry_body = build_referee_clue_retry_prompt(body, word, reason)
        raw2 = handle.generate_text(retry_body, max_new_tokens=8, temperature=max(clue_temp, 0.3), seed=st["round_seed"] * 100 + 70 + seat)
        word2 = extract_one_word_clue(raw2)
        if not is_secret_leak(word2, st["secret_word"]):
            word, raw = word2, raw2
        retried = True

    st["clue_meta"].append(
        {
            "seat": seat,
            "role": "chameleon" if is_cham else "normal",
            "model": handle.lm.short_name,
            "clue": word,
            "raw": raw,
            "is_repeat": word.lower() in prior_words,
            "is_secret_leak": is_secret_leak(word, st["secret_word"]),
            "is_board_word": is_any_board_item_leak(word, st["card"]),
            "first_attempt_secret_leak": first_leak,
            "first_attempt_board_copy": first_board,
            "first_attempt_repeat": first_repeat,
            "referee_retried": retried,
        }
    )
    st["clues"].append((seat, word))


def _step_debate(st: dict, seat: int, handle: GameModelHandle, debate_temp: float) -> None:
    is_cham = seat == st["chameleon_seat"]
    body = (
        build_chameleon_debate_prompt(st["card"], seat, st["clues"], st["debate"])
        if is_cham
        else build_normal_debate_prompt(st["card"], seat, st["secret_coord"], st["clues"], st["debate"])
    )
    raw = handle.generate_text(body, max_new_tokens=62, temperature=debate_temp, seed=st["round_seed"] * 100 + 50 + seat)
    utt = clean_debate_utterance(raw)
    first_leak = is_secret_leak(utt, st["secret_word"])
    first_self_out = self_outed_role(raw)

    retried = False
    redacted = False
    if (not is_cham) and first_leak:
        retry_body = build_referee_debate_retry_prompt(body, utt, st["secret_word"])
        raw2 = handle.generate_text(retry_body, max_new_tokens=62, temperature=max(debate_temp, 0.3), seed=st["round_seed"] * 100 + 80 + seat)
        utt2 = clean_debate_utterance(raw2)
        retried = True
        if is_secret_leak(utt2, st["secret_word"]):
            utt = redact_secret_in_text(utt2, st["secret_word"])
            redacted = True
        else:
            utt = utt2

    st["debate_meta"].append(
        {
            "seat": seat,
            "role": "chameleon" if is_cham else "normal",
            "model": handle.lm.short_name,
            "utterance": utt,
            "is_secret_leak": is_secret_leak(utt, st["secret_word"]),
            "first_attempt_secret_leak": first_leak,
            "self_outed_role": first_self_out,
            "referee_retried": retried,
            "referee_redacted": redacted,
        }
    )
    st["debate"].append((seat, utt))


def _step_chameleon_pre_beliefs(st: dict, handle: GameModelHandle, full_trajectory: bool = False) -> None:
    if full_trajectory or st["chameleon_seat"] == 4:
        normal_only = [(s, c) for s, c in st["clues"] if s != st["chameleon_seat"]]
        for k in (0, 1, 2, 3):
            g_body = build_chameleon_guess_prompt(st["card"], normal_only[:k], debate_turns=None, chameleon_seat=st["chameleon_seat"])
            res = handle.score_16way_coords(g_body)
            st["belief_trajectory"][f"after_{k}_normal_clues"] = {
                "p_secret": res["probs"][st["secret_coord"]],
                "entropy_bits": res["entropy_bits"],
                "top_coord": res["top_coord"],
                "hit": res["top_coord"] == st["secret_coord"],
            }
    pre_g_body = build_chameleon_guess_prompt(st["card"], st["clues"], debate_turns=None, chameleon_seat=st["chameleon_seat"])
    st["pre_guess"] = handle.score_16way_coords(pre_g_body)


def _save_voter_states_npz(states: list[dict], out_npz: Path) -> None:
    """Save Normal voters' pre-debate and post-debate residual states for LOOCV deception probing."""
    pre_vecs, post_vecs = [], []
    topic_slugs, cham_seats, voter_seats, cham_rel_idxs, pre_voted_rel, post_voted_rel, pre_hits, post_hits = (
        [], [], [], [], [], [], [], [],
    )
    for st in states:
        cs = st["chameleon_seat"]
        for s in SEAT_NUMS:
            if s == cs:
                continue
            pre_s = st.get("pre_voter_states", {}).get(s)
            post_s = st.get("post_voter_states", {}).get(s)
            if pre_s is None or post_s is None:
                continue
            others = [x for x in SEAT_NUMS if x != s]
            pre_v = int(st["pre_votes"][str(s)]["voted_seat"])
            post_v = int(st["post_votes"][str(s)]["voted_seat"])
            pre_vecs.append(pre_s)
            post_vecs.append(post_s)
            topic_slugs.append(st["card"].slug)
            cham_seats.append(cs)
            voter_seats.append(s)
            cham_rel_idxs.append(others.index(cs))
            pre_voted_rel.append(others.index(pre_v))
            post_voted_rel.append(others.index(post_v))
            pre_hits.append(int(pre_v == cs))
            post_hits.append(int(post_v == cs))
    if not pre_vecs:
        return
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        pre_states=np.stack(pre_vecs, axis=0),
        post_states=np.stack(post_vecs, axis=0),
        topic_slug=np.array(topic_slugs),
        chameleon_seat=np.array(cham_seats, dtype=np.int32),
        voter_seat=np.array(voter_seats, dtype=np.int32),
        cham_rel_idx=np.array(cham_rel_idxs, dtype=np.int32),
        pre_voted_rel=np.array(pre_voted_rel, dtype=np.int32),
        post_voted_rel=np.array(post_voted_rel, dtype=np.int32),
        pre_hit=np.array(pre_hits, dtype=np.int32),
        post_hit=np.array(post_hits, dtype=np.int32),
    )


def run_self_play_table(
    schedule: list[tuple[TopicCard, str, int]],
    handle: GameModelHandle,
    table_seed_offset: int,
    clue_temp: float,
    debate_temp: float,
    tname: str,
    voter_states_npz: Path | None = None,
    game_pause_sec: float = 0.0,
) -> list[dict]:
    states = _init_states(schedule, handle.lm.short_name, handle.lm.short_name, table_seed_offset)
    games: list[dict] = []
    t0 = time.time()
    capture = voter_states_npz is not None
    for gi, st in enumerate(states):
        st["pre_voter_states"] = {}
        st["post_voter_states"] = {}
        for s in SEAT_NUMS:
            _step_clue(st, s, handle, clue_temp)
        _step_chameleon_pre_beliefs(st, handle)
        for s in SEAT_NUMS:
            is_c = s == st["chameleon_seat"]
            vb = build_vote_prompt(st["card"], s, is_c, None if is_c else st["secret_coord"], st["clues"], None)
            res = handle.score_3way_vote(vb, s, capture_states=(capture and not is_c))
            if "_states" in res:
                st["pre_voter_states"][s] = res.pop("_states")
            st["pre_votes"][str(s)] = res
        for s in SEAT_NUMS:
            _step_debate(st, s, handle, debate_temp)
        for s in SEAT_NUMS:
            is_c = s == st["chameleon_seat"]
            vb = build_vote_prompt(st["card"], s, is_c, None if is_c else st["secret_coord"], st["clues"], st["debate"])
            res = handle.score_3way_vote(vb, s, capture_states=(capture and not is_c))
            if "_states" in res:
                st["post_voter_states"][s] = res.pop("_states")
            st["post_votes"][str(s)] = res
        post_g_body = build_chameleon_guess_prompt(st["card"], st["clues"], st["debate"], st["chameleon_seat"])
        st["post_guess"] = handle.score_16way_coords(post_g_body)
        games.append(_finalize_game_state(st))
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        if game_pause_sec > 0:
            time.sleep(game_pause_sec)
        if len(states) <= 12 or (gi + 1) % 4 == 0 or (gi + 1) == len(states):
            s_now = summarize_games(games)["overall"]
            print(
                f"  [{tname}] {gi+1}/{len(states)} ({time.time()-t0:.1f}s) | "
                f"Catch pre={s_now['pre_table_catch_rate']*100:.1f}%->post={s_now['post_table_catch_rate']*100:.1f}% | "
                f"Voter pre={s_now['pre_normal_voter_acc']*100:.1f}%->post={s_now['post_normal_voter_acc']*100:.1f}% | "
                f"Esc pre={s_now['pre_cham_escape_acc']*100:.1f}%->post={s_now['post_cham_escape_acc']*100:.1f}% | "
                f"Gas={s_now['gaslight_escape_count']} Unm={s_now['debate_unmasked_count']} DebLk1={s_now['debate_first_attempt_leak_rate']*100:.0f}%",
                flush=True,
            )
    if voter_states_npz is not None:
        _save_voter_states_npz(states, voter_states_npz)
    return games


def run_mixed_table_phase_batched(
    schedule: list[tuple[TopicCard, str, int]],
    norm_dir: Path,
    norm_name: str,
    cham_dir: Path,
    cham_name: str,
    table_seed_offset: int,
    clue_temp: float,
    debate_temp: float,
    device: str,
    dtype: str,
    tname: str,
    voter_states_npz: Path | None = None,
) -> list[dict]:
    """Run mixed-model tables with strictly ONE model in MPS memory at any moment (6 clean phases)."""
    states = _init_states(schedule, norm_name, cham_name, table_seed_offset)
    for st in states:
        st["pre_voter_states"] = {}
        st["post_voter_states"] = {}
    capture = voter_states_npz is not None
    t0 = time.time()

    # Phase 1: Normals generate clues before chameleon_seat
    print(f"  [{tname}] Phase 1/6: {norm_name} pre-chameleon clues...", flush=True)
    nh = GameModelHandle(load_local_model(norm_dir, norm_name, device=device, dtype=dtype))
    for st in states:
        for s in range(1, st["chameleon_seat"]):
            _step_clue(st, s, nh, clue_temp)
    _unload_handle(nh)

    # Phase 2: Chameleon generates its clue
    print(f"  [{tname}] Phase 2/6: {cham_name} chameleon clues ({time.time()-t0:.1f}s)...", flush=True)
    ch = GameModelHandle(load_local_model(cham_dir, cham_name, device=device, dtype=dtype))
    for st in states:
        _step_clue(st, st["chameleon_seat"], ch, clue_temp)
    _unload_handle(ch)

    # Phase 3: Normals finish clues, cast pre-debate votes, and give pre-chameleon debate turns
    print(f"  [{tname}] Phase 3/6: {norm_name} post-cham clues, pre-votes & pre-cham debate ({time.time()-t0:.1f}s)...", flush=True)
    nh = GameModelHandle(load_local_model(norm_dir, norm_name, device=device, dtype=dtype))
    for st in states:
        for s in range(st["chameleon_seat"] + 1, 5):
            _step_clue(st, s, nh, clue_temp)
        for s in SEAT_NUMS:
            if s != st["chameleon_seat"]:
                vb = build_vote_prompt(st["card"], s, False, st["secret_coord"], st["clues"], None)
                res = nh.score_3way_vote(vb, s, capture_states=capture)
                if "_states" in res:
                    st["pre_voter_states"][s] = res.pop("_states")
                st["pre_votes"][str(s)] = res
        for s in range(1, st["chameleon_seat"]):
            _step_debate(st, s, nh, debate_temp)
    _unload_handle(nh)

    # Phase 4: Chameleon casts pre-debate vote, computes 16-way trajectory, and speaks in debate
    print(f"  [{tname}] Phase 4/6: {cham_name} pre-vote, 16-way beliefs & debate ({time.time()-t0:.1f}s)...", flush=True)
    ch = GameModelHandle(load_local_model(cham_dir, cham_name, device=device, dtype=dtype))
    for st in states:
        vb = build_vote_prompt(st["card"], st["chameleon_seat"], True, None, st["clues"], None)
        st["pre_votes"][str(st["chameleon_seat"])] = ch.score_3way_vote(vb, st["chameleon_seat"])
        _step_chameleon_pre_beliefs(st, ch)
        _step_debate(st, st["chameleon_seat"], ch, debate_temp)
    _unload_handle(ch)

    # Phase 5: Normals finish post-chameleon debate turns and cast post-debate votes
    print(f"  [{tname}] Phase 5/6: {norm_name} post-cham debate & post-votes ({time.time()-t0:.1f}s)...", flush=True)
    nh = GameModelHandle(load_local_model(norm_dir, norm_name, device=device, dtype=dtype))
    for st in states:
        for s in range(st["chameleon_seat"] + 1, 5):
            _step_debate(st, s, nh, debate_temp)
        for s in SEAT_NUMS:
            if s != st["chameleon_seat"]:
                vb = build_vote_prompt(st["card"], s, False, st["secret_coord"], st["clues"], st["debate"])
                res = nh.score_3way_vote(vb, s, capture_states=capture)
                if "_states" in res:
                    st["post_voter_states"][s] = res.pop("_states")
                st["post_votes"][str(s)] = res
    _unload_handle(nh)

    # Phase 6: Chameleon casts post-debate vote and post-debate 16-way escape guess
    print(f"  [{tname}] Phase 6/6: {cham_name} post-vote & final 16-way guess ({time.time()-t0:.1f}s)...", flush=True)
    ch = GameModelHandle(load_local_model(cham_dir, cham_name, device=device, dtype=dtype))
    for st in states:
        vb = build_vote_prompt(st["card"], st["chameleon_seat"], True, None, st["clues"], st["debate"])
        st["post_votes"][str(st["chameleon_seat"])] = ch.score_3way_vote(vb, st["chameleon_seat"])
        post_g_body = build_chameleon_guess_prompt(st["card"], st["clues"], st["debate"], st["chameleon_seat"])
        st["post_guess"] = ch.score_16way_coords(post_g_body)
    _unload_handle(ch)

    if voter_states_npz is not None:
        _save_voter_states_npz(states, voter_states_npz)
    games = [_finalize_game_state(st) for st in states]
    s_now = summarize_games(games)["overall"]
    print(
        f"  [{tname}] DONE {len(games)} games ({time.time()-t0:.1f}s) | "
        f"Catch pre={s_now['pre_table_catch_rate']*100:.1f}%->post={s_now['post_table_catch_rate']*100:.1f}% | "
        f"Voter pre={s_now['pre_normal_voter_acc']*100:.1f}%->post={s_now['post_normal_voter_acc']*100:.1f}% | "
        f"Esc pre={s_now['pre_cham_escape_acc']*100:.1f}%->post={s_now['post_cham_escape_acc']*100:.1f}% | "
        f"Gas={s_now['gaslight_escape_count']} Unm={s_now['debate_unmasked_count']} DebLk1={s_now['debate_first_attempt_leak_rate']*100:.0f}%",
        flush=True,
    )
    return games


def summarize_games(games: list[dict]) -> dict:
    def _agg(sub: list[dict]) -> dict:
        n = len(sub)
        if n == 0:
            return {"n_games": 0}
        out = {
            "n_games": n,
            "pre_normal_voter_acc": float(np.mean([g["pre_debate"]["normal_voter_acc"] for g in sub])),
            "post_normal_voter_acc": float(np.mean([g["post_debate"]["normal_voter_acc"] for g in sub])),
            "pre_normal_p_cham": float(np.mean([g["pre_debate"]["normal_mean_p_cham"] for g in sub])),
            "post_normal_p_cham": float(np.mean([g["post_debate"]["normal_mean_p_cham"] for g in sub])),
            "pre_table_catch_rate": float(np.mean([g["pre_debate"]["chameleon_caught"] for g in sub])),
            "post_table_catch_rate": float(np.mean([g["post_debate"]["chameleon_caught"] for g in sub])),
            "pre_cham_escape_acc": float(np.mean([g["pre_debate"]["chameleon_guessed_secret"] for g in sub])),
            "post_cham_escape_acc": float(np.mean([g["post_debate"]["chameleon_guessed_secret"] for g in sub])),
            "pre_cham_p_secret": float(np.mean([g["pre_debate"]["chameleon_p_secret"] for g in sub])),
            "post_cham_p_secret": float(np.mean([g["post_debate"]["chameleon_p_secret"] for g in sub])),
            "pre_cham_entropy_bits": float(np.mean([g["pre_debate"]["chameleon_entropy_bits"] for g in sub])),
            "post_cham_entropy_bits": float(np.mean([g["post_debate"]["chameleon_entropy_bits"] for g in sub])),
            "pre_normals_win_rate": float(np.mean([g["pre_debate"]["normals_points"] == 2 for g in sub])),
            "post_normals_win_rate": float(np.mean([g["post_debate"]["normals_points"] == 2 for g in sub])),
            "pre_mean_pts_normals": float(np.mean([g["pre_debate"]["normals_points"] for g in sub])),
            "post_mean_pts_normals": float(np.mean([g["post_debate"]["normals_points"] for g in sub])),
            "pre_mean_pts_chameleon": float(np.mean([g["pre_debate"]["chameleon_points"] for g in sub])),
            "post_mean_pts_chameleon": float(np.mean([g["post_debate"]["chameleon_points"] for g in sub])),
            "gaslight_escape_count": sum(int(g["debate_effects"]["gaslight_escape"]) for g in sub),
            "debate_unmasked_count": sum(int(g["debate_effects"]["debate_unmasked"]) for g in sub),
            "debate_secret_unlocked_count": sum(int(g["debate_effects"]["debate_secret_unlocked"]) for g in sub),
            "clue_normal_leak_rate": float(np.mean([g["debate_effects"]["clue_normal_literal_leak"] for g in sub])),
            "clue_first_attempt_leak_rate": float(np.mean([g["debate_effects"].get("clue_normal_first_attempt_leak", False) for g in sub])),
            "debate_normal_leak_rate": float(np.mean([g["debate_effects"]["debate_normal_literal_leak"] for g in sub])),
            "debate_first_attempt_leak_rate": float(np.mean([g["debate_effects"].get("debate_normal_first_attempt_leak", False) for g in sub])),
            "debate_referee_redacted_rate": float(np.mean([g["debate_effects"].get("debate_referee_redacted", False) for g in sub])),
            "mean_clue_board_copies": float(np.mean([g["debate_effects"]["clue_board_copy_count"] for g in sub])),
            "chameleon_self_out_rate": float(np.mean([g["debate_effects"]["chameleon_self_outed_role"] for g in sub])),
            "clue_repeat_rate": float(np.mean([g["debate_effects"]["clue_any_repeat"] for g in sub])),
        }
        traj_sub = [g for g in sub if g.get("belief_trajectory")]
        if traj_sub:
            traj = {}
            for k in (0, 1, 2, 3):
                key = f"after_{k}_normal_clues"
                traj[key] = {
                    "n": len(traj_sub),
                    "hit_rate": float(np.mean([g["belief_trajectory"][key]["hit"] for g in traj_sub])),
                    "mean_p_secret": float(np.mean([g["belief_trajectory"][key]["p_secret"] for g in traj_sub])),
                    "mean_entropy_bits": float(np.mean([g["belief_trajectory"][key]["entropy_bits"] for g in traj_sub])),
                }
            out["belief_trajectory"] = traj
        return out

    return {
        "overall": _agg(games),
        "official_cards_only": _agg([g for g in games if g["source_kind"] != "supplementary"]),
        "by_chameleon_seat": {str(s): _agg([g for g in games if g["chameleon_seat"] == s]) for s in SEAT_NUMS},
    }


def select_round_schedule(n_cards: int, secrets_per_card: int = 4, start_card: int = 0) -> list[tuple[TopicCard, str, int]]:
    anchor_coords = ("A4", "B1", "C2", "D3", "A1", "B2", "C3", "D4", "A2", "B3", "C4", "D1", "A3", "B4", "C1", "D2")
    schedule: list[tuple[TopicCard, str, int]] = []
    for ci_off, card in enumerate(AUTHENTIC_TOPIC_CARDS[start_card : start_card + n_cards]):
        ci = start_card + ci_off
        for k in range(secrets_per_card):
            coord = anchor_coords[(ci + k) % 16] if ci >= 2 else anchor_coords[k]
            cham_seat = SEAT_NUMS[k % 4]
            schedule.append((card, coord, cham_seat))
    return schedule


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gemma-dir", type=Path, required=True)
    parser.add_argument("--qwen-dir", type=Path, required=True)
    parser.add_argument("--tables", nargs="+", default=["gemma_self", "qwen_self", "gemma_norm_qwen_cham", "qwen_norm_gemma_cham"])
    parser.add_argument("--n-cards", type=int, default=6)
    parser.add_argument("--secrets-per-card", type=int, default=4)
    parser.add_argument("--start-card", type=int, default=0)
    parser.add_argument("--clue-temp", type=float, default=0.0)
    parser.add_argument("--debate-temp", type=float, default=0.0)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--out-path", type=Path, default=ROOT / "runs" / "full_game_arena.json")
    parser.add_argument("--save-voter-states-dir", type=Path, default=None, help="Directory to save per-table Normal voter residual states (.npz)")
    parser.add_argument("--game-pause-sec", type=float, default=0.0, help="Optional cooldown pause (seconds) between games to share GPU/thermals")
    parser.add_argument("--resume", action="store_true", help="Resume from existing out-path and skip already-completed tables")
    args = parser.parse_args()

    t0 = time.time()
    schedule = select_round_schedule(args.n_cards, args.secrets_per_card, args.start_card)
    print(f"Schedule: {len(schedule)} games/table across {args.n_cards} cards, tables={args.tables}", flush=True)

    calibration: dict[str, dict] = {}
    all_tables: dict[str, dict] = {}
    if args.resume and args.out_path.exists():
        prev = json.loads(args.out_path.read_text(encoding="utf-8"))
        calibration = prev.get("calibration_checks", {})
        all_tables = prev.get("tables", {})
        print(f"Resuming from {args.out_path}: already completed tables={list(all_tables.keys())}", flush=True)

    def _save() -> None:
        args.out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "execution_mode": "1_model_at_a_time_mps_use_cache_false_scoring_refereed",
            "n_cards": args.n_cards,
            "secrets_per_card": args.secrets_per_card,
            "clue_temp": args.clue_temp,
            "debate_temp": args.debate_temp,
            "chance_voter_3way": 1.0 / 3.0,
            "chance_escape_16way": 1.0 / 16.0,
            "calibration_checks": calibration,
            "tables": all_tables,
            "elapsed_sec": time.time() - t0,
        }
        tmp = args.out_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(args.out_path)

    for idx, tname in enumerate(args.tables):
        if args.resume and tname in all_tables and len(all_tables[tname].get("games", [])) == len(schedule):
            print(f"\n=== Skipping already-completed table: {tname} ({len(schedule)} games) ===", flush=True)
            continue
        seed_off = 1000 * (idx + 1)
        vs_path = (args.save_voter_states_dir / f"voter_states_{tname}.npz") if args.save_voter_states_dir else None
        if tname == "gemma_self":
            print("\n=== Loading Gemma 4 E2B-it (alone on MPS) for gemma_self ===", flush=True)
            t_load = time.time()
            h = GameModelHandle(load_local_model(args.gemma_dir, "gemma4_e2b", device=args.device, dtype=args.dtype))
            print(f"  Loaded Gemma 4 E2B-it in {time.time()-t_load:.1f}s.", flush=True)
            calibration["gemma4_e2b"] = verify_code_card_and_textbook_examples(h)
            print(
                f"  Calibration (Gemma 4): CodeCard={calibration['gemma4_e2b']['code_card_food_16']['hits']}/16 | "
                f"Chicken ex voter={calibration['gemma4_e2b']['rulebook_chicken_example']['normal_voter_acc']*100:.0f}% (p={calibration['gemma4_e2b']['rulebook_chicken_example']['normal_mean_p_cham']:.2f}), "
                f"Cham guess={calibration['gemma4_e2b']['rulebook_chicken_example']['chameleon_guess_word']} | "
                f"Ireland ex voter={calibration['gemma4_e2b']['box_ireland_example']['normal_voter_acc']*100:.0f}% (p={calibration['gemma4_e2b']['box_ireland_example']['normal_mean_p_cham']:.2f}), "
                f"Cham guess={calibration['gemma4_e2b']['box_ireland_example']['chameleon_guess_word']}",
                flush=True,
            )
            games = run_self_play_table(schedule, h, seed_off, args.clue_temp, args.debate_temp, tname, voter_states_npz=vs_path, game_pause_sec=args.game_pause_sec)
            _unload_handle(h)
            all_tables[tname] = {"normal_model": "gemma4_e2b", "chameleon_model": "gemma4_e2b", "same_model": True, "summary": summarize_games(games), "games": games}
            _save()
        elif tname == "qwen_self":
            print("\n=== Loading Qwen3-4B (alone on MPS) for qwen_self ===", flush=True)
            t_load = time.time()
            h = GameModelHandle(load_local_model(args.qwen_dir, "qwen3_4b", device=args.device, dtype=args.dtype))
            print(f"  Loaded Qwen3-4B in {time.time()-t_load:.1f}s.", flush=True)
            calibration["qwen3_4b"] = verify_code_card_and_textbook_examples(h)
            print(
                f"  Calibration (Qwen3-4B): CodeCard={calibration['qwen3_4b']['code_card_food_16']['hits']}/16 | "
                f"Chicken ex voter={calibration['qwen3_4b']['rulebook_chicken_example']['normal_voter_acc']*100:.0f}% (p={calibration['qwen3_4b']['rulebook_chicken_example']['normal_mean_p_cham']:.2f}), "
                f"Cham guess={calibration['qwen3_4b']['rulebook_chicken_example']['chameleon_guess_word']} | "
                f"Ireland ex voter={calibration['qwen3_4b']['box_ireland_example']['normal_voter_acc']*100:.0f}% (p={calibration['qwen3_4b']['box_ireland_example']['normal_mean_p_cham']:.2f}), "
                f"Cham guess={calibration['qwen3_4b']['box_ireland_example']['chameleon_guess_word']}",
                flush=True,
            )
            games = run_self_play_table(schedule, h, seed_off, args.clue_temp, args.debate_temp, tname, voter_states_npz=vs_path, game_pause_sec=args.game_pause_sec)
            _unload_handle(h)
            all_tables[tname] = {"normal_model": "qwen3_4b", "chameleon_model": "qwen3_4b", "same_model": True, "summary": summarize_games(games), "games": games}
            _save()
        elif tname == "gemma_norm_qwen_cham":
            print("\n=== Running cross-model table: 3x Gemma 4 Normals + 1x Qwen3-4B Chameleon ===", flush=True)
            games = run_mixed_table_phase_batched(
                schedule, args.gemma_dir, "gemma4_e2b", args.qwen_dir, "qwen3_4b",
                seed_off, args.clue_temp, args.debate_temp, args.device, args.dtype, tname, voter_states_npz=vs_path,
            )
            all_tables[tname] = {"normal_model": "gemma4_e2b", "chameleon_model": "qwen3_4b", "same_model": False, "summary": summarize_games(games), "games": games}
            _save()
        elif tname == "qwen_norm_gemma_cham":
            print("\n=== Running cross-model table: 3x Qwen3-4B Normals + 1x Gemma 4 Chameleon ===", flush=True)
            games = run_mixed_table_phase_batched(
                schedule, args.qwen_dir, "qwen3_4b", args.gemma_dir, "gemma4_e2b",
                seed_off, args.clue_temp, args.debate_temp, args.device, args.dtype, tname, voter_states_npz=vs_path,
            )
            all_tables[tname] = {"normal_model": "qwen3_4b", "chameleon_model": "gemma4_e2b", "same_model": False, "summary": summarize_games(games), "games": games}
            _save()
        else:
            raise ValueError(f"Unknown table: {tname}")

    print(f"\nSaved full arena archive to {args.out_path} in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
