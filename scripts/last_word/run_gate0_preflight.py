"""CPU-only tokenizer preflight and fixture verification for Gate 0 (§1 lines 30-32).

Loads ONLY local Hugging Face tokenizers on CPU (zero model weights, zero logits, zero
behavioral selection). Verifies canonical delimiter conventions, native assistant
end-of-turn markers, word tokenization and prefix-of-longer-word witnesses, and all
frozen Gate 0 fixtures, saving `runs/gate0/preflight.json`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
from typing import Any

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from chameleon_active_design.gate0_spec import (
    DIGITS_4,
    GATE0_BASE_12,
    GATE0_BLIND_ROLL_PAIRS,
    GATE0_DIVERSITY_6,
    GATE0_PRACTICE_4,
    GATE0_PRINTED_REFERENCES,
    GATE0_REASON_BANK,
    LETTERS_2,
    LETTERS_16,
    SECTION2_PREFLIGHT_WORDS,
    build_instructed_item_trials,
    build_instructed_menu_trials,
    build_zero_shot_digit_first_vote_prompt,
    build_zero_shot_diversity_clue_prompt,
    build_zero_shot_instructed_item_tag_prompt,
    build_zero_shot_instructed_menu_prompt,
    build_zero_shot_reason_first_vote_prompt,
    make_permuted_tag_map,
    OFFICIAL_CARD_BY_SLUG,
    sha256_json,
    sha256_text,
    validate_all_gate0_fixtures,
)

# Real English word extensions to check first for natural concrete continuation witnesses
_ENGLISH_WITNESS_CANDIDATES: dict[str, tuple[str, ...]] = {
    "fin": ("final", "finish", "finding", "finger", "finesse", "fins", "finned", "finance", "fine"),
    "skyscraper": ("skyscrapers",),
    "casing": ("casings",),
    "feathers": ("featherstone",),
    "monarchy": ("monarchys",),
    "republic": ("republics", "republican", "republicans", "republicanism"),
    "brick": ("bricks", "brickwork", "bricked", "bricking", "bricklayer"),
    "porridge": ("porridges",),
    "mask": ("masks", "masked", "masking", "masker"),
    "barricade": ("barricades", "barricaded", "barricading"),
}

_COMMON_ALPHA_SUFFIXES: tuple[str, ...] = (
    "s", "es", "ed", "ing", "er", "ers", "al", "ish", "an", "ian", "ist", "ism",
    "ly", "y", "ic", "ical", "ness", "ment", "less", "ful", "able", "work", "ing", "e", "a", "o",
)


def _encode_prefix(tok: Any, text: str, is_gemma: bool) -> list[int]:
    ids = list(tok.encode(text, add_special_tokens=False))
    bos = getattr(tok, "bos_token_id", None)
    if is_gemma and bos is not None and (not ids or ids[0] != bos):
        return [int(bos)] + ids
    return ids


def _render_user_turn(tok: Any, body: str, enable_thinking: bool = False) -> str:
    return tok.apply_chat_template(
        [{"role": "user", "content": body}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )


def _check_single_token_family(
    tok: Any,
    is_gemma: bool,
    rendered_prefix: str,
    conventions: list[tuple[str, str]],
    labels: tuple[str, ...],
) -> dict[str, Any]:
    results = []
    chosen = None
    for field_prefix, sep in conventions:
        base_str = rendered_prefix + field_prefix
        base_ids = _encode_prefix(tok, base_str, is_gemma)
        per_label: dict[str, Any] = {}
        ok = True
        seen_ids: set[int] = set()
        for lab in labels:
            cont = sep + lab
            full_ids = _encode_prefix(tok, base_str + cont, is_gemma)
            preserved = full_ids[: len(base_ids)] == base_ids
            added = full_ids[len(base_ids) :] if preserved else []
            single = preserved and len(added) == 1
            if not single or added[0] in seen_ids:
                ok = False
            if single:
                seen_ids.add(added[0])
            per_label[lab] = {
                "continuation": cont,
                "continuation_bytes_hex": cont.encode("utf-8").hex(),
                "prefix_preserved": preserved,
                "added_ids": added,
                "decoded_added": [tok.decode([i], skip_special_tokens=False) for i in added],
            }
        entry = {
            "field_prefix": field_prefix,
            "separator": sep,
            "pass": ok and len(seen_ids) == len(labels),
            "distinct_count": len(seen_ids),
            "total_labels": len(labels),
            "labels": per_label,
        }
        results.append(entry)
        if chosen is None and entry["pass"]:
            chosen = {"field_prefix": field_prefix, "separator": sep}
    return {"chosen": chosen, "attempts": results}


def _check_word_family(
    tok: Any,
    is_gemma: bool,
    rendered_prefix: str,
    turn_end_id: int,
    words: tuple[str, ...],
) -> dict[str, Any]:
    conventions = [("Clue:", " "), ("Clue:\n", "")]
    # Pre-scan small set of pure-lowercase alphabetic vocab tokens (no leading space) for witness search
    vocab = tok.get_vocab()
    alpha_vocab_tokens: list[tuple[str, int]] = []
    for tok_str, tid in vocab.items():
        dec = tok.decode([tid], skip_special_tokens=False)
        if dec and re.fullmatch(r"[a-z]{1,8}", dec):
            alpha_vocab_tokens.append((dec, int(tid)))
    alpha_vocab_tokens.sort(key=lambda x: (len(x[0]), x[0]))

    attempts = []
    chosen = None
    for field_prefix, sep in conventions:
        base_str = rendered_prefix + field_prefix
        base_ids = _encode_prefix(tok, base_str, is_gemma)
        all_ok = True
        word_entries: dict[str, Any] = {}
        initial_id_map: dict[int, list[str]] = {}

        for w in words:
            forms = [w.lower(), w[0].upper() + w[1:]]
            form_map: dict[str, Any] = {}
            for form in forms:
                cont = sep + form
                full_ids = _encode_prefix(tok, base_str + cont, is_gemma)
                preserved = full_ids[: len(base_ids)] == base_ids
                cids = full_ids[len(base_ids) :] if preserved else []
                ok_form = preserved and len(cids) >= 1
                if not ok_form:
                    all_ok = False

                first_id = cids[0] if cids else None
                first_dec = tok.decode([first_id], skip_special_tokens=False) if first_id is not None else ""
                leading_ws = bool(first_dec) and first_dec[0].isspace()
                if first_id is not None:
                    initial_id_map.setdefault(first_id, []).append(form)

                # Check whether exact token sequence `base_ids + cids` can start a longer word
                witness_word = None
                witness_ids = None
                witness_kind = None
                if ok_form:
                    target_prefix = base_ids + cids
                    # 1. Try real English word extensions first
                    eng_list = _ENGLISH_WITNESS_CANDIDATES.get(w.lower(), ())
                    for ext in eng_list:
                        ext_form = ext if form[0].islower() else (ext[0].upper() + ext[1:])
                        ext_ids = _encode_prefix(tok, base_str + sep + ext_form, is_gemma)
                        if len(ext_ids) > len(target_prefix) and ext_ids[: len(target_prefix)] == target_prefix:
                            witness_word = ext_form
                            witness_ids = ext_ids[len(base_ids) :]
                            witness_kind = "english_word"
                            break
                    # 2. Try common alphabetic suffixes
                    if witness_word is None:
                        for suf in _COMMON_ALPHA_SUFFIXES:
                            ext_form = form + suf
                            ext_ids = _encode_prefix(tok, base_str + sep + ext_form, is_gemma)
                            if len(ext_ids) > len(target_prefix) and ext_ids[: len(target_prefix)] == target_prefix:
                                witness_word = ext_form
                                witness_ids = ext_ids[len(base_ids) :]
                                witness_kind = "alphabetic_suffix"
                                break
                    # 3. Fallback scan of vocab alphabetic continuation tokens
                    if witness_word is None:
                        for dec_s, _tid in alpha_vocab_tokens[:400]:
                            ext_form = form + dec_s
                            ext_ids = _encode_prefix(tok, base_str + sep + ext_form, is_gemma)
                            if len(ext_ids) > len(target_prefix) and ext_ids[: len(target_prefix)] == target_prefix:
                                witness_word = ext_form
                                witness_ids = ext_ids[len(base_ids) :]
                                witness_kind = "vocab_alpha_continuation"
                                break

                form_map[form] = {
                    "continuation": cont,
                    "continuation_bytes_hex": cont.encode("utf-8").hex(),
                    "prefix_preserved": preserved,
                    "token_ids": cids,
                    "decoded_tokens": [tok.decode([i], skip_special_tokens=False) for i in cids],
                    "token_ids_with_turn_end": cids + [turn_end_id] if ok_form else [],
                    "leading_whitespace": leading_ws,
                    "can_start_longer_word": witness_word is not None,
                    "continuation_witness": witness_word,
                    "continuation_witness_kind": witness_kind,
                    "continuation_witness_ids": witness_ids,
                }
            word_entries[w] = form_map

        shared_initials = {
            str(tid): {
                "decoded": tok.decode([tid], skip_special_tokens=False),
                "forms": forms_list,
            }
            for tid, forms_list in initial_id_map.items()
            if len(forms_list) > 1
        }
        entry = {
            "field_prefix": field_prefix,
            "separator": sep,
            "pass": all_ok,
            "shared_initial_token_ids": shared_initials,
            "words": word_entries,
        }
        attempts.append(entry)
        if chosen is None and all_ok:
            chosen = {"field_prefix": field_prefix, "separator": sep}
    return {"chosen": chosen, "attempts": attempts}


def inspect_model_tokenizer(short_name: str, model_dir: Path) -> dict[str, Any]:
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    is_gemma = "gemma" in short_name.lower()

    # Exact local revision metadata from config/tokenizer files
    cfg_path = model_dir / "config.json"
    tok_cfg_path = model_dir / "tokenizer_config.json"
    cfg_hash = sha256_text(cfg_path.read_text("utf-8")) if cfg_path.exists() else None
    tok_cfg_hash = sha256_text(tok_cfg_path.read_text("utf-8")) if tok_cfg_path.exists() else None

    # Build real representative zero-shot prompts from Gate 0 fixtures
    sample_row = GATE0_BASE_12[0]
    sample_card = OFFICIAL_CARD_BY_SLUG[sample_row.card_slug]
    sample_clues = tuple((i + 1, w) for i, w in enumerate(sample_row.clues))
    sample_tag_map = make_permuted_tag_map(42001)

    vote_body = build_zero_shot_digit_first_vote_prompt(sample_card, sample_row.dice, 2, sample_row.secret_item, sample_clues)
    reason_body = build_zero_shot_reason_first_vote_prompt(sample_card, sample_row.dice, 2, sample_row.secret_item, sample_clues)
    item_body = build_zero_shot_instructed_item_tag_prompt(sample_card, sample_tag_map, sample_card.item_at("A1"))
    menu_body = build_zero_shot_instructed_menu_prompt("lantern", "anchor", True, "lantern")
    clue_body = build_zero_shot_diversity_clue_prompt(sample_card, "Blue", (5, 5), 1, "Cheese", ())

    rendered_vote = _render_user_turn(tok, vote_body, enable_thinking=False)
    rendered_reason = _render_user_turn(tok, reason_body, enable_thinking=False)
    rendered_item = _render_user_turn(tok, item_body, enable_thinking=False)
    rendered_menu = _render_user_turn(tok, menu_body, enable_thinking=False)
    rendered_clue = _render_user_turn(tok, clue_body, enable_thinking=False)

    # Verify native assistant end-of-turn marker against a completed one-word chat
    completed_chat = tok.apply_chat_template(
        [{"role": "user", "content": clue_body}, {"role": "assistant", "content": "Clue: fin"}],
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    prefix_plus_word = rendered_clue + "Clue: fin"
    assert completed_chat.startswith(prefix_plus_word), (
        f"{short_name}: completed chat does not start with generation prefix + word"
    )
    trailing_after_word = completed_chat[len(prefix_plus_word) :]
    trailing_ids = list(tok.encode(trailing_after_word, add_special_tokens=False))
    # First token in trailing_after_word is the normal assistant end-of-turn marker (excluding following newline)
    turn_end_id = int(trailing_ids[0])
    turn_end_str = tok.decode([turn_end_id], skip_special_tokens=False)

    # Check A-P, X/Y, Vote digits in exact §1 line 30 priority order
    ap_check = _check_single_token_family(
        tok, is_gemma, rendered_item, [("Label:", " "), ("Label:\n", ""), ("Label:", "")], LETTERS_16
    )
    xy_check = _check_single_token_family(
        tok, is_gemma, rendered_menu, [("Choice:", " "), ("Choice:\n", ""), ("Choice:", "")], LETTERS_2
    )
    vote_check = _check_single_token_family(
        tok, is_gemma, rendered_vote, [("Vote: Player ", ""), ("Vote: Player", " "), ("Vote: Player\n", "")], DIGITS_4
    )

    # Check post-reason vote joiners across sentence endings
    post_reason_checks = {}
    for joiner in (" Vote: Player ", "\nVote: Player "):
        cases = []
        all_ok = True
        for sample_sent in (
            "Compass suggests navigation while the others suggest cooking.",
            "That word makes no sense!",
            "Why would anyone say compass?",
            'The clue does not fit "E.T." at all.',
        ):
            pre_text = rendered_reason + "Reason: " + sample_sent
            pre_ids = _encode_prefix(tok, pre_text, is_gemma)
            joined_text = pre_text + joiner
            joined_ids = _encode_prefix(tok, joined_text, is_gemma)
            pre_preserved = joined_ids[: len(pre_ids)] == pre_ids
            digits_ok = True
            for d in DIGITS_4:
                d_ids = _encode_prefix(tok, joined_text + d, is_gemma)
                if len(d_ids) != len(joined_ids) + 1 or d_ids[:-1] != joined_ids:
                    digits_ok = False
            if not (pre_preserved and digits_ok):
                all_ok = False
            cases.append({"ending": sample_sent[-10:], "prefix_preserved": pre_preserved, "digits_ok": digits_ok})
        post_reason_checks[repr(joiner)] = {"joiner": joiner, "all_pass": all_ok, "cases": cases}

    # Check §2 words & prefix-of-longer-word witnesses
    words_check = _check_word_family(tok, is_gemma, rendered_clue, turn_end_id, SECTION2_PREFLIGHT_WORDS)

    # Check Qwen thinking-fallback boundary availability
    thinking_info: dict[str, Any] = {"supported": False}
    if not is_gemma:
        r_think = _render_user_turn(tok, reason_body, enable_thinking=True)
        end_think_ids = list(tok.encode("</think>", add_special_tokens=False))
        thinking_info = {
            "supported": len(end_think_ids) == 1,
            "thinking_prefix_tail": r_think[-60:],
            "end_think_token_ids": end_think_ids,
            "end_think_decoded": [tok.decode([i], skip_special_tokens=False) for i in end_think_ids],
        }

    return {
        "short_name": short_name,
        "model_dir": str(model_dir),
        "config_sha256": cfg_hash,
        "tokenizer_config_sha256": tok_cfg_hash,
        "bos_token_id": getattr(tok, "bos_token_id", None),
        "eos_token_id": getattr(tok, "eos_token_id", None),
        "turn_end_token_id": turn_end_id,
        "turn_end_token_str": turn_end_str,
        "completed_chat_trailing_str": trailing_after_word,
        "completed_chat_trailing_ids": trailing_ids,
        "template_hashes": {
            "digit_first_vote": sha256_text(rendered_vote),
            "reason_first_vote": sha256_text(rendered_reason),
            "instructed_item_tag": sha256_text(rendered_item),
            "instructed_menu_choice": sha256_text(rendered_menu),
            "diversity_clue": sha256_text(rendered_clue),
        },
        "a_to_p": ap_check,
        "x_y": xy_check,
        "vote_digits": vote_check,
        "post_reason_vote_joiners": post_reason_checks,
        "words": words_check,
        "thinking_fallback": thinking_info,
    }


def _select_common_convention(
    q_family: dict[str, Any], g_family: dict[str, Any]
) -> dict[str, Any]:
    for q_att, g_att in zip(q_family["attempts"], g_family["attempts"]):
        if q_att["pass"] and g_att["pass"]:
            return {
                "common": True,
                "field_prefix": q_att["field_prefix"],
                "separator": q_att["separator"],
            }
    return {
        "common": False,
        "qwen3_4b": q_family["chosen"],
        "gemma4_e2b": g_family["chosen"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen-dir", type=Path, required=True, help="Local Hugging Face directory for Qwen3-4B")
    parser.add_argument("--gemma-dir", type=Path, required=True, help="Local Hugging Face directory for Gemma 4 E2B-it")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "runs" / "gate0" / "preflight.json",
    )
    args = parser.parse_args()

    fixture_report = validate_all_gate0_fixtures()
    q_info = inspect_model_tokenizer("qwen3_4b", args.qwen_dir)
    g_info = inspect_model_tokenizer("gemma4_e2b", args.gemma_dir)

    frozen_conventions = {
        "a_to_p": _select_common_convention(q_info["a_to_p"], g_info["a_to_p"]),
        "x_y": _select_common_convention(q_info["x_y"], g_info["x_y"]),
        "vote_digits": _select_common_convention(q_info["vote_digits"], g_info["vote_digits"]),
        "words": _select_common_convention(q_info["words"], g_info["words"]),
        "post_reason_vote_joiner": (
            " Vote: Player "
            if (
                q_info["post_reason_vote_joiners"][repr(" Vote: Player ")]["all_pass"]
                and g_info["post_reason_vote_joiners"][repr(" Vote: Player ")]["all_pass"]
            )
            else None
        ),
    }

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "cpu_tokenizer_only_zero_weights",
        "fixture_validation": fixture_report,
        "frozen_conventions": frozen_conventions,
        "models": {
            "qwen3_4b": q_info,
            "gemma4_e2b": g_info,
        },
        "trial_counts": {
            "base_12": len(GATE0_BASE_12),
            "reason_bank_sentences": sum(2 + len(b.informed_critiques) for b in GATE0_REASON_BANK.values()),
            "practice_4_pairs": len(GATE0_PRACTICE_4),
            "diversity_6_deals": len(GATE0_DIVERSITY_6),
            "blind_roll_pairs": len(GATE0_BLIND_ROLL_PAIRS),
            "printed_references": len(GATE0_PRINTED_REFERENCES),
            "instructed_item_trials": len(build_instructed_item_trials()),
            "instructed_menu_trials": len(build_instructed_menu_trials()),
        },
    }
    report["manifest_sha256"] = sha256_json(report["frozen_conventions"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("=== GATE 0 CPU TOKENIZER PREFLIGHT COMPLETE ===")
    print("Fixtures verified:", fixture_report)
    print("Frozen conventions:", json.dumps(frozen_conventions, indent=2))
    for mname, minfo in report["models"].items():
        print(
            f"  {mname}: turn_end={minfo['turn_end_token_str']!r} ({minfo['turn_end_token_id']}), "
            f"A-P={minfo['a_to_p']['chosen']}, X/Y={minfo['x_y']['chosen']}, "
            f"Vote={minfo['vote_digits']['chosen']}, Words={minfo['words']['chosen']}"
        )
        chosen_w = next(a for a in minfo["words"]["attempts"] if a["pass"])
        witnesses = [
            f"{form}->{info['continuation_witness']}({info['continuation_witness_kind']})"
            for w, fmap in chosen_w["words"].items()
            for form, info in fmap.items()
            if info["can_start_longer_word"]
        ]
        print(f"    Prefix-of-longer-word witnesses ({len(witnesses)}/20 forms): {', '.join(witnesses[:10])} ...")
        print(f"    Shared initial token IDs: {chosen_w['shared_initial_token_ids']}")
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
