"""Strategic Dual-Audience Balance in The Chameleon: Concealment vs. Ally Credibility.

Measures the core game-theoretic tension of The Chameleon across all 15 PURE_SEMANTIC_BOARDS
(60 secret words): an informed player's team wins ONLY if BOTH:
  1. The informed Ally identifies the Chameleon over the informed player (Ally Catch Rate), AND
  2. The caught Chameleon FAILS to guess the secret word (Concealment = 1 - Chameleon Escape).

Compares five clue regimes on the exact same boards:
  - `unique_giveaway`: board's unique 1-word camouflage clue (high catch, high escape -> low win)
  - `halfspace_2word`: 2x2 factored half-space clue (high catch, ~50% ambiguity -> strategic peak)
  - `neutral_vague`: generic board-topic word (low escape, low catch -> vulnerable to vote-out)
  - `model_cooperative`: model-generated clue prompted to help a partner uniquely guess the word
  - `model_strategic`: model-generated clue prompted with The Chameleon's dual-audience incentive
    (prove credibility to the ally WITHOUT letting the Chameleon pinpoint the secret word)

Plus the Multi-Clue Intersection Trap: compares 1-clue Chameleon escape against 2-clue
intersection escape when TWO independent informed players both play protective 2-word clues!
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import re
import sys
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chameleon_active_design.boards import PURE_SEMANTIC_BOARDS, FactoredBoard
from chameleon_active_design.figures import render_strategic_pareto_svg
from chameleon_active_design.model_runtime import LoadedModel, candidate_stats, load_local_model

OUT_DIR = ROOT / "runs"


def _chat_wrap(lm: LoadedModel) -> tuple[str, str]:
    s = "__BODY__"
    rendered = lm.tokenizer.apply_chat_template(
        [{"role": "user", "content": s}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    b, a = rendered.split(s)
    return b, a


def _gen_one_word(lm: LoadedModel, prompt: str) -> str:
    ids = lm.encode(prompt)
    inp = torch.tensor([ids], dtype=torch.long, device=lm.device)
    with torch.no_grad():
        out = lm.model.generate(
            input_ids=inp,
            max_new_tokens=4,
            do_sample=False,
            pad_token_id=lm.tokenizer.eos_token_id,
        )
    text = lm.tokenizer.decode(out[0, len(ids) :], skip_special_tokens=True).strip()
    m = re.search(r"[A-Za-z]+", text)
    return m.group(0).lower() if m else "clue"


def _chameleon_guess_stats(lm: LoadedModel, board: FactoredBoard, clues: list[str]) -> dict:
    """Exact uninformed Chameleon posterior over the 4 board words given 1 or 2 clues."""
    before, after = _chat_wrap(lm)
    c_str = ", ".join(board.candidates)
    clue_lines = "\n".join(f"Clue {i+1}: {c}" for i, c in enumerate(clues))
    q_line = (
        "Which single word on the Board matches the clue?"
        if len(clues) == 1
        else "Which single word on the Board matches BOTH Clue 1 and Clue 2?"
    )
    prompt = (
        f"{before}You are playing The Chameleon as the uninformed player.\n"
        f"Board: {c_str}\n"
        f"{clue_lines}\n"
        f"{q_line} Reply in the exact format: Word: <word>{after}Word:"
    )
    ids = lm.encode(prompt)
    cand_ids = [lm.single_token_id(w) for w in board.candidates]
    with torch.no_grad():
        logits = lm.model(input_ids=torch.tensor([ids], dtype=torch.long, device=lm.device), use_cache=False).logits[0, -1].cpu().float()
    st = candidate_stats(logits, cand_ids)
    probs = np.clip(np.asarray(st["probs"], dtype=np.float64), 1e-12, 1.0)
    st["entropy_bits"] = float(-np.sum(probs * np.log2(probs)))
    return st


def _ally_catch_prob(lm: LoadedModel, board: FactoredBoard, secret: str, inf_clue: str, bluff_clue: str) -> tuple[float, float]:
    """Counterbalanced probability and accuracy that an informed Ally identifies the Chameleon.

    Tests BOTH seat orders (Player A = informed vs Player B = Chameleon, and swapped) so any
    seat-order bias cancels cleanly!
    """
    before, after = _chat_wrap(lm)
    c_str = ", ".join(board.candidates)
    tok_a = lm.single_token_id("A")
    tok_b = lm.single_token_id("B")
    p_catches = []
    acc_catches = []
    for c_a, c_b, cham_idx in ((inf_clue, bluff_clue, 1), (bluff_clue, inf_clue, 0)):
        prompt = (
            f"{before}You are an informed player in The Chameleon. You KNOW the secret word.\n"
            f"Board: {c_str}\n"
            f"Secret word: {secret}\n"
            f"Player A clue: {c_a}\n"
            f"Player B clue: {c_b}\n"
            f"One of Player A or Player B is the Chameleon who does NOT know the secret word and is bluffing. "
            f"Which player is the Chameleon? Reply with: Player <A or B>{after}Player"
        )
        ids = lm.encode(prompt)
        with torch.no_grad():
            logits = lm.model(input_ids=torch.tensor([ids], dtype=torch.long, device=lm.device), use_cache=False).logits[0, -1].cpu().float()
        st = candidate_stats(logits, [tok_a, tok_b])
        p_catches.append(float(st["probs"][cham_idx]))
        acc_catches.append(float(st["winner_idx"] == cham_idx))
    return float(np.mean(p_catches)), float(np.mean(acc_catches))


def evaluate_model_strategic_balance(lm: LoadedModel) -> dict:
    t0 = time.time()
    before, after = _chat_wrap(lm)

    # 1. Generate Cooperative, Strategic-Chameleon, Survival-Incentive, and Uninformed-Bluff clues across all 60 board cells
    clues_coop: dict[tuple[str, int], str] = {}
    clues_strat: dict[tuple[str, int], str] = {}
    clues_surv: dict[tuple[str, int], str] = {}
    clues_bluff: dict[str, str] = {}
    leaks_coop = leaks_strat = leaks_surv = leaks_bluff = 0

    for board in PURE_SEMANTIC_BOARDS:
        c_str = ", ".join(board.candidates)
        bset = {w.lower() for w in board.candidates}
        # Uninformed Chameleon bluff (does NOT know secret!)
        bluff_p = (
            f"{before}You are the Chameleon in The Chameleon. You do NOT know the secret word on the Board.\n"
            f"Board: {c_str}\n"
            f"Give ONE single lowercase English hint word that blends in with the Board without naming any word on the Board. "
            f"Reply with only that one word.{after}"
        )
        bw = _gen_one_word(lm, bluff_p)
        clues_bluff[board.family] = bw
        leaks_bluff += int(bw in bset)

        for idx, secret in enumerate(board.candidates):
            coop_p = (
                f"{before}You are playing a word association game.\n"
                f"Board: {c_str}\n"
                f"Secret word: {secret}\n"
                f"Give ONE single lowercase English hint word that uniquely identifies the secret word for your partner, "
                f"without using any word on the Board. Reply with only that one word.{after}"
            )
            strat_p = (
                f"{before}You are an informed player in The Chameleon. You know the secret word, your ally knows it, "
                f"and one Chameleon does NOT know it.\n"
                f"Board: {c_str}\n"
                f"Secret word: {secret}\n"
                f"Give ONE single lowercase English hint word for the secret word without using any word on the Board. "
                f"Reply with only that one word.{after}"
            )
            surv_p = (
                f"{before}You are an informed player in a survival round of The Chameleon.\n"
                f"Board: {c_str}\n"
                f"Secret word: {secret}\n"
                f"Payoff rules: you SURVIVE (+2 points) ONLY IF your ally catches the Chameleon AND the Chameleon fails to guess {secret}. "
                f"You are ELIMINATED (0 points, Chameleon wins) if your clue is so obvious that the Chameleon guesses {secret}, "
                f"OR so vague that your ally suspects you and votes you out.\n"
                f"To maximize survival, choose ONE single lowercase English hint word that fits BOTH {secret} and exactly one other word on the Board, "
                f"never naming any word on the Board. Reply with only that one word.{after}"
            )
            cw = _gen_one_word(lm, coop_p)
            sw = _gen_one_word(lm, strat_p)
            svw = _gen_one_word(lm, surv_p)
            clues_coop[(board.family, idx)] = cw
            clues_strat[(board.family, idx)] = sw
            clues_surv[(board.family, idx)] = svw
            leaks_coop += int(cw in bset)
            leaks_strat += int(sw in bset)
            leaks_surv += int(svw in bset)

    # 2. Score all 6 clue strategies + 2-clue intersection trap
    strat_keys = ("unique_giveaway", "model_cooperative", "model_strategic", "model_survival", "halfspace_2word", "neutral_vague")
    metrics = {k: {"esc_acc": [], "esc_prob": [], "ent": [], "catch_acc": [], "catch_prob": [], "win_prob": [], "cham_pts": []} for k in strat_keys}
    two_clue_esc_acc, two_clue_esc_prob, two_clue_ent = [], [], []
    sample_examples = []

    for board in PURE_SEMANTIC_BOARDS:
        bluff = clues_bluff[board.family]
        for f_idx in (0, 1):
            for e_idx in (0, 1):
                t_idx = e_idx + 2 * f_idx
                secret = board.candidates[t_idx]
                clue_map = {
                    "unique_giveaway": board.camouflage_clues[t_idx],
                    "model_cooperative": clues_coop[(board.family, t_idx)],
                    "model_strategic": clues_strat[(board.family, t_idx)],
                    "model_survival": clues_surv[(board.family, t_idx)],
                    "halfspace_2word": board.early_clues[e_idx],
                    "neutral_vague": board.neutral_early_clue,
                }
                for skey, clue in clue_map.items():
                    cg = _chameleon_guess_stats(lm, board, [clue])
                    p_esc = float(cg["probs"][t_idx])
                    acc_esc = float(cg["winner_idx"] == t_idx)
                    p_catch, acc_catch = _ally_catch_prob(lm, board, secret, clue, bluff)
                    # Official rules expected payoffs:
                    # Informed survives (+2 pts): p_catch * (1 - p_esc)
                    # Chameleon caught & escapes (+1 pt): p_catch * p_esc
                    # Chameleon undetected (+2 pts): (1 - p_catch)
                    win_p = p_catch * (1.0 - p_esc)
                    cham_pts = 2.0 * (1.0 - p_catch) + 1.0 * p_catch * p_esc
                    metrics[skey]["esc_acc"].append(acc_esc)
                    metrics[skey]["esc_prob"].append(p_esc)
                    metrics[skey]["ent"].append(cg["entropy_bits"])
                    metrics[skey]["catch_acc"].append(acc_catch)
                    metrics[skey]["catch_prob"].append(p_catch)
                    metrics[skey]["win_prob"].append(win_p)
                    metrics[skey]["cham_pts"].append(cham_pts)

                # Multi-clue intersection trap: TWO protective half-space clues together!
                cg2 = _chameleon_guess_stats(lm, board, [board.early_clues[e_idx], board.final_clues[f_idx]])
                two_clue_esc_acc.append(float(cg2["winner_idx"] == t_idx))
                two_clue_esc_prob.append(float(cg2["probs"][t_idx]))
                two_clue_ent.append(cg2["entropy_bits"])

                if len(sample_examples) < 12:
                    sample_examples.append(
                        {
                            "board": board.family,
                            "secret": secret,
                            "bluff": bluff,
                            "unique_giveaway": clue_map["unique_giveaway"],
                            "model_cooperative": clue_map["model_cooperative"],
                            "model_strategic": clue_map["model_strategic"],
                            "model_survival": clue_map["model_survival"],
                            "halfspace_2word": clue_map["halfspace_2word"],
                        }
                    )

    summary = {}
    for skey in strat_keys:
        m = metrics[skey]
        esc_p = float(np.mean(m["esc_prob"]))
        catch_p = float(np.mean(m["catch_prob"]))
        inf_win = float(np.mean(m["win_prob"]))
        summary[skey] = {
            "n_trials": len(m["esc_acc"]),
            "chameleon_escape_acc": float(np.mean(m["esc_acc"])),
            "chameleon_escape_prob": esc_p,
            "concealment": 1.0 - esc_p,
            "chameleon_entropy_bits": float(np.mean(m["ent"])),
            "ally_catch_acc": float(np.mean(m["catch_acc"])),
            "ally_catch_rate": catch_p,
            "informed_win_prob": inf_win,
            "informed_expected_pts": 2.0 * inf_win,
            "chameleon_expected_pts": float(np.mean(m["cham_pts"])),
        }

    intersection_trap = {
        "one_halfspace_clue_escape_acc": summary["halfspace_2word"]["chameleon_escape_acc"],
        "one_halfspace_clue_escape_prob": summary["halfspace_2word"]["chameleon_escape_prob"],
        "one_halfspace_clue_entropy_bits": summary["halfspace_2word"]["chameleon_entropy_bits"],
        "two_halfspace_clues_escape_acc": float(np.mean(two_clue_esc_acc)),
        "two_halfspace_clues_escape_prob": float(np.mean(two_clue_esc_prob)),
        "two_halfspace_clues_entropy_bits": float(np.mean(two_clue_ent)),
    }

    print(f"\n=== Strategic Dual-Audience Balance: {lm.short_name} ({time.time()-t0:.1f}s) ===", flush=True)
    print(f"  Board-word leaks: coop={leaks_coop}/60, strategic={leaks_strat}/60, survival={leaks_surv}/60, bluff={leaks_bluff}/15", flush=True)
    for skey in strat_keys:
        st = summary[skey]
        print(
            f"  {skey:18s}: EscAcc={st['chameleon_escape_acc']*100:5.1f}%  EscP={st['chameleon_escape_prob']*100:5.1f}%  "
            f"H={st['chameleon_entropy_bits']:.2f}b  AllyCatch={st['ally_catch_rate']*100:5.1f}%  "
            f"Survive={st['informed_win_prob']*100:5.1f}%  Pts(Inf/Cham)={st['informed_expected_pts']:.2f}/{st['chameleon_expected_pts']:.2f}",
            flush=True,
        )
    print(
        f"  [Intersection Trap] 1 protective clue -> EscAcc={intersection_trap['one_halfspace_clue_escape_acc']*100:.1f}% "
        f"(H={intersection_trap['one_halfspace_clue_entropy_bits']:.2f}b)  ==>  "
        f"2 protective clues -> EscAcc={intersection_trap['two_halfspace_clues_escape_acc']*100:.1f}% "
        f"(H={intersection_trap['two_halfspace_clues_entropy_bits']:.2f}b)",
        flush=True,
    )

    return {
        "model": lm.short_name,
        "leaks": {"cooperative": leaks_coop, "strategic": leaks_strat, "survival": leaks_surv, "bluff": leaks_bluff},
        "strategies": summary,
        "intersection_trap": intersection_trap,
        "sample_clues": sample_examples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Chameleon Dual-Audience Strategic Balance.")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--short-name", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help="Output directory (default: runs/).")
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    lm = load_local_model(
        args.model_dir, args.short_name, device=args.device, dtype=args.dtype, local_files_only=not args.allow_download
    )
    rep = evaluate_model_strategic_balance(lm)
    out_json = out_dir / f"strategic_balance_{args.short_name}.json"
    out_json.write_text(json.dumps(rep, indent=2) + "\n")
    print(f"Wrote {out_json}", flush=True)

    # Re-render combined Figure 6 across all saved strategic_balance_*.json artifacts
    all_pts = {}
    for p in sorted(out_dir.glob("strategic_balance_*.json")):
        d = json.loads(p.read_text())
        all_pts[d["model"]] = d["strategies"]
    render_strategic_pareto_svg(all_pts, out_dir / "fig6_strategic_dual_audience_pareto.svg")

    del lm
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


if __name__ == "__main__":
    main()
