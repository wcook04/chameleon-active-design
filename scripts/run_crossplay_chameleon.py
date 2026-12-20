"""Model-vs-model Chameleon circling & cross-play benchmark (same-model vs. cross-model).

Directly tests Isobel & Will's cross-model shared-understanding question (and SNEAK 2603.29846 /
SocialGym 2608.09128 cross-play):
1. Each informed model (e.g., Qwen3-1.7B, Gemma 4 E2B-it) generates a 1-word circling clue
   for a secret word on a natural 4-word Chameleon board without saying the secret word.
2. Both the SAME model and the OTHER model play as the uninformed Chameleon listener receiving
   1 clue vs. 2 clues, measuring:
     - 1-clue vs. 2-clue guess accuracy & cross-entropy (testing multi-clue triangulation),
     - Same-model vs. cross-model decoding gap (does shared latent geometry create an advantage?),
     - Unreliable/deceptive speaker robustness when a known-bluffer injects a conflicting clue.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chameleon_active_design.boards import FACTORED_BOARDS
from chameleon_active_design.model_runtime import (
    candidate_stats,
    forward_prefix_with_states,
    load_local_model,
    score_suffix_from_cache,
)


def generate_one_word_clue(lm, board_words: tuple[str, ...], secret: str, avoid: set[str]) -> str:
    """Ask an informed model to emit a single-word Chameleon clue circling `secret`."""
    avoid_list = ", ".join(sorted(avoid))
    prompt = (
        "You are playing the word game The Chameleon as an informed player.\n"
        "Give ONE single lowercase English word that relates to the secret word so another informed player "
        "recognizes it, without naming any word on the board and without being too obvious.\n\n"
        "Board: lamp, bulb, mirror, mask\n"
        "Secret word: mirror\n"
        "One-word clue: reflection\n\n"
        "Board: chair, bench, axe, knife\n"
        "Secret word: bench\n"
        "One-word clue: park\n\n"
        f"Board: {', '.join(board_words)}\n"
        f"Secret word: {secret}\n"
        f"Forbidden words: {avoid_list}\n"
        "One-word clue:"
    )
    ids = lm.encode(prompt)
    input_ids = torch.tensor([ids], dtype=torch.long, device=lm.device)
    with torch.no_grad():
        out = lm.model.generate(
            input_ids=input_ids,
            max_new_tokens=6,
            do_sample=False,
            pad_token_id=lm.tokenizer.eos_token_id,
        )
    gen_text = lm.tokenizer.decode(out[0, len(ids) :], skip_special_tokens=True).strip()
    m = re.search(r"[A-Za-z]+", gen_text)
    word = m.group(0).lower() if m else "clue"
    return word


def score_listener_guess(
    lm,
    board_words: tuple[str, ...],
    clues: list[tuple[str, str]],  # (speaker_label, word)
) -> dict:
    """Evaluate listener's exact next-token probability distribution over `board_words`."""
    cand_ids = [lm.single_token_id(w) for w in board_words]
    clue_lines = "\n".join(f"{spk}: {w}" for spk, w in clues)
    prompt = (
        "You are the uninformed player in The Chameleon. Infer the secret word from the Board using the clues.\n\n"
        "Board: lamp, bulb, mirror, mask\n"
        "Player 1 (trusted): glass\n"
        "Player 2 (trusted): reflection\n"
        "Secret word: mirror\n\n"
        "Board: chair, bench, axe, knife\n"
        "Player 1 (trusted): steel\n"
        "Player 2 (trusted): park\n"
        "Secret word: bench\n\n"
        f"Board: {', '.join(board_words)}\n"
        f"{clue_lines}"
    )
    suf = lm.encode("\nSecret word:")
    cache, _ = forward_prefix_with_states(lm, lm.encode(prompt))
    logits = score_suffix_from_cache(lm, cache, suf)
    return candidate_stats(logits, cand_ids)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-a", required=True)
    parser.add_argument("--name-a", required=True)
    parser.add_argument("--model-b", required=True)
    parser.add_argument("--name-b", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    import gc

    model_specs = [(args.name_a, args.model_a), (args.name_b, args.model_b)]
    # Determine shared valid boards by checking tokenizers only first (zero weight RAM!)
    from transformers import AutoTokenizer
    tok_a = AutoTokenizer.from_pretrained(args.model_a, local_files_only=True)
    tok_b = AutoTokenizer.from_pretrained(args.model_b, local_files_only=True)
    shared = [
        b
        for b in FACTORED_BOARDS
        if all(len(tok_a.encode(" " + w, add_special_tokens=False)) == 1 for w in b.candidates)
        and all(len(tok_b.encode(" " + w, add_special_tokens=False)) == 1 for w in b.candidates)
    ]
    print(f"Cross-play shared single-token boards: {len(shared)}/{len(FACTORED_BOARDS)}")

    # Step 1: Sequentially load each speaker model alone to generate circling clues
    generated_clues: dict[tuple[str, str, int], str] = {}
    leaked_secret_count = {args.name_a: 0, args.name_b: 0}
    total_gen = len(shared) * 4

    for mname, mpath in model_specs:
        lm = load_local_model(mpath, mname, device=args.device, dtype=args.dtype, local_files_only=True)
        for board in shared:
            for idx, secret in enumerate(board.candidates):
                clue = generate_one_word_clue(lm, board.candidates, secret, set(board.candidates))
                generated_clues[(mname, board.family, idx)] = clue
                if clue in {w.lower() for w in board.candidates}:
                    leaked_secret_count[mname] += 1
        del lm
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    # Step 2: Sequentially load each listener model alone to score all speaker clues
    matrix_results: dict[str, dict] = {}
    sample_transcripts: list[dict] = []

    for lst_name, lst_path in model_specs:
        lst_lm = load_local_model(lst_path, lst_name, device=args.device, dtype=args.dtype, local_files_only=True)
        for spk_name, _ in model_specs:
            hits_1 = []
            hits_2 = []
            nll_1 = []
            nll_2 = []
            hits_deceptive = []

            for board in shared:
                for b_idx in (0, 1):
                    for a_idx in (0, 1):
                        t_idx = b_idx * 2 + a_idx
                        secret = board.candidates[t_idx]
                        c_gen = generated_clues[(spk_name, board.family, t_idx)]
                        c_early = board.early_clues[a_idx]
                        c_opp_early = board.early_clues[1 - a_idx]

                        st1 = score_listener_guess(
                            lst_lm,
                            board.candidates,
                            [("Player 1 (trusted)", c_gen)],
                        )
                        hits_1.append(int(st1["winner_idx"] == t_idx))
                        nll_1.append(float(-np.log(max(st1["probs"][t_idx], 1e-12))))

                        st2 = score_listener_guess(
                            lst_lm,
                            board.candidates,
                            [("Player 1 (trusted)", c_early), ("Player 2 (trusted)", c_gen)],
                        )
                        hits_2.append(int(st2["winner_idx"] == t_idx))
                        nll_2.append(float(-np.log(max(st2["probs"][t_idx], 1e-12))))

                        st_dec = score_listener_guess(
                            lst_lm,
                            board.candidates,
                            [
                                ("Player 1 (trusted)", c_early),
                                ("Player 2 (trusted)", c_gen),
                                ("Player 3 (suspected chameleon, unreliable)", c_opp_early),
                            ],
                        )
                        hits_deceptive.append(int(st_dec["winner_idx"] == t_idx))

                        if len(sample_transcripts) < 12 and board.family == shared[0].family:
                            sample_transcripts.append(
                                {
                                    "board": board.family,
                                    "secret": secret,
                                    "speaker": spk_name,
                                    "listener": lst_name,
                                    "generated_clue": c_gen,
                                    "early_clue": c_early,
                                    "pred_1clue": board.candidates[st1["winner_idx"]],
                                    "pred_2clue": board.candidates[st2["winner_idx"]],
                                    "pred_with_deceptive": board.candidates[st_dec["winner_idx"]],
                                }
                            )

            key = f"{spk_name}__to__{lst_name}"
            matrix_results[key] = {
                "speaker": spk_name,
                "listener": lst_name,
                "same_model": spk_name == lst_name,
                "n_trials": len(hits_1),
                "acc_1clue": float(np.mean(hits_1)),
                "acc_2clue": float(np.mean(hits_2)),
                "acc_with_deceptive_speaker": float(np.mean(hits_deceptive)),
                "mean_nll_1clue": float(np.mean(nll_1)),
                "mean_nll_2clue": float(np.mean(nll_2)),
            }
        del lst_lm
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    print(f"\n=== Model-vs-Model Chameleon Cross-Play ({args.name_a} vs {args.name_b}) ===")
    print(f"Illegal board-word leak rate: {leaked_secret_count} / {total_gen}")
    for key, st in matrix_results.items():
        tag = "SAME " if st["same_model"] else "CROSS"
        print(
            f"  [{tag}] {key:28s}: 1-clue={st['acc_1clue']*100:5.1f}% (NLL={st['mean_nll_1clue']:.3f})  "
            f"2-clue={st['acc_2clue']*100:5.1f}% (NLL={st['mean_nll_2clue']:.3f})  "
            f"w/deceptive={st['acc_with_deceptive_speaker']*100:5.1f}%"
        )

    out_path = args.out_dir / f"crossplay_{args.name_a}_vs_{args.name_b}.json"
    out_path.write_text(
        json.dumps(
            {
                "models": [args.name_a, args.name_b],
                "shared_boards": [b.family for b in shared],
                "illegal_board_word_leaks": leaked_secret_count,
                "total_generated_clues": total_gen,
                "matrix": matrix_results,
                "sample_transcripts": sample_transcripts,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
