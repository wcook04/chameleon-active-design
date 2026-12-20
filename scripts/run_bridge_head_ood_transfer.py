"""OOD Transfer of Discovered Bridge Heads: Test W_O weight scaling on Pure-Semantic & Dice+CodeCard.

Takes the top-k XOR bridge heads discovered on training paired-card board families
(by default from `results/data/head_circuit_parameters_{model}.json`) and tests direct
`o_proj.weight` (`W_O`) scaling (`alpha in {0.0, 1.0, 1.5, 2.0}` vs. layer-matched
random heads at `alpha=2.0`) ZERO-SHOT on two completely distinct out-of-distribution tasks:
  1. Pure-Semantic Two-Clue Late Code Card (15 separate boards, NO explicit key table).
  2. Official Rulebook Scrambled 2-Hop Dice -> Code Card -> Topic Grid (14 boards, NO clues).

All evaluations run identically with `use_cache=False`.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chameleon_active_design.boards import FACTORED_BOARDS, PURE_SEMANTIC_BOARDS
from chameleon_active_design.late_code_card import (
    build_informed_dice_prompts,
    build_late_code_prompts,
    forward_uncached_logits,
    partition_label_bit,
)

DATA_DIR = ROOT / "results" / "data"
OUT_DIR = ROOT / "runs"


def _eval_prompt_set(lm, items: list[dict], label_ids: list[int], head_scales: dict[tuple[int, int], float], n_heads: int) -> dict:
    import torch
    from chameleon_active_design.model_runtime import candidate_stats

    saved = []
    try:
        with torch.no_grad():
            for (li, hi), scale in head_scales.items():
                w = lm.layers_module[li].self_attn.o_proj.weight
                hd = w.shape[1] // n_heads
                s0, s1 = hi * hd, (hi + 1) * hd
                saved.append((li, s0, s1, w.data[:, s0:s1].clone()))
                w.data[:, s0:s1].mul_(float(scale))

        g_ok = xor_ok = stated_ok = all3_ok = 0
        g_margins, xor_margins = [], []
        for it in items:
            pref = it["pr"]["prefix_ids"]
            t_w = it["secret_idx"]
            e, f = t_w % 2, t_w // 2
            t0 = partition_label_bit(e, f, 0, "xor")
            t1 = partition_label_bit(e, f, 1, "xor")

            gs = candidate_stats(forward_uncached_logits(lm, pref + it["pr"]["guess_suffix_ids"]), it["cand_ids"])
            c0s = candidate_stats(forward_uncached_logits(lm, pref + it["pr"]["card0_suffix_ids"]), label_ids)
            c1s = candidate_stats(forward_uncached_logits(lm, pref + it["pr"]["card1_suffix_ids"]), label_ids)
            go = gs["logits"].index(max(gs["logits"])) == t_w and gs["logits"].count(max(gs["logits"])) == 1
            best_o = max(gs["logits"][i] for i in range(4) if i != t_w)
            g_margins.append(float(gs["logits"][t_w] - best_o))
            ok0 = c0s["logits"][t0] > c0s["logits"][1 - t0]
            ok1 = c1s["logits"][t1] > c1s["logits"][1 - t1]
            xor_margins.extend([float(c0s["logits"][t0] - c0s["logits"][1 - t0]), float(c1s["logits"][t1] - c1s["logits"][1 - t1])])

            fs0 = candidate_stats(forward_uncached_logits(lm, pref + it["stated0_ids"]), label_ids)
            fs1 = candidate_stats(forward_uncached_logits(lm, pref + it["stated1_ids"]), label_ids)
            st0 = fs0["logits"][t0] > fs0["logits"][1 - t0]
            st1 = fs1["logits"][t1] > fs1["logits"][1 - t1]

            g_ok += int(go)
            xor_ok += int(ok0) + int(ok1)
            stated_ok += int(st0) + int(st1)
            all3_ok += int(go and ok0 and ok1)
    finally:
        with torch.no_grad():
            for li, s0, s1, orig in reversed(saved):
                lm.layers_module[li].self_attn.o_proj.weight.data[:, s0:s1].copy_(orig)

    nh = max(len(items), 1)
    nc = max(2 * len(items), 1)
    return {
        "n_histories": len(items),
        "n_cards": 2 * len(items),
        "guess_hits": g_ok,
        "guess_rate": g_ok / nh,
        "xor_hits": xor_ok,
        "xor_rate": xor_ok / nc,
        "stated_hits": stated_ok,
        "stated_rate": stated_ok / nc,
        "all3_hits": all3_ok,
        "all3_rate": all3_ok / nh,
        "mean_guess_margin": float(np.mean(g_margins)),
        "mean_xor_margin": float(np.mean(xor_margins)),
    }


def run_ood_bridge_transfer(
    model_dir: str,
    short_name: str,
    device: str = "auto",
    dtype: str = "auto",
    *,
    head_circuit_json: Path | None = None,
) -> dict:
    import torch
    from chameleon_active_design.model_runtime import load_local_model

    source = head_circuit_json or DATA_DIR / f"head_circuit_parameters_{short_name}.json"
    hc = json.loads(source.read_text(encoding="utf-8"))
    k = 8 if "boost_xor_top_k8_a2p0" in hc["wo_parameter_edits"] else 4
    bridge_heads = [tuple(h) for h in hc["wo_parameter_edits"][f"boost_xor_top_k{k}_a2p0"]["heads"]]
    rand_heads = [tuple(h) for h in hc["wo_parameter_edits"][f"boost_random_matched_k{k}_a2p0"]["heads"]]
    xor_spec_heads = [tuple(h) for h in hc["wo_parameter_edits"][f"ablate_xor_specific_k{k}"]["heads"]]

    t0 = time.perf_counter()
    lm = load_local_model(model_dir, short_name, device=device, dtype=dtype, local_files_only=True)
    n_heads = hc["n_attention_heads"]
    label_ids = [lm.single_token_id("A"), lm.single_token_id("B")]
    print(f"[OOD-Bridge | {short_name}] Loaded in {time.perf_counter()-t0:.1f}s | testing k={k} bridge heads: {bridge_heads}", flush=True)

    # Build Task 1: Pure-Semantic Two-Clue (15 separate boards, NO key table)
    sem_items = []
    for board in PURE_SEMANTIC_BOARDS:
        cand_ids = [lm.single_token_id(w) for w in board.candidates]
        for s_idx in range(4):
            e, f = s_idx % 2, s_idx // 2
            pr = build_late_code_prompts(lm, board, board.early_clues[e], board.final_clues[f], use_table=False)
            word = board.candidates[s_idx]
            sem_items.append({
                "pr": pr,
                "cand_ids": cand_ids,
                "secret_idx": s_idx,
                "stated0_ids": lm.encode(f"\nThe secret word is {word}." + pr["card0_suffix"]),
                "stated1_ids": lm.encode(f"\nThe secret word is {word}." + pr["card1_suffix"]),
            })

    # Build Task 2: Official Rulebook Scrambled 2-Hop Dice -> Code Card -> Topic Grid (14 boards, NO clues)
    dice_items = []
    for b_idx, board in enumerate(FACTORED_BOARDS):
        cand_ids = [lm.single_token_id(w) for w in board.candidates]
        for s_idx in range(4):
            pr = build_informed_dice_prompts(lm, board, s_idx, b_idx)
            word = board.candidates[s_idx]
            dice_items.append({
                "pr": pr,
                "cand_ids": cand_ids,
                "secret_idx": s_idx,
                "stated0_ids": lm.encode(f"\nThe secret word is {word}." + pr["card0_suffix"]),
                "stated1_ids": lm.encode(f"\nThe secret word is {word}." + pr["card1_suffix"]),
            })

    arms = [
        ("baseline", {}),
        ("ablate_bridge_k", {h: 0.0 for h in bridge_heads}),
        ("ablate_xor_spec_k", {h: 0.0 for h in xor_spec_heads}),
        ("boost_bridge_1p5", {h: 1.5 for h in bridge_heads}),
        ("boost_bridge_2p0", {h: 2.0 for h in bridge_heads}),
        ("boost_random_2p0", {h: 2.0 for h in rand_heads}),
    ]

    results = {}
    for task_name, items in (("pure_semantic_no_key", sem_items), ("informed_scrambled_dice_2hop", dice_items)):
        results[task_name] = {}
        print(f"  === Task: {task_name} ({len(items)} histories) ===", flush=True)
        for aname, scales in arms:
            st = _eval_prompt_set(lm, items, label_ids, scales, n_heads)
            results[task_name][aname] = st
            print(
                f"    {aname:20s}: Guess={st['guess_rate']*100:5.1f}% ({st['guess_hits']}/{st['n_histories']}) "
                f"XOR={st['xor_rate']*100:5.1f}% ({st['xor_hits']}/{st['n_cards']}, mXOR={st['mean_xor_margin']:+.2f}) "
                f"All3={st['all3_rate']*100:5.1f}% Stated={st['stated_rate']*100:5.1f}%",
                flush=True,
            )

    del lm
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    return {
        "model": short_name,
        "execution_mode": "use_cache=False",
        "k": k,
        "bridge_heads": [list(h) for h in bridge_heads],
        "xor_specific_heads": [list(h) for h in xor_spec_heads],
        "random_matched_heads": [list(h) for h in rand_heads],
        "ood_tasks": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--short-name", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument(
        "--head-circuit-json",
        type=Path,
        help="Head selection JSON (defaults to results/data/head_circuit_parameters_<short-name>.json).",
    )
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help="Output directory (defaults to runs/).")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rep = run_ood_bridge_transfer(
        args.model_dir,
        args.short_name,
        device=args.device,
        dtype=args.dtype,
        head_circuit_json=args.head_circuit_json,
    )
    out_path = args.out_dir / f"bridge_head_ood_transfer_{args.short_name}.json"
    out_path.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KiB)", flush=True)


if __name__ == "__main__":
    main()
