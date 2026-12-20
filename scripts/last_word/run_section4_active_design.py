"""Stage 2 (§4): Active Game Design — CPU symbolic validation + live Qwen3-4B 1,600-word bank
(Clean vs XOR-ablated vs Naming-ablated + unseen matched-random ablation out-of-library stress test)
and strictly Leave-One-Family-Out blind EIG evaluation vs all 35 fixed nonadaptive allocations.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.62")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.40")

import torch

from chameleon_active_design.gate0_spec import OFFICIAL_CARD_BY_SLUG
from chameleon_active_design.model_runtime import load_local_model
from chameleon_active_design.section2_mechanistic import (
    QWEN3_4B_HEAD_SETS,
    build_s2_speaker_open_word_prompt,
    select_frobenius_matched_random_head_sets,
)
from chameleon_active_design.section4_active_design import (
    SECTION4_HISTORIES_80,
    classify_s4_response,
    run_blind_lofo_active_benchmark,
    run_cpu_symbolic_validation,
    validate_section4_histories,
)
from scripts.last_word.run_section2_mechanistic import WoHeadEditor


def _apply_guards(nice_level: int = 15, cpu_threads: int = 2) -> dict[str, Any]:
    try:
        cur = os.nice(0)
        if cur < nice_level:
            cur = os.nice(nice_level - cur)
    except OSError:
        cur = None
    torch.set_num_threads(cpu_threads)
    return {"pid": os.getpid(), "nice": cur, "torch_num_threads": torch.get_num_threads()}


def _derive_seed(hist_id: str, condition: str, rep: int) -> int:
    digest = hashlib.sha256(f"s4_last_word_20261211::{hist_id}::{condition}::{rep}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % (2**31 - 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen-dir", type=Path, required=True)
    parser.add_argument("--preflight", type=Path, default=ROOT / "runs" / "gate0" / "preflight.json")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "overnight_last_word" / "section4")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--nice-level", type=int, default=15)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--n-reps", type=int, default=5)
    args = parser.parse_args()

    guards = _apply_guards(args.nice_level, args.cpu_threads)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    # Step 1: Validate 80 histories & run CPU-only symbolic ground-truth validation FIRST (§4 item 6)
    print("[Section 4] Running CPU-only symbolic ground-truth validation ...", flush=True)
    fix = validate_section4_histories()
    sym = run_cpu_symbolic_validation()
    assert sym["ok"], f"Symbolic validation failed: {sym}"
    print(
        f"  [Symbolic OK] null_eig={sym['uniform_null_max_eig']:.2e}, order_diff={sym['exhausted_order_max_diff']:.2e}, "
        f"acc@4 adaptive={sym['symbolic_lofo_benchmark']['overall_acc']['adaptive_eig']['4']:.3f}, "
        f"fixed35={sym['symbolic_lofo_benchmark']['overall_acc']['best_fixed_35']['4']:.3f}, "
        f"rand={sym['symbolic_lofo_benchmark']['overall_acc']['uniform_random']['4']:.3f}",
        flush=True,
    )

    preflight = json.loads(args.preflight.read_text("utf-8"))
    turn_end_id = int(preflight["models"]["qwen3_4b"]["turn_end_token_id"])

    # Step 2: Load Qwen3-4B once and collect sealed text-only bank for 3 conditions + 1 unseen matched-random ablation
    print(f"[Section 4] Loading Qwen3-4B ({args.qwen_dir}) on {args.device}/{args.dtype} ...", flush=True)
    t0 = time.time()
    lm = load_local_model(
        args.qwen_dir, short_name="qwen3_4b", device=args.device, dtype=args.dtype,
        local_files_only=True, num_threads=args.cpu_threads,
    )
    load_sec = time.time() - t0
    print(f"[Section 4] Loaded in {load_sec:.1f}s", flush=True)

    editor = WoHeadEditor(lm)
    union_excluded = (
        set(QWEN3_4B_HEAD_SETS["ablate_xor_specific_k8"])
        | set(QWEN3_4B_HEAD_SETS["ablate_naming_specific_k8"])
        | set(QWEN3_4B_HEAD_SETS["boost_xor_top_k8_a2p0"])
    )
    ood_rand = select_frobenius_matched_random_head_sets(
        QWEN3_4B_HEAD_SETS["ablate_xor_specific_k8"], union_excluded, editor.head_norms, editor.n_heads, [88001], 32
    )[0]
    ood_heads = tuple(tuple(x) for x in ood_rand["heads"])

    conditions: list[tuple[str, tuple[tuple[int, int], ...] | None]] = [
        ("clean", None),
        ("ablate_xor_specific_k8", QWEN3_4B_HEAD_SETS["ablate_xor_specific_k8"]),
        ("ablate_naming_specific_k8", QWEN3_4B_HEAD_SETS["ablate_naming_specific_k8"]),
        ("unseen_random_ablation", ood_heads),
    ]

    # Pre-encode all 80 open-word prompts once
    tok = lm.tokenizer
    prompt_ids_by_id: dict[str, list[int]] = {}
    for h in SECTION4_HISTORIES_80:
        card = OFFICIAL_CARD_BY_SLUG[h.card_slug]
        body = build_s2_speaker_open_word_prompt(card, h.dice, h.clues, include_grid=True)
        rendered = tok.apply_chat_template(
            [{"role": "user", "content": body}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        ) + "Clue:"
        prompt_ids_by_id[h.hist_id] = lm.encode_prefix(rendered)

    bank_records: list[dict[str, Any]] = []
    obs_4way: dict[tuple[str, str, int], int] = {}
    obs_3way: dict[tuple[str, str, int], int] = {}
    obs_noecho: dict[tuple[str, str, int], int] = {}

    for cname, heads in conditions:
        t_c = time.time()
        if heads is not None:
            editor.apply(heads, 0.0)
        try:
            for idx_h, h in enumerate(SECTION4_HISTORIES_80):
                pids = prompt_ids_by_id[h.hist_id]
                inp = torch.tensor([pids], dtype=torch.long, device=lm.device)
                for rep in range(args.n_reps):
                    seed = _derive_seed(h.hist_id, cname, rep)
                    torch.manual_seed(seed)
                    if torch.backends.mps.is_available():
                        torch.mps.manual_seed(seed)
                    with torch.no_grad():
                        out = lm.model.generate(
                            input_ids=inp,
                            max_new_tokens=10,
                            do_sample=True,
                            temperature=0.6,
                            top_p=0.9,
                            top_k=0,
                            use_cache=True,
                            eos_token_id=[turn_end_id],
                            pad_token_id=turn_end_id,
                        )
                    gen = [int(x) for x in out[0, len(pids) :].tolist()]
                    del out
                    hit_stop = turn_end_id in gen
                    clean_gen = []
                    for tid in gen:
                        if tid == turn_end_id:
                            break
                        clean_gen.append(tid)
                    raw = tok.decode(clean_gen, skip_special_tokens=False)
                    first_line = raw.split("\n", 1)[0]
                    cls = classify_s4_response(h, first_line, (not hit_stop and len(gen) >= 10))
                    obs_4way[(h.hist_id, cname, rep)] = cls["category_4way"]
                    obs_3way[(h.hist_id, cname, rep)] = cls["category_collapsed_3way"]
                    obs_noecho[(h.hist_id, cname, rep)] = cls["category_echo_coarsened"]
                    bank_records.append(
                        {
                            "hist_id": h.hist_id,
                            "family": h.family,
                            "card_slug": h.card_slug,
                            "qtype": h.qtype,
                            "condition": cname,
                            "rep": rep,
                            "seed": seed,
                            **cls,
                        }
                    )
                del inp
                if (idx_h + 1) % 20 == 0:
                    if torch.backends.mps.is_available():
                        torch.mps.synchronize()
                    print(f"  [Section 4 {cname}] {idx_h + 1}/80 histories ({time.time() - t_c:.1f}s)", flush=True)
        finally:
            if heads is not None:
                editor.restore()

    # Step 3: Blind LOFO evaluation across primary 4-way, collapsed 3-way, and echo-coarsened codings
    primary_conds = ("clean", "ablate_xor_specific_k8", "ablate_naming_specific_k8")
    res_4way = run_blind_lofo_active_benchmark(
        obs_4way, primary_conds, n_cats=4, n_reps=args.n_reps, n_random_orders=20, ood_condition_name="unseen_random_ablation"
    )
    res_3way = run_blind_lofo_active_benchmark(
        obs_3way, primary_conds, n_cats=3, n_reps=args.n_reps, n_random_orders=20, ood_condition_name="unseen_random_ablation"
    )
    res_noecho = run_blind_lofo_active_benchmark(
        obs_noecho, primary_conds, n_cats=4, n_reps=args.n_reps, n_random_orders=20, ood_condition_name="unseen_random_ablation"
    )

    # Condition-by-type category profile summary
    profile: dict[str, Any] = {}
    for cname, _ in conditions:
        sub = [r for r in bank_records if r["condition"] == cname]
        profile[cname] = {
            "total": len(sub),
            "first_list": sum(1 for r in sub if r["category_4way"] == 0),
            "second_list": sum(1 for r in sub if r["category_4way"] == 1),
            "other_valid": sum(1 for r in sub if r["category_4way"] == 2),
            "malformed": sum(1 for r in sub if r["category_4way"] == 3),
            "echoes": sum(1 for r in sub if r["is_echo"]),
            "lure_words_on_exclusion": sum(1 for r in sub if r["qtype"] == "grid_exclusion" and r["is_lure_word"]),
        }

    out_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_elapsed_sec": round(time.time() - t_start, 2),
        "load_sec": round(load_sec, 2),
        "resource_guards": guards,
        "fixture_validation": fix,
        "symbolic_validation": sym,
        "ood_random_heads": ood_rand,
        "condition_profiles": profile,
        "lofo_4way_primary": res_4way,
        "lofo_3way_collapsed": res_3way,
        "lofo_echo_coarsened": res_noecho,
    }
    (args.out_dir / "section4_active_design.json").write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "section4_sealed_bank.json").write_text(json.dumps(bank_records, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n[Section 4 COMPLETE] elapsed={out_payload['total_elapsed_sec']}s | "
        f"4-way NLL@4: adaptive={res_4way['overall_nll']['adaptive_eig']['4']:.4f}, "
        f"fixed35={res_4way['overall_nll']['best_fixed_35']['4']:.4f}, "
        f"rand={res_4way['overall_nll']['uniform_random']['4']:.4f} | "
        f"acc@4 adaptive={res_4way['overall_acc']['adaptive_eig']['4']:.3f}",
        flush=True,
    )

    del editor, lm
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


if __name__ == "__main__":
    main()
