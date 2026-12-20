"""Master resumable overnight orchestrator for the Full 4x4 (16-Item) The Chameleon suite.

Runs four cleanly checkpointed stages sequentially (strictly 1 model on MPS at a time):
  Stage 1 (~25m): Early Active-KV Clue-Slot Plato's Key (Mode A blind slot + Mode B 1-token
                  counterfactual overwrite across all 6 official cards, strictly LOOCV Procrustes).
  Stage 2 (~115m): Refereed 4-Table 16-Item Arena (gemma_self, qwen_self, gemma_norm_qwen_cham,
                  qwen_norm_gemma_cham x 6 verbatim official cards x 4 rotated seats = 96 games),
                  simultaneously recording Normal voter residual states (zero extra GPU passes).
  Stage 3-4 (~1m, CPU): Leave-One-Topic-Card-Out internal deception & gaslighting probing,
                  three standalone SVG figures, and MORNING_REPORT.md.

Use `--dry-run` to validate paths, checkpoints, single-token anchor invariants, and planned
commands on CPU without loading weights or launching any GPU work.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def _run_stage(label: str, cmd: list[str], dry_run: bool, env: dict[str, str]) -> None:
    print(f"\n{'='*72}\nSTAGE: {label}\nCMD: {' '.join(cmd)}\n{'='*72}", flush=True)
    if dry_run:
        return
    t0 = time.time()
    subprocess.run(cmd, check=True, env=env)
    print(f"FINISHED {label} in {time.time()-t0:.1f}s.", flush=True)


def _dry_run_preflight(gemma_dir: Path, qwen_dir: Path, run_dir: Path) -> None:
    """Validate checkpoints, disk headroom, and single-token clue-slot invariants on CPU."""
    from transformers import AutoTokenizer

    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(HERE))
    from run_early_slot_platos_key import NEUTRAL_SLOT_WORD, OFFICIAL_CARD_CLUE_ANCHORS

    for name, p in (("Gemma 4 E2B-it", gemma_dir), ("Qwen3-4B", qwen_dir)):
        if not p.is_dir():
            raise FileNotFoundError(f"Missing model directory for {name}: {p}")
        sfs = list(p.glob("*.safetensors"))
        if not sfs:
            raise FileNotFoundError(f"No .safetensors files in {p}")
        print(f"  [OK] {name}: {p} ({len(sfs)} safetensors file(s))")

    # Verify all 25 clue-slot words + A..D + 1..4 are exact single tokens in BOTH tokenizers
    words = [NEUTRAL_SLOT_WORD] + [w for pairs in OFFICIAL_CARD_CLUE_ANCHORS.values() for _, w in pairs]
    for name, p in (("gemma4_e2b", gemma_dir), ("qwen3_4b", qwen_dir)):
        tok = AutoTokenizer.from_pretrained(str(p), local_files_only=True)
        bad = [w for w in words if len(tok.encode(" " + w, add_special_tokens=False)) != 1]
        if bad:
            raise ValueError(f"{name}: non-single-token clue anchors: {bad}")
        for col in ("A", "B", "C", "D"):
            assert len(tok.encode(" " + col, add_special_tokens=False)) == 1, (name, col)
        for digit in ("1", "2", "3", "4"):
            assert len(tok.encode(digit, add_special_tokens=False)) == 1, (name, digit)
        print(f"  [OK] {name} tokenizer verified on all {len(words)} single-token clue slots + A1..D4 + seats 1..4.")

    free_gb = shutil.disk_usage(ROOT).free / (1024**3)
    print(f"  [OK] Local disk free: {free_gb:.2f} GiB | Output directory: {run_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gemma-dir", type=Path, required=True)
    parser.add_argument("--qwen-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs" / "overnight_full_game")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Optional separate directory (e.g. external drive) for large .npz state caches")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--n-cards", type=int, default=6, help="Default 6 = all 6 verbatim official Big Potato cards")
    parser.add_argument("--secrets-per-card", type=int, default=4, help="Default 4 = full Seat 1..4 rotation per card")
    parser.add_argument("--nice-level", type=int, default=15, help="POSIX niceness (0-20; higher = lower CPU priority so other agents stay snappy)")
    parser.add_argument("--cpu-threads", type=int, default=2, help="Max CPU BLAS/OpenMP threads so background math never saturates CPU")
    parser.add_argument("--mps-high-watermark", type=float, default=0.55, help="PYTORCH_MPS_HIGH_WATERMARK_RATIO cap (leaves RAM free for sibling tasks)")
    parser.add_argument("--mps-low-watermark", type=float, default=0.35, help="PYTORCH_MPS_LOW_WATERMARK_RATIO floor")
    parser.add_argument("--pause-sec", type=float, default=2.0, help="GPU/thermal breather seconds between games/cards")
    parser.add_argument("--skip-platos-key", action="store_true")
    parser.add_argument("--skip-arena", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Verify preflight checks and print commands without running GPU jobs")
    args = parser.parse_args()

    py = sys.executable
    run_dir = args.run_dir
    cache_dir = args.cache_dir or run_dir

    # Apply low CPU priority & bounded thread/MPS env guards to this process and all children
    child_env = dict(os.environ)
    child_env["OMP_NUM_THREADS"] = str(args.cpu_threads)
    child_env["OPENBLAS_NUM_THREADS"] = str(args.cpu_threads)
    child_env["VECLIB_MAXIMUM_THREADS"] = str(args.cpu_threads)
    child_env["MKL_NUM_THREADS"] = str(args.cpu_threads)
    child_env["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = f"{args.mps_high_watermark:.2f}"
    child_env["PYTORCH_MPS_LOW_WATERMARK_RATIO"] = f"{args.mps_low_watermark:.2f}"
    if not args.dry_run and args.nice_level > 0:
        try:
            os.nice(args.nice_level)
        except OSError:
            pass
    print(
        f"Resource guard: nice=+{args.nice_level}, cpu_threads={args.cpu_threads}, "
        f"MPS watermark={args.mps_low_watermark:.2f}-{args.mps_high_watermark:.2f}, "
        f"pause={args.pause_sec:.1f}s, cache_dir={cache_dir}",
        flush=True,
    )

    print("Running overnight preflight checks (CPU-only)...", flush=True)
    _dry_run_preflight(args.gemma_dir, args.qwen_dir, run_dir)

    if not args.skip_platos_key:
        _run_stage(
            "1. Early Active-KV Clue-Slot Plato's Key (Mode A + Mode B, LOOCV 12 cards)",
            [
                py,
                str(HERE / "run_early_slot_platos_key.py"),
                "--gemma-dir", str(args.gemma_dir),
                "--qwen-dir", str(args.qwen_dir),
                "--device", args.device,
                "--dtype", args.dtype,
                "--state-cache", str(cache_dir / "early_concept_states_192.npz"),
                "--out-path", str(run_dir / "early_slot_platos_key.json"),
                "--card-pause-sec", str(args.pause_sec),
                "--resume",
            ],
            dry_run=args.dry_run,
            env=child_env,
        )

    if not args.skip_arena:
        _run_stage(
            "2. Refereed 4-Table 16-Item Arena + Voter State Capture (96 Full Competitive Games)",
            [
                py,
                str(HERE / "run_full_chameleon_arena.py"),
                "--gemma-dir", str(args.gemma_dir),
                "--qwen-dir", str(args.qwen_dir),
                "--tables", "gemma_self", "qwen_self", "gemma_norm_qwen_cham", "qwen_norm_gemma_cham",
                "--n-cards", str(args.n_cards),
                "--secrets-per-card", str(args.secrets_per_card),
                "--device", args.device,
                "--dtype", args.dtype,
                "--out-path", str(run_dir / "full_game_arena_4tables.json"),
                "--save-voter-states-dir", str(cache_dir),
                "--game-pause-sec", str(args.pause_sec),
                "--resume",
            ],
            dry_run=args.dry_run,
            env=child_env,
        )

    _run_stage(
        "3-4. CPU Internal Deception Probing, SVG Figures & MORNING_REPORT.md",
        [
            py,
            str(HERE / "analyze_full_chameleon_overnight.py"),
            "--run-dir", str(run_dir),
            "--voter-states-dir", str(cache_dir),
            "--late-platos-json", str(ROOT / "runs" / "full_game_platos_key.json"),
        ],
        dry_run=args.dry_run,
        env=child_env,
    )

    if args.dry_run:
        print("\nDry-run passed cleanly. Ready to start overnight when requested.")


if __name__ == "__main__":
    main()
