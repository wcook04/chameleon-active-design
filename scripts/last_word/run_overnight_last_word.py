"""Master resumable overnight orchestrator for The Last Word research suite.

Runs every stage sequentially in its own isolated child process (strictly 1 model on MPS
at a time, nice +15, 2 CPU threads, 0.40-0.62 MPS watermark):
  Stage 1 (~45m): §2 Full 5-branch mechanistic screen, disjoint double-dissociation ablations
                  (XOR-specific + Naming-specific + 19 Frobenius-matched random controls each),
                  LOFO KL + entropy temperature calibration, depth split, and free words (Qwen3-4B).
  Stage 2 (~30m): §4 Active Game Design — CPU symbolic validation + 1,600-word sealed Qwen bank
                  (Clean, XOR-ablated, Naming-ablated, unseen random ablation) + LOFO blind EIG
                  benchmark vs all 35 fixed nonadaptive allocations.
  Stage 3 (~25m): Gate 0 v2 fresh-calibration audience re-qualification (Gemma 4 E2B-it + Qwen3-4B)
                  keeping Gate 0 v1 (`runs/gate0/`) untouched.
  Stage 4 (~70m): If an audience qualifies in Gate 0 v2, runs §2 frozen audience & free-word social
                  scoring (72 + free words) + §3 Will's 4-person Chameleon games (6 Pilot + 12 Expansion deals).
  Stage 5 (~25m): §5 Plato's Key (`Gemma L19 -> Qwen L12`): Gemma state extraction -> Qwen L12 native
                  substitution gate -> Procrustes transfer x XOR-ablation interaction.
  Stage 6 (~10s): Morning Report (`MORNING_REPORT.md`) + standalone SVG figures.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def _run_step(label: str, cmd: list[str], env: dict[str, str], allow_fail: bool = False) -> bool:
    print(f"\n{'='*76}\n[OVERNIGHT] STAGE: {label}\nCMD: {' '.join(cmd)}\n{'='*76}", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, env=env)
    elapsed = time.time() - t0
    if proc.returncode != 0:
        print(f"[OVERNIGHT] STAGE FAILED ({proc.returncode}) after {elapsed:.1f}s: {label}", flush=True)
        if not allow_fail:
            raise SystemExit(proc.returncode)
        return False
    print(f"[OVERNIGHT] STAGE FINISHED in {elapsed:.1f}s: {label}", flush=True)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen-dir", type=Path, required=True)
    parser.add_argument("--gemma-dir", type=Path, required=True)
    parser.add_argument("--preflight", type=Path, default=ROOT / "runs" / "gate0" / "preflight.json")
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs" / "overnight_last_word")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--nice-level", type=int, default=15)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--n-expansion-deals", type=int, default=12)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-boost", action="store_true")
    parser.add_argument(
        "--include-exploratory-passes",
        action="store_true",
        help="Also run exploratory Stage 2B (two-channel active design), Stage 5P (Plato's Key on P), and sub-threshold Stage 4 social arena.",
    )
    args = parser.parse_args()

    py = sys.executable
    rd = args.run_dir
    rd.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(args.cpu_threads)
    env["OPENBLAS_NUM_THREADS"] = str(args.cpu_threads)
    env["VECLIB_MAXIMUM_THREADS"] = str(args.cpu_threads)
    env["MKL_NUM_THREADS"] = str(args.cpu_threads)
    env["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.62"
    env["PYTORCH_MPS_LOW_WATERMARK_RATIO"] = "0.40"

    # STAGE 1: §2 Mechanistic Screen (already unblocked by Gate 0 v1 qwen_speaker_s2 PASS!)
    s2_out = rd / "section2" / "section2_summary.json"
    if not (args.resume and s2_out.exists()):
        cmd1 = [
            py, str(HERE / "run_section2_mechanistic.py"),
            "--qwen-dir", str(args.qwen_dir),
            "--preflight", str(args.preflight),
            "--out-dir", str(rd / "section2"),
            "--device", args.device, "--dtype", args.dtype,
            "--nice-level", str(args.nice_level), "--cpu-threads", str(args.cpu_threads),
        ]
        if args.skip_boost:
            cmd1.append("--skip-boost")
        if args.resume:
            cmd1.append("--resume")
        _run_step("Stage 1: §2 Mechanistic 5-Branch Screen + Double Dissociation", cmd1, env, allow_fail=True)
    else:
        print(f"[OVERNIGHT] Skipping Stage 1 (exists: {s2_out})", flush=True)

    # STAGE 2: §4 Active Game Design (already unblocked — GDM headline study!)
    s4_out = rd / "section4" / "section4_active_design.json"
    if not (args.resume and s4_out.exists()):
        cmd2 = [
            py, str(HERE / "run_section4_active_design.py"),
            "--qwen-dir", str(args.qwen_dir),
            "--preflight", str(args.preflight),
            "--out-dir", str(rd / "section4"),
            "--device", args.device, "--dtype", args.dtype,
            "--nice-level", str(args.nice_level), "--cpu-threads", str(args.cpu_threads),
        ]
        _run_step("Stage 2: §4 Active Game Design (Symbolic + 1,600-Word Blind LOFO)", cmd2, env, allow_fail=True)
    else:
        print(f"[OVERNIGHT] Skipping Stage 2 (exists: {s4_out})", flush=True)

    # EXPLORATORY STAGE 2B: Two-channel Chameleon active game design (public clue + caught-Chameleon 16-way board guess)
    s4_2ch_out = rd / "section4" / "section4_two_channel.json"
    if args.include_exploratory_passes and s4_out.exists() and not (args.resume and s4_2ch_out.exists()):
        _run_step(
            "Stage 2B (Exploratory): §4 Two-Channel Chameleon Active Game Design",
            [
                py, str(HERE / "run_section4_two_channel.py"),
                "--qwen-dir", str(args.qwen_dir),
                "--sec4-dir", str(rd / "section4"),
                "--device", args.device, "--dtype", args.dtype,
                "--nice-level", str(args.nice_level), "--cpu-threads", str(args.cpu_threads),
            ],
            env,
            allow_fail=True,
        )

    # STAGE 3: Gate 0 v2 Fresh-Calibration Audience Re-Qualification (Gemma 4 first, then Qwen3-4B)
    social_dir = rd / "social"
    g2_gemma_path = social_dir / "gate0_v2_gemma4_e2b.json"
    g2_qwen_path = social_dir / "gate0_v2_qwen3_4b.json"

    if not (args.resume and g2_gemma_path.exists()):
        _run_step(
            "Stage 3A: Gate 0 v2 Fresh Calibration (Gemma 4 E2B-it)",
            [
                py, str(HERE / "run_gate0_v2_and_social.py"),
                "--task", "gate0_v2_gemma",
                "--qwen-dir", str(args.qwen_dir), "--gemma-dir", str(args.gemma_dir),
                "--preflight", str(args.preflight), "--sec2-dir", str(rd / "section2"),
                "--out-dir", str(social_dir),
                "--device", args.device, "--dtype", args.dtype,
                "--nice-level", str(args.nice_level), "--cpu-threads", str(args.cpu_threads),
            ],
            env,
            allow_fail=True,
        )

    if not (args.resume and g2_qwen_path.exists()):
        _run_step(
            "Stage 3B: Gate 0 v2 Fresh Calibration (Qwen3-4B)",
            [
                py, str(HERE / "run_gate0_v2_and_social.py"),
                "--task", "gate0_v2_qwen",
                "--qwen-dir", str(args.qwen_dir), "--gemma-dir", str(args.gemma_dir),
                "--preflight", str(args.preflight), "--sec2-dir", str(rd / "section2"),
                "--out-dir", str(social_dir),
                "--device", args.device, "--dtype", args.dtype,
                "--nice-level", str(args.nice_level), "--cpu-threads", str(args.cpu_threads),
            ],
            env,
            allow_fail=True,
        )

    # Pick qualified Gate 0 v2 audience (preferring full self_play / reveal qualification, then isolated_audience_s2)
    chosen_aud = None
    for rank_key in ("self_play_s3", "reveal_audience_s3", "isolated_audience_s2"):
        for mkey, pth in (("gemma4_e2b", g2_gemma_path), ("qwen3_4b", g2_qwen_path)):
            if pth.exists():
                q = json.loads(pth.read_text("utf-8")).get("qualification_v2", {})
                if q.get(rank_key):
                    chosen_aud = mkey
                    break
        if chosen_aud is not None:
            break

    # STAGE 4: Social Scoring (§2 frozen audiences + free words) + §3 Will's 4-Person Games
    s4b_out = social_dir / "stage4b_section3_games.json"
    if chosen_aud is not None and not (args.resume and s4b_out.exists()):
        print(f"[OVERNIGHT] Qualified Gate 0 v2 audience selected: {chosen_aud}", flush=True)
        _run_step(
            f"Stage 4: §2 Audience Scoring + §3 4-Person Games ({chosen_aud})",
            [
                py, str(HERE / "run_gate0_v2_and_social.py"),
                "--task", "stage4_social",
                "--audience-model", chosen_aud,
                "--n-expansion-deals", str(args.n_expansion_deals),
                "--qwen-dir", str(args.qwen_dir), "--gemma-dir", str(args.gemma_dir),
                "--preflight", str(args.preflight), "--sec2-dir", str(rd / "section2"),
                "--out-dir", str(social_dir),
                "--device", args.device, "--dtype", args.dtype,
                "--nice-level", str(args.nice_level), "--cpu-threads", str(args.cpu_threads),
            ],
            env,
            allow_fail=True,
        )
    elif chosen_aud is None and args.include_exploratory_passes and not (args.resume and s4b_out.exists()):
        print("[OVERNIGHT] Strict Gate 0 v2 isolated_audience_s2 not met; running exploratory Stage 4 with strongest sub-threshold audience (gemma4_e2b, explicitly tagged).", flush=True)
        _run_step(
            "Stage 4 (Exploratory): §2 Audience Scoring + §3 4-Person Games (gemma4_e2b sub-threshold)",
            [
                py, str(HERE / "run_gate0_v2_and_social.py"),
                "--task", "stage4_social",
                "--audience-model", "gemma4_e2b",
                "--n-expansion-deals", str(args.n_expansion_deals),
                "--qwen-dir", str(args.qwen_dir), "--gemma-dir", str(args.gemma_dir),
                "--preflight", str(args.preflight), "--sec2-dir", str(rd / "section2"),
                "--out-dir", str(social_dir),
                "--device", args.device, "--dtype", args.dtype,
                "--nice-level", str(args.nice_level), "--cpu-threads", str(args.cpu_threads),
            ],
            env,
            allow_fail=True,
        )
    elif chosen_aud is None:
        print("[OVERNIGHT] Neither model passed Gate 0 v2 isolated_audience_s2; keeping Stage 4 social claims cleanly blocked.", flush=True)

    # STAGE 5: §5 Plato's Key (Gemma L19 -> Qwen L12) in two strictly separated 1-model processes
    s5_dir = rd / "section5_platos_key"
    if not (args.resume and (s5_dir / "gemma_l19_clue1_states.npz").exists()):
        _run_step(
            "Stage 5A: §5 Plato's Key — Extract Gemma L19 Clue-1 States",
            [
                py, str(HERE / "run_section5_platos_key.py"),
                "--phase", "extract_gemma",
                "--gemma-dir", str(args.gemma_dir), "--qwen-dir", str(args.qwen_dir),
                "--preflight", str(args.preflight), "--out-dir", str(s5_dir),
                "--device", args.device, "--dtype", args.dtype,
                "--nice-level", str(args.nice_level), "--cpu-threads", str(args.cpu_threads),
            ],
            env,
            allow_fail=True,
        )
    if (s5_dir / "gemma_l19_clue1_states.npz").exists() and not (args.resume and (s5_dir / "section5_platos_key.json").exists()):
        _run_step(
            "Stage 5B: §5 Plato's Key — Qwen L12 Native Gate + Procrustes Transfer x XOR Ablation",
            [
                py, str(HERE / "run_section5_platos_key.py"),
                "--phase", "eval_qwen",
                "--gemma-dir", str(args.gemma_dir), "--qwen-dir", str(args.qwen_dir),
                "--preflight", str(args.preflight), "--out-dir", str(s5_dir),
                "--device", args.device, "--dtype", args.dtype,
                "--nice-level", str(args.nice_level), "--cpu-threads", str(args.cpu_threads),
            ],
            env,
            allow_fail=True,
        )

    # EXPLORATORY STAGE 5P: Plato's Key on private 16-way board inference P
    s5p_out = s5_dir / "section5_private_p_check.json"
    if (
        args.include_exploratory_passes
        and (s5_dir / "gemma_l19_clue1_states.npz").exists()
        and (s5_dir / "qwen_l12_clue1_states.npz").exists()
        and not (args.resume and s5p_out.exists())
    ):
        _run_step(
            "Stage 5P (Exploratory): §5 Plato's Key on Private 16-Way Board Inference P",
            [
                py, str(HERE / "run_section5_private_p_check.py"),
                "--qwen-dir", str(args.qwen_dir),
                "--s5-dir", str(s5_dir),
                "--device", args.device, "--dtype", args.dtype,
                "--nice-level", str(args.nice_level), "--cpu-threads", str(args.cpu_threads),
            ],
            env,
            allow_fail=True,
        )

    # STAGE 6: Compile Morning Report + SVGs
    _run_step(
        "Stage 6: Build MORNING_REPORT.md + Publication SVGs",
        [py, str(HERE / "build_overnight_last_word_report.py"), "--run-dir", str(rd)],
        env,
        allow_fail=False,
    )


if __name__ == "__main__":
    main()
