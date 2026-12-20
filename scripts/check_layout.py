"""Check the release routes and directory roles in Git's candidate tree."""

import argparse
from pathlib import Path, PurePosixPath
import subprocess


ROOT = Path(__file__).resolve().parents[1]
DAY = "results/day_run"
RECORDS = f"{DAY}/records/part_a"
DAY_FILES = {
    f"{DAY}/README.md", f"{DAY}/manifest.json", f"{DAY}/part_a_timing_projection.json",
    f"{DAY}/choices.csv", f"{DAY}/rivals.csv", f"{DAY}/summary.json",
    *(f"{RECORDS}/{name}/pair_{i:02d}.json"
      for name in ("clean", "top_xor_2x", "top_xor_0x", "xor_specific_0x")
      for i in range(5 if name == "xor_specific_0x" else 12)),
    *(f"{RECORDS}/boost_controls_19/ctrl_{i:02d}_seed{53001+i}.json" for i in range(19)),
}
PAPER_PDFS = {"paper/annex.pdf", "paper/report.pdf"}
REQUIRED = {
    ".github/workflows/ci.yml",
    ".gitignore",
    "CITATION.cff",
    "SECURITY.md",
    ".github/dependabot.yml",
    "LICENSE",
    "NOTICE",
    "README.md",
    "REPRODUCE.md",
    "pyproject.toml",
    "docs/protocol.md",
    "docs/related-work.md",
    "docs/last-word/README.md",
    "docs/last-word/second-word.md",
    "docs/last-word/open-table.md",
    "docs/last-word/live-table.md",
    "scripts/last_word/live_table.py",
    "src/chameleon_active_design/live_table.py",
    "tests/test_live_table.py",
    "docs/last-word/sealed-votes.md",
    "scripts/last_word/strict_table.py",
    "scripts/last_word/sealed_votes.py",
    "src/chameleon_active_design/sealed_votes.py",
    "tests/test_sealed_votes.py",
    "docs/last-word/seat-crossover.md",
    "src/chameleon_active_design/seat_crossover.py",
    "scripts/last_word/seat_crossover.py",
    "tests/test_seat_crossover.py",
    "docs/last-word/game-math.md",
    "docs/last-word/concealment.md",
    "docs/last-word/head-gain-pilot.md",
    "docs/last-word/feedback-pilot.md",
    "docs/last-word/stakes-pilot.md",
    "src/chameleon_active_design/concealment.py",
    "tests/test_concealment.py",
    "src/chameleon_active_design/threat_direction.py",
    "scripts/last_word/threat_direction.py",
    "docs/last-word/threat-direction.md",
    "results/data/threat_readout.json",
    "tests/test_threat_direction.py",
    "scripts/last_word/threat_analysis.py",
    "scripts/last_word/threat_context.py",
    "scripts/last_word/deployment_review.py",
    "scripts/last_word/food_replay.py",
    "scripts/last_word/speaker_replay.py",
    "results/data/speaker_draws.json",
    "results/data/rescue_layouts.json",
    "results/data/rescue_readers.json",
    "results/data/rescue_heads.json",
    "results/data/rescue_pairs.csv",
    "results/data/rescue_results.md",
    "scripts/last_word/rescue_layouts.py",
    "scripts/last_word/rescue_layout_analysis.py",
    "scripts/last_word/rescue_head_patches.py",
    "tests/test_rescue_layouts.py",
    "scripts/last_word/rescue_table.py",
    "scripts/last_word/rescue_table_analysis.py",
    "scripts/last_word/rescue_table_audit.py",
    "scripts/last_word/rescue_stakes.py",
    "scripts/last_word/rescue_capture.py",
    "scripts/last_word/rescue_readout.py",
    "scripts/last_word/deployment_capture.py",
    "scripts/last_word/deployment_analysis.py",
    "src/chameleon_active_design/threat_context.py",
    "docs/last-word/threat-context.md",
    "scripts/last_word/threat_scenarios.json",
    "tests/test_threat_context.py",
    "scripts/last_word/open_table.py",
    "src/chameleon_active_design/free_play.py",
    "tests/test_free_play.py",
    "tests/test_order_evidence.py",
    "scripts/last_word/order_analysis.py",
    "src/chameleon_active_design/order_evidence.py",
    "docs/last-word/order-analysis.md",
    "docs/last-word/copying.md",
    "docs/last-word/informed-play.md",
    "results/data/cell_pilot.json",
    "results/data/rescue_reference.json",
    "results/data/rescue_stakes.json",
    "results/data/rescue_table.json",
    "src/chameleon_active_design/informed_play.py",
    "scripts/last_word/informed_play.py",
    "tests/test_informed_play.py",
    "src/chameleon_active_design/copy_context.py",
    "scripts/last_word/copy_context.py",
    "scripts/last_word/apple_backend.py",
    "tests/test_copy_context.py",
    "docs/last-word/copy-context.md",
    "src/chameleon_active_design/copying.py",
    "tests/test_copying.py",
    "scripts/last_word/cross_card.py",
    "scripts/last_word/layout_response.py",
    "docs/last-word/role-gap.md",
    "scripts/last_word/role_gap.py",
    "src/chameleon_active_design/role_gap.py",
    "tests/test_role_gap.py",
    "docs/last-word/head-interactions.md",
    "docs/last-word/github-annex.md",
    "scripts/last_word/github_annex.py",
    "scripts/last_word/head_interactions.py",
    "scripts/last_word/head_clamp.py",
    "results/data/head_interactions.json",
    "src/chameleon_active_design/head_interactions.py",
    "tests/test_head_interactions.py",
    "docs/last-word/research-annex.md",
    "docs/last-word/review-sources.md",
    "scripts/last_word/review_sources.py",
    "scripts/last_word/relay.py",
    "scripts/last_word/relay_backend.py",
    "src/chameleon_active_design/relay.py",
    "src/chameleon_active_design/relay_table.py",
    "tests/test_review_sources.py",
    "tests/test_relay.py",
    "tests/test_relay_backend.py",
    "tests/test_relay_table.py",
    "docs/last-word/after-the-word.md",
    "docs/last-word/returning-bluff.md",
    "docs/last-word/table-first.md",
    "docs/last-word/next-experiment.md",
    "paper/annex.tex",
    "paper/evidence.tex",
    "paper/report.tex",
    "results/README.md",
    "results/SUMMARY.md",
    "results/last_word/README.md",
    "results/last_word/bank.json",
    "results/last_word/games.json",
    "results/last_word/screen.json",
    "results/last_word/sources.json",
    "results/last_word/summary.json",
    "results/figures/fig10_board_choices.svg",
    "results/figures/fig11_echo_replay.svg",
    "results/figures/fig12_relabelling.svg",
    "results/figures/fig13_pair_response.svg",
    "src/chameleon_active_design/last_word_design.py",
    "src/chameleon_active_design/clue_channel.py",
    "scripts/build_report.py",
    "scripts/check_layout.py",
    "scripts/generate_summary_tables.py",
    "scripts/regenerate_figures.py",
    "scripts/README.md",
    "scripts/last_word/audit.py",
    "scripts/last_word/check_day_choices.py",
    "scripts/last_word/clue_channel.py",
    "scripts/last_word/day_results.py",
    "results/figures/fig14_runner_up.svg",
    "results/figures/fig15_gain.svg",
    "tests/test_day_results.py",
    "tests/test_clue_channel.py",
    "scripts/last_word/preview_design.py",
    "scripts/last_word/v3_common.py",
    "scripts/last_word/run_v3_day_experiment.py",
    "scripts/last_word/run_v3_part_a.py",
    "scripts/last_word/run_v3_part_b.py",
    "scripts/last_word/run_v3_part_c.py",
    "scripts/last_word/run_v3_part_d.py",
    "scripts/last_word/extract_snapshot.py",
    "scripts/last_word/replay.py",
    "scripts/last_word/run_overnight_last_word.py",
    "scripts/pilots/run_overnight_full_chameleon.py",
    "src/chameleon_active_design/__init__.py",
} | PAPER_PDFS | DAY_FILES
ROLES = {
    ".github/workflows": {".yml"},
    "docs": {".md"},
    "docs/last-word": {".md"},
    "results/data": {".json"},
    "results/figures": {".svg"},
    "scripts": {".py", ".md"},
    "scripts/last_word": {".py"},
    "scripts/pilots": {".py"},
    "src/chameleon_active_design": {".py"},
    "tests": {".py"},
}


def candidate_paths(index: bool = False) -> set[str]:
    options = ["--cached"]
    if not index:
        options.extend(["--others", "--exclude-standard"])
    output = subprocess.check_output(["git", "ls-files", "-z", *options], cwd=ROOT)
    paths = {name.decode() for name in output.split(b"\0") if name}
    if index:
        return paths
    return {name for name in paths if (ROOT / name).exists() or (ROOT / name).is_symlink()}


def nonregular_paths(paths: set[str], *, index: bool) -> set[str]:
    if not index:
        regular = set()
        for name in paths:
            file = ROOT / name
            if file.is_file() and file.resolve() == file:
                regular.add(name)
        return paths - regular

    output = subprocess.check_output(["git", "ls-files", "--stage", "-z"], cwd=ROOT)
    regular = set()
    for record in output.split(b"\0"):
        if record:
            metadata, name = record.split(b"\t", 1)
            mode, _, stage = metadata.split()
            if mode in {b"100644", b"100755"} and stage == b"0":
                regular.add(name.decode())
    return paths - regular


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", action="store_true", help="Check staged paths and file types.")
    args = parser.parse_args()
    paths = candidate_paths(args.index)
    misplaced = []
    nested_commands = {
        PurePosixPath(p).name for p in paths
        if p.startswith(("scripts/last_word/", "scripts/pilots/"))
    }
    for name in paths - REQUIRED:
        file = PurePosixPath(name)
        if (file.suffix not in ROLES.get(file.parent.as_posix(), set())
                or (file.parent.as_posix() == "scripts" and file.name in nested_commands)):
            misplaced.append(name)

    issues = {
        "Missing release routes": REQUIRED - paths,
        "Unexpected file placements": misplaced,
        "Nonregular files": nonregular_paths(paths, index=args.index),
    }
    for label, entries in issues.items():
        if entries:
            print(f"{label}: {', '.join(sorted(entries))}")
    if any(issues.values()):
        raise SystemExit(1)
    print("Repository layout verified.")


if __name__ == "__main__":
    main()
