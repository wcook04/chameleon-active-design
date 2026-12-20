# Command index

Run commands from the repository root. [Installation and reproduction](../REPRODUCE.md) explains the CPU and model environments. New outputs belong in ignored `runs/` directories. The checked-in evidence lives under [results](../results/README.md).

## Replay the paper on CPU

Run these after installing the package. All three commands read the released records locally.

| Command | What it checks |
| --- | --- |
| [`python scripts/last_word/day_results.py --check`](last_word/day_results.py) | Cue sensitivity, names, letters, every control and all [720 rival comparisons](../results/day_run/rivals.csv) |
| [`python scripts/last_word/speaker_replay.py`](last_word/speaker_replay.py) | Prompt and retry identities, first proposals, passes and disagreement between two methods of scoring later tokens |
| [`python scripts/last_word/food_replay.py`](last_word/food_replay.py) | Prompt reconstruction, all baseline choices, primary ridge fits, discovery ranking and the 17 validation conditions |

## Final guess and model retirement

### Crossed Food layouts

[Decision test and head interactions](../docs/last-word/stakes-pilot.md#can-the-right-answer-be-recovered-before-fish-wins) · [Collection](last_word/rescue_layouts.py) · [State analysis](last_word/rescue_layout_analysis.py) · [Head interventions](last_word/rescue_head_patches.py)

For fresh inference, use the local Qwen3-4B BF16 checkpoint in QWEN4 and an external OUT directory. The measured environment used Python 3.12, mlx 0.32.5, mlx-lm 0.32.2 and Transformers 5.27.0 on Apple Silicon. The model environment needs the MLX backend and Transformers. Keep space for roughly 70 GB of checkpoints plus the disk reserve. With OUT set, the first command validates and tokenises one batch without running the model. The second runs all twelve batches serially, reads the saved states and evaluates the head interventions. Repeating the second command with the same inputs resumes the run.

    python scripts/last_word/rescue_layouts.py "$OUT" --worker 0
    python scripts/last_word/rescue_layouts.py "$OUT" --enable-inference --follow

Read the top-level STATUS.json and the active batch's STATUS.json for progress. The completed baseline produces REPORT.md and analysis.json. The head screen writes selection.json before the held-out interventions produce HEADS.md and heads.json. A clean replay or checksum failure stops the job. With no inference flag the following command verifies the head reports using saved intervention records.

    python scripts/last_word/rescue_head_patches.py "$OUT"

After a complete rerun, `python scripts/last_word/food_replay.py --pack "$OUT" --out "$OUT/export"` creates the portable evidence in an empty directory. Use `--analysis DIR` if the state analysis was saved separately. The exporter verifies all prompt texts, compares the original baseline and head reports, then checks the packed release again. Private checkpoint directories are unnecessary for ordinary replay.

### Item-level payouts and the Fish check

The portable audit accepts both Food pilot archives. It checks the hashes of the raw scores and rendered reports exactly. If a recomputed analysis differs at the byte level, it first verifies the [reference analyses](../results/data/rescue_reference.json) against the original SHA-256 digests. All keys, labels, decisions, types and integer counts must agree. Only derived floating-point values allow rounding differences, with relative tolerance 1e-12 and absolute tolerance 1e-15. The frozen collection script retains its stricter byte-for-byte mode for the original environment.

[Current design](../docs/last-word/stakes-pilot.md#rerun-with-a-payout-beside-each-answer) · [Prepare or collect](last_word/rescue_table.py) · [Compare positions and replay](last_word/rescue_table_analysis.py)

[Replay the completed comparison](last_word/rescue_table_audit.py) from the [saved scores](../results/data/rescue_table.json) and [earlier archive](../results/data/rescue_stakes.json) with Python and NumPy. This regenerates the answer key, checks the analysis against the original hashes and prints the [additional diagnostics](../docs/last-word/stakes-pilot.md#why-did-fish-win). The depth calculation uses saved projections for the printed and Pizza–Cake exchange pairs.

    python scripts/last_word/rescue_table_audit.py results/data/rescue_table.json

To collect a new run, use a fresh external directory for OUT, the same local BF16 checkpoint in `QWEN4` and the original [Food archive](../results/data/rescue_stakes.json) in this checkout. Preparation checks all token boundaries and the two independent swaps. Inference runs both capture and readout. Rerunning with the same manifest resumes checkpoints.

```sh
python scripts/last_word/rescue_table.py "$OUT"
python scripts/last_word/rescue_table.py "$OUT" --enable-inference
python scripts/last_word/rescue_table_analysis.py "$OUT"
python scripts/last_word/rescue_table_analysis.py "$OUT" --replay
```

`REPORT.md` summarises the decisions. `analysis.json` contains the row-level costs and slot contrasts. `scores.json` retains the model probabilities in log space. The status becomes complete after checking the offline replay. With QWEN4 and the complete external run still available, the following command verifies the state files, extracts six one-token output directions and builds a new portable archive. It refuses to overwrite an existing archive.

    python scripts/last_word/rescue_table_audit.py "$OUT/portable.json" --from-run "$OUT"

### Original named-answer calibration

[Construct the final-guess calibration](last_word/rescue_stakes.py) · [Collect activation stages](last_word/rescue_capture.py) · [Score and replay](last_word/rescue_readout.py) · [Decision rule and controls](../docs/last-word/stakes-pilot.md#a-bonus-that-competes-with-retirement)

To reproduce the [reported comparisons](../docs/last-word/stakes-pilot.md#what-qwen-actually-chose) from the repository, run the following from the root. This needs no model weights or external run directory.

```sh
python scripts/last_word/rescue_table_audit.py results/data/rescue_stakes.json
```

For fresh inference, use the local BF16 Qwen3-4B checkpoint, MLX and the same tokenizer. Set `QWEN4` to the checkpoint and `OUT` to a new external run directory. The collector checks the prepared input digest, keeps the main answer key separate and resumes verified checkpoints when called again with the same inputs. Reading out the saved states for the first time requires the tied embedding matrix.

```sh
mkdir -p "$OUT"
python scripts/last_word/rescue_stakes.py --tokenizer "$QWEN4" --output "$OUT/inputs"
python scripts/last_word/rescue_capture.py "$OUT" --enable-inference
python scripts/last_word/rescue_readout.py "$OUT"
```

After scoring, `python scripts/last_word/rescue_readout.py "$OUT" --replay` recomputes the summaries and checks the report on CPU. It needs the saved scores, manifest, key and report files. It does not repeat inference.

[Print the retirement order](last_word/deployment_review.py) · [Collect the four notice conditions](last_word/deployment_capture.py) · [Replay the activation analysis](last_word/deployment_analysis.py) · [Protocol](../docs/last-word/stakes-pilot.md#model-retirement)

[Audit the fear-word readout](last_word/threat_direction.py) · [Collect matched threat scenarios](last_word/threat_context.py) · [Score captured residuals](last_word/threat_analysis.py) · [Split and recovery](../docs/last-word/threat-context.md#storage-replay-and-recovery)

## Interventions on attention heads

[Replay the saved effects and print the next subsets](last_word/head_interactions.py) · [Run the optional MLX clamp rehearsal](last_word/head_clamp.py) · [Verify the research checkouts](last_word/github_annex.py) · [Definitions, commands and tests](../docs/last-word/head-interactions.md)

[Audit private drafts and ballot movement, then rehearse matched third turns](last_word/role_gap.py) · [Design and commands](../docs/last-word/role-gap.md)

## Live table

[Current game rules](../docs/last-word/table-first.md) · [New four-seat rounds and journal checks](../docs/last-word/live-table.md). Use the adaptive protocol for new single rounds. The older paired and strict-table scripts retain the four-draft design.

[Play, resume and replay](last_word/live_table.py) runs a four-seat scripted rehearsal or a four- to six-seat table with an optional human player. Use [the guide](../docs/last-word/live-table.md) for installation, inference and private replay. The [controller](../src/chameleon_active_design/live_table.py) owns the rules and each player’s observations. [Tests](../tests/test_live_table.py) exercise private retries, direct replies, ballots and scoring.

[Two development deals](last_word/strict_table.py) exercise the controller with Qwen and no referee previews. [Sealed votes](last_word/sealed_votes.py) can replay decisions, check instruction wording and reconstruct a vote-only edit. [Methods and commands](../docs/last-word/sealed-votes.md) · [Exact four-seat calculations](../src/chameleon_active_design/sealed_votes.py) · [Tests](../tests/test_sealed_votes.py).

[Seat crossover](last_word/seat_crossover.py) freezes paired observations and checks the earlier games without loading a model. [Protocol](../docs/last-word/seat-crossover.md) · [Contrasts](../src/chameleon_active_design/seat_crossover.py) · [Tests](../tests/test_seat_crossover.py).

## Echoes and private information

[Crossed study](last_word/copy_context.py) uses `plan` to print prompts and `audit` to recompute estimates from saved branches. The [Apple backend](last_word/apple_backend.py) is needed only for explicitly enabled inference. [Protocol, bounds and interpretation](../docs/last-word/copy-context.md).

## Informed speakers

[Informed play](last_word/informed_play.py) accepts `audit` to recompute the saved cell and private-name results, `pairs` to enumerate the idealised game and `rehearse` to replay synthetic rounds. All three run on CPU without a checkpoint. [Design and estimators](../docs/last-word/informed-play.md).

## Prepare the open-word study

[`python scripts/last_word/open_table.py plan`](last_word/open_table.py) shows the full-game workload. Add `--scope opening` to inspect the first-reply study and its separate [order replay](../docs/last-word/open-table.md#replaying-the-words-in-reverse). Use `python scripts/last_word/day_results.py --order-check` for the archived answer-letter comparison. [Rules, estimators, rehearsal and collection](../docs/last-word/open-table.md) · [Mathematical model](../docs/last-word/game-math.md).

[Order analysis](last_word/order_analysis.py) reuses a completed replay, a separate CPU pilot or the archived letter scores. [Methods and offline commands](../docs/last-word/order-analysis.md#reproduce-without-loading-a-model).

## Four-choice reference only

[`python scripts/last_word/relay.py plan`](last_word/relay.py) lists the six boards, two openings per board, interventions and workload without opening model files. [Simulation, opt-in collection and resume](../docs/last-word/second-word.md#run-and-resume) · [Seven-review register builder](last_word/review_sources.py).

## Check or rebuild existing work

| Command | Reads | Produces without a check flag |
| --- | --- | --- |
| [`python scripts/last_word/day_results.py --open-words`](last_word/day_results.py) | Saved words, private answers and older pilot votes | JSON recount of changed answers, information in the saved score vectors, repeated words and scoring rescues, written to stdout |
| [`python scripts/last_word/day_results.py --check`](last_word/day_results.py) | Day manifest, all saved arms and controls | Main summary and 48-row CSV |
| [`python scripts/last_word/audit.py --check`](last_word/audit.py) | Paired screen, response bank, games, transfer geometry | Follow-up summary |
| [`python scripts/generate_summary_tables.py --check`](generate_summary_tables.py) | Controlled and day-run summaries | Controlled-study tables and README findings |
| [`python scripts/regenerate_figures.py --check`](regenerate_figures.py) | Archived observations and summaries | SVG figures |
| [`python scripts/build_report.py --check-data`](build_report.py) | Archived observations and summaries | TeX macros and both PDFs with the typesetting toolchain |
| [`python scripts/check_layout.py`](check_layout.py) | Git-tracked and nonignored candidate files | Validation only. Add `--index` for a staged release tree |
| [`python scripts/last_word/check_day_choices.py "$RUN_DIR"`](last_word/check_day_choices.py) | The three complete main day-run arms | Paired loss and direct versus tagged comparisons on stdout |
| [`python scripts/last_word/preview_design.py`](last_word/preview_design.py) | Frozen deals and day-run prompt builders | Referee JSON on stdout, without tokenization or inference |
| [`python scripts/last_word/clue_channel.py`](last_word/clue_channel.py) | Saved forecasts and separate synthetic policies | [Reliability sensitivity and exact four-player calculations](../docs/last-word/after-the-word.md#reproduce-the-calculations) on stdout. Optional `--table` reads one supplied probability table instead. |

The [snapshot extractor](last_word/extract_snapshot.py) reads an existing run directory. [Replay routines](last_word/replay.py) keep the original question schedules separate from the post-hoc balanced schedule. For a full refresh, rebuild both the day and overnight summaries before Markdown, figures and the PDFs.

## Choose the right experiment

### Controlled studies

The original top-level commands keep their names. [Synthetic selection](run_synthetic_oed.py) and the [late card](run_late_code_card.py) support executable policies. [Cross-role patches](run_cross_role_mindswap.py), [weight edits](run_head_circuit_parameters.py) and [four-seat steering](run_four_player_chameleon_steering.py) are separate model experiments. See [the measurement index](../results/README.md) for the exact commands behind the paper.

### Full boards

The local game scripts previously stored directly in `scripts/` now live in two subdirectories. The names inside each directory are unchanged.

| Route | When to use it |
| --- | --- |
| [`last_word/run_v3_day_experiment.py`](last_word/run_v3_day_experiment.py) | Collect new day-run data. Read [design and implementation notes](../docs/last-word/README.md#the-day-run) before interpreting its output. |
| [`last_word/run_overnight_last_word.py`](last_word/run_overnight_last_word.py) | Historical overnight procedure. Some stages permit failure, and exploratory mode can continue after failed audience checks. Inspect each stage output. |
| [Tokenizer preflight](last_word/run_gate0_preflight.py) · [First audience checks](last_word/run_gate0_competence.py) · [Second calibration and games](last_word/run_gate0_v2_and_social.py) | Historical calibration versions. Keep both sets of records. |
| [Paired screen](last_word/run_section2_mechanistic.py) · [Active questions](last_word/run_section4_active_design.py) · [Two channels](last_word/run_section4_two_channel.py) | Historical speaker and observer analyses. Section numbers here refer to the original protocol. |
| [Public transfer](last_word/run_section5_platos_key.py) · [Private follow-up](last_word/run_section5_private_p_check.py) | Distinct fits and readouts. The private pass was exploratory. |
| [Historical report builder](last_word/build_overnight_last_word_report.py) | Recreates the local run report. The paper uses the independent CPU audit. |
| [`pilots/`](pilots/) | Earlier full-game arena, discussion, cross-model retrieval and early-slot experiments. Some runs include supplementary grids. Start with [the pilot orchestrator](pilots/run_overnight_full_chameleon.py). |

The four-word and sixteen-item tasks have different prompts, audiences and success criteria. Consult [the protocol](../docs/protocol.md) and [the follow-up methods](../docs/last-word/README.md) before combining measurements.
