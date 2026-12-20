# Reproduce the Chameleon experiments

Start with [the main results](results/day_run/README.md). The CPU checks also audit the controlled studies in [results/data/](results/data/) and the follow-up in [results/last_word/](results/last_word/README.md). The published SVGs live in `results/figures/`. The model reruns below make new measurements from frozen weights; they do not recreate the original execution environment. The [artifact inventory](results/README.md) gives the command for each entry. The [protocol](docs/protocol.md) defines the prompts, eligibility gates, scores, and controls.

## Install and verify the archive on CPU

From the root of a clone with Python 3.12, run the commands below. The [README](README.md) reproduces the main result in an extracted ZIP as well. Only the full layout tests and Git diff checks require Git metadata. To run those on an extracted ZIP, initialize a local repository inside the extracted directory and stage the supplied files with `git init` and `git add .` before installing.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install .
python -m unittest discover -s tests -v
python scripts/check_layout.py
python scripts/last_word/day_results.py --check
python scripts/last_word/speaker_replay.py
python scripts/last_word/food_replay.py
python scripts/last_word/audit.py --check
python scripts/generate_summary_tables.py --check
python scripts/build_report.py --check-data
python scripts/regenerate_figures.py --check
```

Installation may require network access to obtain dependencies. Once installed, the checks above work offline: they use NumPy and checked-in data, download no checkpoints, and run no model forward passes. The unit suite checks task algebra, archived claims, document links, and figure assets. The figure command rebuilds the SVGs in a temporary directory and compares them with the tracked copies. For the candidate release tree use `python scripts/check_layout.py --index` after staging the intended files or on a clean clone. The default checks existing tracked files and nonignored additions.

To regenerate the tables from the archived JSON:

```sh
python scripts/generate_summary_tables.py
git diff --exit-code -- README.md results/SUMMARY.md
```

To run both synthetic active design benchmarks locally:

```sh
RUN_DIR="$(mktemp -d)"
python scripts/run_synthetic_oed.py --out-dir "$RUN_DIR"
python scripts/run_late_code_card.py --out-dir "$RUN_DIR"
diff -u results/data/synthetic_oed_benchmark.json "$RUN_DIR/synthetic_oed_benchmark.json"
diff -u results/data/late_code_oed_benchmark.json "$RUN_DIR/late_code_oed_benchmark.json"
```

The synthetic commands simulate policy responses and can take longer than the verification suite.

## Check the paired comparisons

These commands verify the original files and print the retrospective calculations in the short paper without writing new records.

~~~sh
python scripts/last_word/day_results.py --paired
python scripts/last_word/day_results.py --open-words
python scripts/last_word/food_replay.py --value
~~~

For [clues](results/day_run/README.md#what-if-the-predictions-were-assigned-at-random), compare `clean` with `top_xor_2x`. Each pair fixes a roll and a clue order. The losses are family means in nats. The second command compares private decisions with the three observed words per prompt. For [bets](docs/last-word/stakes-pilot.md#what-if-we-exchange-the-two-bets), compare `clean`, `target_1` and `ignore_fish`. Divide `value`, `exchanged`, `random`, `regret` and `advantage` by 100 times `decisions` to get expected amounts per bet. The random baseline averages the two possible assignments exactly. No random seed is needed.

## What the later replays reconstruct

For the [speaker pilots](docs/last-word/copy-context.md#what-the-players-tried-to-say), the archive contains the exact prompts and generation records, including rejected attempts. Each replay recalculates the first-word checks and compares the decisions with the saved public words. It also measures disagreements on token paths shared with the batch scorer. The original prompt-level vocabulary vectors and full probability trees are omitted. The three game summaries allow checking displayed actions and gate counts. Only the original run directory can replay the complete games.

For the [Food experiment](results/data/rescue_results.md), the audit regenerates 2,016 prompts and their answer keys. It reconstructs and hashes all twelve original score files. It refits the block 28 ridge classifiers from saved centered inner products and recomputes the paired results from every readout. For other depths the release includes per-prompt predictions and projections. The head ranking is recomputed from 225 triples of first-token logits per discovery prompt, including the unedited comparison. Validation uses full sequence scores for 32 forms, with and without a leading space, on all 288 prompts. The replay checks the clean scores against the original files. The saved self-transfer flags count checks that passed at inference time. Repeating those checks or extracting new features from hidden states requires [fresh inference](scripts/README.md#crossed-food-layouts).

In the [decision CSV](results/data/rescue_pairs.csv), group by grid, table, frame and favourite. Each group has one row for each payment on a miss. The Pizza, Cake and Fish columns give expected payoffs. The remaining answer columns are model or reader choices. The zero-based grid and table orders are PFC, PCF, FPC, FCP, CPF and CFP, using the initials of the three names in slots one, three and four. Empty intervention cells denote discovery rows. For a transfer the donor has the same grid, frame, favourite and payoffs as the recipient, with only the Pizza and Cake table rows exchanged. Its unedited answer is recorded in `donor_top`. Both directions are included. The column `clean_without_fish` retains all fifteen other exact scores and takes their winner. The single-head columns `target_1` and `control_1` delete heads 0 and 22 of block 32, respectively.

To repeat inference, follow [the collection guide](scripts/README.md#crossed-food-layouts). A fresh run needs separately obtained weights. The archive omits model parameters and intermediate BF16 tensors. The exact shift in the scores when one changes backend or execution shape can matter. The discovery and validation comparisons use their own matched baselines.

## Informed play and the cell pilot

```sh
python scripts/last_word/informed_play.py audit
python scripts/last_word/informed_play.py pairs
python scripts/last_word/informed_play.py rehearse
```

These read the [bundled scores and manifest](results/data/cell_pilot.json), enumerate the idealised game and check the [informed-player protocol](docs/last-word/informed-play.md) on a synthetic backend, respectively. The archive contains complete scored paths for selected utterances. It excludes full-vocabulary logits, so the audit cannot recover fresh words or prefix forecasts. No weights are needed.

## Output paths and migration

Older instructions and links may refer to JSON or SVG files directly under `results/`. Their frozen equivalents are now `results/data/<name>.json` and `results/figures/<name>.svg`, respectively. Fresh experiment commands default to the gitignored repository-root `runs/` directory. Passing `--out-dir` still selects the output directory explicitly; individual runs can write JSON and SVG files flat there. For example, `--out-dir "$RUN_DIR"` writes `"$RUN_DIR/synthetic_oed_benchmark.json"`, not `"$RUN_DIR/data/synthetic_oed_benchmark.json"`. Compare fresh outputs with the frozen archive rather than replacing it inadvertently.

## Set up frozen-model reruns

The reference environment uses Python 3.12.9, NumPy 2.5.5, PyTorch 2.15.0, Transformers 5.27.0, Safetensors 0.8.0, and huggingface-hub 2.6.0. Install the model extra and these versions in the active Python 3.12 environment:

```sh
python -m pip install '.[models]' numpy==2.5.5 torch==2.15.0 transformers==5.27.0 \
  safetensors==0.8.0 huggingface-hub==2.6.0
```

Download the snapshots below into the Hugging Face cache. Each shell variable captures the local snapshot directory and is used by the [artifact commands](results/README.md#model-reruns). Run the downloads and model commands in the same shell. Each command downloads weights for one model, so a warmed cache helps when rerunning multiple conditions.

| Shell variable | Hugging Face model | Pinned revision for reruns |
| --- | --- | --- |
| `QWEN05` | [Qwen/Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987) | `060db6499f32faf8b98477b0a26969ef7d8b9987` |
| `SMOL360` | [HuggingFaceTB/SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M/tree/f8027fd0eaeea54caa13c31d31b9fdc459c38b49) | `f8027fd0eaeea54caa13c31d31b9fdc459c38b49` |
| `QWEN17` | [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e) | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| `QWEN4` | [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c) | `1cfa9a7208912126459214e8b04321603b3df60c` |
| `GEMMA4` | [google/gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it/tree/4adf15748de9e1a0097b6274cee9c15836c41c37) | `4adf15748de9e1a0097b6274cee9c15836c41c37` |

```sh
fetch_model() {
  hf download "$1" --revision "$2" \
    --include '*.safetensors' --include '*.json' --include '*.txt' \
    --include '*.jinja' --include '*.model'
}
QWEN05="$(fetch_model Qwen/Qwen2.5-0.5B 060db6499f32faf8b98477b0a26969ef7d8b9987)"
SMOL360="$(fetch_model HuggingFaceTB/SmolLM2-360M f8027fd0eaeea54caa13c31d31b9fdc459c38b49)"
QWEN17="$(fetch_model Qwen/Qwen3-1.7B 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e)"
QWEN4="$(fetch_model Qwen/Qwen3-4B 1cfa9a7208912126459214e8b04321603b3df60c)"
GEMMA4="$(fetch_model google/gemma-4-E2B-it 4adf15748de9e1a0097b6274cee9c15836c41c37)"
RUN_DIR="$(mktemp -d)"
```

Use `--device mps --dtype bfloat16` for Apple Silicon, or `--device cpu --dtype float32` for CPU. The individual model runners also accept `--device cuda` on a PyTorch installation with CUDA support. The combined pure-semantic runner selects MPS/bfloat16 when available and otherwise CPU/float32. The Gemma loader uses the checkpoint's text backbone. Keep the reruns in the scratch output directory and compare conditions and denominators before comparing rounded scores.

The controlled-study JSON does not identify the exact original checkpoint revisions or the full software environment. The day manifest records versions and metadata hashes, without weight-shard checksums. The table pins available model revisions for new runs. The matched depth and repair archives record MPS and bfloat16. The cross-role and head-weight archives record uncached execution without device or precision fields. Device, precision, tokenizer revisions, and kernel differences can affect clue generation, eligibility, and logits. The saved JSON is the source for the numbers quoted in this repository.

## The Last Word

The December day run stopped in a secondary arm. [Coverage and provenance](results/day_run/README.md#what-survived) describe how the missing end-of-run checks limit interpretation. The archive includes all original pair records. No setup on Apple Silicon is needed to reproduce the analysis.

~~~sh
python scripts/last_word/day_results.py --check
~~~

Expect 33, 38 and 25 direct hits in the printed order (unedited, doubled, zeroed). The primary comparison ranks first of twenty on the two-name contrast. Omit `--check` to rebuild only the day summary and case CSV. The original record files remain untouched. Then regenerate Markdown, graphics and paper evidence in that order.


The [command index](scripts/README.md) distinguishes the exploratory pilots, the archived overnight run and the interrupted day study. Model reruns here require the local `QWEN4` and `GEMMA4` checkpoint directories. Only the historical commands below need a preflight file from the earlier runner.

### CPU audit and prompt preview

~~~sh
python scripts/last_word/audit.py --check
PYTHONPATH=src python -m chameleon_active_design.last_word_design
preview_dir="$(mktemp -d)"
python scripts/last_word/preview_design.py > "$preview_dir/design-preview.json"
~~~

The first command reconstructs reported results from the compact snapshot and compares scores with the original selection records. The next two Python commands verify the new stimuli and render the day-run prompts. No command in this block collects new observations. [Provenance and optional comparison to retained originals](results/last_word/README.md#rebuild-from-retained-local-records)

### Recreate the historical experimental conditions

Use a new scratch directory. These commands are for the 12-deal exploratory study in the supplement.

~~~sh
study_dir="$(mktemp -d)"
python scripts/last_word/run_gate0_preflight.py --qwen-dir "$QWEN4" --gemma-dir "$GEMMA4" \
  --out "$study_dir/preflight.json"
python scripts/last_word/run_overnight_last_word.py --qwen-dir "$QWEN4" --gemma-dir "$GEMMA4" \
  --preflight "$study_dir/preflight.json" --run-dir "$study_dir/overnight" \
  --n-expansion-deals 6 --include-exploratory-passes
~~~

The six pilot deals plus six expansion deals give 48 linked rounds. Exploratory mode allows a social pilot despite failed audience checks and enables the secondary private-transfer and joint-selector passes. The historical runner can continue after a failed worker. Inspect each output before extraction. The second calibration can consult earlier direct-mode supportive revotes under `runs/gate0/`. A fresh checkout lacks these local records. Neither reported audience passed the isolated criterion, so those revotes cannot change the reported eligibility failures. A fresh run may have different qualification outcomes. Never present a partial reproduction as the original run.

### Collect a new day study

Read the [frozen design and implementation notes](docs/last-word/README.md#the-day-run) first. The following entry point uses cached local weights on Apple Silicon and creates a new directory. Fresh outputs are separate from the archived December data. Give each run a distinct ID. Do not run two model workers on the same device.

~~~sh
python scripts/last_word/run_v3_day_experiment.py --qwen-dir "$QWEN4" --gemma-dir "$GEMMA4" \
  --run-id "$(date -u +%Y%m%dT%H%M%SZ)" --budget-hours 22 --reserve-minutes 20
~~~

A budget is an upper target for scheduling, not a runtime forecast. Check `manifest.json`, individual records, `stage_status.json` and `REPORT.md` under the new directory in `runs/last_word_v3/`. Only resume a matching manifest with unchanged worker sources. Report the actual cue order, answer parser, scoring branches and qualification stage used. The prospective document records the stronger controls to check against the implemented study.

## Build the research report

The [report](paper/report.pdf) and [technical supplement](paper/annex.pdf) use their respective LaTeX sources ([report](paper/report.tex), [supplement](paper/annex.tex)) and share [numerical evidence](paper/evidence.tex) generated from the archived JSON. Rebuilding them uses frozen data and figures, not fresh model runs. Check or regenerate the evidence with Python alone.

~~~sh
python scripts/build_report.py --check-data
python scripts/build_report.py --data-only
~~~

Install Tectonic and the system Cairo library to rebuild both PDFs. The historical reference build used Tectonic 0.15.0 and CairoSVG 2.9.0. Run the following in a Python environment for document builds. Tectonic may need network access to fetch its TeX resources on a first build.

~~~sh
python -m pip install cairoSVG==2.9.0
python scripts/build_report.py
~~~

The build converts the archived figures and compiles both documents in a staging directory before replacing the evidence and PDFs in `paper/`. On macOS, if Cairo was installed with Homebrew and the loader cannot find it, run with `DYLD_FALLBACK_LIBRARY_PATH="$(brew --prefix)/lib"` set. The build requires no model checkpoints.
