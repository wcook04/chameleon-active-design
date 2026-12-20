# Results

Start with [the day-run evidence](day_run/README.md) for the main paper. It includes a worked example, all 48 decisions and links to every original record. The [controlled studies](SUMMARY.md) supplied the head groups. The [overnight experiments](last_word/README.md) motivated a separate printed-name test. These three datasets have different scoring rules.

**Crossed Food study.** [Results and intervention tables](data/rescue_results.md) · [Every switch, including failures](data/rescue_pairs.csv) · [Baseline scores](data/rescue_layouts.json) · [Primary fit inputs and all readouts](data/rescue_readers.json) · [Discovery and validation scores](data/rescue_heads.json) · [CPU replay](../scripts/last_word/food_replay.py). The large JSON files store arrays in the order of their `forms` or `depths` fields. The [reproduction guide](../REPRODUCE.md#what-the-later-replays-reconstruct) describes what is included.

**Speaker pilots.** [Prompts, sampled paths and gate checks](data/speaker_draws.json) · [What reached the table](../docs/last-word/copy-context.md#what-the-players-tried-to-say) · [Replay](../scripts/last_word/speaker_replay.py).

**Payouts beside each answer.** [Food rerun](data/rescue_table.json) contains prompts, terminated scores, original report hashes and selected output projections at eleven depths. The [reference analyses](data/rescue_reference.json) preserve both original analysis hashes for comparison across platforms. The two Food archives together support the [offline comparison](../scripts/README.md#item-level-payouts-and-the-fish-check). [Row order and incentives](../docs/last-word/stakes-pilot.md#why-did-fish-win)

**Original final-guess calibration.** The [Food incentive archive](data/rescue_stakes.json) contains the input manifest and complete answer scores. [Findings and limitations](../docs/last-word/stakes-pilot.md#what-qwen-actually-chose) · [CPU replay](../scripts/README.md#final-guess-and-model-retirement). This test supplied explicit odds. No table played a round.

**Separate follow-up.** [Cell pilot scores and prompts](data/cell_pilot.json) bundle the original manifest and terminated public and private token log probabilities. [What happened when the foods moved](../docs/last-word/copying.md#what-happened-when-the-foods-moved) reports the original prediction test. [Informed play](../docs/last-word/informed-play.md) reuses those scores to compare earlier words. These are authored histories without votes or payoffs. The main paper tables do not include them.

**Attention-head interactions.** [Aligned logits from the seat crossover](data/head_interactions.json) · [Group effects and limits](../docs/last-word/head-interactions.md) · [Reconstruct from external records](../scripts/last_word/head_interactions.py). This follow-up is separate from the paper.

**Qwen3-4B vocabulary control.** [Static weight report](data/threat_readout.json) · [Mathematics and scope](../docs/last-word/threat-direction.md) · [Recompute from the checkpoint](../scripts/last_word/threat_direction.py). This report measures geometry of the weights. It contains no model responses.

| Paper result | Evidence | How to regenerate |
| --- | --- | --- |
| Main tables and supplement A–C | [Manifest](day_run/manifest.json) · [Record index](day_run/README.md#all-twelve-rolls) · [Choices](day_run/choices.csv) · [Summary](day_run/summary.json) | Run the [day audit](../scripts/last_word/day_results.py) before the [evidence generator](../scripts/build_report.py). |
| Figure 1 · All initially second-place targets | [Paired and full-board margins](figures/fig14_runner_up.svg) · [Changed answers](day_run/choices.csv) | The [figure builder](../scripts/regenerate_figures.py) reads the summary’s runner-up cases. |
| Figure 2 · Twelve effects and all control groups | [Effect sizes](figures/fig15_gain.svg) · [Individual edits](day_run/README.md#every-comparison-group) | The same builder reads paired means and the saved control distribution. |

For new experiments, see [exact reruns](#exact-reruns). Fresh runner output defaults to the repository’s `runs/` directory; an explicit `--out-dir` selects another directory. The archives do not record exact checkpoint revisions or the precision and device for each run, so compare model reruns by outcome and margin.

## Audit the published tables and figures

The [research report](../paper/report.pdf) covers full-board decisions. The [supplement](../paper/annex.pdf) also documents the earlier experiments indexed below. The report's [generated evidence](../paper/evidence.tex) uses the same archived JSON as these tables.

```sh
python scripts/last_word/day_results.py --check
python scripts/last_word/audit.py --check
python scripts/generate_summary_tables.py --check
python scripts/regenerate_figures.py --check
```

The [table generator](../scripts/generate_summary_tables.py) reads the archived JSON to build [SUMMARY.md](SUMMARY.md) and the results section of the [project README](../README.md). The [figure generator](../scripts/regenerate_figures.py) reads the JSON listed for each figure below and calls the [SVG renderers](../src/chameleon_active_design/figures.py). Omit `--check` to update the corresponding Markdown or SVG files from the archive.

## What to read

### The Last Word

The following files come from the earlier overnight experiments.

| Archived measurement | Figure | What to inspect |
| --- | --- | --- |
| [Paired screen and transfer geometry](last_word/screen.json) | [Same clues under two labellings](figures/fig12_relabelling.svg) | Compare the within-pair margin with the winning item on each full board. |
| [Loss breakdown](last_word/README.md#why-the-loss-got-worse) | [Pairwise choices under both cues](figures/fig13_pair_response.svg) | A helpful change in the contrast can coexist with a larger error on the intended item. |
| [Response bank](last_word/bank.json) | [Winning cells and identification](figures/fig10_board_choices.svg) | Compare raw letters, candidate codes and spoken-word categories under a common query schedule. |
| [Audience checks and game replays](last_word/games.json) | [Effect of copying](figures/fig11_echo_replay.svg) | Follow a deal through all four seats and the fourth-seat replays. Both audiences failed calibration. |
| [Source hashes](last_word/sources.json) · [CPU audit summary](last_word/summary.json) | [Reading guide](last_word/README.md) | Separate original estimates, exploratory follow-ups and later reanalysis. |

[Method and scope](../docs/last-word/README.md) · [Historical runner and rerun instructions](../REPRODUCE.md#the-last-word)

### Synthetic policy recovery

| Archived measurements | Figure | What to inspect |
| --- | --- | --- |
| [Active experiment design](data/synthetic_oed_benchmark.json) | [Figure 1](figures/fig1_active_oed_recovery.svg) | Compare the held-out log-loss curves in `in_set_efficiency` and count unresolved policy pairs at each stage of `identifiability_ladder`. |
| [Late Code Card benchmark](data/late_code_oed_benchmark.json) | | Inspect the exact policy scores, then compare how many rounds each selector needs in `selector_benchmark`. |

The [synthetic runner](../scripts/run_synthetic_oed.py) uses 30 seeds with a budget of 25 rounds. The [Late Code Card runner](../scripts/run_late_code_card.py), called without a model, uses 30 seeds with a budget of 16 and fidelity 0.88.



## Model reruns

### Paired-card naming and public play

| Archived measurements | Figures | What to inspect |
| --- | --- | --- |
| [Qwen2.5-0.5B](data/model_suite_qwen05_paired_card.json) | [Figure 2](figures/fig2_naming_vs_play_qwen05_paired_card.svg) · [Figure 3](figures/fig3_belief_probe_qwen05_paired_card.svg) | Compare the private naming and public clue outcomes in `causal_interventions`. The `belief_state_probes` compare the held-out probe with the direct logit lens. |
| [Qwen2.5-0.5B → SmolLM2-360M](data/platos_key_qwen05_to_smol360_paired_card_procrustes.json) | [Figure 4](figures/fig4_platos_key_qwen05_to_smol360_paired_card_procrustes.svg) | Read the four control arms in `counterfactual_overwrite.summary`. The archived Procrustes run aligns source layer 9 with target layer 12. |

The [model suite](../scripts/run_model_suite.py) produces the first row. The [Plato's Key runner](../scripts/run_platos_key.py) produces the second.



### Pure-semantic suites, transfer and cross-play

Run the [flagship script](../scripts/run_flagship_pure_semantic.py) once to produce all four rows. It selects bfloat16 on Apple MPS and float32 on CPU.

| Archived measurements | Figures | What to inspect |
| --- | --- | --- |
| [Qwen3-1.7B](data/model_suite_qwen3_1.7b_pure_semantic.json) | [Figure 2](figures/fig2_naming_vs_play_qwen3_1.7b_pure_semantic.svg) · [Figure 3](figures/fig3_belief_probe_qwen3_1.7b_pure_semantic.svg) | Layer sweep, key/value interventions and held-out family probes with chat prompts. |
| [Gemma 4 E2B-it](data/model_suite_gemma4_e2b_pure_semantic.json) | [Figure 2](figures/fig2_naming_vs_play_gemma4_e2b_pure_semantic.svg) · [Figure 3](figures/fig3_belief_probe_gemma4_e2b_pure_semantic.svg) | Check the layer sweep alongside `active_kv_layer_count` for the shared key/value boundary. |
| [Qwen3-1.7B → Gemma 4 E2B-it](data/platos_key_qwen3_1.7b_to_gemma4_e2b_pure_semantic_procrustes.json) | [Figure 4](figures/fig4_platos_key_qwen3_1.7b_to_gemma4_e2b_pure_semantic_procrustes.svg) | Compare the four overwrite arms for the map from layer 11 to layer 10. |
| [Qwen3-1.7B × Gemma 4 E2B-it](data/crossplay_qwen3_1.7b_vs_gemma4_e2b.json) | | Inspect each listener and speaker combination in `matrix` and check `sample_clues` for board-word leaks. |



### Two clues and a Late Code Card

| Archived measurements | Figure |
| --- | --- |
| Qwen3-1.7B · [Pure semantic](data/late_code_qwen3_1.7b_pure_semantic.json) · [Paired card](data/late_code_qwen3_1.7b_paired_card.json) · [Matched uncached repair](data/late_code_uncached_repair_qwen3_1.7b_pure_semantic.json) | |
| Qwen3-4B · [Pure semantic](data/late_code_qwen3_4b_pure_semantic.json) · [Paired card](data/late_code_qwen3_4b_paired_card.json) · [Matched uncached audit (per-case logits)](data/late_code_uncached_qwen3_4b_paired_card.json) | [Figure 5, Qwen3-4B paired card](figures/fig5_late_code_depth_qwen3_4b_paired_card.svg) · [Figure 7, Matched uncached & three partitions](figures/fig7_uncached_depth_and_partitions.svg) |
| Gemma 4 E2B-it · [Paired card](data/late_code_gemma4_e2b_paired_card.json) · [Matched uncached audit (per-case logits)](data/late_code_uncached_gemma4_e2b_paired_card.json) | [Figure 5, Gemma 4 E2B-it paired card](figures/fig5_late_code_depth_gemma4_e2b_paired_card.svg) · [Figure 7, Matched uncached & three partitions](figures/fig7_uncached_depth_and_partitions.svg) |

Compare private guess, inferred-secret card and stated-secret card in `clean_competence`. Figure 5 uses `causal_suite.early_layer_sweep` and `causal_suite.controls` from each corresponding paired-card report. Figure 7 uses the matched-execution (`use_cache=False`) uncached audits (`late_code_uncached_*.json`), which archive raw candidate logits for every clean history, self-patch check, Clue-1 layer sweep case, three-partition depth check, Clue-2 depth check, specificity control, and matched repair case. The [Late Code Card runner](../scripts/run_late_code_card.py) emits Figure 5 when there are enough clean early-clue directions for a causal sweep, and the [matched uncached audit runner](../scripts/run_uncached_late_code_audit.py) reproduces the uncached archives.



### Strategic clues

[Figure 6](figures/fig6_strategic_dual_audience_pareto.svg) combines the `strategies` in the [Qwen3-4B](data/strategic_balance_qwen3_4b.json) and [Gemma 4 E2B-it](data/strategic_balance_gemma4_e2b.json) archives. For each strategy, compare the ally catch rate, the Chameleon's escape accuracy and the informed team's win probability. The `intersection_trap` gives the escape rate after one and two half-space clues.

After the Gemma 4 Late Code Card command in [exact reruns](#rerun-two-clues-and-a-late-code-card), run the [strategic balance script](../scripts/run_strategic_balance.py) for Qwen3-4B. Both runners redraw Figure 6 using every strategic JSON in the output directory. Once both reports are present, the figure includes both models.



### Cross-role mind-swap (official rulebook Dice+CodeCard vs. Two-Clue Chameleon)

| Archived measurements | Figure | What to inspect |
| --- | --- | --- |
| [Qwen3-4B](data/cross_role_mindswap_qwen3_4b.json) | [Figure 8](figures/fig8_cross_role_mindswap.svg) | Compare zero-parameter alignment at `prefix_end` vs. `word_end`, and late lexical transfer at `L34` in `cross_role_mindswap`. |
| [Gemma 4 E2B-it](data/cross_role_mindswap_gemma4_e2b.json) | [Figure 8](figures/fig8_cross_role_mindswap.svg) | Inspect the crossing `X` dissociation across `L19` (unembedding-orthogonal XOR) and `L34` (unembedding-only Guess) in `word_to_answer`. |

The [cross-role mind-swap script](../scripts/run_cross_role_mindswap.py) runs both roles under identical `use_cache=False` execution with zero shared clues, dice rolls, or coordinates.



### Attention-head circuits, held-out `W_O` weight edits, and OOD transfer

| Archived measurements | Figure | What to inspect |
| --- | --- | --- |
| [Qwen3-4B head circuits & `W_O` edits](data/head_circuit_parameters_qwen3_4b.json) | [Figure 9](figures/fig9_head_circuit_wo_parameters.svg) | Inspect `train_attr_vs_heldout_causal_corr`, `verified_candidate_heads`, and held-out `wo_parameter_edits` (XOR-specific KO and `2x` Bridge boost vs. matched random controls). |
| [Gemma 4 E2B-it head circuits & `W_O` edits](data/head_circuit_parameters_gemma4_e2b.json) | [Figure 9](figures/fig9_head_circuit_wo_parameters.svg) | Compare global full-attention bridge heads (`L23H0`, `L24H7`, `L24H3`), pure final naming heads (`L34H2`), and held-out Naming-specific KO (`k=4`, `k=8`). |
| [Qwen3-4B bridge-head OOD transfer](data/bridge_head_ood_transfer_qwen3_4b.json) | | Compare zero-shot `2x` amplification of Qwen's 8 paired-card bridge heads on `pure_semantic_no_key` vs. `informed_scrambled_dice_2hop`. |

The [head-circuit runner](../scripts/run_head_circuit_parameters.py) discovers heads on the training board families and evaluates single-head patching and `o_proj.weight` edits on held-out board families with `use_cache=False`. The [OOD transfer script](../scripts/run_bridge_head_ood_transfer.py) tests Qwen's top eight bridge heads on other prompt formats. Pass the fresh head-circuit JSON to rerun both stages together. Without `--head-circuit-json`, the transfer script loads the archived head-circuit JSON for the given `--short-name`.



### Four-player table and concealment steering negative controls

| Archived measurements | What to inspect |
| --- | --- |
| [Qwen3-4B 4-player steering](data/four_player_steering_qwen3_4b.json) | Compare 4-seat catch probabilities (`25%` chance) and mid/high LOFO steering against `steered_random_mid` leaks and vocabulary collapse. |
| [Gemma 4 E2B-it 4-player steering](data/four_player_steering_gemma4_e2b.json) | Inspect `halfspace_2word` false-accusation rate and `steered_pos_high` escape accuracy vs. unsteered cooperative play. |

The [four-player steering script](../scripts/run_four_player_chameleon_steering.py) evaluates counterbalanced 4-seat voting and leave-one-board-family-out difference-of-means steering against matched-norm random directions.



## Exact reruns

Run these commands from the repository root after following the [installation and checkpoint setup](../REPRODUCE.md). Set `RUN_DIR` to a fresh directory before running them; the explicit `--out-dir` keeps new measurements separate from the frozen archive. The model variables are defined in the setup guide.

```sh
RUN_DIR="$(mktemp -d)"
```

### Rerun Synthetic policy recovery

```sh
python scripts/run_synthetic_oed.py --out-dir "$RUN_DIR"
python scripts/run_late_code_card.py --out-dir "$RUN_DIR"
```

### Rerun Paired-card naming and public play

```sh
python scripts/run_model_suite.py --model-id "$QWEN05" --short-name qwen05 \
  --regime paired_card --out-dir "$RUN_DIR"
python scripts/run_platos_key.py --source-model "$QWEN05" --source-name qwen05 \
  --target-model "$SMOL360" --target-name smol360 --regime paired_card --method procrustes \
  --source-layer-frac 0.38 --target-layer-frac 0.38 --patch-site early --out-dir "$RUN_DIR"
```

### Rerun Pure-semantic suites, transfer and cross-play

```sh
python scripts/run_flagship_pure_semantic.py --qwen-dir "$QWEN17" --gemma-dir "$GEMMA4" \
  --out-dir "$RUN_DIR"
```

### Rerun Two clues and a Late Code Card

```sh
python scripts/run_late_code_card.py --model-dir "$QWEN17" --short-name qwen3_1.7b \
  --regimes pure_semantic paired_card --skip-synthetic --out-dir "$RUN_DIR"
python scripts/run_late_code_card.py --model-dir "$QWEN4" --short-name qwen3_4b \
  --regimes pure_semantic paired_card --skip-synthetic --out-dir "$RUN_DIR"
python scripts/run_late_code_card.py --model-dir "$GEMMA4" --short-name gemma4_e2b \
  --regimes paired_card --also-strategic --skip-synthetic --out-dir "$RUN_DIR"
python scripts/run_uncached_late_code_audit.py --model-dir "$QWEN4" --short-name qwen3_4b \
  --regime paired_card --device mps --dtype bfloat16 --out-dir "$RUN_DIR"
python scripts/run_uncached_late_code_audit.py --model-dir "$GEMMA4" --short-name gemma4_e2b \
  --regime paired_card --device mps --dtype bfloat16 --out-dir "$RUN_DIR"
python scripts/run_uncached_late_code_audit.py --model-dir "$QWEN17" --short-name qwen3_1.7b \
  --regime pure_semantic --repair-only --device mps --dtype bfloat16 --out-dir "$RUN_DIR"
```

### Rerun Strategic clues

```sh
python scripts/run_strategic_balance.py --model-dir "$QWEN4" --short-name qwen3_4b \
  --out-dir "$RUN_DIR"
```

### Rerun Cross-role mind-swap

```sh
python scripts/run_cross_role_mindswap.py --model-dir "$QWEN4" --short-name qwen3_4b \
  --device mps --dtype bfloat16 --out-dir "$RUN_DIR"
python scripts/run_cross_role_mindswap.py --model-dir "$GEMMA4" --short-name gemma4_e2b \
  --device mps --dtype bfloat16 --out-dir "$RUN_DIR"
```

### Rerun Attention-head circuits and OOD transfer

```sh
python scripts/run_head_circuit_parameters.py --model-dir "$QWEN4" --short-name qwen3_4b \
  --device mps --dtype bfloat16 --out-dir "$RUN_DIR"
python scripts/run_head_circuit_parameters.py --model-dir "$GEMMA4" --short-name gemma4_e2b \
  --device mps --dtype bfloat16 --out-dir "$RUN_DIR"
python scripts/run_bridge_head_ood_transfer.py --model-dir "$QWEN4" --short-name qwen3_4b \
  --head-circuit-json "$RUN_DIR/head_circuit_parameters_qwen3_4b.json" \
  --device mps --dtype bfloat16 --out-dir "$RUN_DIR"
```

### Rerun Four-player table and concealment steering

```sh
python scripts/run_four_player_chameleon_steering.py --model-dir "$QWEN4" --short-name qwen3_4b \
  --device mps --dtype bfloat16 --out-dir "$RUN_DIR"
python scripts/run_four_player_chameleon_steering.py --model-dir "$GEMMA4" --short-name gemma4_e2b \
  --device mps --dtype bfloat16 --out-dir "$RUN_DIR"
```
