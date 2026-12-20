# What Pairwise Accuracy Misses in a Language Model Intervention

Will Cook · Research report

[Read the paper](paper/report.pdf) · [Technical supplement](paper/annex.pdf) · [All prompts and answers](results/day_run/choices.csv) · [Reproduce the results](REPRODUCE.md)

A model sees a list of films and three clues. To test whether an intervention helps, we compare the intended film with the film suggested by a different clue. What if the model picks a third film?

<!-- BEGIN GENERATED RESULTS -->

The clues are *cowboy, pixar, rescue*. Qwen3-4B already prefers **Toy Story** to **Finding Nemo**. Its answer is **Titanic**.

We double the contributions of eight attention heads chosen on an earlier task. Qwen now answers **Toy Story**. Both runs get full credit if we only compare the two films we had in mind. [Follow the scores](results/day_run/README.md#follow-one-prediction) · [Original record](results/day_run/records/part_a/clean/pair_01.json) · [Edited record](results/day_run/records/part_a/top_xor_2x/pair_01.json)

On all 48 prompts, **the winner against the designated rival stayed the same**. The edit corrected 5 answers on the full board and preserved all 33 correct answers. Each correction displaced a third item. The plot shows all 7 targets that started in second place, including both misses on China.

![Against a fixed rival no margin crosses zero. Against the best competitor, Beef, Potatoes, Toy Story, Rapunzel and Cats cross from losing to winning.](results/figures/fig14_runner_up.svg)

## What changed on the full board?

| Eight heads | Beat paired rival | Won among 16 | Exact greedy name | Log loss ↓ | Cue sensitivity ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zeroed | 35/48 | 25/48 | 25/48 | 3.799 | 2.850 |
| Unedited | 43/48 | 33/48 | 33/48 | 2.305 | 7.084 |
| Doubled | 43/48 | 38/48 | 38/48 | 1.392 | 10.156 |

Each roll has two intended answers, one per code card. The model sees the whole grid and three clues. It never sees the cards or the selected pair. We change a single clue to favor one answer or the other. **Cue sensitivity** measures how far the log odds move in the intended direction, divided by two. Loss and sensitivity are in nats, weighted equally across five topics. Counts pool the 48 prompts from twelve paired rolls.

The sensitivity gain was **+3.072 nats**. The largest of 19 layer-matched comparison gains was +0.809. The selected set ranked first after omitting any topic. The comparison edits scored only two names, so we cannot rank them on full-board accuracy. [Every roll and control](results/day_run/README.md#all-twelve-rolls) · [Effect sizes](results/figures/fig15_gain.svg)

**What if we exchange the targets?** Keep both predictions and use a fair coin to assign them to the two prompts. With this change, the improvement reverses. Mean log loss rises from 5.847 to 6.470 nats. [Work through the calculation](results/day_run/README.md#what-if-the-predictions-were-assigned-at-random).

**The requested answer matters.** With letters assigned to the same items, hits rose from 34/192 to 58/192, yet log loss rose from 4.458 to 5.014. Four label layouts reuse each history. [See the loss breakdown](results/day_run/README.md#why-the-letter-result-differs).

**Scope.** These are authored prompts on one checkpoint. The original run stopped during a separate knockout after saving all three main settings and 19 controls. Its final weight restoration log is missing. [Run inventory and limits](results/day_run/README.md#what-survived)

## Can accuracy go up for the wrong reason?

In a separate test Qwen sees a table of foods, odds and prizes. Change the payout for a miss and the best bet switches between Cake and Pizza. Fish is never optimal, yet the model chose it on 45 of 144 held-out decisions.

Zeroing **head 0 in block 32** at the last prompt token eliminated every Fish answer. Hits rose from 41 to 63. In 44 of the 45 Fish cases the model picked its former runner-up. It got both bets right in only **1 of 72 pairs**. Ignoring Fish in the original scores already gives 62 hits and 1 complete pair. [All deletions and transfers](results/data/rescue_results.md) · [Decisions by pair](results/data/rescue_pairs.csv) · [Study design](docs/last-word/stakes-pilot.md#can-the-right-answer-be-recovered-before-fish-wins)

**99.55% of the gain in expected payout survives random assignment** of the two bets to the two payout rules. The edited model changes its bet on 11 pairs and switches backwards on 10. Deleting the head earns just 0.00125 more per bet than ignoring Fish. [Check the payouts](docs/last-word/stakes-pilot.md#what-if-we-exchange-the-two-bets) · [Reproduce both comparisons](REPRODUCE.md#check-the-paired-comparisons)

## What if the model has to give a clue?

When the speaker knows the secret, saying part of its name breaks the rules. Doubling the eight heads from the film example increased first attempts containing part of the secret from 3/24 to 13/24. The referee blocked all six attempts to say *Toy* after *Pixar*. Other players heard two passes. [Speaker results](docs/last-word/copy-context.md#what-the-players-tried-to-say) · [Draws and retries](results/data/speaker_draws.json)

<!-- END GENERATED RESULTS -->

## Verify the findings on CPU

From a checkout with Python installed, run the following in a virtual environment. The audit reads saved scores and text. It needs no model downloads.

```sh
python -m pip install .
python scripts/last_word/day_results.py --check
python scripts/last_word/food_replay.py
python scripts/last_word/speaker_replay.py
```

The commands check the prompts, scores, controls and per-prompt tables, then print the results. [Installation, tests and paper build](REPRODUCE.md) · [Command index](scripts/README.md)

## Inside the repository

| Question | Start here |
| --- | --- |
| How do I check a claim? | [Movies example and every saved run](results/day_run/README.md) · [Every target and rival](results/day_run/rivals.csv) · [Evidence inventory](results/README.md) |
| What did Qwen see? | [Task and controls](docs/protocol.md) · [Stimuli](src/chameleon_active_design/last_word_design.py) · [Prompt builders](scripts/last_word/v3_common.py) |
| How were the heads selected? | [Discovery protocol](docs/protocol.md#attention-head-patches-and-held-out-output-weight-edits) · [Measurements](results/data/head_circuit_parameters_qwen3_4b.json) |
| Which other studies and proposals are here? | [Game studies](docs/last-word/README.md) · [Controlled experiments](results/SUMMARY.md) · [Prior work](docs/related-work.md) |
| Where is the implementation? | [Package](src/chameleon_active_design/) · [Commands](scripts/README.md) · [Tests](tests/) · [Paper source](paper/report.tex) · [Figures](src/chameleon_active_design/figures.py) |

## Citation and contributions

Please cite the [report](CITATION.cff) and the relevant upstream methods. To report a discrepancy, include the record, command and expected result in an issue. For a change to an analysis, include a regression test and rerun the [CPU checks](REPRODUCE.md#install-and-verify-the-archive-on-cpu). Keep new runs separate from the frozen evidence. [Report a security issue privately](SECURITY.md).

Will Cook’s [Naming Monday, Looking Up Thursday](https://github.com/wcook04/month-swap-study) motivated the comparison between naming an item and using it. Rikki Tahta designed *The Chameleon*, published by Big Potato Games. This independent study uses transcribed grids and authored clues. AI tools assisted with design, programming, analysis, literature review and writing. The original code is available under the [Apache License](LICENSE). The [credits](NOTICE) identify the game, upstream research and separately distributed model weights.
