# The day run · what the evidence supports

[Paper](../../paper/report.pdf) · [Supplement A–C](../../paper/annex.pdf) · [All 48 decisions](choices.csv) · [Machine-readable summary](summary.json) · [CPU audit](../../scripts/last_word/day_results.py)

The model sees three clues, a public roll and sixteen items. The investigator knows two possible targets from the two code cards. **The model never sees a two-item menu.** Each of twelve rolls supplies four prompts, with each cue first and last.

## Follow one prediction

On roll 01, find `payload.histories.side0_early` in the [original record](records/part_a/clean/pair_01.json) and the [doubled record](records/part_a/top_xor_2x/pair_01.json). The clues are *cowboy, pixar, rescue*. In `direct.raw_log_p_16`, subtract the score for Finding Nemo from the score for Toy Story. Now take Toy Story minus the highest of the other fifteen scores. Finally read `direct.greedy.raw_text`.

| Observation | Unedited | Doubled |
| --- | ---: | ---: |
| Toy Story over Finding Nemo | +1.00 | +3.13 |
| Toy Story over best competitor | −0.38 | +1.62 |
| Rank of Toy Story | 2 | 1 |
| Generated answer | Titanic | Toy Story |

Reverse the clues (`side0_late`). The rank improves from 9 to 4. The answer changes from The Matrix to The Godfather. This is one of two wrong-to-wrong transitions. The [CSV](choices.csv) includes all seven changed answers and 41 unchanged answers.

## What if the predictions were assigned at random?

Fix the roll and the order of the clues. Keep the model's two probability distributions. Score each against its own target and then against the other target. In the Movies example, exchanging targets adds 1.000 nats of loss for the *cowboy* prompt and 2.125 for *clownfish*. Average those numbers to get the cue sensitivity $D$ for this pair.

If a fair coin decides whether to exchange targets, the expected loss is the original loss plus $D/2$. We average the losses of the two assignments. Averaging probabilities before taking logarithms would answer a different question. This is a retrospective calculation on the same scores.

| Eight heads | Both correct | One | Neither | Actual loss | Loss under random assignment |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zeroed | 7 | 11 | 6 | 3.799 | 5.223 |
| Unedited | 12 | 9 | 3 | 2.305 | 5.847 |
| Doubled | 15 | 8 | 1 | 1.392 | 6.470 |

The first three columns count outcomes on the full board for 24 pairs. A pair with one correct answer contributes one hit, so hits equal 24 plus both minus neither. Doubling completed three more pairs and reduced double misses by two. The last two columns weight topics equally. With the original assignment, mean loss falls by 0.913 nats. With random assignment, it rises by 0.623. Compare the [same check on the bets](../../docs/last-word/stakes-pilot.md#what-if-we-exchange-the-two-bets).

Run `python scripts/last_word/day_results.py --paired` to check the archive and print both the two-name and full-board counts, followed by the losses in nats.

## What if we had picked a different rival?

The [complete comparison table](rivals.csv) holds the target fixed and compares it with every other name, using the same recorded log probabilities. Positive margins favour the target. Of 720 comparisons, 23 turn into wins for the target and two turn into losses. The 48 rivals from the other code card account for none of the changes.

For each corrected answer, exactly one of the fifteen rivals changes sides. Toy Story beats fourteen films before the edit and all fifteen afterwards. Only Titanic could have detected the correction. In the reverse order, Toy Story overtakes five films but still finishes fourth. A large number of comparisons changing direction can therefore coexist with a wrong answer. These are related comparisons within prompts, counted after inspecting the results.

Run `python scripts/last_word/day_results.py --check` to regenerate every row in memory and verify the saved CSV.

## What survived

The [manifest](manifest.json) was written at 07:54 UTC on 12 December 2026. The last retained pair was written at 09:57 UTC that day. The [timing projection](part_a_timing_projection.json) estimates cost from a pilot and gives no evidence of completion. Neither a final stage report nor a saved exception explains the stop.

| Block | Saved | Interpretation |
| --- | --- | --- |
| Unedited, doubled and zeroed on the same eight heads | 12/12 pairs each | Primary comparison and directional check. Every arm includes 48 name prompts, 192 tagged readouts, 144 clue generations and separate controls. |
| Other groups doubled | 19/19 groups, 48 histories each | Only two printed names scored per history. Compare cue sensitivity D. No full-board accuracy ranking is possible. |
| Different XOR-specific knockout | First 5/12 pairs | 8/20 hits versus 9/20 on the same unedited subset. Excluded from main tables. |
| Naming-specific and random knockouts | No records | Cannot test a double dissociation or the planned three-setting detector. |
| Voting, transfer and active questions | No records | No new evidence for these claims. [Earlier pilots](../last_word/README.md) remain separate. |

The [plan](../../docs/last-word/next-experiment.md) is a frozen local design. Its setup paragraph predates the runner. The manifest pins six inputs and model metadata, including the model index. It does not pin the worker revision or the weight shards. The worker checks three restoration prompts and stops on a maximum change over 0.001. It writes each main pair before restoration and each comparison record after the check. It saves the numerical log only at the end of Part A. Later records show progression, but there is no independent numerical verification of restoration. All 62 original files are retained byte for byte. The raw digest is a retrospective integrity check.

## How to verify

Run from the repository root after [CPU installation](../../REPRODUCE.md#install-and-verify-the-archive-on-cpu).

~~~sh
python scripts/last_word/day_results.py --check
report_dir="$(mktemp -d)"
python scripts/last_word/check_day_choices.py results/day_run > "$report_dir/choices.json"
~~~

The first command validates the archive and recomputes [summary.json](summary.json) and [choices.csv](choices.csv) in memory. The second emits all pair-by-layout diagnostics. To verify a local copy of the original, append `--compare-run "$RUN_DIR"` to the first command. No model weights are required. For the exact prompt templates and departures from plan see the [methods](../../docs/last-word/README.md#the-day-run).

The CSV uses zero-based roll and side indices. `early` and `late` refer to the position of the changing clue, never the player's seat. Under each gain, `rival_margin` is the target score minus the paired name, `margin` compares with the strongest non-target, `p` normalizes across sixteen names, and `no_grid` is the signed paired margin with neither grid nor roll. All log differences use nats. The greedy column strips surrounding spaces. The original JSON retains text and token IDs.

## All twelve rolls

The numbers under each gain are D, the mean of the signed target-over-rival margins for the four histories. Each links to its raw record. The two Countries boards together receive one fifth of the final weight. All other boards individually receive one fifth. Top hits count the correct name out of four in gain order. The final link goes to the separate partial knockout.

| ID | Targets | Zeroed | Unedited | Doubled | Hits | Partial |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 00 | Beef / Potatoes | [2.719](records/part_a/top_xor_0x/pair_00.json) | [10.422](records/part_a/clean/pair_00.json) | [15.250](records/part_a/top_xor_2x/pair_00.json) | 0 / 1 / 3 | [record](records/part_a/xor_specific_0x/pair_00.json) |
| 01 | Toy Story / Finding Nemo | [0.406](records/part_a/top_xor_0x/pair_01.json) | [1.875](records/part_a/clean/pair_01.json) | [3.750](records/part_a/top_xor_2x/pair_01.json) | 0 / 2 / 3 | [record](records/part_a/xor_specific_0x/pair_01.json) |
| 02 | China / Japan | [3.375](records/part_a/top_xor_0x/pair_02.json) | [4.250](records/part_a/clean/pair_02.json) | [5.625](records/part_a/top_xor_2x/pair_02.json) | 2 / 2 / 2 | [record](records/part_a/xor_specific_0x/pair_02.json) |
| 03 | Snow White / Rapunzel | [0.562](records/part_a/top_xor_0x/pair_03.json) | [2.000](records/part_a/clean/pair_03.json) | [4.063](records/part_a/top_xor_2x/pair_03.json) | 2 / 2 / 3 | [record](records/part_a/xor_specific_0x/pair_03.json) |
| 04 | Chicago / Hamilton | [-0.375](records/part_a/top_xor_0x/pair_04.json) | [-0.375](records/part_a/clean/pair_04.json) | [-0.625](records/part_a/top_xor_2x/pair_04.json) | 2 / 2 / 2 | [record](records/part_a/xor_specific_0x/pair_04.json) |
| 05 | Iceland / Kenya | [6.688](records/part_a/top_xor_0x/pair_05.json) | [11.500](records/part_a/clean/pair_05.json) | [13.844](records/part_a/top_xor_2x/pair_05.json) | 3 / 4 / 4 | — |
| 06 | Cake / Pizza | [2.813](records/part_a/top_xor_0x/pair_06.json) | [5.407](records/part_a/clean/pair_06.json) | [7.251](records/part_a/top_xor_2x/pair_06.json) | 4 / 4 / 4 | — |
| 07 | E.T. / Titanic | [3.826](records/part_a/top_xor_0x/pair_07.json) | [11.679](records/part_a/clean/pair_07.json) | [17.323](records/part_a/top_xor_2x/pair_07.json) | 3 / 4 / 4 | — |
| 08 | Brazil / UK | [9.125](records/part_a/top_xor_0x/pair_08.json) | [17.328](records/part_a/clean/pair_08.json) | [24.000](records/part_a/top_xor_2x/pair_08.json) | 4 / 4 / 4 | — |
| 09 | Little Red Riding Hood / Peter Pan | [4.656](records/part_a/top_xor_0x/pair_09.json) | [12.625](records/part_a/clean/pair_09.json) | [16.813](records/part_a/top_xor_2x/pair_09.json) | 2 / 4 / 4 | — |
| 10 | Mamma Mia / Cats | [-0.094](records/part_a/top_xor_0x/pair_10.json) | [2.594](records/part_a/clean/pair_10.json) | [5.766](records/part_a/top_xor_2x/pair_10.json) | 0 / 0 / 1 | — |
| 11 | Greece / Thailand | [8.781](records/part_a/top_xor_0x/pair_11.json) | [16.156](records/part_a/clean/pair_11.json) | [20.469](records/part_a/top_xor_2x/pair_11.json) | 3 / 4 / 4 | — |

The primary effect is +3.072 nats. The original model already beats the assigned rival in 43/48 cases. Five of seven second-place names become correct. Both remaining second-place names are China, behind Japan. The other eight initial errors all start below second. This rank analysis was added after inspecting the results. [All seven runner-up cases](../figures/fig14_runner_up.svg)

## Every comparison group

Each link gives the eight heads and all 48 margins for one saved seed. Groups have the same number of heads in each layer. The output column norms are similar and can differ. The rank is descriptive. The groups overlap one another and were selected by a procedure different from that used for the target heads.

| Seed | D | Change from unedited | Paired wins / 48 |
| --- | ---: | ---: | ---: |
| [53001](records/part_a/boost_controls_19/ctrl_00_seed53001.json) | 6.167 | -0.918 | 39 |
| [53002](records/part_a/boost_controls_19/ctrl_01_seed53002.json) | 6.481 | -0.603 | 40 |
| [53003](records/part_a/boost_controls_19/ctrl_02_seed53003.json) | 6.182 | -0.902 | 40 |
| [53004](records/part_a/boost_controls_19/ctrl_03_seed53004.json) | 5.923 | -1.161 | 41 |
| [53005](records/part_a/boost_controls_19/ctrl_04_seed53005.json) | 7.249 | +0.165 | 41 |
| [53006](records/part_a/boost_controls_19/ctrl_05_seed53006.json) | 6.044 | -1.040 | 40 |
| [53007](records/part_a/boost_controls_19/ctrl_06_seed53007.json) | 7.024 | -0.061 | 41 |
| [53008](records/part_a/boost_controls_19/ctrl_07_seed53008.json) | 6.989 | -0.095 | 43 |
| [53009](records/part_a/boost_controls_19/ctrl_08_seed53009.json) | 7.199 | +0.115 | 43 |
| [53010](records/part_a/boost_controls_19/ctrl_09_seed53010.json) | 6.578 | -0.507 | 41 |
| [53011](records/part_a/boost_controls_19/ctrl_10_seed53011.json) | 6.961 | -0.124 | 42 |
| [53012](records/part_a/boost_controls_19/ctrl_11_seed53012.json) | 6.734 | -0.350 | 42 |
| [53013](records/part_a/boost_controls_19/ctrl_12_seed53013.json) | 6.783 | -0.302 | 41 |
| [53014](records/part_a/boost_controls_19/ctrl_13_seed53014.json) | 7.095 | +0.011 | 41 |
| [53015](records/part_a/boost_controls_19/ctrl_14_seed53015.json) | 7.095 | +0.011 | 43 |
| [53016](records/part_a/boost_controls_19/ctrl_15_seed53016.json) | 6.308 | -0.776 | 40 |
| [53017](records/part_a/boost_controls_19/ctrl_16_seed53017.json) | 6.966 | -0.118 | 42 |
| [53018](records/part_a/boost_controls_19/ctrl_17_seed53018.json) | 7.335 | +0.250 | 41 |
| [53019](records/part_a/boost_controls_19/ctrl_18_seed53019.json) | 7.893 | +0.809 | 42 |

## Why the letter result differs

The intervention improves name accuracy and reduces name loss. With four label assignments per history it improves the count of correct letters but increases loss. The table gives each group’s contribution to the **overall** family-weighted change in loss. Negative values favor doubling. Tags break tied scores by grid order. The supplement also reports split credit.

| Outcome | Names, count | Change in loss | Letters, count | Change in loss |
| --- | ---: | ---: | ---: | ---: |
| Wrong both times | 10 | −0.677 | 134 | +0.834 |
| Corrected | 5 | −0.197 | 24 | −0.240 |
| Lost | 0 | 0 | 0 | 0 |
| Correct both times | 33 | −0.039 | 34 | −0.038 |
| Total | 48 | −0.913 | 192 | +0.556 |

There are 15 tied letter maxima in each of the unedited and doubled conditions. With split credit and equal topic weights the hit rates are 18.3% and 29.3%. Changing the requested form also changes prompt wording, visible labels and tokenization. A causal attribution to one of those differences requires another comparison.

There is also a way to see this reversal without grouping prompts by their winners. Let $m$ be the total probability on the two designated items. Let $b$ be half the difference between the two signed target margins, whose average is $D$. With $g(x)=\log(1+e^{-x})$, the average loss on a pair is

$$
\overline{-\log m} + g(D) + \left(\frac{g(D+b)+g(D-b)}{2}-g(D)\right).
$$

The parentheses measure the extra loss from unequal margins. They are nonnegative because $g$ is convex. For names the three terms change by −0.659, −0.016 and −0.238 nats. For letters they change by +0.189, −0.119 and +0.486. The middle term improves in both cases. The other two account for the reversal. [Supplement B](../../paper/annex.pdf) gives the levels before rounding the changes.

## Where each calculation lives

- `summary.json → arms → top_xor_2x` gives per-topic scores, changed cases, rank counts, spelling checks, clue outcomes and the held-out temperature fits. `groups.all` combines raw counts and family means.
- `measures.direct` gives the three components of loss. `map0` through `map3` repeat this per label layout. `clean_prior` is an additional offline rescoring with unedited no-clue preferences. It does not represent a generated answer.
- `matched` and `exclude` give all control values and the rank after omitting each topic. [All effect sizes](../figures/fig15_gain.svg)
- [Stimuli](../../src/chameleon_active_design/last_word_design.py) · [Worker](../../scripts/last_word/run_v3_part_a.py) · [Verification tests](../../tests/test_day_results.py) · [Evidence inventory](../README.md)
