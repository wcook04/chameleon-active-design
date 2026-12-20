# The Last Word

**Start with the [mathematical framework](concealment.md).** The central question is how a player should use information without giving too much away. In the [four-player game](table-first.md), every speaker hears all earlier public words. Discussion follows the last word. A captured Chameleon still gets a final guess.

[Play or replay a round](live-table.md) · [Detailed derivations](game-math.md) · [Study commands](../../scripts/README.md) · [Paper](../../paper/report.pdf) · [Supplement](../../paper/annex.pdf)

## Crossed Food layouts

[Study plan](stakes-pilot.md#can-the-right-answer-be-recovered-before-fish-wins) · [Commands and checkpoints](../../scripts/README.md#crossed-food-layouts). The [completed comparison](../../results/data/rescue_results.md) crosses all 36 orders of Pizza, Fish and Cake on the grid and ledger. A held-out test scores both sides of a change in the optimal answer. Deleting head 0 in block 32 removed all 45 Fish answers on the 144 held-out bets. Qwen then chose the old runner-up on 44 of those 45 prompts and completed just one of 72 pairs. [What changed](../../results/data/rescue_results.md#what-if-we-just-ignore-fish-when-scoring)

## Earlier payout experiment

[Why did Fish win?](stakes-pilot.md#why-did-fish-win) On the Food final guess, Qwen3-4B picked Fish in 28/32 printed cases. Moving only the Pizza and Cake payout rows reduced this to 0/32. After the swap it followed the ticket favourite 29/32 times. [Larger bonuses attracted probability](stakes-pilot.md#did-the-incentives-change-the-decision), but no five-decision sequence in the conflict test followed all the optimal switches. These are repeated prompts on one card, with no weight edits.

[Scores, prompts and projections](../../results/data/rescue_table.json) · [Where the scores diverged](stakes-pilot.md#where-the-row-order-difference-appears-in-the-weights) · [Replay commands](../../scripts/README.md#item-level-payouts-and-the-fish-check)

In the [earlier labelled comparison](stakes-pilot.md#what-qwen-actually-chose), changing which item was called *priority* changed the highest-scoring answer in all eight comparisons where the bonus was zero. [Original archive](../../results/data/rescue_stakes.json) · [Decision threshold](stakes-pilot.md#which-prediction-is-diagnostic)

## Evidence by question

| Question | Start here | What was observed |
|---|---|---|
| Did a model edit change the chosen item? | [Day run](#the-day-run) · [Recorded choices](../../results/day_run/choices.csv) | Full-board decisions and more limited pairwise comparisons |
| Does the answer track the item or its position? | [Food layouts](copying.md) · [Informed play](informed-play.md) | Scores on authored histories, including Pizza and Cake |
| What changes when continued service depends on play? | [Retirement comparison](stakes-pilot.md#model-retirement) · [Scenario calibration](threat-context.md) | Pre-answer activations. The [weight audit](threat-direction.md) is a separate vocabulary test |
| Could an apparent voting improvement be a display effect? | [Seat and label controls](seat-crossover.md) · [Sealed votes](sealed-votes.md) | Ballot diagnostics and development rounds |
| Do attention heads interact? | [Joint and individual edits](head-interactions.md) · [Earlier role comparison](role-gap.md) | Changes at specific prompts and readouts |
| Does one private guess explain a public word? | [Order and guessing](order-analysis.md) · [Copying controls](copy-context.md) | Distinct measurements of private answers and public words |

## Designs and variants

These are separate research questions. Each requires an explicit protocol and its own evidence.

- **Changing play.** [Head strength in one speaker](head-gain-pilot.md), [feedback and false reports](feedback-pilot.md), [ordinary play with unrestricted vocabulary](open-table.md) and [second-turn reference model](second-word.md).
- **Earlier variants.** [Intervening after a word](after-the-word.md), [hearing a bluff repeated](returning-bluff.md), [a designated question turn](one-point-away.md) and [paper replication](one-point-protocol.md#separate-replication-of-the-original-paper).
- **Sources and tools.** [Research annex](research-annex.md), [review sources](review-sources.md), [GitHub implementations](github-annex.md) and [earlier overnight data](../../results/last_word/README.md).

## Original fixed-prompt paper

<a id="handoff-for-the-next-analysis"></a>

## What the run established

The [day-run audit](../../results/day_run/README.md) now covers the three complete interventions and the 19 matched comparisons. The runner stopped in a secondary arm. The [scoring script](../../scripts/last_word/day_results.py) reads saved outputs on CPU. See [all decisions](../../results/day_run/choices.csv) before interpreting aggregate numbers.

For a replication, prioritize the missing comparison. Score the full sixteen names for **every** matched edit, alongside the two-target contrast. Save each restoration check before entering the next arm. Use fresh topic grids with assigned targets and retain both hard and obvious examples. The existing run cannot rank these controls on full-board accuracy. Voting, cross-model transfer and active identification require their own complete records.

## Which experiment answers which question?

| Question | What stays fixed | What changes | What the answer measures |
| --- | --- | --- | --- |
| Does a changed clue reach an answer? | Board, roll, two of the three clues, scoring prompt | One cue, then head weights in a separate comparison | Log odds between two specified words or items |
| Does the same answer survive a new label? | Every clue, item and cell | Whole-board letter assignment | Decoded item agreement and distance between distributions |
| Can an outside observer identify the model setting? | Three known settings and the query budget | Question choice and observed response | Held-out log loss compared with fixed, random and uniform forecasts |
| Does hearing others help? | Deal, first three speakers and audience for a fourth-seat replay | Information available before the last clue | Change in first-ballot suspicion |
| Does the table reward a repeated word? | Secret, two filler clues and a pair of candidate words | Whether two seats say the same word | **Proposed** matched repetition effect |
| Can a cue representation cross models? | Receiver, intervention site and contrast | Native, mapped or shuffled change | A specific causal transfer effect if the controls succeed |

## What the boards mean

The [game module](../../src/chameleon_active_design/full_chameleon_game.py) contains six transcribed grids and six supplementary grids. The Last Word uses Food, Movies, Fairy Tales, Musicals and both Countries grids. Hold the two Countries cards together during evaluation. The [earlier proxies](../protocol.md) use much smaller boards. Their XOR card makes guessing and applying a new rule separately testable.

In a four-person [printed round](https://www.sutherlandshire.nsw.gov.au/__data/assets/pdf_file/0037/77887/Chameleon-rulebook.pdf) the dealer starts, clues travel clockwise, and players may repeat a clue. An informed player resolves the dice via the code card. The Chameleon sees the board without that private lookup. The dealer breaks voting ties. A caught Chameleon has one chance to name the secret.

In the two-ballot variant, after all four clues each player writes a sealed reason and accusation. Everyone sees the submissions together, including their own. We replay the same first ballot with either reasons or names alone before a binding revote. This replaces open discussion. The diagnostic clue pairs use the same dice on two different code cards. The analyst controls the intended contrast. The actor receives neither the deck colour nor a two-item menu. The separate 80-history identification task has candidate annotations and no dealt secret.

## Reading the earlier overnight run

1. Inspect the [six paired histories](../../src/chameleon_active_design/section2_mechanistic.py). Both knockout groups lowered the private contrast. The expected public effect of the XOR-specific knockout was weak against matched controls. The result does not establish separate mechanisms for guessing and speaking.
2. [Compare the layouts](../../results/figures/fig12_relabelling.svg). A score restricted to two plausible items can move sharply while the most probable item lies elsewhere. This is why the day run asks for the printed name.
3. [Inspect the choice counts](../../results/figures/fig10_board_choices.svg). The letter-only replay was added after seeing a concentration of answers at one cell. The single map cannot separate label, location and item preferences.
4. [Read all twelve fourth-seat replays](../../results/figures/fig11_echo_replay.svg). The last player could blend in by copying a better word. Both audiences missed their competence checks. The pilot motivates the next test without establishing a game strategy.
5. For transfer, see [the derivation in supplement section 13](../../paper/annex.pdf). A 64-row centered fit can constrain at most 63 directions. Two equally good fits can point in markedly different directions on the test examples. No model was run with the reflected map in the reported analysis.

## The day run

**Primary question.** When the first or last clue changes, does doubling the same eight Qwen heads improve the model's choice of the *printed item*? Keep the spoken words, letter answers and direct choices separate. Freeze the 12 paired rolls before inspecting scores. Compare gain 2 with 1, then use gain 0 on that same set to test direction. An increase in the two-item score counts as improved choice only with better whole-board decisions and lower target log loss. Report all five families, including omissions, and the rank against the 19 matched edit groups.

The [original plan](next-experiment.md) is a frozen input to the day-run manifest. Its statement that a runner is still needed predates the separate implementation. Keep that file byte-identical for resumption. It describes the desired experiment. The [day runner](../../scripts/last_word/run_v3_day_experiment.py) was prepared separately. The following checks and clarifications take priority over the planning draft’s setup paragraph. The paper analyzes the saved main comparison. [Coverage and limits](../../results/day_run/README.md#what-survived) list what finished.

~~~sh
PYTHONPATH=src python -m chameleon_active_design.last_word_design
preview_dir="$(mktemp -d)"
python scripts/last_word/preview_design.py > "$preview_dir/design-preview.json"
~~~

The module’s `--json` option exports the **structural stimuli**, including early and late clue tuples. The [preview](../../scripts/last_word/preview_design.py) renders them with the runner's actual prompt builders and includes all 19 matched head groups. Both outputs contain referee information. Neither replaces a checkpoint manifest. Do not pass the whole record to an actor.

### What each stage requires

| Part | Essential record | Boundary on the conclusion |
| --- | --- | --- |
| [A · direct choices](../../scripts/last_word/run_v3_part_a.py) | All 48 histories, paired raw item scores, native stop token, unrestricted text, all four layouts, three restoration sentinels and 19 matched edits | The runner scores two strings in the no-grid control. This suffices for the two-item contrast. Full-board no-grid accuracy is unavailable. Check the text cap and parse rules before using raw hits. |
| [D · active selection](../../scripts/last_word/run_v3_part_d.py) | Actions, smoothing, fold assignments, independent train/test labels, per-family log loss and uncertain predictions on unknown edits | The runner includes a clue-legality channel, giving six actions. The plan’s four-action comparison and family reweighting are distinct sensitivity analyses. A constrained tag argmax cannot establish identification from free speech. |
| [B · audience and game](../../scripts/last_word/run_v3_part_b.py) | Isolated, reveal and self-play gates for each model and mode, all four copy cells, both source positions, first and binding ballots, reasons, seeds and completion flags | A digit-only audience can judge controlled copying only if it passed independently. Keep actual social play reason-first. A supportive 3–1 script does not identify self-anchoring. The preview includes matched 2–1–1 alternatives. A live/committed comparison with different seeds stays exploratory. |
| [C · transfer](../../scripts/last_word/run_v3_part_c.py) | Native gate, retained rank, injection norms, training set, each shuffle and both cue positions | The non-Countries fit only holds out Countries at the family level. The full five-fold comparison and reflected-map intervention in the plan require separate confirmation. |

Only the main comparison and controls in A have complete coverage. D lacks two complete library settings and the random knockout. No new B or C measurements are available. Never pool pilots or incomplete arms into a qualified score. [Command routes and storage](../../REPRODUCE.md#the-last-word) · [Literature](../related-work.md)

### Separate sensitivity from successful decisions

The [earlier loss decomposition](../../results/last_word/README.md#why-the-loss-got-worse) motivated an additional analysis for the day run. This is a post-hoc diagnostic on top of A. Keep the planned direct contrast and 19 matched controls as originally specified.

The [offline comparison](../../scripts/last_word/check_day_choices.py) can read them without loading weights. Point it at the directory containing the runner's `manifest.json` and `records/`. Use a fresh output location outside the measured run directory.

~~~sh
RUN_DIR=results/day_run
analysis_dir="$(mktemp -d)"
python scripts/last_word/check_day_choices.py "$RUN_DIR" > "$analysis_dir/choice-audit.json"
~~~

- Inspect `summary.direct.top_xor_2x.change_vs_clean` first. Positive `shift` means higher cue sensitivity. Negative `target_loss` means better prediction. `board_credit` splits tied maxima. `strict_switch` tests whether each member of the pair wins its own cue head-to-head.
- The three loss components are `pair_mass_cost`, `centered_loss` and `offset_cost`. The midpoint is not itself evidence of a letter bias. Compare direct results with `map0` through `map3`, their average and every family omission. Treat layouts as repeated measurements of the same pair.
- `exact_text_transitions` uses the full generated answer, Unicode NFC, case folding and stripped edge spaces. A capped answer fails. This intentionally stricter comparison supplements the runner's first-line parser. A 0-to-1 transition is a hit gained on the same history.
- The check requires all 36 arm-by-pair files, matching record keys, finite scores for all 16 items, correct target histories and agreement between letter and cell logits. Passing it does not certify the weight edits, model restoration or matched-control rank. Check the runner’s own status records as well.

### A control using the same grid before any clues

The `clean_prior` entry in the optional audit holds the edit’s no-clue preference fixed at the unedited value. It needs the existing no-clue scores and no additional model calls. It does not use the intended answer in making the adjustment.

For a printed item j, use its complete log probability z under the edited or clean checkpoint. On the same board and roll, compute

~~~text
adjusted(j, history) = edited(j, history) − edited(j, no clues) + clean(j, no clues)
~~~

Normalize the 16 adjusted scores together. The subtracted vector is the same for both cue histories. It cancels exactly from the paired difference D while leaving room for the chosen item to change. The audit asserts this identity on each pair and order. This uses the no-clue prompt as an estimate of a default preference. Actual contextual dependencies can be more complex.

- **Higher D, worse raw loss, better adjusted loss.** The change already visible before the first clue can account for part of the deterioration. Report the original decisions alongside the adjusted scores.
- **Higher D, both losses worse.** Inspect the midpoint, competing items and the two cue orders. The no-clue adjustment did not repair the choices.
- **Higher D, better raw loss and better raw choices.** Check matched head controls, direct text, family omissions and stated copies before interpreting the gain.

These are score comparisons. The adjusted distribution is a counterfactual calculation, never the model's observed answer. [Contextual calibration and scoring precedents](../related-work.md#default-answer-preferences) motivate the control.

## Does changing a speaker’s weights make it repeat what it heard?

[Crossing the last word with the private item](copy-context.md) measures attempted echoes and fresh associations with the secret. Each player must use a new word. The referee blocks repetitions and printed items. [Design and maths](../../src/chameleon_active_design/copy_context.py) · [Collection and replay](../../scripts/last_word/copy_context.py) · [Apple backend](../../scripts/last_word/apple_backend.py) · [Checks](../../tests/test_copy_context.py)

## How can the informed players make guessing harder?

[Can three players keep the same second answer alive?](informed-play.md) On the Food card, replace *pepperoni* with *crust* and hold *slice, party* fixed. The model's private answer shifts toward Cake while its public word shifts toward Bread. [Saved evidence](../../results/data/cell_pilot.json) · [CPU audit](../../scripts/last_word/informed_play.py)

The next experiment lets players choose their own words. It asks whether keeping the same alternative plausible helps the informed team win. The sequential games have been rehearsed with synthetic players only. [Protocol](informed-play.md#how-to-play-the-next-round) · [Mathematics](../../src/chameleon_active_design/informed_play.py) · [Tests](../../tests/test_informed_play.py)

[The earlier cell prediction failed when the foods moved.](copying.md#what-happened-when-the-foods-moved) The layout test and the new game proposal are separate from the paper above.

## Related experiments and methods

[A game with no word list](open-table.md) asks whether knowing which word was spoken first helps a listener decode the next word. A separate full game tests the effect of editing one speaker on Chameleon points. Everyone sees the topic and all sixteen entries. Players sample their own words and respond to the words already spoken. [Mathematical model](game-math.md) · [Research annex](research-annex.md) · [CPU rehearsal and collector](../../scripts/last_word/open_table.py). Only synthetic checks have run for this design. The report above concerns earlier work.

[Can one private guess explain what gets said?](game-math.md#could-one-private-guess-explain-the-next-word) The opening study now saves complete first-token scores and [replays the three replies in both orders](open-table.md#replaying-the-words-in-reverse) after the primary panel. `python scripts/last_word/day_results.py --order-check` tests the method on earlier answer letters. The open-word result remains unknown.

[What can the first token prove about the spoken word?](order-analysis.md) A separate offline analysis bounds the information in displayed words, tests two independent guesses and checks sensitivity to rescaling the name probabilities. [Analysis command](../../scripts/last_word/order_analysis.py) · [Tests](../../tests/test_order_evidence.py)

[Can the first word change which cell the model repeats?](copying.md#when-the-content-of-a-cell-changes) The layout exchange separates the effect of the first cue from a general preference for one response. [Replay with saved logits](../../scripts/last_word/layout_response.py)

[Does the edit just make the model copy?](copying.md) The five-card diagnostic changes one earlier word at a time, then separates the effect of printed names from the choice among other words. [Offline analysis](../../scripts/last_word/cross_card.py) · [Mathematics](../../src/chameleon_active_design/copying.py) · [Tests](../../tests/test_copying.py)

[How much did the top answer miss?](game-math.md#how-much-did-the-top-answer-miss) · [From attention to points](game-math.md#differentiating-an-attention-head-through-the-model) · [First tokens and completions](open-table.md#does-the-difference-begin-at-the-first-token)

[Walk through a Movies deal](game-math.md#movies-from-the-deal-to-the-last-word) · [How the Qwen intervention works](game-math.md#inside-qwen3-4b-on-the-second-turn) · [How to read each role’s score](open-table.md#following-the-intervention-through-the-table)

[Why change the experiment?](game-math.md#which-parts-of-the-earlier-evidence-still-apply) On five saved histories the weight edit corrected the private answer. All ten matched sampled words stayed the same and one of five greedy words changed. These observations motivated separate measurements of [what gets spoken](game-math.md#did-changing-the-parameters-change-what-the-table-heard), [what a listener can infer](game-math.md#measuring-the-value-of-an-opening-without-relying-on-a-reader) and [what earns points](game-math.md#a-better-opening-a-better-reader-and-a-better-game). Recount the archive with `python scripts/last_word/day_results.py --open-words`.
