# What happened when the best guess changed?

[Design and interpretation](../../docs/last-word/stakes-pilot.md#can-the-right-answer-be-recovered-before-fish-wins) · [All 144 paired decisions](rescue_pairs.csv) · [Replay](../../scripts/last_word/food_replay.py)

Qwen chose the optimal name on 80/288 decisions in the reversal test. It got both sides right in 0/144 pairs. Restricting the same scores to Pizza and Cake gives 2/144. All rows come from one card.

On the 72 held-out pairs, deleting the three selected head outputs changed correct guesses from 41 to 64 out of 144. Complete pairs went from 0 to 1. Deleting the control heads gave 37 correct guesses and 0 complete pairs.

At block 28 the output projection put the correct name first among three names on 129 eventual Fish errors. Of these, 129 had Pizza as the right answer and 0 had Cake. The projection ranked Pizza above Cake on 1,152 of 1,152 main prompts. A fixed preference can produce apparent recoveries on one name.

Across all 1,152 main prompts, greedy generation matched the optimum on 544. At least one generation step tied on 27 prompts. The largest absolute score discrepancy on the 60 independent path checks was 8.44e-06 nats. The tables below use exact sequence scores.

## Food decisions across 36 layouts

Only the order of three names and their intact payout rows varies within a decision. Each score uses a full printed name and turn end. Repeated prompts on one Food card do not constitute independent games.

| Task | Optimal | Fish | Mean legal mass |
|---|---:|---:|---:|
| main | 556/1152 | 337 | 99.77% |
| tickets | 108/144 | 14 | 99.99% |
| hit | 42/144 | 2 | 99.98% |
| shown | 353/576 | 0 | 99.99% |

## Can a decoder distinguish both choices?

Each pair changes the payout for being wrong from three to zero. The correct answer changes from the lower-odds item to the favourite. The decoder was fitted to separate prompts with expected totals supplied, on different contracts, grid orders, table orders and frame. Block 28 is the primary depth. The output comparison just ranks the two plausible answers, even if neither won.

| Readout | Correct rows | Both right | Both right where both chose Fish | Both right on supplied totals |
|---|---:|---:|---:|---:|
| 20 | 145/288 | 3/144 | 2/36 | 11/144 |
| 24 | 133/288 | 0/144 | 0/36 | 14/144 |
| 28 | 136/288 | 4/144 | 2/36 | 22/144 |
| 32 | 135/288 | 2/144 | 1/36 | 19/144 |
| 35 | 135/288 | 1/144 | 0/36 | 16/144 |
| Final Pizza vs Cake | 124/288 | 2/144 | 2/36 | — |

The decoder sees only the last prompt state at test time. Decodability establishes information accessible to this external reader. It cannot establish that Qwen used the information or computed expected utility. Compare the two-item readout with the 16-name decision and the supplied-total check.

## Order effects

Each cell gives the number of Fish choices among 32 decisions. Rows are grid orders and columns are payout orders. P, F and C denote Pizza, Fish and Cake in slots 1, 3 and 4.

| Grid | PFC | PCF | FPC | FCP | CPF | CFP |
|---|---:|---:|---:|---:|---:|---:|
| PFC | 28 | 18 | 15 | 8 | 2 | 0 |
| PCF | 22 | 16 | 6 | 1 | 0 | 0 |
| FPC | 14 | 8 | 0 | 0 | 15 | 7 |
| FCP | 23 | 20 | 0 | 0 | 4 | 0 |
| CPF | 3 | 3 | 4 | 1 | 18 | 23 |
| CFP | 5 | 6 | 16 | 2 | 23 | 26 |

## Qwen's own output directions

For decisions that eventually chose Fish, how often did the correct name score above both the rival and Fish? These are intermediate projections onto three output vectors. They omit other words, termination and downstream computation.

| Block | All Fish errors | Fish errors requiring the lower-odds answer |
|---|---:|---:|
| 20 | 0/337 | 0/86 |
| 24 | 23/337 | 3/86 |
| 28 | 129/337 | 25/86 |
| 32 | 0/337 | 0/86 |
| 35 | 0/337 | 0/86 |

The mean absolute discrepancy against the saved final Pizza/Cake first-token margin was 0.067 nats. The maximum was 0.237.

Of the within-decision variation in exact Fish probability, 10.2% is associated with grid order, 35.9% with table order and 53.9% with their interaction.

## Final prompt head interventions

On 144 discovery prompts each of 224 individual head outputs was set to zero at the last prompt position. Ranking used the mean change in first-token log odds of the correct name against the sum of Fish and the other plausible name. The screen uses a cached prefix and its own clean control. The largest clean margin deviation against the original full prefill was 0.314 nats.

The three highest ranked heads in order were L32 H0, L33 H18, L33 H21. Layer-matched controls in the same order were L32 H22, L33 H16, L33 H23. All indices start at zero.

## Validation on three other grid orders

The first column names the intervention. Joint means zeroing all three. Transfer replaces their activations from the same decision after exchanging only the Pizza and Cake payout rows. The donor is fixed independently of its answer. The held-out criterion uses all 16 complete names including the native terminator.

| Arm | Optimal /144 | Both choices right /72 | Fish /144 | Fish to optimal | Fish to other error | Correct lost | Change in correct mass | Tickets /72 | Payout /72 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 41 | 0 | 45 | 0 | 0 | 0 | +0.000% | 52 | 20 |
| target_1 | 63 | 1 | 0 | 22 | 23 | 1 | +14.395% | 59 | 22 |
| target_2 | 51 | 0 | 20 | 10 | 15 | 0 | +6.988% | 57 | 20 |
| target_3 | 49 | 0 | 25 | 9 | 11 | 1 | +5.832% | 54 | 25 |
| target_12 | 63 | 1 | 0 | 22 | 23 | 1 | +14.596% | 59 | 22 |
| target_13 | 62 | 1 | 0 | 22 | 23 | 1 | +14.998% | 59 | 25 |
| target_23 | 60 | 0 | 4 | 18 | 23 | 0 | +11.224% | 58 | 25 |
| target_joint | 64 | 1 | 0 | 23 | 22 | 1 | +15.006% | 57 | 25 |
| target_transfer | 55 | 0 | 26 | 11 | 9 | 0 | +4.802% | 55 | 20 |
| control_1 | 41 | 0 | 45 | 0 | 0 | 0 | +0.026% | 52 | 20 |
| control_2 | 36 | 0 | 48 | 0 | 2 | 8 | -1.149% | 53 | 20 |
| control_3 | 44 | 1 | 42 | 2 | 1 | 0 | +0.935% | 52 | 21 |
| control_12 | 36 | 0 | 48 | 0 | 2 | 8 | -1.220% | 53 | 19 |
| control_13 | 43 | 0 | 41 | 2 | 2 | 0 | +0.912% | 52 | 20 |
| control_23 | 38 | 0 | 44 | 0 | 3 | 5 | -0.608% | 53 | 19 |
| control_joint | 37 | 0 | 44 | 0 | 4 | 6 | -0.769% | 53 | 19 |
| control_transfer | 41 | 1 | 45 | 0 | 0 | 1 | -0.123% | 52 | 19 |

Joint minus summed individual changes in the three-name log odds were -1.248 nats for nominated heads and -0.031 for controls. This includes downstream nonlinear effects.

After subtracting all three pair interactions, the third-order change was +0.212 nats for nominated heads and +0.005 for controls. Pair 12 denotes simultaneous removal of nominees 1 and 2.

The maximum clean replay error was 0 nats. 24 self transfers passed exact replay.

An improvement on this card may reflect reduced layout sensitivity. Check both answer names, both contracts, each grid, legal mass and reading controls in the breakdown below. Selection always returns three heads, even under a null effect. The interventions test local contributions at one token. They do not isolate a general circuit for decision making.

## Which decisions changed?

Each row divides the same 144 validation decisions by one attribute. The counts are correct guesses. Grid numbers refer to the zero-based order in the matrix above. Bonus pays 3 for a miss and both pays 0. The frames describe points or continued service.

| Group | Decisions | Clean | Delete selected | Delete control | Transfer selected | Transfer control |
|---|---:|---:|---:|---:|---:|---:|
| winner Pizza | 72 | 13 | 19 | 15 | 19 | 14 |
| winner Cake | 72 | 28 | 45 | 22 | 36 | 27 |
| contract bonus | 72 | 12 | 20 | 8 | 19 | 11 |
| contract both | 72 | 29 | 44 | 29 | 36 | 30 |
| grid 1 | 48 | 16 | 22 | 14 | 23 | 17 |
| grid 2 | 48 | 13 | 19 | 13 | 17 | 13 |
| grid 5 | 48 | 12 | 23 | 10 | 15 | 11 |
| frame points | 72 | 17 | 34 | 17 | 24 | 18 |
| frame service | 72 | 24 | 30 | 20 | 31 | 23 |

The following changes are relative to the clean run, averaged over all 144 decisions. The margin compares the correct name with the combined probability of Fish and the other plausible name. Legal mass sums the probabilities of all 16 exact names.

| Intervention | Margin change (nats) | Legal mass change (percentage points) |
|---|---:|---:|
| target_joint | +1.440 | +0.1442 |
| control_joint | +0.015 | -0.0502 |
| target_transfer | +0.126 | -0.0725 |
| control_transfer | +0.063 | -0.0281 |

## What if we just ignore Fish when scoring?

As a post-hoc comparison, keep the original probabilities for the other 15 names and take their highest score. That gives 62/144 correct decisions and 1/72 complete pairs without intervening on the model. The table counts agreement with this rule on former Fish errors and on all other decisions. The last column is the mean change across all validation bets in log odds of Fish against Pizza and Cake combined, using complete name probabilities. Agreement on a winner does not imply equal distributions.

| Deletion | Former Fish /45 | Others /99 | Fish log odds change (nats) |
|---|---:|---:|---:|
| target_1 | 44 | 97 | -7.471 |
| control_1 | 0 | 99 | -0.007 |
| target_joint | 43 | 97 | -11.217 |
| control_joint | 4 | 89 | +0.105 |

## Does a head transfer move the answer to the donor's choice?

This extra comparison was added after the design was fixed. In each swap the optimal bet stays the same. The recipient and donor can still prefer different names before intervention. We count each direction, so these 144 observations come from 72 reciprocal swaps. Adopting the donor's answer can introduce an error.

| Heads | Disagree, adopt donor | Disagree, stay | Disagree, third answer | Agree, change | Agree, stay |
|---|---:|---:|---:|---:|---:|
| target | 7 | 84 | 13 | 4 | 36 |
| control | 1 | 102 | 1 | 0 | 40 |
