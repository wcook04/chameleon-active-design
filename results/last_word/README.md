# The Last Word · archived observations

This directory holds a compact, CPU-readable snapshot of the December overnight run. The [day-run archive](../day_run/README.md) contains the main paper results. [Methods](../../docs/last-word/README.md) · [Technical supplement](../../paper/annex.pdf) · [All results](../README.md)

## Audit in one command

From the repository root after installing the CPU package, run

~~~sh
python scripts/last_word/audit.py --check
~~~

This rebuilds the summary, replays the original question selectors against their stored scores and verifies the compact observations. The [audit](../../scripts/last_word/audit.py) checks the public and private paired contrasts, control ranks, board probabilities, remapping, game transcripts, calibration votes and transfer geometry. The [replay](../../scripts/last_word/replay.py) also computes the new equal-budget comparison. No tokenizer or model weights are required.

| File | Unit and contents | What it cannot reconstruct |
| --- | --- | --- |
| [screen.json](screen.json) | Six pairs for each of four settings. Two histories per pair with two complete letter-logit maps, case-summed word scores, matched control summaries, transfer scores and packed inner products | New completions, new weight edits or the original hidden vectors |
| [bank.json](bank.json) | 80 histories × five settings for private choices. 80 × four settings × five first-line samples for public clues. Includes the original selector metrics | Independent model calls for each private draw. The draws reuse one distribution per setting and history |
| [games.json](games.json) | Twelve linked deals × four role positions, fourth-seat replays, reveal verdicts and audience checks | All individual votes or full reason text. A change of final verdict cannot identify who changed their mind |
| [sources.json](sources.json) | Relative paths and SHA-256 of the 15 local source files used by the extractor | Model snapshots or runtime environment |
| [summary.json](summary.json) | Generated metrics for the paper, figures and README, rounded to ten significant digits | Unobserved model behavior |

## What was planned, and what came later?

**Original screen.** We expected the XOR-specific knockout to reduce sensitivity of the spoken clue to an earlier cue. It ranked 15th among 20 settings in the planned direction. On private item odds both the naming-specific and XOR-specific knockouts ranked first in their respective comparisons. The top-XOR boost raised the private contrast from 0.650 to 1.494 nats. The boosted heads overlap five of the eight XOR-specific heads. The contrasts test different interventions. See the [prompt pairs and exact head identities](../../src/chameleon_active_design/section2_mechanistic.py).

**After inspecting the screen.** Unedited Qwen chose the intended item once in 24 tagged prompts. It chose the same item in one of 12 histories across the two maps. Allowing any overlap in tied maxima raises that to two. Mean total variation between item distributions was 0.750. The median combined mass on the two candidate spoken words with native turn ends was about 5.6 × 10⁻⁸. A higher relative score for either word does not establish that the model will generate it.

### Why the loss got worse

![Connected log odds for each of the six pairs and both labellings. Only the Spain and France comparisons switch correctly in both directions under the boost.](../figures/fig13_pair_response.svg)

Take the Movies row in layout one. After doubling the heads, changing *Jackson* to *Spielberg* moves the log odds of *Jaws* over *King Kong* from −11.5 to −11.0. This shift has the right sign. Both histories still strongly favor *King Kong* over *Jaws*. On each of the six grids, changing all the labels moved the clean distribution more than changing the first clue did. The mean total variation across grids was 0.750 versus 0.256.

For log odds of A over B under cues A and B, let **s** be half their difference and **b** their midpoint. Both within-pair answers are strictly correct exactly when **s > |b|**. A positive s alone is insufficient. Doubling the heads increased s on every pair under both label assignments. Two of the twelve resulting comparisons achieved a correct switch. They share a single grid.

| Mean across five topic families | Unedited | Doubled | Better direction |
| --- | ---: | ---: | --- |
| Cue response s | 0.650 | 1.494 | Higher |
| Absolute midpoint | 4.438 | 7.981 | Lower for fixed s |
| Loss from assigning little mass to the pair | 3.202 | 2.779 | Lower |
| Within-pair loss if the midpoint were zero | 0.484 | 0.384 | Lower |
| Additional loss from the actual midpoint | 1.537 | 3.035 | Lower |
| **Total intended-item loss** | **5.223** | **6.198** | **Lower** |

The last three components add to the total. All losses are in nats, conditional on a legal tag. A uniform 16-item prediction scores 2.773. The centered term needs both prompts and is not a deployable correction. A midpoint can reflect factual associations, a particular clue, the position of an item or its letter. This post-hoc calculation isolates the arithmetic and leaves the cause open. See [paper section 7.1](../../paper/report.pdf), [the exact implementation](../../scripts/last_word/audit.py) and the `screen` entries in [summary.json](summary.json).

### Identification, social play and transfer

**Original selector.** The [80 histories](../../src/chameleon_active_design/section4_active_design.py) contain two candidate annotations each. No secret was dealt. The boost moved the highest-scoring item onto the first candidate 12 times and away once. In 22 histories the winning cell changed, including changes between other answers. Eight pairwise preferences reversed strictly. These are changes in choices, with no accuracy interpretation. The original adaptive selector lost to random questions at four queries for public clues, board guesses and the combined channel.

**After inspecting the bank.** A fixed map assigns each raw letter to one cell. Withhold one topic family and use the other four to predict the setting from answer frequencies. Give all three decoders one query of each type. Average over the empirical response distribution within each type, then integrate over the four independent choices of type-specific observations. Give each training history total weight one. This is the balanced, nonadaptive comparison in the [board figure](../figures/fig10_board_choices.svg).

| Four responses, 0.5 count added per class | Identification accuracy | Log loss in nats |
| --- | ---: | ---: |
| Public clue category | 37.9% | 1.101 |
| Private candidate category | 46.5% | 1.045 |
| Raw answer letter | 57.3% | 1.035 |
| Uniform over three settings | 33.3% | 1.099 |

Each row uses the same three settings, clean and the two targeted knockouts. The extra random knockout and boost are outside this library. The raw-letter decoder sees no clues. In this archive a bijection makes letters mathematically interchangeable with coordinates. Its mean loss rises above the uniform baseline with only 0.1 added count. See `balanced` for every family and smoothing choice. This analysis was motivated by the data. A test with independent label assignments is essential.

**Exploratory social pilot.** Gemma achieved both correct majorities on 8/12 paired seat layouts and Qwen on 5/12. The threshold was 9/12. Gemma still played the pilot. Its fourth-seat top guess was correct on 2/12 deals at each clue count, with different individual successes. Replacing the live word with the previous clue lowered suspicion in 10 deals, raised it in one and tied in one. The average change was −43.4 percentage points. The [paired figure](../figures/fig11_echo_replay.svg) retains all twelve. The live and committed generations used different seeds. The first ballot included literal disclosures, so the comparison between revealing reasons and names alone is exploratory.

**Exploratory transfer.** The public-word native patch failed. The private follow-up used a different fit. Its genuine contrast (+0.1313) trailed a single shuffle (+0.1500). The later geometry check uses the training Gram matrix, each test contrast’s inner products with training rows and its squared norm. Centering leaves 63 independent training directions in 1,536 input dimensions. Two row-isometric maps that fit the training rows equally well yield obtuse angles between corresponding mapped changes for three of six pairs. This is a property of the fit. Downstream behavior under the alternate map is unknown.

## Rebuild from retained local records

Only a machine with the original run directory can perform this check. It reads the original JSON and two compressed state arrays without changing them.

~~~sh
python scripts/last_word/extract_snapshot.py runs/overnight_last_word --compare results/last_word
~~~

To inspect another compatible run, replace `--compare results/last_word` with `--output runs/new-snapshot`, then run `python scripts/last_word/audit.py --snapshot runs/new-snapshot`. The destination must be new. The extractor selects fields explicitly, computes inner products in float64 and excludes paths outside the run, free-form logs and checkpoint data. Its source hashes document the originals. Replaying the checked-in snapshot tests the analysis and cannot attest independently to missing source files.
