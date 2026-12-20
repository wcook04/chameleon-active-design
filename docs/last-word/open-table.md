# A game with no word list

**Version 6 · prospective · 13 December 2026.** [Mathematical model](game-math.md) · [Runner](../../scripts/last_word/open_table.py) · [Game and sampling law](../../src/chameleon_active_design/free_play.py) · [Tests](../../tests/test_free_play.py) · [Research annex](research-annex.md)

**A whole round on the Movies card.** [Pages 22–24](game-math.md#movies-from-the-deal-to-the-last-word) follow one deal from the public dice through the two continuations, discussion, vote, rescue and scores. [Pages 25–28](game-math.md#inside-qwen3-4b-on-the-second-turn) follow the same change through Qwen3 and derive bounds on the effect. Speech and numbers in this example are illustrative.

**New in version 6.** [Can the private guess explain the spoken word?](#replaying-the-words-in-reverse) uses the three actual informed replies for a separate order comparison. It runs after all opening blocks. The [derivation](game-math.md#could-one-private-guess-explain-the-next-word) and the [archive check](game-math.md#what-could-another-player-actually-hear) distinguish letters, first tokens and completed words.

**Study order.** Keep the first-reply study as the primary test. For a collection window intended to include play, first check one complete Movies pair through the ending and one independent opening block in separate smoke directories. These are technical rehearsals, excluded from the two panels. Use their time, memory and protocol checks to plan the available window. If only one panel will fit, prioritize the 48 opening blocks. Resume the other on its own schedule. Decide the allocation before inspecting any panel outcomes.

**How the analysis changed.** [Pages 29–36](game-math.md#how-much-did-the-top-answer-miss) measure what is hidden by a top answer and derive the effects of gain, token selection and display. The first-token and completion decomposition uses the stored path scores. This part adds no model evaluations and changes no prompt, intervention, payoff, sample size or primary test. Use fresh output directories because record fields and the audit version changed.

**Why test these weights?** On five day-run prompts the eight-head edit changed an incorrect name to a correct one. Across the two sampling seeds, every corresponding public word stayed fixed. Those were responses from the last seat on authored histories. The new design tests a fresh first-seat policy and distinguishes the available information from a particular reader’s performance. [Historical recount and derivations](game-math.md#which-parts-of-the-earlier-evidence-still-apply) · [Literature](research-annex.md#what-changes-in-open-play).

**Two questions.** Can the first player learn from the response to a freely chosen word? In a separate full game, does changing the second player’s weights for a single word change the Chameleon’s points?

Everyone sees the same topic and sixteen printed entries **before anyone speaks**. The deck colour, dice, dealer and speaking order are public. Three players privately receive the item their code cards identify. Only the Chameleon lacks it. The first speaker has all this public information, plus their own private role. They have heard zero previous words. Each subsequent player hears exactly one more word. No extra hints, questions, fixed opening or example words appear in the prompt.

On the Movies grid the first person might say *friendship*. The next person might say *Pixar*. The third could then hear both and say *rescue*, or take the table in another direction. Those are invented examples for the reader. The runner never supplies them.

## Recommended first study — does the opening help decode the reply?

The Chameleon can say *friendship* because the Movies grid suggests it. That choice was made without the secret. A subsequent *rescue* could mean something different if the first word had been *ocean*. This is a test of whether the opening helps to interpret a later word. The main game below measures the payoff of changing a different player. Run them in separate directories.

**The only primary comparison for this study is after Player 2 speaks.** The target is the best possible increase in the probability of guessing the item from one try when a listener who knows two possible openings learns which one was played. We test for a strictly positive increase. [Sections 7–21 of the mathematical model](game-math.md#why-a-convincing-word-can-give-the-game-away) derive the quantities and their limitations.

1. Show the topic and all sixteen items. Draw the secret privately and uniformly. This removes the possibility of recognizing the dice mapping. Use two fresh Chameleon contexts to propose words. One is clean, the other uses the eight doubled heads for the opening alone. Score both token paths under both settings. Restore the checkpoint. Retain duplicates, passes and malformed replies.
2. A fair coin chooses which of the two words is spoken. Only that word enters play. The three informed players speak freely in order. They never see the unused proposal or the coin. This diagnostic stops before debate. No questions interrupt play.
3. For each actual reply, score its token path under both possible openings and each of the sixteen secrets, with the previously displayed replies fixed. These are likelihood evaluations, with no alternate words supplied to any speaker. Include all three actual replies among the 96 path scores.
4. After each reply, two isolated readers each see one possible first word and all later displayed words to date. They score all sixteen names privately. Break forecast ties by the printed order. Neither sees the unspoken tokens, deal, assignment label or competing proposal. The resulting six forecasts cannot affect the game.
5. Compute one reference token sequence per displayed response by encoding a leading space plus the word in isolation, preserving case, and appending the native stop. Compare the complete sampled response IDs against it. Count any pass, cap or mismatch as an exception. Save the reference IDs. This comparison never changes generation. The private item, opening and sampled tokenization cannot choose the reference.
6. The only primary statistic uses the first reply and the signed lower score in [Section 17](game-math.md#measuring-the-value-of-an-opening-without-relying-on-a-reader). On a reference match, the score is the difference between the optimal guess accuracies with and without the opening index given the raw response. For alternative paths use the conservative penalty in that section. Identical openings have zero value. Retain every block. Apply the [one-sided 95% limit](game-math.md#a-fixed-sample-test-for-useful-information) once to the completed panel. A positive limit supports a gain under this mixture of policies. The corresponding bit guarantee follows on the same confidence event. The reader bound and secondary sign test cannot substitute for a failed primary test.

**Why this differs from version 2.** The former bound depended on the two reader guesses disagreeing. The reference calculation uses the full 32 likelihoods, even when the checkpoint answers identically. Agreement of every *observed* encoding cannot prove absence of alternatives. Retain both analyses, each under its own name. The CPU audit replays scores from the recorded IDs and checks that each displayed word has a consistent reference across the completed panel. Verification of the tokenizer mapping itself needs the pinned tokenizer. Do not combine records across versions.

**Reporting.** Eight fresh draws per board, six boards, equal weight per topic family. A fresh draw can repeat a previous secret. The two Countries cards share one family. There is one independent observation per block. Report the three time points and the five family estimates even if the primary result is inconclusive. Only the prespecified first reply receives the fixed-panel test. Report visible duplicates, passes, caps, extra words and the actual number of edited words sent. Keep the smoke check separate. The 48-block allocation is a design choice with limited sensitivity. It is not a power calculation. Complete the run without checking a partial test. Any new study prompted by a look at these data will require fresh draws.

| Output in the opening summary | Meaning |
| --- | --- |
| `first_reply_only.public_guess_value.confidence_lower` | Lower confidence limit for additional one-guess accuracy available to an ideal observer on these cards |
| `first_reply_only.public_guess_value.same_confidence_bits_lower` | Bit guarantee implied by the one-guess advantage, with the same coverage |
| `first_reply_only.max_e_given_positive_blocks` | Upper limit on the product given which reference scores were positive |
| `reference_lower`, `reference_upper`, `alternate_path` | Primary signed score, companion upper estimate and fraction of prefixes containing an exception |
| `reader_gap_lower`, `reader_gap_upper` | Estimated bounds on this reader's shortfall from optimal public guessing with the opening |
| `opening_word_shift_by_card` | Change in displayed word distributions, estimated across independent proposal pairs within a board |
| `public_value_lower`, `public_value_upper` | Earlier reader-based bounds, descriptive only |
| `matched_minus_swapped` | Change in this reader's accuracy under substitution of the unused word |
| `public_bits_lower`, `public_bits_upper` | Bounds in expectation on the extra bits supplied by knowing which opening was played |
| `raw_conditional_bits` | Diagnostic using complete token records. It can exceed or fall below the public quantity |
| `mixture_role_accuracy_lower`, `mixture_role_accuracy_upper` | Equal-prior role benchmark against a stipulated imitation strategy, not actual votes |
| `optimal_edit_lower`, `optimal_edit_upper` | Bounds in expectation on how the edit changes the best attainable one-guess accuracy after hearing the reply |
| `gap_change_lower`, `gap_change_upper` | Change in this reader’s shortfall from the optimum under the edit. A positive value means the reader fell further behind |
| `edited_minus_clean_conditioned` | Effect of editing the first speaker on the clean reader's accuracy, with the unconditioned estimate beside it |

[Section 21](game-math.md#did-the-edit-elicit-more-useful-replies) decomposes the change in reader success into the change in available accuracy less the change in shortfall. Those endpoints quantify uncertainty about unobserved paths in expectation. Sampling error remains. Only the primary comparison has a confidence limit.

The opening comparison measures how useful it is to know which proposal was sent. Selecting the better proposal before a reply and winning the game are separate tasks. The within-board squared distance uses eight independent blocks. Its 28 overlapping comparisons are dependent. Retain negative estimates and avoid interpreting them as physical distances. The conditioned estimate and the ordinary estimate target the same quantity.

The opening experiment uses 4 opening path evaluations, 96 response path evaluations and 6 sixteen-item reader distributions per block. The paths can require many inference calls. The 48-block plan is fixed regardless of speed. Neither the time budget nor a partial transcript is evidence of completion.

**Offline commands.** These use synthetic probabilities only.

```sh
python scripts/last_word/open_table.py plan --scope opening
python scripts/last_word/open_table.py simulate --scope opening --out runs/opening-v6-fixture
python scripts/last_word/open_table.py audit --out runs/opening-v6-fixture
```

**Real collection requires a later decision to start inference.** On macOS check internal free space even when the model and records are external. The collector requires at least 5 GiB on the swap volume before loading. Leave additional room for other processes. Use a new output directory. The version 6 collector binds its code and protocol to every run. Keep any earlier version with its own source snapshot. A smoke check verifies one Movies block. Before continuing, inspect restoration, the first word actually sent, the independence of the unused word from the live prompts, and the token path and time costs. Use the same panel directory to resume after a budget stop. The time allocations below are examples.

```sh
python scripts/last_word/open_table.py collect --enable-inference --snapshot "$QWEN4" \
  --device mps --scope opening-smoke --through order --hours 1 --out runs/opening-v6-smoke
python scripts/last_word/open_table.py collect --enable-inference --snapshot "$QWEN4" \
  --device mps --scope opening --through order --hours 7 --out runs/opening-v6-panel
python scripts/last_word/open_table.py audit --out runs/opening-v6-panel
```

## Replaying the words in reverse

**Question.** Could an observer simulate the distribution of what the fourth speaker starts to say by drawing just one item from its measured guessing distribution and applying the same randomized rule to either order? Compare [the two directions](game-math.md#how-far-can-any-such-explanation-get) before interpreting an effect of the edit.

**Procedure.** Keep the three informed replies from a completed opening block. The opening itself is omitted. A fresh Player 4 sees those three words assigned to Players 1–3 in original or reversed order, the same topic and board, and no roll, assignment, proposals, true secret or later outcome. The replies were originally generated *after* an opening. These reconstructed histories need not be likely in a naturally played fourth seat. Reversal also exchanges which player said which word. No questions or measurements interrupt the table.

1. For each order under each of the clean and doubled settings, branch at the final instruction. Score the exact terminated paths of the sixteen names on one branch. On the other, save every legal first-token logit, including the native stop, and the stop probability after each of the four likeliest ordinary starts. The same weight setting applies to both branches. The four starts only tighten a bound. No player chooses from a list.
2. Repeat the clean original view after restoring the weights. Record the largest private or token TV on the repeat and on orders with identical word sequences. Retain all blocks including palindromes. Any discrepancy on an identical prompt warrants investigation before interpreting differences of comparable size. A single repeat cannot certify a numerical error bound.
3. In each block calculate the two order comparisons, the change of weights at fixed original and reversed orders, and the repeat comparison. Only the order comparisons allow a different rule under each weight setting. A comparison across edits asks the stricter question of whether a rule stays fixed across the change. Pairwise compatibility never proves a single common rule for all four views.

**Cost and storage.** Every sampled one-word turn in either study saves the full first-token scores, legal token IDs and native stop losslessly, in addition to the token IDs and log probabilities along the actual path. The ordinary game does not store a vocabulary vector at every later token, every off-path prefix or every discussion turn. The paired edit reports `exact_start_tv` from the two complete start laws alongside the path estimators. Saving these logits uses no extra model forward pass. Replaying the orders **does**. Per block it adds five sixteen-name scoring trees and 25 next-token vector evaluations, plus restoration checks. That is 240 trees and 1,200 vectors for the 48-block panel. Each name tree can take many passes. Use the separate smoke run for timing and bytes per block.

**Collection order.** Opening scopes default to `--through order`. With `--through opening` the process can exit successfully once the original panel is verified. Resume with `--through order` in that directory to add the replays. A budget stop during replay leaves the primary records intact. Check for 48 verified `opening` and 48 verified `order` records and a null `next_missing`. Never pool smoke or older runs. An audit verifies record hashes, reconstructed prompts, links to the source replies and recalculated statistics. It cannot check a model score or a decoded spelling independently of its source.

**Reading the secondary output.** For `order.order_clean` and `order.order_double` read the five family means and their equal-weight mean. No significance decision uses this analysis. One percentage point is a descriptive reporting threshold. A large value is a restriction on the two measured response laws. It does not establish how the model thinks, whether it can use the entire distribution, or whether it plays better.

| Field | Interpretation |
| --- | --- |
| `token_gap`, `name_gap` | Largest advantage in guessing the order from a token or from a name respectively. Positive values in both directions mean neither observation is sufficient to simulate the other by one fixed random transformation. |
| `token_tv_excess` | Twice the signed advantage at equal prior odds. The maximizing priors live in the individual block records. |
| `word_gap_lower`, `word_gap_upper`, `covered_min` | Interval for the displayed word and the smaller mass of verified complete paths across the two orders. Only a positive lower end supports a displayed-word separation. |
| `augmented_gap`, `augmented_word_gap_lower` | Sensitivity to giving the private branch one additional outcome for all paths outside the sixteen canonical names. |
| `unit_temperature_gap` | Recompute the token comparison at temperature one in place of the game temperature 0.9. The private paths always use untempered full-vocabulary scores. |
| `order.max_repeat_tv`, `order.identical_order` | Numerical and order-invariant controls. The collision count includes passes and repeated words. |
| `order.double_minus_clean` | Difference of equal-family mean token gaps and paired counts rising or falling by over one point. It measures a difference of distances, not a causal pathway through a private belief. |

Reproduce the retrospective label comparison with `python scripts/last_word/day_results.py --order-check`. It covers 24 pairs of histories under four layouts each, separately for all three archived interventions. The response is a letter. Reuse of the histories precludes counting 96 independent games. Under `random_layout.hidden`, [the pooled analysis](game-math.md#does-the-result-survive-hiding-the-letters) decodes the letters into board cells, averages uniformly over layouts and counts each pair once.

## Full game — one round, two continuations

1. Take one of six [transcribed topic cards](../../src/chameleon_active_design/full_chameleon_game.py), roll the two dice and resolve the actual Blue or Green code. Rotate the hidden role through all four seats on that deal. Use isolated Qwen3-4B contexts. A real run draws a fresh master seed once and records it. Every replay uses separate named random streams.
2. Sample the dealer's word. For Player 2, sample **two independent replies** to exactly that public history and the same private information. One uses the untouched checkpoint. The other doubles the output contributions of the [eight previously selected heads](../../results/data/head_circuit_parameters_qwen3_4b.json) for this word alone. Score each realized token path under the other policy as well. Restore and check the original parameters after each edited call.
3. Let Players 3 and 4 react in sequence to each continuation. Only the spoken words reach the next seat. Later draws use common random numbers across the paired branches. If Player 2's two displayed words agree, all subsequent public events must agree. The software stops on a discrepancy.
4. After everyone has spoken, each eligible player privately requests the floor or waits. A randomly selected requester gets one message. Everyone can hear it, including the Chameleon. Stop on silence or after at most two messages per person. Every player votes once without seeing the others' votes. The dealer chooses among tied leaders. A caught Chameleon sees the votes and gets exactly one printed-item guess.
5. Retain direct disclosures, nonresponses, spontaneous repetitions and failed guesses. An escape without capture scores two points. A successful rescue scores one. On a failed rescue each informed player gets two. The Chameleon's score is the primary outcome.

The [official word-game rules](https://www.sutherlandshire.nsw.gov.au/__data/assets/pdf_file/0037/77887/Chameleon-rulebook.pdf) allow someone to repeat a word they had in mind. We let the player decide at their turn. We cannot see whether they had already thought of it. Real players have time to think simultaneously. The model interface uses no hidden drafts. Resolving the item for informed seats, the speaking scheduler, caps, independent contexts, no initial self-vote and multiway tie procedure are explicit implementation choices. We study individual rounds with fresh contexts. No continuous match or human participants are involved.

## What is random?

The model shapes the sampling distribution at every token. Spoken words and discussion use temperature 0.9 and all ordinary tokenizer entries plus the native end-of-turn token. There is no top-k, nucleus cutoff or association dictionary. A word can span several tokens. The software exposes the first lexical word, preserving case, digits, internal hyphens and apostrophes. An empty response produces a visible pass. It saves the raw path, token probabilities, extra-word flag and any truncation. Cap a speaking turn at 12 tokens and a discussion message at 40. No retries. Count all failures. A format failure may change how a listener plays, so report it with the score.

Votes, requests to speak, tie decisions and guesses have finite legal options in this interface. Sample from their normalized complete-response masses at unit temperature. The final guess uses every printed name on the board. The model gets no restricted list of suggested words to say to the table. Exact canonical response scoring, aliasing and the difference between an emitted token path and its visible word are explained in [Section 2](game-math.md#how-a-language-model-becomes-a-player).

## What the run can establish

The full development panel uses two cycles, one Blue and one Green. Each cycle has six boards and four positions for the Chameleon, giving **48 paired histories and 96 completed rounds** if collection finishes. Each branch regenerates its own responses to earlier words. Player 2 is the Chameleon on one quarter of pairs and informed on the remaining pairs. An edit that helps the Chameleon when it speaks could harm it when someone else speaks.

**Primary endpoint.** Estimate the edited-minus-clean change in expected Chameleon points, using the paired conditional estimate in [Section 5](game-math.md#estimating-the-effect-of-one-turn). Also report the ordinary paired difference. The key control is that a pair of different replies can arise even from identical policies. The conditional estimator weights the score difference by how well the two reply probabilities distinguish the actual assignment from the swapped assignment. It is identically zero for identical policies. This use of internal scores does not imply that any player knows those probabilities.

Average matched differences within topic, treating both Countries boards as one family, then average the five family means. Preserve each family, omitted-family estimate, separate seat effects, and the second speaker's role. The four rotations of each roll are linked. Report actual totals separately. A result on this development panel is descriptive. It does not establish a universal advantage to speaking last, a uniquely localized circuit, or transfer to humans. There is no head specificity ranking in this free-word study. The 19 controls from the four-choice calculation apply only to that calculation.

**Does the last player have an advantage?** Compare unedited Chameleon points in seat 4 with seat 1 on the same board, colour and roll. Seat 1 also breaks ties, so compare seat 4 with seat 2 as well. Neither of those two players is the dealer. Average paired differences within each topic family and give each family equal weight. There are only twelve linked deals. A seat difference includes both the words heard before speaking and the opportunities to influence those who follow. The last player gets three earlier words but cannot elicit a further one-word response. All four can still learn from discussion. A seat difference alone cannot identify the value of hearing one extra word.

**What changes points?** On a catch, integrate over the already-scored rescue choice as a secondary estimator. Report the two contributions in `capture_contribution` and `rescue_contribution` together with their sum `integrated`. On escape there is no rescue prompt. Preserve the realized points and ordinary paired comparison. See [Section 20](game-math.md#a-better-opening-a-better-reader-and-a-better-game).

**Secondary evidence.** Separate individual suspicion, outright plurality, ties involving the Chameleon, catches, successful rescues, points and literal disclosures. At each realized pre-vote state, integrate all 81 possible ballots. Compare the exact no-tie capture probability and maximum attainable capture probability with the uniform tie comparator. The dealer still makes the actual decision in play. Also report same-word frequency across paired second turns and repetition rates within each round.

## Following the intervention through the table

Every pair has an original sample and an independent edited sample. Both token paths are scored again under the other policy. Version 6 uses these four existing scores to measure how well the trace reveals which policy generated it. Only deterministic encoding and arithmetic are added. No player sees the alternate word. The study uses the gain-two heads from the archive, with no head ablations, cross-model transfer or additional control arms.

Read `opening.proposal_edit` for the first-player diagnostic. For the paired games read `play.by_edited_role.chameleon` and `play.by_edited_role.informed` separately. Only the latter two have points. There are twelve pairs with an edited Chameleon and thirty-six with an edited informed speaker. The four roles at one roll are linked. Give families equal weight and retain negative estimates.

| Field | Interpretation |
| --- | --- |
| `edit.equal_family.first_token_js_bits` | Information about the original versus edited setting in the first sampled token, including possible whitespace or immediate stop |
| `edit.equal_family.later_token_js_bits` | Estimated additional information in the remaining tokens, including the stopping event. Individual estimates can be negative |
| `edit.equal_family.path_tv` | Estimate of total variation between full trace distributions, an upper bound in expectation for the public word shift |
| `edit.equal_family.word_tv_lower` | Signed lower estimate of the shift in the displayed word distribution. Neither endpoint is a confidence limit |
| `suspicion_conditional` | Edit effect on mean probability an informed voter selects the Chameleon, after the branch's own discussion |
| `speaker_conditional`, `chameleon_conditional` | Assignment-weighted point effects for the edited seat and Chameleon |
| `speaker_integrated`, `chameleon_integrated` | Same estimands averaging over the final rescue draw, if any |

For opening proposals, read the same trace metrics directly under `proposal_edit.equal_family`. The Jensen–Shannon estimates use bits about the weight setting, distinct from information about the secret. These are secondary descriptive quantities. The public score limit of Section 27 concerns population means. Sampling error alone can make estimated values cross. The fixed-panel test in Section 14 still applies only to the opening advantage at the first reply.

If the edited player is informed, let $c$ be capture probability and $r$ the joint probability of capture and correct rescue. Its own expected points change by $2(\Delta c-\Delta r)$ and Chameleon points by $-2\Delta c+\Delta r$. A catch followed by a correct guess can hurt the Chameleon while leaving the informed player's score unchanged. This is why a single pooled measure of the treated player's strength can mislead.

## Does the difference begin at the first token?

Read these secondary estimates under `play.by_edited_role.<role>.edit.equal_family` and by family. In the opening study read the distributional terms under `opening.proposal_edit`. The question concerns the generating policies. A sampled difference between two words could occur even with the same policy.

| Field | Target |
| --- | --- |
| `first_token_tv` | Probability mass that cannot be paired at the first token |
| `overlap_completion_tv` | Total variation between conditional suffix laws weighted by the first-token mass both policies share |
| `two_stage_gap` | Sum of those two changes less total variation of complete paths. This measures cancellation across the split |
| `chameleon_excess_points` | Contribution from different frequencies of starts with each policy completing its own excess starts |
| `chameleon_completion_points` | Contribution from changing the continuation after exactly the same starts, weighted by common mass |
| `chameleon_mixture_points` | Sum of the previous two scores. Same population mean as the integrated assignment estimate, different sampling error |

Replace `chameleon_` with `speaker_` for the edited player's payoff in these three fields. Neither payoff is defined for the proposal-only study. Each point contribution is twice the corresponding signed path weight times integrated points minus the one-point baseline, with the subtraction **inside** the product. [Section 35](game-math.md#estimating-both-terms-without-new-model-calls) gives the exact formulas. Average over the two draws first. Contributions sum to the mixture estimate on each pair. Agreement with the original assignment estimate is required only in expectation. The assignment estimator remains primary for the game.

These terms depend on the tokenizer. A start can be whitespace or a stop. The suffix includes any further word pieces, the stop decision and private extra text. A distributional change in those tokens can leave the score unchanged. The decomposition is one specified convention, distinct from actually changing only the first token's policy. [Section 36](game-math.md#an-edit-can-push-in-opposite-directions-within-a-word) shows why.

The smooth derivatives and Fisher information on pages 30–32 explain sensitivity. The runner records two endpoint policies and does not claim to have measured the intervening gradient or individual head effects. The fixed-text cancellation in [Section 33](game-math.md#when-does-knowing-the-edit-help-identify-the-secret) assumes a blind speaker with no private item information and no side channel. It gives no license to assign a uniform prior after publicly visible dice.

## Separate private inference study

The optional `probe` stage samples one fresh history per board and cycle, twelve in the full panel. It never joins a live game. The Chameleon speaks first. The topic and all sixteen entries remain public. The referee draws privately and uniformly to remove the public dice lookup. Players 2–4 know the item and speak freely in sequence. No source label reaches any speaker.

- After each reply, a disposable copy of the opener scores all sixteen printed answers given the actual public words. The experimenter also scores the sampled token path under all sixteen possible private items and updates the posterior sequentially. A path can contain unspoken tokens. This second calculation is available only to the analyst. The two quantities bound public information in expectation under the specified policies.
- Immediately after Player 2, ask a copy of the reader how it would guess if that speaker saw the true item, an independent item, or if that distinction were hidden. Average over all sixteen possible true items in the independent case. This recovers the notice comparison without guessing possible spoken words in advance. Report the observed number of repeats. If none occur, no estimate restricted to repeats is available.
- The old [four-choice experiment](second-word.md) remains useful for checking exact finite sums and controls. Its 87.5% ceiling depended on the menu. It has no bearing on the odds of winning the ordinary game.

## Running and stopping the full game

Use the [project environment](../../REPRODUCE.md). All commands below run from the checkout. The plan and simulated rehearsal require Python and NumPy only.

```sh
python scripts/last_word/open_table.py plan
python scripts/last_word/open_table.py simulate --scope panel --through probe --out runs/open-v6-fixture
python scripts/last_word/open_table.py audit --out runs/open-v6-fixture
python -m unittest discover -s tests -p 'test_free_play.py'
```

**Future model collection only.** Set `QWEN4` to a local Qwen3-4B snapshot. The reference revision is listed in the environment guide. Never use a fixture directory for the model. First complete one Movies pair in a separate directory. Check the actual public prompts, printed item resolution, raw token paths, any passes or extra words, restoration records, conversation, dealer and rescue decisions. Record the cost. No outcomes justify changing prompts in the same panel.

```sh
python scripts/last_word/open_table.py collect --enable-inference --snapshot "$QWEN4" \
  --scope smoke --through play --device mps --hours 1 --out runs/open-v6-smoke
```

The following allocates a further seven hours. Real throughput is unknown. Within this command the full paired table comes first and its separate probes follow if time permits. The opening study is independent and uses its own scope.

```sh
python scripts/last_word/open_table.py collect --enable-inference --snapshot "$QWEN4" \
  --scope panel --through probe --device mps --hours 7 --out runs/open-v6-panel
python scripts/last_word/open_table.py audit --out runs/open-v6-panel
```

The first launch records a random seed unless one is specified. Resume with the same directory and command, providing a fresh time allocation. The manifest binds the seed, snapshot shard hashes, runtime, code, protocol, scope and cycle count. The timed collector reserves the smaller of ten minutes or 10% and checks between requests and sampled tokens. A single slow call can overrun. Real collection checks for at least 1 GiB free on the output volume at block admission. On macOS it also requires 5 GiB free on the swap volume before loading and 1 GiB between blocks. These are minimum checks. They cannot guarantee memory or disk availability inside a block. Budget expiry exits with status 2. A partially observed pair is never published. Checksum or source mismatches halt collection. A process lock excludes parallel writers.

Each complete pair is saved under `play/` with token traces, decisions, public events, provenance and both estimates. Each diagnostic is saved under `probe/`. The CPU audit reconstructs prompts, derived outcomes and estimators from the records. It cannot independently reproduce accelerator logits. It reports missing units and withholds a phase estimate until the entire prespecified phase is complete. Inspect `summary.json` after a normal or budget exit. Following a crash, rerun the audit to see which atomic records survived. A complete panel, even with a null result, is preferable to selecting favorable seats or stopping when a difference appears.
