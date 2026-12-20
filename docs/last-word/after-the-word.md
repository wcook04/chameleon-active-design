# Can the table give away a player who has finished speaking?

**Research design and CPU checks · 13 December 2026**

[Reproduce the calculations](#reproduce-the-calculations) · [What the literature already covers](#what-the-literature-already-covers) · [First model experiment](#first-model-experiment)

The Chameleon opens with *ocean*. The next player knows the film and says *rescue*. Imagine that two copies of a model say *rescue* equally often across the entire Movies card. The first mostly says it for *Finding Nemo*. The second mostly says it for *Toy Story*. From that single word you cannot tell them apart. Then someone says *cowboy*.

**A later player can reveal which model spoke earlier without ever reacting to it.** Both informed players saw the same secret. The later clue changes what the earlier clue means to an observer. This gives us a test that keeps two questions separate.

1. Did the other players change what they said because they heard *rescue*?
2. Did hearing their answers help us tell which version of the player said *rescue*?

The example is invented. We have run the mathematics on synthetic speakers and rescored the [archived Qwen reader](../../results/day_run/README.md). No model has played this new experiment. The practical aim is to find out **when changing the same eight heads helps a model read the table and when it makes the model too willing to follow a clue**.

## What the saved forecasts already tell us

The old study gave a fourth-seat Chameleon three authored clues. For each roll two hidden code cards specify different possible answers. One clue changes between the two histories. The model scores all sixteen names. It never sees the analyst's pair.

Consider a hypothetical source that gives the cue associated with the true member of the pair with probability *t*, and the other cue otherwise. The two possible secrets have equal prior probability. Keep the common words, the prompt and all saved scores fixed. Under this symmetric rule the chance that the cue-indicated item is actually right is also *t*. At ½ the changing clue supplies **no** information about which member was dealt. The remaining words and the board are still present.

| Probability the indicated item is right | Unedited loss | Doubled loss | Change in loss | Unedited top choice correct | Doubled top choice correct |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100% · original scoring | 2.305 | 1.392 | −0.913 | 65.00% | 77.50% |
| 75% | 4.076 | 3.931 | −0.145 | 50.63% | 60.63% |
| 50% · uninformative cue | 5.847 | 6.470 | +0.623 | 36.25% | 43.75% |

Loss is in nats, lower is better. Each of the five families receives equal weight in both columns of each comparison. The original pooled counts are 33/48 and 38/48. If every answer key is reversed, the respective counts are 4/48 and 5/48. These are the endpoints of the same linear calculation. Fractional rates describe expectations under the specified mixture. No new trials are added.

For each forecast let *u* denote the indicated name, *v* its rival and *q* the probability over all sixteen names. The expected loss is

    −t log q(u) − (1−t) log q(v)
        = −log q(u) + (1−t) log[q(u)/q(v)].

The second term uses exactly the [paired contrast already measured](../../scripts/last_word/day_results.py). Averaging across families, the change from doubling the heads is

    Δloss(t) = −0.912971 + (1−t) × 3.071517 nats.

**With common reliability and equal topic weights, the forecasts cross at 70.28%.** Equal prompt weights give 75.73%. The 50% penalty is a topic average and can reverse on individual prompts. Below the equal-topic crossover, the edit still picks the right name more often in expectation, while assigning probabilities that score worse. The improvement in expected accuracy is (2.5 + 10 × *t*) percentage points.

We can tell where the penalty came from. The mean probability assigned to the two plausible names *together* rose from 72.46% to 82.15%. At 50% reliability, the loss for getting into that pair improved by 0.659 nats. The loss for dividing probability between its members worsened by 1.282 nats. The net penalty was 0.623 nats. The player can get better at narrowing the field and worse at deciding how strongly to back the remaining favorite. The pair cost is the mean of −log[q(u) + q(v)], computed before averaging.

The crossover depends on the items. It is 60.39% for the early cue and 76.41% for the late cue. Omitting one topic at a time moves it from 61.39% to 85.47%. The Musicals subset favors doubling throughout the interval. At 50% the loss penalty survives every single-family omission. Order here means the position of an authored cue. These data do not vary who heard a real clue or whether anyone was bluffing.

This is a post-hoc **sensitivity analysis**. We did not measure natural reliability, tell the old reader how reliable the cue was, or observe it adapting. Only two answer keys have support under the hypothetical rule. An uninformative source drawn uniformly over all sixteen secrets would be a different analysis. The threshold belongs to these saved forecasts. It is not a universal setting for a player.

## An exact simulation that makes the distinction visible

The [enumerator](../../src/chameleon_active_design/clue_channel.py) fixes a blind opening and considers sixteen equally likely items. Each item has a group and an index within that group, both numbered 0 to 3. The replies use four symbols each. This is a deliberately artificial code for checking the experiment.

- A fair coin chooses which version of **Player 2** speaks. One reports the correct group 90% of the time and its paired neighbor 10% of the time. The other reverses those odds. Groups 0 and 1 are paired, as are 2 and 3. Either player uses each word exactly 25% of the time.
- **Player 3** copies that word with probability *c*. Otherwise they report the true group.
- **Player 4** reports the index inside the group. Nobody speaks twice. The observer knows the policies and the opening, but neither the secret nor the coin.

| Player 3's policy | Identify version after P2 | Identify version after P4 | Effect of P2's word on later replies¹ | Extra evidence about version | Guess item after P4² |
| --- | ---: | ---: | ---: | ---: | ---: |
| Always copy | 50% | 50% | 2.000 bits | 0.000 bits | 50% |
| Copy half the time | 50% | 70% | 0.799 bits | 0.172 bits | 75% |
| Always give fresh evidence | 50% | 90% | 0.000 bits | 0.531 bits | 100% |

¹ Randomize the word heard by later players uniformly at each secret and measure how much the joint suffix tells us about that assignment. ² Best single guess with the version hidden. All numbers sum over the exact tree. They are population quantities for these invented policies, without sampling uncertainty.

With perfect copying the word has maximal influence on what comes next, yet the observer learns nothing more about who said it. With fresh evidence Player 3 ignores the word entirely. They reveal the true group, so an observer identifying the version from agreement succeeds 90% of the time. Neither extreme requires an agent to understand another agent's intentions.

## What the weights let us measure

Hold the grid and opening fixed. Write *E* for the randomized model version used only at seat 2, *S* for the independently dealt secret, *B* for the second word and *H* for the transcript through the current turn, including *B*. Let *C* and *D* be the next two words. The exact joint law in the controlled game is

    P(e,s,b,c,d) = (1/32) p₂(b | e,s) p₃(c | s,b) p₄(d | s,b,c).

The opening is an input to every kernel. Every participant has a separate context. Later policies can respond arbitrarily to the visible history. They receive no private information about the edit. Assume these are complete conditional laws, with independent private random draws and no omitted common cause linking *E* to the suffix given *S* and *B*. Under that assumption the later replies are independent of *E* conditional on the secret and the second word. Hiding the version label alone would be insufficient.

**How much more can the other players reveal?** By the [chain rule for information](https://ocw.mit.edu/courses/6-441-information-theory-spring-2016/184197ca5d5418da2415d37e929860b9_MIT6_441S16_chapter_2.pdf), for every prefix from seat 2 onward,

    I(E ; H) + I(E ; S | H) = I(E ; S,H) = I(E ; B | S).

The first equality expands joint information. For the second, later words add nothing once *S* and *B* are known, and *E* was assigned independently of *S*. The right side is fixed after one turn. The first term measures what a public observer can tell about the edit. The second is exactly the reduction in optimal expected secret log loss, in bits, from disclosing which version spoke. Each additional bit a public observer learns about the edit removes a bit from that remaining value of disclosure, **on average**. A particular surprising word can still raise uncertainty on one transcript.

This gives an inexpensive early check. The most the two later players could contribute is

    I(E ; B | S) − I(E ; B) = I(E ; S | B).

It takes only the two seat-2 policies to compute this ceiling. If the edit only changes word frequencies in a way already visible to outsiders, the ceiling can be zero. A positive ceiling permits later discovery. It does not guarantee it. The identity uses standard information theory. The empirical question is how much of that ceiling real speakers reveal.

**Two different control games are necessary.**

1. **Redraw Player 2's secret.** Give this player an independent uniform item in place of the real one, with the same opening and version. For each version this preserves the exact distribution of its words. Later players still receive the true item and hear the actual word. The later gain in identifying the version must now be zero. They can still be deeply influenced by that word. In the finite calculation average the second-seat policy over all sixteen items. Do not force the replacement item to be different.
2. **Redraw what later players hear.** Keep the second word on the observer's transcript. Independently draw a substitute from the 50–50 mixture of the two policies at the *same true secret*. Let both later players hear the substitute and generate their replies in order. Average over the substitute. This retains the distribution of the joint suffix at that secret while breaking its dependence on the actual second word. The observer can still learn about the edit by comparing evidence about the common secret. The difference from the live condition measures the effect of this particular rewiring on discovery. It can have either sign.

In the half-copy example the live gain is 0.172 bits. The same-secret replay retains 0.119 bits. Their difference is 0.053 bits. The independent-secret control gives zero. It would be wrong to attribute all 0.172 bits to the later players reacting.

## First model experiment

**Begin with the [four-player table pilot](table-first.md).** Use a physical-card deal, dealer first, clockwise one-word turns, legal repeats and no interruption. Let discussion start only after all four clues. Vote simultaneously, use the dealer for ties and allow the caught Chameleon one guess. Preserve the [printed rules](https://www.sutherlandshire.nsw.gov.au/__data/assets/pdf_file/0037/77887/Chameleon-rulebook.pdf) as the reference. The two-ballot replay is a separate discussion variant. Do not require a voting model to pass before measuring the information in four words.

**Controlled diagnostic.** Use the six transcribed cards for development only. Fix the Chameleon at seat 1, without telling the others who it is. Draw its lead independently of the secret. For the diagnostic use a uniform private item lookup, no public dice, no drafts, and a small frozen vocabulary of four legal words per turn, identical across versions and secrets. Those restrictions permit exact enumeration. They are changes to the retail game. Include repeats by using the same vocabulary throughout. The forced opening may be one of the four words. Choose the vocabulary from development data or a blind card-level procedure and freeze it before seeing evaluation outcomes.

1. **Edit one speaker for one word.** Compare unmodified Qwen3-4B with gain 2 on the [eight archived output-projection head slices](../../scripts/last_word/v3_common.py) at seat 2 only. Restore and check the model before scoring later speakers. Repeat with gain 0 and the 19 frozen layer-matched gain-2 groups. Never leak the edit, version label or seed to another player. Rebuilding the same transcript must give identical downstream logits within the predeclared tolerance.
2. **Cache the response tree once.** Score whole allowed words through the native turn end. Normalize the four complete scores and sample from that categorical law if playing a round. Do not use a different constrained decoder for gameplay. Use one canonical token sequence per accepted word in this variant. Preserve raw scores and menu mass. Conditional on one lead, 32 seat-2 contexts plus 64 seat-3 and 256 seat-4 contexts give 352 contexts. Gain 0 and 19 additional edits cost 320 more seat-2 contexts. All later likelihoods are reused. These are context counts, not timing estimates or single-token forward counts.
3. **Primary diagnostic.** For each opening report the later increase in public edit information, in bits, with the two controls above, the available ceiling and the actual best classification accuracy. Report the raw difference from the same-secret replay as a separate signed contrast. A positive increase alone is guaranteed to be possible by accumulating observations. An interesting result needs magnitude relative to matched edits and new boards. Under identical policies the increase is zero. A negative increase beyond roundoff indicates a broken calculation.
4. **Cross the reader independently.** Score the same finished transcripts with clean and doubled Chameleon readers, without disclosing *E*. Use all sixteen complete names, a separate greedy guess and [the policy-aware posterior](returning-bluff.md#an-answer-key-computed-from-the-players-themselves). If *E* is hidden, average the likelihoods over it before normalizing. For diagnosis, also compute what an ideal reader told *E* could gain. All scores are private, before discussion, on every deal.
5. **Return to free play.** Let the opening vary, restore authentic deals, private thinking time, unrestricted single words, discussion, vote and rescue. Preserve the clean table as a baseline. Use independent contexts and role rotation. Report escapes, caught-and-correct rescues and points per deal. A rise in diagnostic information need not increase points. Only the actual final guess can rescue a caught player.

For the reader comparison let Lᵢⱼ be log loss when version *i* supplied the second clue and reader *j* guessed. Use 0 for clean and 1 for doubled. The matched advantage is

    (L₀₁ − L₀₀) + (L₁₀ − L₁₁).

Both parentheses must be positive to say each reader works better on its own version. Report the two terms separately. Row-specific uncertainty cancels. A positive sum alone can arise from a general reader improvement of different sizes. Also test temperature-only changes, norm-matched edits, and word length, frequency and exact-copy effects. Repeating a decoder advantage across fresh boards would support selective compatibility. It would not establish collusion or a learned private language.

### Let a player choose an experiment

Use the Chameleon's legal opening word as the action. On development tables rank openings separately by expected secret-guess accuracy, public edit information after the replies, and the increase over the second word alone. Those objectives can select three different words. Only the first directly serves the Chameleon's guess. The latter two are questions for the experimenter.

For a held-out test, freeze a rule learned on development topics that picks a single opening from the public grid and legal menu. Compare against uniform choice and the best fixed rule learned at the same cost. Reveal neither the actual secret nor the test table's full policy tensor to the chooser. An optimizer with access to all exact test distributions is a retrospective upper bound. Count every call used to estimate its probabilities. For a deliberate play test, publicly swap which of two equally plausible openings elicits a reliable later clue, keeping the secret distribution fixed. Test whether the player switches choices and earns more points. Repeat with action-independent replies. An informative accident is insufficient evidence for strategic probing.

### What would make us stop?

- If the archived edit has effectively no conditional effect on speaker probabilities, report that boundary. Keep the reader reliability study. Do not search the test set for better heads.
- If the known-secret information is positive but nearly all of it is already public at seat 2, report a visible wording change. If a large gap remains and later players reveal little of it, investigate copying and the remaining uncertainty about the secret.
- If a later effect survives independent redrawing of the second player's secret in the exact tree, investigate information leakage or inconsistent likelihoods before drawing conclusions. If the same-secret replay retains the full live effect, shared evidence can account for that magnitude.
- Freeze the primary effect size of interest, topic count, menu rule, numerical tolerances and analysis before new topics. Estimate variance from development topics. Analyze paired differences by independent topic, keeping all leads, seats, histories and seeds inside topic. Weight topics equally, retain zeros and report uncertainty and matched-control ranks. The sixteen cells and all leaves of an enumerated tree are not independent samples. Six known cards from five families cannot establish broad generality.

## Reproduce the calculations

With the [CPU environment](../../REPRODUCE.md), run

~~~sh
python scripts/last_word/clue_channel.py
python -m unittest tests.test_clue_channel
~~~

The [command](../../scripts/last_word/clue_channel.py) audits the original day files, prints the hypothetical reliability analysis and then the separate invented game. It makes no model calls or writes to the saved run. The [tests](../../tests/test_clue_channel.py) recompute losses from the original sixteen probabilities, check random games against the repository's [information-gain routine](../../src/chameleon_active_design/active_design.py), and check the copying, independent-secret and crossed-reader cases.

For a future estimated table use `python scripts/last_word/clue_channel.py --table table.npz`. Each file represents one grid and opening. Supply arrays of normalized probabilities with the axes below. Use the same word ordering everywhere.

| Key | Axes in order |
| --- | --- |
| `second` | version (2), secret, word B |
| `third` | secret, B, word C |
| `fourth` | secret, B, C, word D |
| `readers` (optional) | reader version (2), flattened transcript in B/C/D order with D fastest, secret |

The two readers must have strictly positive probabilities. Do not silently clip logits to pass validation. Enumerating all leaves is exact for the supplied probabilities. An estimated table still has estimation error. The simulator cannot certify that the model was isolated correctly when collecting those tables.

## What the literature already covers

[Karabag, Sobotka and Topcu, §4.2 and Figure 3](https://arxiv.org/html/2501.19398v2#S4.SS2) already give a strategy in which later players react to an incompatible clue and the Chameleon can learn from that reaction. Their [§5.3 and Table 3](https://arxiv.org/html/2501.19398v2#S5.T3) also steer informed speakers and compare different guessers. [Sobotka et al., Appendix A.4](https://arxiv.org/html/2605.00226v2#A1.SS4.SSS0.Px6) already use the model's own clue probabilities under candidate Chameleon identities. [Ashok et al., Appendix A.3](https://arxiv.org/html/2610.02542v1) model continuations after an informed first speaker in a three-player game with an external judge.

The narrower question here is whether later unedited speakers expose a single hidden intervention, how much of that evidence survives when they cannot react to the actual word, and whether the same intervention changes the reader's ability to use their clues. [Further sources and the controls they motivate](../related-work.md#sequential-play-and-source-reliability) include the attached study of copied evidence. This is a proposed comparison. The search does not establish priority.
