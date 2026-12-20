# Can a model come to believe its own bluff?

**Design note · 13 December 2026 · no new model results.** Start with the [ordinary four-player table](table-first.md). This note specifies a controlled experiment on the four uninterrupted clues. It also gives a way to measure how the intervention changes the rest of the game.

The [companion simulation](after-the-word.md) moves the edit from the uninformed opener to the first informed respondent. That change tests whether later replies expose which model spoke, even when nobody reacted to its word. It also tests how the archived forecasts score if a clue is unreliable.

Suppose the Chameleon opens with *ocean*. The others say *rescue*, *journey* and *family*. The Chameleon guesses **Finding Nemo**.

There are at least three explanations. The other players really had Finding Nemo. The guesser was drawn to its own word. Or the opening word caused other people to say things that sounded like Finding Nemo, even on deals where the secret was something else.

**We can replay all three explanations.** Give the same players the same secret and change just the Chameleon's opening word. Then remove that word from a copy of the transcript and see if its influence is still readable in the other three clues.

## What the weights buy us

Use four isolated contexts with the same checkpoint, separate random streams and no shared private memory. Only text crosses seats. Sharing weights gives us a copy of each player's decision rule. For each word it actually says, we can reconstruct how likely that word was under every possible secret and the exact history visible at the time.

The players have no access to these calculations. The analyst can use the very same model in three different ways.

1. **As a speaker** it gives one word at a time.
2. **As a statistical model of the other speakers** it supplies the likelihood of the three replies under each of the sixteen secrets.
3. **As a player making a guess** it answers in the normal way. That answer can be worse than what the model's own speaking probabilities allow a listener to infer.

The central comparison is between 2 and 3. Access to the weights enables internal interventions. For the likelihood calculation alone, an interface returning exact probabilities under every required input and decoding rule would suffice. We can tell whether the replies contained little information or the guesser failed to use information that was available. Getting every score also makes it possible to separate a change in the speaker from a change in the listener.

## First experiment

The Chameleon goes first. Use the real Movies grid for the worked example and the [six transcribed grids](../../src/chameleon_active_design/full_chameleon_game.py) for development. In this diagnostic the referee deals uniformly over all sixteen printed items and keeps the lookup private. No public deck or roll can reveal a memorized table. This is a deliberate change from the physical-card baseline. Everyone still speaks once in order, repeats are legal and nobody questions anyone until all four words are out.

**Plant a lead unrelated to the secret.** On Movies let a fair coin select *ocean* or *cowboy* before the deal, associated in advance with Finding Nemo and Toy Story respectively. Force the Chameleon to use that word. Use both openings on every secret with equal weight. Keep coincidental matches. Choosing only false leads would itself reveal information. Never hand the guesser the target pair. Tell it truthfully that its first word was assigned independently of the secret.

**Let the table answer.** Give Player 2 the opening, Player 3 both earlier words, and Player 4 all three. They are informed, remain unedited and speak with their ordinary incentives. Call their ordered words R. Now make the following copies.

| What the informed players heard | What the final reader sees | Question |
| --- | --- | --- |
| Actual opening, then earlier replies | Opening and replies | What does the player conclude in the ordinary sequence? |
| Actual opening, then earlier replies | Only the three replies | Can the opening be recovered through other people alone? |
| Opening withheld from all three, prior informed replies still visible | Opening and replies | How strongly does the opening itself pull the answer when others could not react to it? |
| Opening withheld from all three, prior informed replies still visible | Only the three replies | Did the isolation actually work? |

Use identical reader templates across the two speaker conditions for each display. Explain the possible visibility manipulation in a shared instruction. Never mark which condition generated a given transcript in that comparison. A second diagnostic tells the reader the true hearing rule and compares it to the corresponding Bayesian calculation. A missing opening gets one constant placeholder. The analyst always keeps the true condition. The fourth cell must be independent of the randomized lead. Score it by reusing exactly the same response distribution for both leads.

**Take a private measurement immediately after clue four** in a disposable copy, before any discussion. Score every complete printed name and also record a free greedy guess. Continue the actual game from the untouched public transcript, with [open discussion, simultaneous vote and one last guess if caught](table-first.md). Never show the private answer. Later events add information. The exact calculation below ends at clue four. For actual games report catches, rescues per deal, escapes, points and changed outcomes. A final-guess improvement on caught tables alone is open to selection effects.

## An answer key computed from the players themselves

Fix a grid. Let s be the secret, a the opening and r the ordered replies. In a diagnostic with no hidden drafts and independent private randomness the likelihood of the three replies is

    L_s(r | a) = p₂(r₂ | s,a) p₃(r₃ | s,a,r₂) p₄(r₄ | s,a,r₂,r₃).

Each factor is the actual distribution used to speak. The listener with knowledge of the policies should put probability

    p*(s | a,r) = L_s(r | a) / Σ_x L_x(r | a)

on s, using the uniform deal. Sum over **all sixteen** names. A reply can be unsurprising after *ocean* yet surprising before it. Scoring the replies independently would miss this. With a hidden opening, average the likelihoods over the randomized opening distribution **before normalizing**. With hidden hearing condition, also marginalize the condition using its actual prior. With private drafts, marginalize each draft under that player's policy or abandon the exact claim.

Let q(s | a,r) be the guesser's normalized full-name score. With the same information available to both readers, expected log loss in bits separates exactly into

    E[−log₂ q(S | A,R)] = H(S | A,R) + E[KL₂(p* || q)].

The first term is uncertainty that remains even for a reader who knows the speaking policies. The second is the extra loss from using the model's answer distribution. Neither is a direct measurement of a hidden belief. Also report how much probability the model places on valid names before renormalization, all greedy answers and full-board accuracy. Reversals against a single rival are inadequate here, as the [day run](../../results/day_run/README.md) showed.

### The check that makes the bluff test possible

For any fixed opening a and any candidate film z, average over deals and responses generated under that opening. A calibrated posterior satisfies

    Σ_r P(r | a) p*(z | a,r) = P(z | a) = 1/16.

The first equality is the law of total probability. The second holds because the opener was chosen independently. No single game must end at 1/16. Strong evidence should move the reader a long way on individual deals. The requirement is about averages across the entire assignment. It fails if we retain only catches or select games on whether a lead was false.

Use the difference d = q(Finding Nemo) − q(Toy Story) as a prespecified diagnostic within the full sixteen-name distribution. For each cell above, define

    B = (mean d after ocean − mean d after cowboy) / 2.

Replace the words and names by the preregistered pair on each board. The zero benchmark applies to a reader who sees the opening and knows the hearing rule. If we sort trials by information hidden from the reader, even a calibrated reader can have a nonzero contrast. In those analyses use the corresponding marginalized benchmark below.

**Primary comparison.** Use the full display with the hearing rule disclosed. Compare B when the other players heard the opener with B when they did not. Both ideal averages are zero. A positive difference says that hearing the opener increased the guesser's average attraction to its assigned lead. Because the rule description also changes, require the effect to survive the common-template comparison before attributing the difference to the words returned by the other players. For the common template compute the Bayesian comparison under a 50:50 mixture of hearing rules. Subtract its corresponding contrast, which need not vanish within one hidden rule.

**Did it travel through the other people?** On the blinded display compute exactly the same contrast on d(q) minus d(p* blind), with p* blind calculated using the information actually shown. An observer denied a can make rational errors associated with the hidden a. Separately predict the opening from the three replies using their known likelihoods, marginalizing the secret. A positive signal in the replies is evidence of propagation. A positive excess over the blinded benchmark is additional directional distortion. A causal effect on word choice alone establishes neither a false belief nor a worse decision.

**What would disprove the story?** If the informed players echo the opening but the full reader's excess disappears, the reader dealt with that dependence. If only the full display moves, direct association remains a plausible explanation. If hiding the opening makes guessing worse, the opening may be useful context for interpreting what came next. In fact, independence of the opening and the secret gives

    I(S;R | A) − I(S;R) = I(S;A | R) ≥ 0.

A bluff carries no initial clue about the deal, yet remembering it can make later clues more informative.

## Replace the forced opening with a change inside one player

Change one seat for one turn. Restore its parameters, discard its cache and rebuild the final reader from a clean snapshot. The only thing the other players ever see is the word. Do this in stages.

1. **A weight intervention with a prior result.** Reuse the [eight archived Qwen heads and matched controls](one-point-protocol.md#6-the-parameter-intervention) at gain 2, then 0. Start with the Chameleon's first utterance only. This tests whether the edit changes what it says. An unsigned gain is not an instruction to think of a particular movie. If its opening distribution barely moves, the experiment has no leverage through that route.
2. **A targeted change in the same model.** In separate donor calls show Qwen one or the other randomly assigned movie as a potential association, never the true secret. Compare matched contexts differing only in that name. At the same neutral delimiter after the hint, extract their residual difference. Add opposite half-differences to the same position in the uninformed opener's neutral prompt, before the word is produced. Keep the donor text out of gameplay. Validate direction, layer and dose on development topics only. Require a shift toward the intended opening under both signs, versus no patch, same-state, wrong-name and norm-matched random controls. No first-stage effect means no claim about social transfer. An intervention can change associations without implanting a belief.
3. **A different model as donor.** Only after the same-model test works, try a Gemma-to-Qwen rotation and scale following [Cheng et al., Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key). Fit on separate entities, select layers on validation swaps and hold out all test topics. Use shuffled pairings, a wrong concept, matched norms and alternatives equally good on the training span. The [earlier test](../../results/last_word/README.md) lost to a shuffle on the private comparison. A good retrieval score cannot replace a successful intervention.
4. **Change the listener alone.** Reuse the exact same words and true speaker likelihoods. Run clean, doubled and zeroed readers. The first term of the log-loss decomposition must stay fixed. A change in the second term measures readout performance for fixed evidence. Cross opener setting with reader setting. Never edit all four copies together and call that a listener effect.

**Decisive isolation check.** Hold the emitted word fixed across the two opener interventions. With all later state rebuilt, downstream prompts and next-token distributions must agree up to the registered numerical tolerance. A remaining effect means a hidden route, cache reuse, leakage or a reproducibility problem. Stop and investigate. Conversely, restoring the edited word in an entirely clean game must reproduce its downstream consequences in distribution.

For a targeted donor, balance the randomized name Z independently of the true deal and estimate the effect by **assigned donor**, including times it failed to change the word. Average the hidden-opening likelihood over the actual opener distribution. Keep the donor hidden from every later reader. The forced-word experiment and the donor experiment answer different causal questions.

## How to do the accounting without sampling thousands of games

**Exact, restricted version.** Use one fixed four-word menu for a board, shown identically to every player, independent of the secret. For Movies a development menu could be *ocean, cowboy, rescue, family*. Verify single-token continuations with the actual tokenizer before freezing. A test card needs a broad enough menu to avoid forcing obviously inappropriate words. Retain repeats. Normalize the four next-token logits at temperature one with no truncation, no hidden drafts and full support. This defines a small stochastic game. It is an instrument for checking the calculation, not evidence of natural play.

For each first word cache the later players' probabilities under every secret at every possible prefix. The tree has 4 × 16 × (1 + 4 + 16) = **1,344 informed speaker contexts** per live board. The unheard-opening condition adds 16 × (1 + 4 + 16) = 336. Every first word has 64 ordered reply sequences. There are 256 four-word transcripts per board and 4,096 transcript-secret combinations. These counts exclude the opening policy, reader, voting, controls and validation. The forced comparison uses just two openings. All four support the later edit tests.

For any downstream score define V(a) as its expectation when forcing a, averaging the true secret uniformly and replies by their conditional probabilities. For an opening distribution b under intervention g,

    E_g[score] = Σ_a b_g(a) V(a).

The table can be reused for every intervention restricted to the opener. This gives more than a cheap comparison. If a weight change doubles the chance of one word, **we know exactly which continuations receive the extra probability**. For a differentiable gain its local effect is Σ_a V(a) db_g(a)/dg. Verify actual finite changes using the edited logits. The derivative need not predict a large edit. The formula assumes that only the first word crosses the intervention boundary. A changed listener needs its own V. Payoff estimates based on sampled discussion remain estimates.

An active designer may now ask which opening maximizes expected information about the secret in later replies, and which maximizes expected points including capture. Choose before observing the secret. Intentional use requires the actual player to pick valuable words on unseen cards. The optimum among four scored moves is only a reference for this game. Use the [existing information-gain routine](../../src/chameleon_active_design/active_design.py) with hypotheses equal to secrets and actions equal to ordered reply strings, converting nats to bits and checking its probability clipping against a log-space implementation.

**Open-language check.** Return to real cards, free one-word answers and ordinary discussion. For a controllable likelihood comparison use the turn-only, no-draft condition and sample the raw token stream from a specified distribution. Teacher-force the entire emitted sequence, including the native stop, at every alternative secret with identical decoding rules. Use true token log probabilities, not the first subword alone. The model must observe exactly what is scored. If multiple token paths produce the same public display, sum their probabilities or explicitly label the calculation a token-path diagnostic. Filters, retries, punctuation cleanup, hidden drafts, top-p zeros and failed completions change the distribution. A finite menu result does not automatically carry over. Report the ordinary complete-game outcomes even where no exact likelihood is available.

### Before any model run

- Check that each conditional distribution and the full tree sum to one, that averaging the informed posterior recovers the prior for each opening, and that direct summation and reweighting agree. A referee-forced echo adds zero conditional evidence. When later players cannot hear a, replies alone cannot predict it above chance.
- Reuse the [baseline pilot](table-first.md). Treat its five topic families as development. Lock each fresh board, menu, lead pair, actor template, numerical precision, independent unit, effect threshold, sample size and missing-data procedure before testing. Pair the two randomized leads within each topic. Choose the panel size from a development estimate of the SD of the paired topic contrast and a prespecified smallest effect. For planning at two-sided 5% and 90% power use approximately (3.24 × SD / effect)² independent topics, rounded up, then check coverage and joint requirements. No power estimate yet exists for this outcome.
- Use the directional contrast on the full display as the primary behavioral endpoint. Report both components and paired confidence intervals by topic. Test the common-template and blinded excess as ordered follow-ups. Also report log loss, full-board hit rate, changes in other names and actual points. Call a shift costly only if the relevant performance measure worsens. Preserve all board results, even ones with the opposite sign.
- Make the [earlier game checks](one-point-protocol.md#9-run-contract-for-the-implementing-researcher) for context isolation, seed routing, numerical restoration and resume mandatory for the corresponding interventions. No active adversarial search on evaluation topics. Use written decisions, never a retrospective menu that maximizes the effect.

## Why a hidden opener needs its own benchmark

Take just two equally likely films, Nemo and Toy Story, and two equally likely opening words, ocean and cowboy. The assignments are independent. A single informed responder says either water or land. These are invented probabilities to validate the estimator.

| Chance of answering water | Nemo | Toy Story | Average |
| --- | ---: | ---: | ---: |
| After ocean | .90 | .70 | .80 |
| After cowboy | .30 | .10 | .20 |

A reader who saw ocean and water assigns Nemo probability 9/16. After ocean and land it assigns Nemo 1/4. Averaged over replies, .80 × 9/16 + .20 × 1/4 = .50. The analogous mean after cowboy is also .50.

A reader who saw **only the response** assigns Nemo .60 after water and .40 after land. On the hidden ocean trials this averages .56. On hidden cowboy trials it averages .44. The apparent twelve-point separation is fully rational with less information. A test that declared those twelve points irrational would flag its own Bayesian reference. This is why the reader's information set has to travel with its score.

## Research context

[Gao et al., *Copies or Sources?*, §2](https://arxiv.org/abs/2610.06192v1) measure how much a known restatement changes a decision. In this game another player controls whether to repeat, so an echo can supply evidence. [Krishnamurthy on social learning](https://www.cambridge.org/core/books/abs/partially-observed-markov-decision-processes/multiagent-sensing-social-learning-and-data-incest/319E5628A9B382732A9B520163EC85CE) treats feedback of a participant's earlier actions. [Jaques et al.](https://proceedings.mlr.press/v97/jaques19a.html) use counterfactual actions to measure social influence. [Gelpí et al.](https://arxiv.org/abs/2507.03682) use LLM likelihoods in Bayesian inverse planning. [Karabag et al.](https://arxiv.org/html/2501.19398v2) already study strategic disclosure, sequential clues and steering in The Chameleon. The proposed test combines these questions in a single intervention with an independently assigned lead, a known path through other players and a reader-specific statistical reference. No priority claim follows from that combination.

## What a perfect imitator can hide

A separate control connects the opening experiment to the original question about speaking order. The argument uses standard [information-theory chain rules](https://ocw.mit.edu/courses/6-441-information-theory-spring-2016/184197ca5d5418da2415d37e929860b9_MIT6_441S16_chapter_2.pdf). The following is a derivation for this proposed game, not an empirical finding or a claim of a new information identity.

At a public prefix h, let q be the distribution over the secret after the earlier informed speakers. A Chameleon about to speak knows that all earlier speakers were informed. Let p_s be the informed player's next-word distribution given secret s and h. Let b be the Chameleon's distribution without access to s. Define m = Σ_s q(s) p_s. Assume common support and use base-two logs.

    Σ_s q(s) KL(p_s || b) = I(S; next word | h) + KL(m || b).

Proof. In every log ratio p_s(w)/b(w), insert m(w) in the numerator and denominator. The first log term averages to conditional information at this prefix. The second averages over m. This separates the evidence available to someone who knows the word from the difference a stranger can see in the next-word distributions.

**An implementable comparison.** Sample a hypothetical secret from q and have an informed copy of the same model produce a clue for that hypothetical secret. Its distribution is exactly m. It minimizes this average forward KL. An outsider without the real secret cannot tell from this next word alone whether an informed speaker or this imitator acted, conditional on h. An informed player still can have evidence because the word may fit the wrong secret. This is not a proof that the imitator maximizes points.

There is also a precise meaning to the danger of going first. Construct an analyst-only reference P₀ in which all four clue calls use the informed policy, without changing what anyone is told about the game. Let Pᵢ replace just speaker i by the imitator above. The informed policies after i are identical functions of the secret and visible prefix in both worlds. Only the factor for i differs.

    KL(P₀(S,H₄) || Pᵢ(S,H₄)) = I₀(S; Wᵢ | Hᵢ₋₁).

Here H is the public clue history and Wᵢ the word at turn i. Factor each joint probability into the same prior and four sequential likelihoods. All but the i-th likelihood cancel at a fixed history. Take expectation under P₀ and apply the preceding identity with b = m. Summing over the four separate replacement worlds gives I₀(S; H₄), at most four bits for sixteen items. This bound is an average under the all-informed reference. It is neither a limit on an individual clue's log odds nor a bound on the actual vote or the performance of arbitrary bluffers.

At the instant i speaks, the public prefix distributions coincide. Later informed words can expose an inconsistency with the real secret. For each subsequent turn t, measure KL(P₀(H_t) || Pᵢ(H_t)). It starts at zero through i and cannot decrease as more words are observed, by the KL chain rule. It can stay zero. For the last speaker it is exactly zero throughout the clue phase. Votes, private information and discussion can still expose that player.

A two-secret example makes the distinction visible. Informed players independently say the word corresponding to the secret with probability .9 and the other word with probability .1. Both secrets are equally likely. The first speaker's word is a fair coin in either world. Two informed words agree with probability .9² + .1² = .82. With the first speaker replaced by the imitator, the first two agree with probability .50. An outsider distinguishing these two equally likely worlds by guessing “both informed” on agreement succeeds 66% of the time, up from 50% after the first word. This comparison concerns two possible histories, not an actual four-way vote.

This gives a sharp control for the live study. **Can the next player give away your bluff even when you sounded statistically perfect on your own turn?** Compare that later evidence across seats with the real agents' accusations. The reference uses the same four-word tree with the sixteen extra informed calls at the root and the corresponding bluff calls where needed. Use identical prefixes for reference and replacement, with all players prompted as in the normal game. No all-informed transcript is counted as a legal game.
