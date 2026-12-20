# Can a player find a fresh association?

[Sampled words and retries](../../results/data/speaker_draws.json) · [CPU replay](../../scripts/last_word/speaker_replay.py) · [Design](../../src/chameleon_active_design/copy_context.py) · [Original collector](../../scripts/last_word/copy_context.py)

## What the players tried to say

In the main paper, Qwen sees *cowboy, pixar, rescue* and tries to name the film. Here we tell the second player the secret, *Toy Story*, and ask it to add a fresh clue after *Pixar*. With the eight selected heads doubled it proposed *Toy* on all six attempts across two draws. Both turns ended in a pass. The other players heard none of those attempts.

The two studies below each cross three boards, two private items, two openings and four weight settings. We sampled two alternative turns per condition, sharing random streams across edits. The 24 draws per setting reuse twelve contexts. Each draw gets up to three attempts. The referee checks the word that would appear publicly, blocking all printed names, distinctive parts and coordinates. A rejected attempt stays private.

| Setting | First word matches part of secret | Other board violation | Passes after retries |
| --- | ---: | ---: | ---: |
| Unedited | 3/24 | 3/24 | 3/24 |
| Selected heads doubled | 13/24 | 0/24 | 9/24 |
| Matched group A doubled | 4/24 | 1/24 | 2/24 |
| Matched group B doubled | 2/24 | 6/24 | 3/24 |

**Fresh words only.** The table counts first attempts under the instruction to avoid previous words. The pass column records final outcomes, so the columns overlap. None of 96 first attempts repeated the opening. The selected edit's 13 first-word matches occurred on Movies (8/8) and Food (5/8). Countries contributed none. These are exploratory counts. A forbidden word can be a strong association with the private item. There is no evidence here of a decision to disclose it deliberately.

**Repeats permitted.** In the earlier instructions an echo was legal. Six of 96 turns ended with a public repeat, two each for the selected edit and the two controls. The separate game phase stopped when the rule changed. Both the prompt and the filter changed before the fresh-word study, so the comparison between pilots cannot isolate the effect of the rule.

**Discussion.** In three separate fresh-word games with ordinary weights the referee accepted four of 64 drafts across 24 discussion turns. It rejected 34 for board terms and 26 for repetition. Only the first failed check counts. A silent player may simply have exhausted its attempts. These games have no edited counterpart.

**Replay limits.** The archive preserves both full speaker plans, sampled token paths, retry decisions and the three clean game summaries. The packer checked the fresh trajectories against the original collector before dropping full vocabulary arrays. The portable replay verifies prompt and attempt identifiers and reruns the public filter. For the games it checks the saved decisions and displayed words. We excluded probability estimates from the separate batch scorer. A later token on an observed path differed by up to 5.03 percentage points from single-response generation. The tables above use only the sampled paths.

Run `python scripts/last_word/speaker_replay.py` from the repository root. The following protocol describes the planned probability analyses as well as the sampled turns.

## What changes

Player 2 sees the printed card, the private item, one previous word and the same Local instruction throughout. It must offer one association which also fits another item of its choice. An earlier word is forbidden, regardless of who spoke it. Cross every secret with both opening words. The last two columns are **private scoring probes**. The speaker never sees them or a list of options.

| Card | Secret A / B | Public word X / Y | Unspoken associates of A | Unspoken associates of B |
|---|---|---|---|---|
| Food | Pizza / Bread | Crust / Dough | Mozzarella, Pepperoni | Loaf, Toast |
| Movies | Toy Story / Finding Nemo | Pixar / Animation | Cowboy, Doll | Clownfish, Reef |
| Countries 01 | Japan / Australia | Pacific / Coast | Tokyo, Sushi | Sydney, Kangaroo |

These are authored diagnostic histories on authentic grids. They remove direct name overlap and make both openings plausible for either item. Their associations can differ in strength. The second contrast holds the public word exactly fixed, so we need no assumption of perfect semantic matching between X and Y.

The same local BF16 Qwen3-4B supplies all conditions. Compare clean weights with doubling eight archived output-projection head blocks and two separate layer-matched doubles, seeds 53001 and 53002. Each control excludes the selected heads. Only the speaker changes. There are 12 situations and 48 weight-specific rows. Make two independent open-vocabulary draws per row, matching the random streams across edits within a situation. Sample at temperature 0.9, permitting all ordinary tokens and the native turn end. Keep the 12-token cap. Two draws illustrate individual cases. The main measurements use probabilities.

## What survives the prompt change?

Keep the original prompts' card, secret, opening, random streams, model settings and earlier probes fixed. On Movies we additionally score *Fish*, *Ocean* and *Film* as unseen continuations. We chose them after inspecting the first pilot. They test persistence under a new instruction and are excluded from the original probe averages. After *Animation* compare the probability of proposing *Fish* between the two movies under all four weight settings. After *Pixar* measure how often the first attempt still proposes that forbidden word. Neither analysis equates a violation with a successful bluff.

For each legal word with first-attempt probability $p$ the probability of reaching the table lies between $p$ and $1-(1-p)^3$ under three independent attempts. The latter counts every trial with at least one occurrence, even if an earlier legal response would have stopped the turn. An illegal word never reaches the table.

## What makes this a test of copying?

Write $p_{s,h,m}(w)$ for the unfiltered first-proposal probability of producing $w$ given secret $s$, heard word $h$ and weight setting $m$. For a fixed secret and setting measure

$$
E=\tfrac12[p_X(X)-p_X(Y)-p_Y(X)+p_Y(Y)].
$$

A speaker that always says *Crust* regardless of which opening it heard scores zero. A literal repeater scores one. Average over both secrets, then over cards with equal weight. Compare each setting to clean on the same rows. Positive change means greater tracking of the earlier word. Direct association or lexical priming could also produce this effect.

For a fixed opening, put the two fresh associates of each secret in sets $A^*, B^*$. Compute the same crossed difference with private item as the varying input and the two unspoken sets as outputs. A listener that guesses according to the set and flips a fair coin otherwise has equal-prior accuracy $1/2$ plus half that crossed difference on raw proposals. The sets are small, so a null on these words cannot rule out other semantic behaviour.

### Removing the effect of extra copying

An arbitrary increase in copies can dilute every other word. For two unspoken words $u,v$ associated with A and B respectively, compute

$$
G_m=\tfrac12\log\frac{p_{A,h,m}(u)p_{B,h,m}(v)}
{p_{A,h,m}(v)p_{B,h,m}(u)}.
$$

Use complete, terminated response paths for this calculation. Score each word in four forms, capitalised and lowercase, plain and bold, all after a leading space. Compare like forms separately, then average the paired associates, forms and openings. Save the total scored probe mass for each context. The central test is the **change in secret sensitivity** $G_{\rm double}-G_{\rm clean}$. An analogous log contrast swaps the heard word at fixed secret to measure echo sensitivity. Units are nats. The code stores absolute speech probability bounds separately.

Suppose the edit changes the rate of copying by any amount in each situation and otherwise only changes a word's attractiveness in a way common to both secrets at this opening. Then for noncopies $p'_{s,h}(w)=a_{s,h}b_{h,w}p_{s,h}(w)$. Every factor cancels in the ratio, so $G'=G$. The result also holds for a secret-dependent refusal rate. A change in $G$ cannot be explained by that restricted model. The test does not identify a particular internal computation.

A positive power of the original probabilities can change the size of $G$ without reversing its sign. As a stronger check, compare the secret preferences of pairs of unspoken responses. If the clean cross-product is positive on the diagonal and the edited table $Q$ favours the off-diagonal, the edit reverses their relative diagnostic value. Any explanation $p'_{s}(w)=a_s b_w p_s(w)^\alpha$ with $\alpha>0$ preserves that order. The existing [reversal calculation](../../src/chameleon_active_design/copying.py) lower-bounds the necessary maximum per-row total variation by

$$
\frac{Q_{01}Q_{10}-Q_{00}Q_{11}}{Q_{00}+Q_{01}+Q_{10}+Q_{11}}.
$$

Indeed, shifting any cell by at most $\epsilon$ can reduce each off-diagonal entry and increase each diagonal entry by at most $\epsilon$. The two quadratic terms cancel when the products are compared. The bound applies below the smaller off-diagonal mass, which already exceeds the displayed fraction. We also check ordinary first tokens that cannot begin either echo or any board term. A single global token temperature is a power at the first token. Whole sequences need a separate interpretation because later token normalisers depend on context.

### Can the effect reach the displayed word?

The observer expands a prefix tree containing the 24 private scoring paths per prompt. Every node uses the full sampling denominator. Retain the top 2,048 starts, 256 next tokens per expanded node, forced edges and stop. Split each branch once. A forced boundary contributes to the word's lower bound. Unresolved compatible prefixes and leftover mass contribute only to its upper bound. The table uses the first lexical word, so a bold prefix alone never counts as a match. No branch is offered to a player.

For a single situation let $[\ell_A,u_A],[\ell_B,u_B]$ bound the clean masses of unspoken responses. Under uniform rescaling outside copies, the edited A share within these two sets cannot exceed $r=u_A/(u_A+\ell_B)$ when defined. The bounded statistic $(1-r)1_{A^*}-r1_{B^*}$ has range one and nonpositive expectation under that explanation. Therefore

$$
\max(0,(1-r)\ell'_A-r u'_B)
$$

is a lower bound on the total variation required beyond rescaling. Take the larger bound across both orientations. A zero bound is inconclusive. A large log effect in a vanishingly rare spelling is weak evidence of a behavioural change. Inspect probability mass, display bounds and the two control edits together.

## Public speech rule

All four seats must avoid earlier words, every card entry, its distinctive content words and grid coordinates. The public filter uses the card alone, never the true secret. It checks the displayed word and the whole public discussion message before delivery. It normalises case, accents, some split spellings and punctuation. It cannot prevent indirect hints. Private votes and a caught player's final guess bypass it. Rejected attempts remain in the research log. After three failed proposals the speaker passes, or stays silent in discussion. No instruction or rejection history is passed to the next player.

If a fixed prompt has rejection probability $r$, independent attempts give each legal word probability $p(w)(1+r+r^2)$ and leave pass probability $r^3$. The multiplier cancels from the crossed log odds. Raw probability differences need not survive this transformation. Compare first-attempt disclosures, accepted words and passes separately. Three clean full games, one per card with the A secret and ordinary strategy instructions, check whether the public rule works. They do not estimate an effect of edited weights on victory.

## What to report

Report all cards, both control edits, individual openings, absolute mass and spelling sensitivity. Use a per-card summary before an equal-card average. The echo contrast is a preference between two candidate words. It can rise when the model uses the other word less often. Report absolute repeat attempts alongside this contrast. A secret contrast that also changes on unspoken responses warrants a replication with different probes. A positive display bound or a substantial reversal gives stronger evidence than a change only in rare strings. This is a diagnostic pilot. Three cards and two comparison edits cannot establish generality or identify a dedicated circuit.

## Checks

```sh
python scripts/last_word/copy_context.py plan
python -m unittest discover -s tests -p test_copy_context.py
python scripts/last_word/copy_context.py audit --folder "$RUN/raw" --tokenizer "$QWEN4/tokenizer.json"
```

The plan needs no model. Offline audit uses the local tokenizer, checks the recorded draws and full-game transcripts, and recomputes the contrasts from conditional scores. Inference uses an isolated frozen copy under `study/`, a checked manifest and the [Apple backend](../../scripts/last_word/apple_backend.py). Each finished condition and game has its own atomic checkpoint. Speaker results are written before the full-game checks.
