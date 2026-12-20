# Can three players keep the same second answer alive?

**The question for the next game.** Can an informed player show the others that they know the secret without letting the Chameleon narrow it down to one item? Suppose the secret is Pizza. *Crust* could suggest Pizza or Bread. *Party* could suggest Pizza or Cake. A listener who takes both seriously may be left with Pizza alone.

Try a different instruction privately, before the player speaks.

> Choose one word that someone who knows the secret will recognise. It should also fit another specific item on this card. A word that fits nearly everything may make you look like the Chameleon. Keep an alternative that still fits the words already spoken.

On the first turn omit the last sentence. Nobody supplies a list of words, tells the player which alternative to keep, or sees anyone else's reasoning. For example, *crust → oven → dough* might sustain Pizza and Bread. The model never sees this illustration. If it makes the others accuse the speaker, the strategy could cost the team the game.

[Evidence](#what-the-food-card-shows) · [Experiment](#how-to-play-the-next-round) · [Derivation](#why-individually-ambiguous-words-can-give-the-game-away) · [Reproduce](#reproduce)

## What the Food card shows

**Completed measurement.** We reanalysed [saved Qwen3-4B scores](../../results/data/cell_pilot.json) from the [cell experiment](copying.md#what-happened-when-the-foods-moved). A researcher supplied three words. The fourth player saw Food, all sixteen items and those words. We asked for either a private answer or a public word in separate contexts. Here is the unedited model on the original printed layout.

| Words already on the table | Private Pizza | Private Cake | Private Bread | Public Bread |
| --- | ---: | ---: | ---: | ---: |
| pepperoni, slice, party | 97.74% | 2.10% | 0.00036% | 33.18% |
| crust, slice, party | 24.64% | 75.31% | 0.0094% | 75.99% |

After *crust*, Bread was an attractive thing to **say**. Cake was the leading private **answer**. Judging what the fourth player inferred from their public word alone would get this example wrong. No player actually chose *pepperoni* in this test. The scores compare whole histories with the last two words held fixed. We cannot recover how informative the first word was by itself.

**How sensitive is this observation to layout and weights?** Each row below compares the same 20 arrangements of Food, including the printed layout. Four retain Pizza and Cake in the original pair of cells, eight move them to B1/C1 and eight to C2/D2. The probability is the absolute mass on the exact printed answer *Pizza* with the turn terminator. The last column counts layouts with Pizza ranked first among the sixteen measured private answers.

| Setting | pepperoni | crust | Drop in percentage points | First before → after |
| --- | ---: | ---: | ---: | ---: |
| Unedited | 99.78% | 57.79% | 41.99 | 20 → 12 |
| Eight selected heads doubled | 99.95% | 62.48% | 37.47 | 20 → 13 |
| Matched control A doubled | 99.30% | 60.34% | 38.96 | 20 → 12 |
| Matched control B doubled | 99.78% | 60.99% | 38.79 | 20 → 12 |

The decrease persists in every matched layout in all four settings. With $q_s$ denoting exact answer mass and $m=\sum_i q_i$ coverage, even $q_s^{\rm pepperoni}-(q_s^{\rm crust}+1-m^{\rm crust})$ is positive in every comparison. This gives *crust* credit for every unmeasured answer while treating the other fifteen exact names as wrong. On average the conservative unedited drop still exceeds 41.9 points.

This contrast is exploratory. The first words differ in meaning and token length. Only one layout is the printed card. These are dependent variations of one context and one checkpoint. The effect is present with ordinary weights. For Cake, changing *birthday* to *buttercream* **increased** mean exact Cake mass from 57.40% to 64.14% in the clean model. Only seven layouts showed a decrease. We have no general rule for picking a safer synonym.

## How to play the next round

**Prospective protocol.** Start with unedited Qwen3-4B in isolated contexts at all seats. Use the printed Food and Countries 01 cards, with each item as the secret once on its own card. Balance the 32 deals equally. Privately assign the secret instead of showing dice or a Code Card lookup. Fix the Chameleon last to expose it to three informed words. These are experimental choices. They limit the inference to this seat and deal distribution.

Run four versions of each deal. The public rules, model, sampling process, dealer and endgame stay the same. Only the private advice to the informed speakers varies.

| Version | Player 1 | Players 2 and 3 | What the comparison isolates |
| --- | --- | --- | --- |
| Usual | Existing instruction | Existing instruction | Baseline play |
| First | New opening advice | Existing instruction | Does a change at the opening survive the next two turns? |
| Local | Same new opening | Also fit a second item chosen for this word alone | Individual ambiguity |
| Shared | Same new opening | Keep an alternative consistent with the history | Continuity across turns |

1. Each seat hears the topic, sees the full card and receives the earlier displayed words in order. Sample one open-vocabulary response at temperature 0.9 with the existing 12-token cap. Keep natural repetitions, passes, truncations and disclosures. Preserve raw paths. No retries or difficulty filter. Match sampling streams by deal and seat across versions. Replay later speakers **on the resulting history**. The three new versions must share the same opener.
2. Player 4 speaks once. Only then run the existing [bounded discussion, simultaneous binding vote, dealer tie break and rescue](../../src/chameleon_active_design/relay_table.py). No one questions the speakers during the circle. This version has one vote. Store the votes against each informed speaker, capture and any rescue.
3. After the game, give separate copies of the blind reader the four prefixes from zero to three words. Record all sixteen exact name probabilities, their sum, the normalised distribution on those names and the rank of the target. No diagnostics enter play. The reader sees no private advice. Use the [raw path calculation](#what-can-an-ideal-listener-gain-from-one-more-word) on a fixed subset if compute permits.
4. Make **Shared minus Local** the main comparison. Measure informed points per deal, then ask whether the same alternative survived. Use **First minus Usual** at one and three words to distinguish an early advantage from one that lasts. Report both cards separately, retain failed responses, and show paired differences for every secret. This is an exploratory pilot with one draw per policy per secret. Repeat with fresh seeds and untouched cards before claiming generalisation.

A useful strategy must improve play. Write $C$ for capture, $G$ for a successful rescue when caught, $c=P(C)$ and $r=P(C\cap G)$. Under this scoring rule,

$$
U_{\rm informed}=2(c-r),\qquad U_{\rm Chameleon}=2(1-c)+r.
$$

For a sampled game use $v=2(1-g)$ if caught, where $g$ is the final rescue policy's probability of the right item given the actual discussion and vote. Otherwise use $v=0$. This integrates out the last random guess. It leaves that guess undefined on an escape. Report realised scores too. For each paired deal split $v_A-v_B$ into the contribution from exactly one capture and the contribution from both versions catching the Chameleon. Two escapes contribute zero. This accounting depends on how the games were paired and does not identify separate causal pathways.

**Interpret the outcome.** Lower private Pizza mass could mean a confident wrong answer. A lasting rival could still make the informed players sound suspicious. A secret hidden during the circle could come out in discussion. Inspect each of these outcomes separately before attributing a points gain to successful concealment.

## Why individually ambiguous words can give the game away

Consider an idealised game with $n$ equally likely secrets. Every word reveals an unordered pair containing the secret $s$ and a uniformly selected rival. The next speaker keeps that rival with probability $\alpha$, otherwise redraws uniformly from the $n-1$ other items, possibly drawing it again. This describes a toy information channel. Real speakers have the whole vocabulary.

If two different pairs appear, their intersection identifies $s$. If every pair is identical, swapping its members leaves the likelihood unchanged. Each member has posterior probability one half. The chance that the next rival matches the last is $b=\alpha+(1-\alpha)/(n-1)$. Therefore the probability of a correct optimal guess after $t\ge1$ words is

$$
V_t=1-\tfrac12 b^{t-1},\qquad V_0=1/n.
$$

| Rule for the rival on a sixteen-item card | One word | Two words | Three words |
| --- | ---: | ---: | ---: |
| Redraw independently | 50% | 96.67% | 99.78% |
| Always keep it | 50% | 50% | 50% |

Enumerating all 54,000 equally likely three-turn worlds under independent draws gives 53,880 correct guesses. The numerical resemblance to the *pepperoni* mean is coincidental. No parameter was estimated from that pilot.

**What survives in open vocabulary?** Suppose the pair is chosen once with a symmetric prior on its two orientations. Conditional on the unordered pair and any public history, suppose every speaker has the same word distribution under either orientation. Multiplying those conditional probabilities shows that the entire transcript has the same likelihood under either secret. Even a listener told the pair can do no better than one half. A listener who only hears the words cannot do better either. The symmetry assumption is strong. *Crust* might fit two foods but still be ten times as likely under one of them.

## What can an ideal listener gain from one more word?

Let $h$ contain the displayed history before turn $t$, and let $K_{t,s}(w\mid h)$ be the probability that the speaker displays $w$ when the secret is $s$. For a fixed policy and a fourth-seat Chameleon, all three earlier speakers are informed. Starting with $p_0(s)=1/16$,

$$
p_t(s)=\frac{p_{t-1}(s)K_{t,s}(w_t\mid h)}
{\sum_j p_{t-1}(j)K_{t,j}(w_t\mid h)}.
$$

Each likelihood conditions on prior words. A repetition conveys no new information if its conditional probability is the same across all still-possible secrets. Hearing the same sound twice does not by itself establish that condition.

For a previous best guess $a$, define $D_t=\max_s p_t(s)-p_t(a)$. Average $p_t(a)$ over the old maximisers in case of a tie. The posterior has conditional mean $p_{t-1}$, so

$$
E[D_t\mid h]=E[\max_s p_t(s)\mid h]-\max_s p_{t-1}(s)\ge0.
$$

This measures what the option to **change one's guess** buys. A word can change the odds substantially and still have zero value for that one decision if the old winner stays best on every possible continuation. The maximum probability may fall along an individual history. Neither the identity nor monotonicity in expectation is automatic for an LLM's prompted answers.

### What the weights let us calculate

For a sampled raw token path $z$, at step $k$ let $\ell_{\theta,k}$ be the logits given the speaker's private prompt, earlier displayed words and tokens $z_{<k}$. With $A$ the sampler's allowed tokens including turn end,

$$
\log L_{t,s}(z\mid h)=\sum_k\left[
\ell_{\theta,k}(z_k)/T-\log\sum_{v\in A}\exp(\ell_{\theta,k}(v)/T)\right].
$$

Count the stop token if it occurred. At the cap score only the sampled tokens. Rescore that same path under every alternative secret, keeping the displayed history and instruction fixed. The [existing filter](../../src/chameleon_active_design/free_play.py) applies Bayes' rule to these sixteen likelihoods per turn. This takes 45 additional forced path scores per game, since the actual three paths are already scored. The [implementation](../../scripts/last_word/informed_play.py) stores the resulting posterior and $D_t$ separately from the prompted reader.

The displayed-word likelihood is $K_{t,s}(w\mid h)=\sum_{z:f(z)=w} L_{t,s}(z\mid h)$ for the interface $f$. A single sampled token path cannot supply that sum. The raw observer can always discard the extra information, so its **expected** optimal accuracy is an upper bound on optimal accuracy from displayed words alone under the same policy and prior. Subtracting those bounds across policies gives no such bound on a policy effect.

### Did the same alternative survive?

Take either a sequence of private exact-name masses $q_t$ or, separately, the raw observer's posterior. Let $s$ be the true item and $b_{tj}=\min(q_t(s),q_t(j))$ for each other item $j$. For $t=1,2,3$ compute

$$
L=\max_{j\ne s}\min_t b_{tj},\qquad F=\min_t\max_{j\ne s} b_{tj},\qquad 0\le L\le F\le\tfrac12.
$$

$L$ is the largest probability floor sustained by the truth and **one fixed rival** at all three prefixes. $F$ lets the rival change. For any fixed $j$, its worst prefix is no better than the worst of the per-prefix maxima, giving $L\le F$. The two items together have mass at most one. A large $F-L$ exposes changing alternatives. If both are small, inspect coverage, target mass and the winning wrong answer. A diffuse distribution over many items can also have small $L$.

The saved pilot has only the last prefix. It supports $B_3=\max_{j\ne s} b_{3j}$ alone. Its unedited mean rose from **0.18% to 14.68%** when *crust* replaced *pepperoni*. It rose on all twenty layouts. Whether the same rival survived the first two turns is still unknown.

## Reproduce

Run from the repository root after [installation](../../REPRODUCE.md). These commands never load a checkpoint.

```sh
python scripts/last_word/informed_play.py audit
python scripts/last_word/informed_play.py pairs
python scripts/last_word/informed_play.py rehearse
```

The first command verifies the two original JSON payloads bundled together, checks the recorded restoration receipt and recomputes absolute probabilities from terminated token scores for 88 histories and four weight settings. Public paths use temperature 0.9 and sum measured spelling variants. Private paths use temperature 1 and the printed spelling. The second command enumerates pair histories. The third plays and replays 128 synthetic rounds, including a raw observer on the first secret per card in each version. It checks software behaviour only. There is no new model-play result.

[Definitions and private instructions](../../src/chameleon_active_design/informed_play.py) · [Tests](../../tests/test_informed_play.py) · [Earlier model of the game](game-math.md) · [Research annex](research-annex.md)
