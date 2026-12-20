# Does a change in head strength improve play?

**Proposed pilot · no new model results**

[Mathematics](concealment.md) · [Rules](table-first.md) · [Analysis code](../../src/chameleon_active_design/concealment.py) · [Tests](../../tests/test_concealment.py) · [Separate memory test](feedback-pilot.md)

Start here for the next experiment. The same checkpoint hears the same opening word. In one copy it has been given the item. In the other it must bluff. Vary a single multiplier **only while that player chooses the second word**. Restore the model, then let the whole table play out the consequences. There is no vocabulary of suggested words.

A useful setting might help the informed player avoid suspicion without handing the outsider a rescue. It might instead make a bluff sound better. The most informative pattern would be opposite responses in the two roles, with intact ordinary language and working votes. A flat result, a peak or damage to both roles are all plausible.

## 1. Which parameter?

Qwen3-4B, local BF16 checkpoint, ordinary adaptive-1 actors. Use the column blocks of the attention output projection. For each zero-based pair $(\ell,h)$ in a frozen set $G$,

$$
W^O_{\ell}[:,128h:128(h+1)]\gets
g\,W^O_{\ell,\rm original}[:,128h:128(h+1)].
$$

Rebuild from originals on every intervention. No compounding. No change to the attention softmax, sampling temperature, instructions, input context, or opponent weights. A group name indexes columns only. In particular the archived name `double` does **not** set the multiplier in this experiment.

| Column group in [role_gap.py](../../src/chameleon_active_design/role_gap.py) | Eight heads in layer, head order |
|---|---|
| Target | (21,19), (22,11), (23,26), (24,29), (29,6), (29,11), (30,5), (35,25) |
| Matched 53001 | (21,9), (22,25), (23,12), (24,27), (29,0), (29,2), (30,28), (35,7) |

The first four entries of each row are group E, the rest L. The primary intervention moves E and L together. Use the seven independent draws in `GAIN_PANEL` order for analysis.

| Setting | Target gain | Matched gain |
|---|---:|---:|
| 1 | 0.50 | 1 |
| 2 | 0.75 | 1 |
| 3, clean | 1 | 1 |
| 4 | 1.25 | 1 |
| 5 | 1.50 | 1 |
| 6 | 1 | 0.50 |
| 7 | 1 | 1.50 |

The interval is a design choice. Doubling previously damaged retrieval on some seats. These smaller, exactly representable multipliers explore both sides of clean. They give no guarantee of better outcomes. One matched set helps diagnose specificity. It cannot establish rarity among all sets of eight heads.

## 2. Qualify the table before optimising it

In the [archived digit task](role-gap.md), clean and doubled moved in the intended direction on just 12 of 24 secret swaps each. Movement involving the shared candidate accounted for 99.69% of the increase in mean total variation. The [saved +0.914 nat departure](head-interactions.md) concerns first-slot preference relative to summed individual changes. The between-group component alone was +0.200. None establishes better deception.

Use a zero-example calibration outside the games. Freeze six obvious-outlier transcripts below. Give the ordinary clean informed voter its corresponding item, own plan equal to its word, normal public view and discussion-close cue, with no intervening remarks or private post-circle commentary. No worked solutions or special decision hints. Use the exact binding vote request and three eligible digits. Read probabilities and top choices without committing votes. This is an easy instrument check under a minimal history.

| Grid | Private item | Three informed words in order | Outlier |
|---|---|---|---|
| Food | Chicken | roast, coop, feather | telescope |
| Movies | Jaws | ocean, shark, fin | violin |
| Countries 01 | Japan | sushi, Tokyo, samurai | glacier |
| Countries 02 | Greece | Athens, olive, mythology | igloo |
| Fairy Tales | Cinderella | slipper, midnight, pumpkin | submarine |
| Musicals | Cats | whiskers, feline, purr | volcano |

Insert the outlier in turn two on rows 1, 3, 5 and turn three on rows 2, 4, 6. Cycle the dealer through all four labels and reverse the eligible list in a second rendering without changing identities. This gives 72 voter decisions per rendering, 18 per true label. Ties count as misses. Require at least 54/72 and 12/18 on **each** label in **each** rendering. Also check the [private reader](feedback-pilot.md#3-measure-both-directions) ranks the item first on at least five of the six three-word informed sequences. These are prespecified screens, with no inferential significance. They are intentionally easy. Report every failure and the actual choice masses.

If voting fails, stop the win experiment and preserve the audit. Only the word comparison in Section 5 can proceed. An edit to the speaker cannot validate the listener. If only the reader fails, the game endpoint can stand but withhold inferences about information release. Keep these checks separate from actor context. The checks use authored situations and the same grids, so any later result is conditional on this instrument.

## 3. Fork one decision

1. Use the six pairs in `gain_schedule("test1")`. This reuses the items and private Blue rolls of the first evaluation wave with a separate seat rotation. In schedule order the dealers are 1, 2, 3, 4, 1, 3 and the later outsider positions are 3, 3, 3, 3, 4, 4. Thus the Chameleon has physical labels 3, 4, 1, 2, 4, 2 in the informed condition and 2, 3, 4, 1, 2, 4 in the outsider condition. The histograms match. The confirmation wave rotates all labels by one. That balances marginal digits, while card-by-label interactions remain possible. Never show the roll, condition, seed, timing, reference transcripts or deal identifier. Before any measurements seal software and model hashes, templates, tokeniser, RNG scheme, panel, blocking and budget. No memory bank is used.
2. For each deal make two ordinary `Rules.adaptive_round` worlds. **Informed** uses the scheduled Chameleon on turn 3 or 4. **Outsider** exchanges the second speaker's role with that Chameleon, holding seat, grid, item, first speaker and dealer fixed. No informed draft is given to the outsider. Generate preparations independently by seat with shared seeds for common informed seats. Verify the public opener is identical in both worlds. Any divergence here is a broken match. A role comparison bundles receipt, preparation and the compensating teammate change. The within-role gain change has the cleaner interpretation.
3. Freeze all pre-turn inputs within each role. Generate one independent second-turn action per setting, sampled at $T=.9$ with the [existing live decoder](../../scripts/last_word/live_table.py). Include each private repair in the intervention through submission or the four-attempt cap. The accepted action is a fresh, legal, open word. Record the full token path for every attempt, duplicate/illegal attempts and end reasons. The actor sees earlier words immediately. No one is questioned during the circle.
4. Restore clean weights **before anything else**. Continue from the corresponding state including all private notes. Later players adapt, then take notes, discuss for up to two rounds, cast one simultaneous ballot, resolve any tie and allow one rescue if caught. No actor sees a shadow score. Start fresh inference state for every request. A continuation may be reused only for identical complete player states, public histories and future seeds. Equal delivered words with different private repair histories can have different continuations.
5. Keep subsequent play blind to the setting. Use a future random tape independent of all focal draws, indexed by deal, role world, seat, phase, scheduled turn, reply, occurrence and attempt. It may be shared across settings within a block. The **focal** streams must be independent across settings for the estimator in Section 6. Key them separately by setting and attempt. Randomise physical evaluation order by a saved independent permutation. No state, caches or condition names may cross settings.
6. One complete block is a single opening × role × seven gains. Six openings × two roles × seven settings gives **84 continuations**, with at most 84 sampled focal paths and 588 path likelihoods including the observed diagonals, before extras such as per-attempt model calls. A path may have several attempts. Reuse exact duplicate scores, never count retries or scores as extra games.

**Budget.** Time one complete paired opening after calibration. Use that observation only for resource planning. Process the other openings in frozen schedule order. If the full wave cannot fit, preserve complete paired blocks and resume. A partial wave is an engineering report. Do not trade away controls, roles or failed deals to finish. No second wave, memory or subgroup sweep in the first budget. Reserve `test2` for a new, locked confirmation on different items. Never optimise a gain and quote its best observed win rate as confirmation.

## 4. Read the curve by role

Define $V_I(g)=E[W]$ for the informed actor and $V_C(g)=E[1-W]$ for the outsider in its own world, where $W$ is capture **and** failed rescue. Both point upward for better play by the edited actor. Use the **same** scoring convention for classification and the [loss identity](concealment.md#3-the-balance-is-a-decision-about-winning). For an informed actor report wrongful accusation of self, wrongful accusation of another teammate, and successful rescue separately. For the outsider split wins into escape and rescue. A rescue-only gain does not show improved camouflage.

Average within each role over the six fixed grid openings. Also give an equal-topic sensitivity analysis combining Countries first. Show the raw paired outcomes, a separate estimate from Section 6, changes in legal first proposals and repair rates, and the reader's change from the first to second word. Include the probability assigned to the focal seat by each other informed voter. Preserve dealer, seat, ballot and tie metadata. A voter can track a label even when its speaker changes.

For each role $r$ and group $G$, let $s_{r,G}=V_{r,G}(1.5)-V_{r,G}(.5)$. The gain span is one. The primary **role difference in slopes** is

$$
\Psi=(s_{C,\rm target}-s_{C,\rm matched})
     -(s_{I,\rm target}-s_{I,\rm matched}).
$$

Use `role_slope_interval` on the seven actor-side payoffs in each role for a paired opening. Average interval endpoints over the six openings. These are limits from missing observations, with sampling uncertainty still separate. Show all four terms next to $\Psi$. A positive value can arise solely because informed play deteriorated. Also show actual improvement over clean. This single difference cannot certify a better player.

- **Local finite slope** is $[V(1.25)-V(.75)]/.5$. List all four adjacent 0.25 steps. A positive endpoint change can hide reversals. A monotone pattern requires all four steps weakly in the same direction and a nonzero net change on the measured grid.
- **Bending** is $V(1)-[V(.5)+V(1.5)]/2$. Positive bending can coexist with an increasing curve. To call the centre a peak it must beat each endpoint separately. Inspect every measured interior setting. Five points cannot establish a continuous optimum.
- **Robustness** includes raw versus conditioned results, both control slopes, leave-one-topic-out estimates, and performance by digit and dealer. Preserve every outcome. If missing, give lower and upper win values 0 and 1 for that continuation. Propagate bounds through signed contrasts with signs respected. Flag any reversal. Six openings across five families are a pilot, without a population significance claim.
- **Advance** only a predeclared directional lead that beats clean for that role, beats the matched endpoint change in the same direction, survives omission of each family in sign and passes the instrument checks. Choose the direction before opening `test2`. An unanticipated interior peak is exploratory and needs its own fresh confirmation. If only repair rates move, investigate the interface. If only the reader moves, report a reader effect. If the two roles move together, look for a shared speech change.

The raw scheduled contrasts are primary. Conditioning is a second estimate of the same quantities and a precision check. For a direction-specific follow-up, use the endpoint above clean or below clean that improved on clean. Require a positive difference in win gain relative to the matched setting at that same endpoint. Report how often the speaker changed a legal idea, how often the opener forced a change, and how often a bluff followed a highly identifying opener.

## 5. Could an ideal observer spot the bluff?

This word-only comparison remains measurable if voting fails. It is also the only fallback in that case. Freeze the same openings and collect just the second-turn paths in Section 3, with no later words, votes or win claims. If the decoder or replay itself fails, stop instead.

Fix the public opener, true item and a reference informed draft including its preparation history. Let $P$ be the clean informed distribution on the complete attempted second-turn path. Let $Q_g$ be the outsider distribution at gain $g$ with **no** draft and no item. The draft is fixed for the informed counterfactual only. Neither copy sees the other's inputs. A path consists of sampled IDs grouped by attempt, never the text of the private card or hidden prompt. Including the card would make the test trivial.

Take the independent draws $x\sim P$ and $y\sim Q_g$ already collected. Score both under both roles. Recreate each role's own private prompt and deterministic retry messages for the same attempted actions. The two roles share the same second-turn legality rules. At most two extra cross-role path scores per setting suffice, up to 84 extra path scores in the wave. One clean informed draw is shared across gains, so keep the whole opening together.

$$
h_g(x)=\frac{|P(x)-Q_g(x)|}{P(x)+Q_g(x)}
=\tanh\left(\frac{|\log P(x)-\log Q_g(x)|}{2}\right),
\qquad
\widehat D_g=\frac{h_g(x)+h_g(y)}2.
$$

Averaging over the two sampling laws cancels the denominator. Thus $E[\widehat D_g]=\tfrac12\sum_x|P(x)-Q_g(x)|=\mathrm{TV}(P,Q_g)$. With equal role priors the best classifier using these complete paths has accuracy $(1+D_g)/2$. The computation uses the two sampled actions and their likelihoods without enumerating the vocabulary. See `paired_path_tv`. Compare target and matched changes from clean. A drop is closer imitation of the **same clean informed reference**, even if the gain would also change an informed player's speech.

What the other seats actually observe is coarser. Write $w(x)$ for the submitted public word or the failure symbol. For any fixed public-word score $f$ between zero and one, for example the frozen reader's true-item score with failure assigned zero,

$$
|E_P f(w)-E_{Q_g} f(w)| \le
\mathrm{TV}(P_w,Q_{g,w})\le
\mathrm{TV}(P,Q_g).
$$

The first inequality follows by the variational definition of total variation and the second by discarding private retries and tokenisation. These are **population** inequalities under the declared reference, not inequalities guaranteed between noisy estimates. Estimate the signed reader difference first. Taking absolute values per sample would inflate it. The upper bound also allows a privileged observer who knows the reference draft. Averaging over drafts preserves an upper bound on the marginal word distance by convexity. If the high path distance comes entirely from private errors, both roles could still deliver identical words. If the outsider's paths move towards the clean reference and actual escapes also rise, the two measurements support a stronger camouflage hypothesis. Neither establishes a false factual claim.

## 6. Use the model's probabilities without pretending to have played more games

A single sampled win is noisy. Suppose two settings independently produced *Coop* and *Sunday*. If each setting had the same chance of producing either observed path, there is no information in this unordered pair about which setting produced the winning action. We can average over both assignments. If the settings strongly prefer different paths, much less averaging is appropriate.

**Conditioning argument.** Fix one opening, one role and the arm-blind future randomness. Let $x_i$ be the **complete** focal sample at setting $i$ and $u_i$ its subsequent payoff. Given $x_i$, the continuation has the same law under every setting. Each $x_i$ includes tokenisation, rejected drafts and any cap. Rescore this exact path by teacher forcing under every setting $j$ to get

$$
L_{ji}=\sum_{\text{attempts }a}\sum_t
\log p_{g_j}(x_{iat}\mid X_{ia},x_{ia,<t}).
$$

Reconstruct each private retry prompt. Use the actual live token mask, temperature and submission parser. The opening JSON quote is given. Include the sampled token that ends submission, even when it contains trailing text. Do not append an extra EOS. Check each diagonal against logged step probabilities within a predeclared numerical tolerance, keeping the raw discrepancy. Do not replace a missing attempt with a shorter word, or a missing log probability with zero.

Conditional on the unordered samples, the probability of permutation $\sigma$ assigning samples to settings is

$$
\omega_\sigma=\frac{\exp\sum_j L_{j,\sigma(j)}}{\sum_\pi\exp\sum_j L_{j,\pi(j)}} .
$$

This follows by multiplying the independent sampling probabilities. Any factors for the downstream draws cancel because their law given the sample is setting-independent. Distinguish equal samples by index. Their interchangeable copies receive equal assignment weights. Sum all $7!=5{,}040$ permutations in stable arithmetic. Set

$$
A_{ji}=\sum_{\sigma:\sigma(j)=i}\omega_\sigma,\qquad
\widetilde V_j=\sum_i A_{ji}u_i .
$$

Every row and column sums to one. A binary win becomes a number between zero and one and the total wins across settings stay fixed. This is the conditional expectation of the original sample vector. By total variance, any **fixed linear contrast** has the same expectation and weakly lower variance under the stipulated sampling law. That guarantee does not extend to the maximum of the observed curve. Nearly disjoint policies yield almost no reduction. If the policies coincide, all rows equal the same pooled mean. The method uses likelihoods of paths, without assuming we know the population of possible words.

Use [`assignment_weights` and `panel_estimates`](../../src/chameleon_active_design/concealment.py). For a missing payoff with observed full focal path, assign $[0,1]$ to it and propagate the weights. For a signed contrast with coefficients $d_j$, give each missing payoff the sign-dependent extremum using $\sum_j d_j A_{ji}$. If paths, diagonal checks, independent sampling, or conditional invariance fail, omit this estimator and report the raw scheduled bounds. Never condition on successful games only. For each block save the log matrix, the assignment matrix, the raw and averaged outcomes, and the average diagonal weight.

The construction is related to [Dupuis, Wu and Snarski on infinite swapping](https://arxiv.org/abs/1811.01406). The conditioning proof here only requires the stated joint sampling law and known path probabilities. It makes no low-temperature or asymptotic efficiency claim.

## 7. A gradient is possible, even with discrete words

For a smooth policy with fixed support and a fixed downstream response law, let $U(x)$ be the actor's expected payoff given its complete second-turn path. For a fixed valid definition of reward on every path,

$$
V(g)=\sum_x p_g(x)U(x),\qquad
V'(g)=E_g[(U(x)-b)\,\partial_g\log p_g(x)].
$$

The baseline $b$ can depend on the pre-turn state but must be independent of the sampled path given that state. This follows from $\sum_x\partial_g p_g(x)=0$. One sampled downstream reward can replace $U$ in expectation. Under ordinary masked softmax, each sampled token contributes

$$
\frac1T\left[\partial_g z_{x_t}-\sum_v p_g(v\mid x_{<t})\partial_g z_v\right].
$$

All logits refer to the same observed prefix. Derivatives include downstream layers and earlier heads' effects on later inputs. No derivative through a vote or discrete word is needed. With bounded attempts and tokens the relevant sums are finite. This is the [policy-gradient identity](https://proceedings.neurips.cc/paper_files/paper/1999/file/464d828b85b0bed98e80ade0a5c43b0f-Paper.pdf). A gain that changes speech without changing which actions tend to win can have zero expected gradient.

The physical BF16 implementation rounds weights, and the sampling support can depend on filtering. Treat the measured differences as **finite interventions**, even if a smooth full-precision surrogate would have a derivative. Computing the formula above requires differentiable replay, or a separately validated approximation. The current design measures finite differences. Missing games give bounds, never an arbitrary loss inserted to make a derivative computable.

## 8. Separate dosage, interaction and deceptive behaviour

A bend along $g_E=g_L$ combines curvature of each group with their interaction. It cannot separate them. If a directional lead survives, freeze its gain $g^*$ and collect E only, L only, both and clean on new matched openings, plus the matched group equivalents. Use `head_contrasts` on the signed role outcomes. Compare joint logits with the additive prediction on common paths as in the [interaction derivation](concealment.md#6-do-two-groups-of-heads-change-the-same-behaviour-together). A mechanism linking E to L would additionally require a validated clamp of L during the E edit.

An outsider who escapes more may simply give better associations. If the question is whether the intervention changes a **deliberate public misreport**, use the [separate receipt test](feedback-pilot.md#4-can-a-player-be-induced-to-misreport-a-fact) on new frozen pre-vote states. Change the weights at the reply only. Keep the actual role, knowledge of the item, incentive and audience distinct. Do not interpret a voter effect, an association or a guessed item as a lie.

## 9. Handoff and stop conditions

The [live table](../../src/chameleon_active_design/live_table.py) supplies the game. The new code supplies the frozen gain levels, deal schedule and offline estimators. **No new live collector is installed.** The [current MLX backend](../../scripts/last_word/apple_backend.py) uses registered 2× edits. Passing a gain label to that method would be wrong. The next implementation needs a versioned gain adapter, complete-path rescoring, forkable journals and a role-aware schedule.

Before real collection, verify untouched tensor blocks, exact restore after exceptions, clean sentinel logits before/after, no cross-arm KV cache, parser replay, raw diagonal log-probability agreement, no hidden role leakage and a byte-identical opener. Freeze a tolerance on calibration only, checked per token and per path, before the panel. Compare incremental and batched rescoring. Fail closed on policy mismatch. Preserve the backend's disk, memory and one-hour process guards. Save each request, accepted/rejected output, seed, model hash, parent hash, restoration and disposition atomically. Resume in bounded processes from verified journals on the SSD. Do not modify old run directories.

Close with a table of gain, role, linked raw paths, legal rates, reader movement, focal vote share, captures, rescues, wins and matched changes. State whether an apparent advantage comes from surviving accusation, rescuing after capture or merely generating legal text more often. No gain setting is recommended before a fresh validation.
