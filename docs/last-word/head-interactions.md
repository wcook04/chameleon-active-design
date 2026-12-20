# How the eight heads interact

[Saved logits](../../results/data/head_interactions.json) · [Analysis](../../src/chameleon_active_design/head_interactions.py) · [Replay](../../scripts/last_word/head_interactions.py) · [Tests](../../tests/test_head_interactions.py) · [GitHub sources](github-annex.md)

**The later group partially offsets the earlier group's tendency to favor the first displayed choice.** On each of three cards, doubling the earlier four heads together produced a larger shift than adding their individual effects. The later four moved less than their individual effects predicted. Combining both groups introduced a further positive interaction. The group boundaries come from the archived experiment. Individual head pairs remain unresolved.

This is a retrospective analysis of the [seat crossover](seat-crossover.md). There are 96 controlled observer prompts and 24 literal lookups. The numerical extract carries 15 settings per prompt, 1,800 saved decisions in all. All use the original Qwen3-4B, three forced digits and temperature 0.9. Three authored situations are crossed with player labels, displayed order, private secret, word assignment and least/most wording. Each card contributes equally. This panel cannot measure performance in open games.

[Follow the shifted probability through a secret swap](role-gap.md). The extension separates movement involving the shared candidate from direct exchange between the two alternatives and proposes a third-turn test with open words.

The [proposed gain experiment](head-gain-pilot.md) changes these groups in one speaker and follows open words through the whole round. Its [interaction measure](concealment.md#6-do-two-groups-of-heads-change-the-same-behaviour-together) compares both groups with matched controls.

## Where the extra shift came from

The earlier group E is L21H19, L22H11, L23H26 and L24H29. The later group L is L29H6, L29H11, L30H5 and L35H25. Here earlier refers to depth in the network. It says nothing about the point in the conversation when an effect emerged.

Let f(S) be an outcome when only heads in S have their output projection columns doubled. Define Δ(S) = f(S) − f(∅). For each group G, its internal interaction is Δ(G) minus the sum of the single-head changes within it. The interaction between groups is

    I = f(E ∪ L) − f(E) − f(L) + f(∅).

Apply this to the mean log odds of the first displayed option over the last. The middle choice remains available. Across all 96 observer prompts the sum of eight individual changes was +1.8070 nats and the joint change was +2.7214. The exact remainder splits as follows.

| Interaction in nats | Fairy Tales | Movies | Musicals | Mean |
|---|---:|---:|---:|---:|
| Within E | +0.994 | +0.881 | +1.202 | +1.026 |
| Within L | −0.330 | −0.265 | −0.339 | −0.311 |
| Between E and L | +0.069 | +0.213 | +0.317 | +0.200 |
| All departures from adding singles | +0.734 | +0.829 | +1.181 | +0.914 |

**The sign of an interaction is relative to a prediction.** Doubling L alone still increased the measured slot preference by +0.509 nats. Its single-head changes summed to +0.820. The difference is negative. No individual inhibitory pathway has been established. At zero gain the measured between-group interaction was +0.234 nats. The eight individual zero-gain runs were unavailable.

For retrieval, the mean departure from adding the individual effects was just +0.041 nats. Across the 24 prompts its root mean square was **1.521 nats**. Positive and negative effects can cancel in an average. The retrieval margin compares the correct extreme seat with the opposite extreme. It does not include the shared player.

A second check keeps all three logits. Subtract each row's mean and compute the difference between the actual joint edit and the additive prediction. For a matched pair of secrets let the two residual vectors be r₊, r₋. Their average and half-difference give orthogonal components over the balanced design. The half-difference accounts for **36.97% of the squared residual**. A card-by-layout mean independent of secret, word assignment and instruction accounts for 44.72%. The remaining 18.32% varies with word assignment or question while unchanged by the secret swap. This partitions the residual's squared size. It cannot establish that the secret-dependent movement helps the voter. The components include any numerical variation of the archived forward passes.

## Which switch can a vote reveal?

Fix the card and the remaining experimental factors. Draw a vote Y from the conditional three-way ballot. Let X be either the private secret switch or the display reversal, chosen with equal probability. Map the output back to the same speakers before comparison. Write p₀ and p₁ for the vote distributions, and H for Shannon entropy in bits. Then

    I(X;Y | other factors) = mean over contexts of
        H((p₀+p₁)/2) − (H(p₀)+H(p₁))/2.

This is the Jensen–Shannon divergence for each matched intervention. The inference task concerns a hypothetical observer of one sampled vote. We can evaluate its information exactly from the saved laws. No sampling or decoder training is needed.

| Least question, 48 prompts per setting | Bits about display | Bits about secret | Probability of intended vote | Benefit of the correct secret |
|---|---:|---:|---:|---:|
| Clean | 0.63585 | 0.00999 | 25.780% | −0.009 pp |
| E doubled | 0.78451 | 0.03432 | 32.863% | −0.080 pp |
| L doubled | 0.71438 | 0.01340 | 29.860% | −0.294 pp |
| Both doubled | 0.84834 | 0.03266 | 37.985% | −0.118 pp |

To compute the last column, score each row against its fixed intended answer twice. First use that row's vote law. Then use the average of its law and its secret-swapped twin's law. The difference U is the benefit in intended-vote probability of linking that vote law to the right secret. The baseline preserves the observed mixture of responses. This is a scoring comparison, distinct from deleting the secret in a prompt.

The edit increased information about the secret but left U slightly negative. A decoder can learn that a response changes with a secret even when that change points to the wrong seat. With both groups doubled the information about display exceeded that about the secret on each individual card. These values concern a forced vote on one panel. The original report on full-board naming has a different endpoint.

**Implementation check.** [Lowe et al.](https://ifaamas.org/Proceedings/aamas2019/pdfs/p693.pdf) distinguish communication from task value. The [pinned helper](https://github.com/facebookresearch/measuring-emergent-comm/blob/95e144cc7eacc3407fe1bbef8d26a06095b03bfc/measuring_emergent_comm/eval.py#L88-L101) first forms a normalized joint law, then takes a mean over message rows. The action marginal requires a sum. With m rows the mean divides each marginal by m and adds log₂ m bits to the result. On two identical response rows the isolated helper returned one bit after unit conversion, and on two deterministic opposite rows it returned two. The entropy calculation above gives zero and one. The [regression tests](../../tests/test_head_interactions.py) enforce both limits. This observation applies to that code revision only.

## Separating the network from softmax

A vote probability can show interaction even if the logits add exactly. Let z(S) be the three logit vectors per prompt scaled by temperature, and F the mean correct probability after softmax on the least question. Define two synthetic predictions

    z_single = z(∅) + Σ_i [z({i}) − z(∅)]
    z_groups = z(E) + z(L) − z(∅).

Recompute the entire vote law at each step, including its third option.

| Step | Change in intended-vote probability |
|---|---:|
| Add the eight individual probability changes | +9.242 pp |
| Replace that prediction by F(z_single) | −1.333 pp |
| Replace F(z_single) by F(z_groups) | +2.682 pp |
| Replace F(z_groups) by the actual joint vote | +1.614 pp |
| Total | +12.205 pp |

The second line is generated by softmax alone. The last two lines together are **+4.297 points** relative to the additive-logit model. That model would already have raised expected accuracy to 33.69%. Its secret information was 0.06114 bits, higher than the observed 0.03266. Additivity would therefore give the wrong prediction in opposite directions for the two outcomes. The split depends on this declared order. The +1.614 points compares a synthetic logit sum with the joint edit. The direct probability difference of differences I is +1.042 points. These are different counterfactuals.

## Finding which combinations matter

The anchored interaction of a subset T is the Möbius coefficient

    m(T) = Σ_{S ⊆ T} (−1)^{|T|−|S|} f(S).

Inversion gives f(S) as the sum of m(T) over all T contained in S. Consequently I sums exactly the coefficients touching both groups, including higher orders. A single pair, a triple and a four-head mechanism could all produce the same observed I. For example, adding a term proportional to the indicator that both heads i and j were edited, and subtracting the same term for a different cross-group pair, leaves every one of the twelve observed doubling subsets unchanged. There is no way to identify the two coefficients separately from those subsets.

The Shapley allocation averages a head's gain over orders of addition. Each m(T) is divided among members of T because each is equally likely to be last. This is a convention for sharing an interaction, with no assumption that the individual effects are equal. For the measured two-group problem it assigns +2.112 and +0.609 nats of slot shift to E and L. [shapiq](https://github.com/mmschlk/shapiq/blob/336096d78e24005ef759f2cb7d618b6f9ca33baa/src/shapiq/game_theory/exact.py) independently reproduced all seven group allocations and all 256 coefficients on a synthetic eight-head example. Those 256 synthetic inputs do not count as measured subsets.

### Spend the next runs in stages

1. **Finish each half first.** A four-head half has 16 subsets. We have the baseline, four singles and the whole half. Add the six pairs and four triples for each half. Twenty additional settings give all internal coefficients, including the four-way terms. That costs 1,920 observer decisions plus 480 lookups. Check archived clean, singleton and joint parity first. Recollect a balanced panel if parity fails.
2. **Test a route.** Run the reciprocal clamp below. Keep changes in secret information, intended-vote utility and slot preference separate. Run matched control groups on the same prompts before attributing selectivity to the chosen heads.
3. **Locate cross-group effects.** For an exact map, 224 mixed settings remain after the two halves. A cheaper estimate samples independent uniform permutations of E and L. In a 5 × 5 grid evaluate the union of each pair of prefixes. The edges on the axes and the complete corner already exist, leaving at most 15 new settings per grid. Cache repeated subsets. Freeze the number and random seed in advance and keep each grid intact.

For any pair i in E and j in L take the mixed finite difference across the rectangle where i and j enter. Sum all sixteen rectangles and the interior terms cancel, leaving I exactly, even for one grid. The individual entries depend on the permutations. Their expectation allocates a term m(T) touching both groups equally over its cross-group pairs, since i and j must each be last among the members of T in their respective groups. Its weight is

    1 / (|T ∩ E| · |T ∩ L|).

This is a split-specific allocation of higher orders. The clean-background pair effect m({i,j}) may be very different. The tests average all 576 pairs of orders on a synthetic tensor and compare with the closed form. Real ordered-grid replicates measure allocation uncertainty conditional on these prompts.

## Does the earlier edit act through later heads?

A statistical interaction can arise downstream even if neither selected head directly affects the other. The [MLX intervention](../../scripts/last_word/head_clamp.py) tests this on a fixed prompt. For a,b in {0,1}, write Y_ab for an outcome with early and late gains 1+a and 1+b. Capture the later heads' outputs before the output projection and before applying the local gain. Define C_b as the outcome at (1,b) with those later vectors replaced by their values from (0,b). Recompute all other activations normally. Hold b fixed across donor and recipient.

    I_held = (C₁ − Y₀₁) − (C₀ − Y₀₀)
    I_removed = (Y₁₁ − C₁) − (Y₁₀ − C₀)
    I = I_held + I_removed.

Reverse the donors and report both decompositions. Compare the final prompt position with the entire prefill. The four late heads include two at the same layer. They receive their inputs in parallel. Replacing several outputs together can overwrite subsequent responses of the same group. Report the result as a controlled replacement of that group. A unique causal edge or natural mediation fraction would need further interventions. The [mediation study](https://arxiv.org/abs/2606.27510) defines its cross-interaction using the opposite sign. Our checks explicitly reverse that convention.

The helper requires a clean unscaled model and one fresh unpadded forward per condition. It applies gains to the input of the projection. Never combine these gains with a weight-scaling context. Before any interpretation compare each gain with the original weight edit on the complete checkpoint. Validate token hashes, self swaps, inactive hooks and restoration. Abort the affected comparison if parity fails. The code passed synthetic checks with three random MLX-LM Qwen3 attention layers on CPU. The full checkpoint has yet to run this test.

## Transfer to a freely spoken word

On new paired histories keep the blind last speaker's incoming words and private plan fixed. Compare clean, E, L and both on each same input and keep both matched random controls. Use common sampling streams across edits within a world and independent streams across worlds. Preserve the topic, board, no-repeat rule and actual private retries. Use the same contrast I separately on first proposals, successful delivery, and the [isolated reader's](research-annex.md) paired hit from the actual word. No diagnostic response enters the conversation. Keep failures in the denominator and report bounds. A +1.026-nat interaction on the old vote gives no prediction of its sign on speech.

## Replay

Run from the checkout with NumPy installed. The first command reads only the compact numerical extract. The optional external comparison checks the plan, every record digest, common token hashes and the reconstructed conditional laws.

```sh
python scripts/last_word/head_interactions.py
python scripts/last_word/head_interactions.py --schedule
python scripts/last_word/head_interactions.py --extract "$EXPERIMENT_ARCHIVE"
python -m unittest discover -s tests -p 'test_head_interactions.py'
```

The external folder contains the original seat crossover and Priority A and E directories. Masks use the [extract](../../results/data/head_interactions.json) head order, least significant bit first. The additional CPU check with MLX and MLX-LM installed is `python scripts/last_word/head_clamp.py`. [Pinned source register and verification](github-annex.md).
