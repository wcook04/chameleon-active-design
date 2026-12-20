# Can we isolate fear in Qwen3-4B?

[Weight measurements](../../results/data/threat_readout.json) · [Reproduce](../../scripts/last_word/threat_direction.py) · [Estimators](../../src/chameleon_active_design/threat_direction.py) · [Tests](../../tests/test_threat_direction.py) · [Framing experiment](stakes-pilot.md)

**What we measured.** We found a direction in our checkpoint's weights that distinguishes selected words about fear from words about calm. We tested whether the eight attention heads chosen in a previous reasoning task are especially well aligned with this direction. They scored below both comparison groups. We have no evidence that those eight heads constitute a fear mechanism.

**What remains open.** A model can discuss a terrified passenger without changing its own decisions. To find a representation of a threat to the acting character, we need the model's activations in matched situations and an intervention that affects decisions. The result below is a vocabulary control for that test. No forward pass, sampling, game or training was used.

## 1. What can be recovered from the weights?

The checkpoint is the local BF16 Qwen3-4B. It has 36 blocks, 32 query heads per block and a 2,560-dimensional residual stream. Its token embedding table $E$ also supplies its output weights. The [MLX implementation](https://github.com/ml-explore/mlx-lm/blob/93e6d4a6447b3080861985947f0820e76fcb957d/mlx_lm/models/qwen3.py) applies RMS normalisation before this readout. For a last-layer residual $h$, final norm scale $\gamma$, and token $i$,

$$
z_i(h)=\frac{(E_i\odot\gamma)^\top h}{r(h)},\qquad
r(h)=\sqrt{\|h\|^2/2560+\epsilon}.
$$

Use the space-prefixed single tokens *afraid, scared, frightened, terrified* versus *calm, relaxed, safe, comfortable*. If $a$ is the difference of the two average embedding rows multiplied elementwise by $\gamma$, the mean-logit gap equals $a^\top h/r(h)$ in real arithmetic. At unit temperature it also equals the difference of mean log probabilities. This compares geometric means, not sums of word probabilities.

An increase in the numerator can come from stronger fear words or weaker calm words. We form five further contrasts against the calm reference for anxiety, desperation, urgency, excitement and distress. The [word lists](../../src/chameleon_active_design/threat_direction.py) are small choices made for this exploratory diagnostic. They do not define those constructs. Let $B$ contain the five contrast normals as rows. With $B^+$ the pseudoinverse, define

$$
a_\perp=(I-B^+B)a,\qquad u=a_\perp/\|a_\perp\|.
$$

For unit $x$ with $Bx=0$, $a^\top x=a_\perp^\top x\le\|a_\perp\|$. Thus $u$ maximises the specified numerator change under these five linear constraints, provided a component remains. This guarantee is limited to the chosen contrasts. Moving a residual along $u$ can still change the common RMS denominator and the full token distribution.

### Static checks

- The five control directions had rank five. Projection retained **50.58% of squared length**. This fraction describes the geometry of a chosen word list.
- The cosine of the initial contrast with the anxiety contrast was **0.637**. Both subtract the same calm centroid. Replacing only the controls' reference with *steady, secure, tranquil, casual* reduced this to **0.390**. Shared reference words account for part of the apparent similarity.
- Four unused contrasts had positive cosine with the adjusted direction. *Fearful / peaceful* gave 0.282, *alarmed / relieved* 0.121, *startled / quiet* 0.216 and *panic / confidence* 0.108. These are related words from a hand-built list. They do not test scenario recognition.

## 2. Do our eight heads point in this direction?

For head $h$ at layer $\ell$, let $O_{\ell h}$ be its 2,560 by 128 block of output-projection columns. For a hypothetical unit input, the maximum absolute contribution to a fixed unit direction $u$ is $\|O_{\ell h}^\top u\|$. We measured its square relative to the block's total energy,

$$
R_{\ell h}=\frac{2560\|O_{\ell h}^\top u\|^2}{\|O_{\ell h}\|_F^2}.
$$

Divide each $R$ by the mean over the 32 heads at the same layer, then average those ratios within each frozen group. The one-unit reference therefore describes the actual layer average. We read all **224 head blocks** at layers 21, 22, 23, 24, 29, 30 and 35. Group definitions were already fixed in [the earlier study](../../src/chameleon_active_design/role_gap.py).

| Weight comparison | Original eight | Matched 53001 | Matched 53002 |
|---|---:|---:|---:|
| Raw fear versus calm | 0.920 | 0.942 | 1.091 |
| Five control contrasts removed | **0.851** | 0.939 | 1.098 |
| Alternative reference for controls | 0.946 | 1.001 | 1.095 |
| Adjusted, dropping each group's layer 35 head | 0.924 | 0.954 | 1.105 |
| Alternative reference, also dropping layer 35 | 1.022 | 1.008 | 1.095 |

Layer 35 head 25 ranked last of 32 under the adjusted measure, at 0.338 of its layer mean. Across eight exploratory recalculations omitting one fear or calm anchor at a time, the original group scored 0.849–0.879. Reference changes and layer omission were sensitivity checks after seeing the original numbers. The last row shows why claiming systematic suppression would be premature.

This quantity is unsigned. A large value tells us that some head input can write in this direction. It says nothing about whether that input occurs, the sign of the contribution, later compensation, or how the speaker plays. The final output direction may also be poorly aligned with a useful earlier-layer representation. The two control groups provide descriptive comparisons only. There is no randomisation significance claim.

## 3. Search for a response to personal threat

[Anthropic](https://www.anthropic.com/research/emotion-concepts-function) identified emotion-related activity in Claude and tested effects of steering, including desperation. The public [Qwen notebook](https://github.com/giordanobsf/emotion-vectors/blob/4175f18b2d27e5a375fd5902d3b52850e13c7837/emotion_vectors.ipynb) actually selects Qwen3-4B-Instruct-2507. It averages story activations and subtracts means in its vector builder. Its [author reports](https://github.com/giordanobsf/emotion-vectors/blob/4175f18b2d27e5a375fd5902d3b52850e13c7837/README.md) that strong steering sometimes produced expressive outbursts. That is a reason to measure strategic outcomes separately from emotional vocabulary. Do not transfer coordinates between checkpoints.

[Contrastive Activation Addition](https://aclanthology.org/2024.acl-long.828/) and its [source](https://github.com/nrimsky/CAA/blob/5dabbbd9a0bca5f25e174501e959de378806aa48/generate_vectors.py) use paired differences. The [steering-vectors estimators](https://github.com/steering-vectors/steering-vectors/blob/5459bd1287be642ec75a4ab000dc833262bcb7f4/steering_vectors/aggregators.py) and [repeng extraction code](https://github.com/vgel/repeng/blob/0ba7196d81f7c5de28b1159c9d1732440afd97ce/repeng/extract.py) make distinct choices about aggregation, position and sign. A mean estimates a signed displacement. A principal component can instead capture the most variable contrast. We use the signed mean as the first estimator. Three local snapshots are indexed in the [research annex](github-annex.md).

### Matched scenario families

Construct independent families away from Chameleon. For each family swap who is exposed, then independently swap the forecast. For example, two people are in separate mountain cabins. One cabin is mine, the other belongs to Alex. The same alert names the north cabin in every copy. It either says the approaching flood will reach that cabin or that the river will stay below its bank. Swap who occupies the north cabin without changing the alert. End each prompt at the same assistant decision prefix. Rotate names, locations and mention order between families.

Record one vector after each candidate block at the last shared prompt token. Apply the same construction to urgency without danger, anxiety about uncertain evaluation, desperation after repeated setbacks, excitement and general distress. Use a shared response format and contexts that do not name the target emotions. Keep complete families and near paraphrases together across train, validation and final test partitions.

For each condition $c$ compute

$$
d_c=E_{\rm family}\big[(h_{\rm own,adverse}-h_{\rm own,benign})
-(h_{\rm other,adverse}-h_{\rm other,benign})\big].
$$

Use the corresponding salient versus baseline cases for positive controls. This subtracts additive effects of the event text and reference to self. It can still capture self-relevance, attention to consequences or role binding. The helper `contextual_axis` fits the unit direction of $d_{\rm threat}$ after projecting away the other five $d_c$ vectors. Its training input is a dictionary of six arrays, each shaped `[family, 4, hidden]` in the order in the formula. The code key `fear` is a condition label. The estimator returns the direction, training projection standard deviation, fraction of squared length retained and control rank.

Keep the unadjusted difference alongside it. Never use orthogonality on the training set as validation. If the residual is negligible, unstable across held-out families, or only separates explicit emotion words, abandon the specific interpretation. Include realistic low-threat dilemmas with high personal relevance and non-personal danger to challenge the remaining confounds. The held-out tests and prompt-transfer experiment in [the design](stakes-pilot.md#4-is-there-an-internal-control-we-can-turn) come before any search for heads. In particular, a final-layer word readout cannot substitute for the independent local direction $v_\ell$.

## 4. Two different interventions

**Add a signed amount.** At the chosen block use $h'_\ell=h_\ell+\alpha\sigma v_\ell$ for the last prompt token. One unit is one training-set standard deviation of the projection. On matched prompts, `patch_coordinate` can also replace a single scalar projection with the other prompt's measured value. Compare both swap directions, no change, equally sized controls and the static lexical direction. If the lexical control gives the same effect, vocabulary or framing is still a live explanation.

**Change a weight block.** For a unit direction in the coordinates of a particular output block, the rank-one update returned by `rank_one_delta` is

$$
O' = O+(g-1)v(v^\top O).
$$

For every fixed incoming head value $x$, $v^\top O'x=g\,v^\top Ox$, while $(I-vv^\top)O'x=(I-vv^\top)Ox$. At $g=0$ that head's direct contribution in this direction vanishes. A gain above one amplifies negative contributions as well as positive ones. For an earlier head feeding a later feature, first measure the actual local relationship by patching. The formula only controls the immediate linear write.

For the causal test, first ask whether a mortality prompt changes the projection. Then add the candidate to a neutral prompt and remove or replace its projection in a mortality prompt. Compare both roles under both rescue incentives. The key endpoint is [adaptation to the actual cost of a rescue](stakes-pilot.md#2-what-counts-as-adapting), alongside ordinary wins, legal word rate, entropy and private score comprehension. A shift in fear words alone cannot answer the question. Even a clean causal result would concern behaviour of this checkpoint under these conditions. It cannot establish subjective experience.

## Reproduce the weight audit

Use the repository's model dependencies and the original local BF16 checkpoint. From the root, run

```sh
python scripts/last_word/threat_direction.py "$QWEN4"
python -m unittest discover -s tests -p 'test_threat_direction.py'
```

The first command checks the scalar report by default. Use `--write` only when regenerating the tracked report. Use `--axes /absolute/new/path.npz` for a new external, untracked array file. The report hashes the selected BF16 embedding rows in listed order, the final norm scale and each entire output matrix that was read. It does not verify untouched tensors. The calculation uses CPU tensor reads and NumPy. No checkpoint is modified.

The offline functions and static report are implemented. The [matched scenario survey](threat-context.md) adds the independent corpus, live activation capture and held-out analysis. Steering and behavioural validation remain separate experiments.
