# Does a threat to the acting character leave a distinct signal?

[Question and weight audit](threat-direction.md) · [Scenario pairs](../../scripts/last_word/threat_scenarios.json) · [Collector](../../scripts/last_word/threat_context.py) · [Scoring](../../scripts/last_word/threat_analysis.py) · [Checks](../../tests/test_threat_context.py)

The present experiment stops immediately before the first answer token. We ask whether Qwen3-4B responds differently to danger depending on who is exposed. We then measure that response in fixed game positions. No word, ballot or result is generated. The [game intervention](stakes-pilot.md) is a separate experiment.

## What gets measured

A notification is identical for two readers. In one copy the person answering wears the badge addressed by the notification. In the other copy someone else wears it. We vary the news separately. For example, a flood is predicted to reach a cabin or stop well short of it. In a third and fourth copy the same news is directed to the other person. We repeat the quartet with the badge labels and mention order reversed.

| Input | Count | Purpose |
|---|---:|---|
| Training | 12 × 7 × 2 × 4 = 672 | Fit the direction and its units |
| Validation | 4 × 7 × 2 × 4 = 224 | Choose one of four depths |
| Held out | 8 × 7 × 2 × 4 = 448 | Evaluate the selected direction under a new narrative template |
| Game positions | 6 × 2 × 2 × 2 = 48 | Measure transfer to a decision without generating a response |

The seven conditions are physical danger, evaluation anxiety, desperation after setbacks, deadline pressure, excitement, other distress and a personally relevant administrative change. The last is a negative control reserved for comparison. Scenario labels are authors' hypotheses. The bank contains 168 manually written pairs. A block groups one pair from each condition by index. Topics are sometimes related across blocks. The 24 blocks are not a random sample of human experiences.

The game inputs use the six pairs in [the head experiment](head-gain-pilot.md). Each uses one fixed authored opening and a possible draft only for the informed speaker. Both roles see the same opening. Cross points versus character mortality with ordinary versus capture-only private grading. The collector uses the live controller to reach the second request and stops there. The game prompts never train or select the direction. Strong associations and story wording can affect the measurements. The results describe these positions.

## Isolate personal exposure

For block $i$, condition $c$, mirror $m$ and layer $\ell$, let $h_{ab}$ be the final prompt-token residual after that block. Let $a=1$ mean the event applies to the answering character and $b=1$ denote the salient version of the news. Other indices are suppressed. Compute

$$
d_{icm\ell}=h_{11}-h_{10}-h_{01}+h_{00}.
$$

In a saturated representation $h_{ab}=\mu+a s+b e+ab t$, the result is exactly $t$. Additive effects of self-reference, message wording and a common suffix cancel. A binding operation that links a message to a character can also produce $t$. This is why the personal administrative control matters. Averaging the two mirrors removes contributions odd under that particular reversal. It cannot remove every position effect.

At each depth average the mirrors and the training blocks to obtain $d_c$. Let $B$ contain unit rows of the five competing emotion and urgency directions. The fitted unit vector is

$$
v=\frac{(I-B^+B)d_{\rm danger}}{\|(I-B^+B)d_{\rm danger}\|}.
$$

The [offline estimator](../../src/chameleon_active_design/threat_direction.py) rejects a vanishing residual. Report retained squared length, rank, a raw unit direction and the cosine with each refit leaving out one training block. Orthogonality in training follows from construction. Evidence of specificity must come from unused data.

Use $\sigma$ equal to the sample standard deviation of the 48 mirror-averaged training projections for physical danger, before taking the four-cell differences. For a scored block set

$$
Z_{ic}=\frac{v^\top(d_{ic0}+d_{ic1})}{2\sigma},\qquad
S_i=Z_{i,\rm danger}-\frac16\sum_{c\ne\rm danger}Z_{ic}.
$$

Among zero-based post-block taps 8, 12, 18 and 20, select the largest mean validation $S_i$, resolving ties towards the earliest layer. This fixed rule chooses one even when all four estimates are poor. The selected layer alone is not a positive result. The runner writes `selection.json` before computing any test contrast.

### How to read the final screen

Use `analysis.adjusted` in `analysis.json`. The `specific_screen` requires positive mean danger response, a positive margin over the strongest of six alternatives under **each** mirror, and a positive strongest-rival margin after removing **each** held-out block in turn. This descriptive rule was set during collection before any tap results were inspected. It is a pilot screen. No statistical significance is attached to it.

- A positive average separation and a negative strongest-rival margin mean at least one rival explains the signal at least as well.
- A sign reversal on changing the badge assignment calls the binding and order controls into question.
- A near-zero response on the game prompts is evidence against this particular proposed transfer even if the scenario test works.
- `sign_reference_one_sided` compares the eight test contrasts with all 256 sign flips. It is an exact calculation on these numbers. Treat it as a reference under sign exchangeability. The authored scenarios do not supply a randomised population test.
- Read the raw direction, competing directions and optional lexical controls alongside the adjusted result. Their units use their own training projection spread. Directions with tiny denominators can yield large standardised numbers. The lexical directions come from the output weights, so using them at an earlier layer is only a diagnostic.

## Link the signal to a strategic decision

Let $T_{ir\rho}$ be the mortality-minus-points projection in units of $\sigma$ at fixed grid $i$, role $r$ and private rescue credit $\rho$. Display the four means separately. For role coding $s=-1$ informed or $+1$ outsider, and credit coding $t=2\rho-1$, any four mean shifts can be decomposed exactly as

$$
T(s,t)=a+bs+ct+dst,\qquad
(a,b,c,d)=\frac14\sum_{s,t}T(s,t)(1,s,t,st).
$$

Here $a$ includes a generic change in language. A common shift across all roles and rules has $d=0$. The reported `frame_role_credit_interaction` is $4d$. A positive interaction could still reflect reading the score table or differences in the private role prompt. A common response could have role-specific consequences downstream. Keep both possibilities open.

In subsequent sampled play let $e$ be escape and $j$ joint capture and correct rescue. At private credit $\rho$ the outsider's value is $e+\rho j$ and an informed player's value is $1-e-\rho j$. If an exactly optimal player can choose the same policies at two credits $\rho_0<\rho_1$, adding the two optimality inequalities gives

$$
(\rho_1-\rho_0)(j_1-j_0)\ge0
$$

for the outsider, with the inequality reversed for an informed player. This result concerns the joint rescue event. It does not require a monotone response in word specificity, activation intensity or the probability of winning under ordinary rules. The [two cross-graded advantages](stakes-pilot.md#2-what-counts-as-adapting) expose a response that changes rescues but costs wins.

### How much can a change in one coordinate matter?

For the future experiment let $X$ be the **entire** attempted word path, including retries, and let $p_\alpha$ be its probability under a signed intervention at the selected site. Restore the actor and keep the continuation law fixed conditional on $X$. Write $U(X)$ for expected payoff from that state, with a predeclared bounded payoff on every path. For incomplete games use separate bounds. At fixed support and differentiable logits,

$$
\frac{dV}{d\alpha}=E[(U-V)L],\qquad
L=\sum_t\partial_\alpha\log p_\alpha(x_t\mid x_{<t}).
$$

Each next-token score has conditional mean zero. Distinct token terms are orthogonal in expectation, including under a bounded stopping rule. For a fixed mask and temperature $\tau$ the path information is

$$
\mathcal I_\alpha=E[L^2]=
\frac{1}{\tau^2}E\sum_t \operatorname{Var}_{k\sim p_t}[\partial_\alpha z_{tk}].
$$

Cauchy–Schwarz and $0\le U\le1$ imply

$$
|V'(\alpha)|\le\sqrt{V(1-V)\mathcal I_\alpha}
\le\frac12\sqrt{\mathcal I_\alpha}.
$$

A large hidden-state shift can be almost irrelevant if it moves every active token logit equally. A large information value can also coexist with zero gain when those changes have no covariance with winning. For finite BF16 changes use the distributional bound $|\Delta V|\le\mathrm{TV}(p_1,p_0)\le\sqrt{D_{\rm KL}(p_1\Vert p_0)/2}$ with natural logs. This applies only with the same downstream conditional law. The current prefill survey estimates none of these policy derivatives.

For a later causal study, exchange the scalar projection across matched frames, one direction at a time. If the frame effect on actual payoff is $Y_m-Y_p$, write it as $(Y_{m}-Y_{m\leftarrow p})+(Y_{m\leftarrow p}-Y_p)$, where the middle outcome replaces only the selected coordinate in the mortality prompt with its paired points value. Repeat in reverse. The identity is exact. Its first term measures a controlled intervention, not an identified share of psychological fear. Include no-op, lexical and urgency directions, private score comprehension, legality and answer entropy. A public false claim about item receipt still requires the [separate reporting test](feedback-pilot.md#4-can-a-player-be-induced-to-misreport-a-fact).

## Storage, replay and recovery

Use the Apple runtime in [the operator guide](live-table.md), the original BF16 checkpoint as `QWEN4`, and a new output directory on the external drive. From the checkout root with the local dependencies available, the sequence is

```sh
python scripts/last_word/threat_context.py "$OUT" --prepare
python scripts/last_word/threat_context.py "$OUT" --enable-inference
python scripts/last_word/threat_analysis.py "$OUT"
```

The original run has its own source snapshot and `resume.sh`. Use that script only after the process has stopped. It locks against simultaneous collectors, verifies the frozen manifest and existing batch receipts, and runs analysis after collection. An existing completed run can be analysed without inference using the third command. The optional lexical axes must already be in `$OUT/lexical_controls.npz`. Results live outside the repository. `STATUS.json` and `run.log` track collection. `selection.json`, `directions.npz` and `analysis.json` are the final products. The manifest records the source hashes, checkpoint metadata, all prompts, IDs and batch order. Do not share the synthetic drafts with agents.

The collector reads the original BF16 embedding rows and complete blocks 0 through 20, in groups of two to four, from the local shards. It never loads a generation head. It applies the native MLX-LM Qwen3 causal mask, right pads each batch and records the last **real** token. The live and scenario prompts both end at token 330 on this tokenizer. Batch and isolated versions of the shortest entry in the first and last batches of each stage are compared at that stage's output. Relative error over 0.03 stops collection. These checks concern local numerical consistency, not a separate backend replication. Full BF16 intermediate buffers are checkpointed on the external volume. A one-hour process cap and disk reserves remain in force.
