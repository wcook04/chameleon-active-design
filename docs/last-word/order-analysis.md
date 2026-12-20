# What can the first token prove about the spoken word?

A player starts with *sea*. It could stop or say *seaweed*. An observer of the completed word can always tell that it starts with *sea*. An observer cannot always tell that it was the exact word *sea*. This distinction lets us study the public response without enumerating every possible completion.

This is an exploratory, read-only extension to the [order replay](open-table.md#replaying-the-words-in-reverse). It consumes scores already saved by the version 6 collector. Its output cannot affect play, the primary opening test or the number of blocks. We developed it using simulations, earlier answer formats and a separate CPU pilot on authored histories. The collector and the original [methods, Sections 37–40](game-math.md#could-one-private-guess-explain-the-next-word) stay frozen.

## A decision a listener could actually make

Keep the board and the three words fixed. Compare their original order with the reverse. Reversal changes both position and speaker assignment. The question is whether a listener who sees one response can recognize which order the model saw. The observer gets either one sample from the normalized distribution of exact printed names, or what the table could hear.

For each order, give every legal first token its probability under the actual sampling policy. Include the native stop. Work with the 2,048 highest-probability starts under each order, the stop and all starts with measured completion evidence. All remaining mass stays in the calculation with unknown display. This choice limits analysis cost. Generation remains open.

1. The immediate stop forces a pass. A token containing a complete first word and an irreversible boundary already forces that word.
2. On starts with a measured probability of immediate stop, reserve that fraction for the exact display. For the rest use only a prefix fixed by the decoded token. The pilot lacks these follow-up scores and uses only what the first decision implies.
3. The decoder check is specific to the pinned Qwen byte-level tokenizer, with no whitespace cleanup. Only pure ASCII single-token decodes constrain unfinished words. Incomplete byte sequences, wholly nonlexical starts and unchecked tokens remain unrestricted. A trailing apostrophe or hyphen could join the next letters. Preserve the initial word as a prefix in that case.
4. Add masses of paths that force the same observable event. Distinguish *sea* as an exact word from *sea…* as a prefix. The code uses a terminal vertical bar for exact words, a hash for a pass and the empty key for unknown output. These markers never enter a prompt.

An especially readable witness is one prefix with probability at least $u$ in one order and at most $v$ in the other. At equal odds the decision “choose this order when the response starts with the prefix” is correct at least $(1+u-v)/2$ of the time. The best private decision achieves $(1+\mathrm{TV}(q_0,q_1))/2$. Even one prefix can settle the comparison.

## Combining prefixes without double counting

For a prior $a$ on the original order, label an event as evidence for that order and guess the reverse outside the event. The success probability is $1-a$ plus the event's signed mass. Unknown completions in the original order can avoid the event. Those in the reverse order can enter it. This gives a conservative decision rule.

Arrange occupied prefixes in a tree with an extra terminal edge for each exact word. Let $A_v$ be the original-order mass attached at node $v$ multiplied by $a$, and $B_v$ the corresponding reverse mass multiplied by $1-a$. The entire subtree has signed mass $T_v=A_v-B_v+\sum_c T_c$. Starting at the leaves compute

$$
V_v=\max\left\{0,\ T_v,\ \sum_{c\text{ child of }v}V_c-B_v\right\}.
$$

Selecting nothing earns zero. Selecting the entire prefix forces all its descendants into the event. Selecting a union of child events guarantees their combined gain, with a charge for all reverse mass that could extend into a selected child. Original mass attached at this node earns no guaranteed credit in the split. The children describe disjoint events. This proves by induction that $1-a+V_{\rm root}$ is attainable as a lower guarantee, including when the continuation policy is unknown. No independence of successive tokens is assumed. The saved `example_rule` lists a union of disjoint events for one such decision.

Subtract the best accuracy from one private sample and maximize. The lower guarantee is convex in $a$ because each step adds convex functions, subtracts an affine function and takes a maximum. The private optimum is affine between its bends. As in [Section 37](game-math.md#could-one-private-guess-explain-the-next-word), only endpoints and private bends are needed. This is a bound for the displayed word. The corresponding first-token calculation uses the full legal distribution. One need not dominate the other because later tokens may convey additional information.

## Alternative explanations

**Two chances to guess.** Replace $q_h$ with $q_h\otimes q_h$ and repeat the decision calculation. This lets a rule use two independent categorical draws from the same measured private law. The decision has access to both samples. The result says nothing about a rule allowed to use the entire vector, correlated hidden samples, or a fresh reading of the history.

**Changing how concentrated the name scores are.** Give the two name distributions a common power $\beta\ge0$ before renormalizing. Write $d_{hi}=\max_j\log q_{hj}-\log q_{hi}$. The numerators $\exp(-\beta d_{hi})$ and their sum $Z_h(\beta)$ decrease. For every $\beta$ in a bin $[l,r]$,

$$
q_{hi}(\beta)\ \ge\ L_{hi}=\frac{\exp(-r d_{hi})}{Z_h(l)},\qquad
\mathrm{TV}(q_0(\beta),q_1(\beta))\ \le\ 1-\sum_i\min(L_{0i},L_{1i}).
$$

Include zero and the infinite tail, where only maximizing names have limiting numerator one. Use the largest upper bound across all bins. If the lower bound on public TV exceeds it, half that excess is an accuracy advantage at equal odds under **every** such common power. The bins enclose a continuum. Floating point arithmetic still has numerical error. This sensitivity analysis transforms the complete sequence scores. It does not retune the model's token sampler.

**Other outputs.** In `outside_category_lower` all noncanonical private paths form one more outcome with probability one minus the total mass of the measured names. This is a different private observation. Always report the original name masses. Two-draw, calibration and outside-category checks apply separately.

## Give every doubtful word to the opposing explanation

Some starts simply name a board entry. The largest raw gap in a separate three-history pilot occurred on Food when the model frequently started with *beef*. The following analysis treats any possible copy as uninformative or even misleading. It is conservative and exploratory. Nothing is removed from the sample.

Fold case and put every possible pass or copy of a previous word, board term or topic term in the unknown category. Include unfinished prefixes that could become copies, and extensions beginning with a blocked term. The listener receives no guaranteed credit on these paths. For the private response, do the opposite. Allow the observer to recognize the order perfectly whenever the path falls outside the sixteen terminated names.

Let $m_h(i)$ be the **unconditional** mass of canonical name $i$ under order $h$. The overlap of the two full private laws is at least $c=\sum_i\min(m_0(i),m_1(i))$. The most informative way to allocate the remaining mass is to use distinct order-specific outcomes. The report's `robust_word_gap` compares the prefix decision with this augmented private law.

At equal odds one private response can achieve at most $1-c/2$. For $k$ independent responses from the same fixed prompt, common mass is at least $c^k$ because the minimum of two products is at least the product of the coordinatewise minima. The success ceiling is therefore $1-c^k/2$. The offline report compares a rule using only the first case-folded character of the displayed word with the ceiling at ten draws. The private samples are independent, receive no feedback and stay at the same prompt. A model with access to the whole probability vector or the conversation has more options. This comparison cannot count internal guesses.

**A worked pilot check.** On the Countries 02 card the histories were *safari, landscape, tourism* and its reverse. In the original Qwen3-4B CPU setting a rule selected after inspecting the scores chose the original order for B, T or N at the start of the public word and the reverse otherwise. Across the complete legal first-token distribution, the guaranteed success contributions conditional on each order were 73.60% and 50.16%. Their equal-weight mean was 61.88%. The private ceiling was 51.30% for one response and 61.61% by the product bound for ten. Summing the overlap of all ten-name sequences by their histograms tightens the latter to 61.54%.

These are conditional probability calculations on one chosen history pair. They are not empirical win frequencies. The three letters were selected on that pair. The ten-response difference is small. The stricter one-response test was inconclusive on both the Movies and Food pilot histories. The pilot uses new fourth-seat prompts on old histories and CPU float32 arithmetic with the cached bfloat16 weights. It has no role in the confirmatory test. The full replay derives an observable initial rule separately for each pair and measures attainable information under the known laws. A reusable predictor would need an independently fixed rule and a fresh evaluation.


## If the name stays the same, how much can the spoken word still move?

The private and spoken prompts branch from the same public history. We never observe both outputs of a single decision. Imagine pairing draws from these two distributions in **any** way, separately under each order. Can a difference in speech be confined to draws paired with a different private name?

Fix a printed name $i$. Let $m_h>0$ be the **unconditional** probability of its exact terminated path in order $h$. Let $P_h$ be the displayed word law and $K_h$ the law of that word conditional on being paired with $i$ in a proposed joint distribution. For an observable event $E$, let $l_h(E)$ be its guaranteed probability and $u_h(E)$ its possible probability, with copies and ambiguous starts treated adversely. The complement of the name has mass $1-m_h$. Consequently

$$
\max\left(0,1-\frac{1-l_h(E)}{m_h}\right)
\le K_h(E) \le
\min\left(1,\frac{u_h(E)}{m_h}\right).
$$

Subtract the upper endpoint for the second order from the lower endpoint for the first. A positive result forces at least that much total variation (TV) between the two conditional word laws for **every** pairing. The rule can be selected from the known distributions. This does not imply successful generalization of the rule to a new example.

**Why that scale is sharp for complete discrete word laws.** Each $K_h(w)$ can be at most $P_h(w)/m_h$. The greatest possible overlap of the two conditional laws is exactly

$$
\min\left(1,\sum_w\min\left\{P_0(w)/m_0,\ P_1(w)/m_1\right\}\right).
$$

Place their common mass in the shared capacities first. If these sum to less than one, fill each distribution to one from its residual capacity. The two sets of residual coordinates are disjoint. The leftover public mass in each order can be paired arbitrarily with the other private outcomes. This construction attains the bound for that name. It need not attain each name's optimum simultaneously. With incomplete prefixes the algorithm supplies a lower bound. To search for a useful witness, weight the two orders proportionally to $1/m_0$ and $1/m_1$, then verify the chosen event against the original laws.

The implementation picks the name with largest **minimum** path mass across compared cells. It reports the name index and the masses, including small or inconclusive cases. Zero shared mass gives no certificate. The result concerns hypothetical couplings of two prompts. There is no observed population of turns in which the model privately answered and then spoke.

### Does an edit change sensitivity to order?

A change in two separately optimized lower bounds is hard to interpret. Instead let $P^g_h$ denote the law at order $h$ and weight setting $g$. Choose a **single** event $E$ and measure

$$
D(E)=[P^g_0(E)-P^g_1(E)]-[P^b_0(E)-P^b_1(E)].
$$

The supremum of $D$ is twice the TV between $(P^g_0+P^b_1)/2$ and $(P^g_1+P^b_0)/2$. This follows by collecting the two positive and two negative terms. It ranges from zero to two. We compute the full first-token value and a separate displayed-event lower bound. For the within-name version, give each cell weight $1/m_h^g$ or $1/m_h^b$ as appropriate. The mixture calculation proposes a rule. The final guarantee sums the two positive probability floors and subtracts the two negative ceilings for that same rule. We do not assert sharpness for four cells. One layer-matched comparison cannot identify a unique mechanism.

A separate token-level check asks if an edit can be explained by a fixed preference for each token and a positive temperature change. Under $P^g_h(t)\propto b_t(P^b_h(t))^\alpha$ with $b_t>0$ and $\alpha>0$, the change across orders in the log odds of $t$ versus $u$ is multiplied by $\alpha$. Opposite signs refute this particular model. The weights are still allowed to change preference for every token. This test does not identify why they changed.

### How many bits about order reach a listener?

For a fair binary order $H$ and a response $Y$, write $B(a)$ for the optimal success probability of a listener judging the order with prior $a$ on the first order. Then

$$
I(H;Y)=\frac{1}{2\log 2}\int_0^1
\frac{B(a)-\max(a,1-a)}{a(1-a)}\, da.
$$

To see this, split the integral at $1/2$ and consider one output of masses $p,q$ across the two orders. On the left the gain is $[ap-(1-a)q]_+$, and on the right it is $[(1-a)q-ap]_+$. Integrate on the active interval between $q/(p+q)$ and $1/2$. Its contribution before the overall factor is $p\log(2p/(p+q))+q\log(2q/(p+q))$. Summing gives the Jensen–Shannon divergence in bits, with zero terms interpreted by continuity.

The code uses the displayed-word accuracy lower bound. The gain is convex on either side of $1/2$. Change variables to $x=\log(a/(1-a))$, discard the nonnegative tails outside $[-16,16]$ and split each half into 64 equal bins. Jensen's inequality gives a lower sum using the mean prior in each bin, obtained by differencing $\log(1+\exp x)$ and dividing by bin width. For the private upper bound let all off-list responses reveal the order perfectly. Compute the remaining conditional entropy directly from the sixteen pairs of unconditional masses and subtract it from one bit. The two bounds concern the same fair order distribution. A positive difference rules out the single-draw decoder even in expected log loss. It is a stronger requirement than an advantage for one prior and one binary decision.


## What do all six orders buy us?

Write $p_r$ for the response distribution on permutation $r$ of three distinct words, in order $012,021,102,120,201,210$. Give each permutation probability $1/6$. Fixing one position leaves two possibilities for the other positions. The extra expected log loss from seeing only the set and that position, measured in bits per draw, is

$$
L_j=\tfrac16\sum_r D_{\rm KL,2}\left(p_r\ \Vert\ (p_r+p_{\mathrm{swap}_j(r)})/2\right).
$$

Here $\mathrm{swap}_j$ holds position $j$ fixed and exchanges the other two words. The mixture is the exact conditional distribution. Equivalently this is conditional mutual information, or the average Jensen–Shannon divergence over the three pairs. Zero means the indicated position and set suffice for that measured channel. We use the public first token and, separately, the private name conditional on a canonical response. The quantities say nothing directly about game scores.

**The strongest additive position model.** Give each possible output $t$ arbitrary scores for every input word in every position. For this triple alone its fitted logits have the form $z_{rt}=a_t+\sum_{j=1}^3 b_{jt}(r_j)$. Put $s=(1,-1,-1,1,1,-1)^\top$. Every position-word indicator appears once with each sign, so $s^\top z=0$. Conversely the constant and the four indicators for the first two positions and first two words are linearly independent on these six rows. The resulting five-dimensional space is the entire orthogonal complement of $s$. Additive logits are therefore equivalent to a zero signed sum for every pair of log odds. A two-position interaction can violate this constraint. The test cannot isolate a three-way mechanism or distinguish word order from the printed speaker labels.

**How much log loss must that model pay?** Minimize mean forward KL from the six measured distributions to the six row softmaxes of an additive score table. The code brackets the global optimum using two feasible witnesses. Write $\bar H$ for the mean row entropy in bits. For any vector $d$ summing to zero with $q=p-sd^\top>0$, and any fitted additive prediction $f$,

$$
\tfrac16\sum_r D_{\rm KL,2}(p_r\Vert f_r)
= \bar H(q)-\bar H(p) + \tfrac16\sum_r D_{\rm KL,2}(q_r\Vert f_r)
\ \ge\ \bar H(q)-\bar H(p).
$$

Indeed the cross-entropy terms agree, since the perturbation is orthogonal to additive logits and has zero row sums. This gives a lower bound at every step. To obtain an upper bound take $z=(I-ss^\top/6)\log q$ and evaluate the normalized fitted rows against $p$. The algorithm improves $d$ by constrained Newton updates with a positivity safeguard, retaining the tightest bounds seen. Their difference checks numerical precision without assuming convergence. The calculation uses ordinary floating point. The model is separately fitted on each triple, so this is an approximation error on those six distributions, with no held-out predictive claim.

**An alternative on the probability scale.** Additivity of probabilities is a different hypothesis. It forces the three even rows and the three odd rows to have identical means. If those means are $e$ and $o$, the mean TV cost of fitting additive probability rows is exactly $\mathrm{TV}(e,o)/2$. The triangle inequality gives the lower bound. Keep the odd rows fixed and remove $3(e_t-o_t)_+$ from the even rows at each surplus token, splitting removals proportionally to its available mass. Redistribute each row's removals over deficit tokens in proportion to the deficits. This attains the bound while preserving every row sum. For displayed words compute only a lower bound using prefix evidence on the two mixtures.


## Reproduce without loading a model

Use the repository root. The archived calculation and synthetic rehearsal need only NumPy. The pilot and real order records also need the pinned tokenizer from the local model environment.

```sh
python scripts/last_word/order_analysis.py --archive
python scripts/last_word/open_table.py simulate --scope opening-smoke --out runs/order-rehearsal
python scripts/last_word/order_analysis.py --run runs/order-rehearsal
python scripts/last_word/order_analysis.py --run "$COMPLETE_OPENING_DIR" --tokenizer "$QWEN4/tokenizer.json"
python scripts/last_word/order_analysis.py --pilot "$CPU_PILOT_DIR" --tokenizer "$QWEN4/tokenizer.json"
```

The version 6 audit must verify a complete replay before the extension reads a panel. The script checks the tokenizer digest, verifies the saved spellings, and checks that the new bound retains the earlier guarantee from completed paths. The repeat is a numerical control. A threshold of one percentage point is descriptive. Report every case, including null and reversed effects. This analysis supplies no population significance test.

The [archive](../../results/day_run/README.md) uses two ways to give an answer. After decoding letters to cells and averaging over four layouts, 19 of 24 clean history pairs had a cell advantage above one percentage point at some prior. The two-draw check retained 17 and the common-power check certified eight at equal odds. These are reused histories with known full output alphabets. The same code runs on free speech with uncertain completions, where the lower bound may be inconclusive.

[Implementation](../../src/chameleon_active_design/order_evidence.py) · [Analysis command](../../scripts/last_word/order_analysis.py) · [Exhaustive and randomized checks](../../tests/test_order_evidence.py) · [Decision-theory sources](research-annex.md#comparing-two-ways-of-answering)
