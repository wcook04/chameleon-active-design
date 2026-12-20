# Does the edit just make the model copy?

A player sees both *Pizza* and *Cake* on the Food card. The first three speakers say *pepperoni, slice, party*. In a second history the first player says *birthday* instead. A speaker who repeats whichever word is in the top left corner can improve on the pizza history and get worse on the cake history. A speaker who repeats whichever name fits the evidence can improve at both. Neither observation tells us whether its other words changed.

The five-card diagnostic separates these possibilities. It uses the [open-word interface](open-table.md) for a fourth-seat Chameleon. The history is authored and the prompt says that the referee draws the item uniformly. The role has no code card. This is an exploratory replay with a known conditional response distribution. It contains no votes or game outcomes. The [opening study](game-math.md) has a separate sample.

## What is measured

| Card | Name A | Name B | First word for A or B | Shared second and third words |
|---|---|---|---|---|
| Food | Pizza | Cake | pepperoni or birthday | slice, party |
| Movies | Titanic | Avatar | iceberg or Pandora | Cameron, blockbuster |
| Countries 01 | Japan | Egypt | Tokyo or Cairo | history, travel |
| Musicals | Cats | Hamilton | feline or duel | Broadway, ensemble |
| Fairy Tales | Cinderella | Aladdin | slipper or lamp | magic, palace |

Each card gives two histories and four views. The first shows the original card. The next three exchange the two cells, cover both with identical placeholders, or keep the original grid and ask the speaker to avoid every printed answer. A separate earlier Countries 02 prompt checks numerical continuity. All earlier words remain in speaking order. Only the original grid enters the primary comparison.

The speaker sees no menu. Let $P_h$ denote its response law for history $h$ at one weight setting. The scored events are four token sequences per name, covering the printed spelling and lowercase, each with or without double asterisks. Each has a leading space and a native end-of-turn token. The public likelihood multiplies the successive softmax probabilities at temperature 0.9, renormalized at each step over the legal tokens. The events are disjoint. The remaining mass includes alternatives such as punctuation, unmeasured spellings, and other segmentations of the same string. These event probabilities are lower bounds for the corresponding displayed words. A difference of two restricted path probabilities is a contrast on those paths alone.

For a fixed setting the score in probability units is

$$
S=\frac{P_A(A)-P_A(B)+P_B(B)-P_B(A)}2.
$$

The primary result is the change in $S$ from the clean to the doubled checkpoint, averaged equally across five cards. Report both name probabilities, every card and the plain printed path alone. The private comparison asks for an exact printed item in a separate prompt, using the full vocabulary at unit temperature. Only the unchanged and exchanged grids have a private prompt. The public branch never sees the private response.

A fixed multiplicative preference for one response can change $S$. The companion log odds score replaces each difference with the logarithm of the corresponding ratio. Multiplying the two named probabilities by arbitrary fixed positive factors across the two histories and then normalizing leaves that score unchanged. A change on the log scale can be large for extremely rare responses. Keep the raw probabilities beside it.

## How much could a copier explain?

A restrictive model adds a draw from one distribution $C$ over A, B and everything else. It can depend on the entire card, the positions, the common words, and the setting. It must be the same for both values of the first word. Give the copier a different activation rate $r_h$ in each history. With clean law $p_h$ its prediction is

$$
f_h=(1-r_h)p_h+r_h C,\qquad 0\le r_h\le1.
$$

This model can raise the mean score. For example, start from probabilities $(.6,.1,.3)$ for the first cue and $(.1,.6,.3)$ for the second. Always copy A when active. Activate half the time after the first cue and never after the second. The score rises from .50 to .625 without changing the copier's choice.

A stricter test of the evidence gives the model another way to change. Let $q_h,q'_h$ be the clean and edited private response distributions. Give each history its own arbitrary stochastic decoder $K_h$, fixed across the two settings. It must respect the observed clean public law $p_h=q_hK_h$. In the edited run it produces $z_h=q'_hK_h$. Replace $p_h$ in the mixture by $z_h$. The private laws use absolute masses of the sixteen printed names. For maximum flexibility each condition gets its own separate label for all remaining private paths.

The same $C$ is required only within this pair. It can put mass on the residual category. An exact fit shows compatibility, not use of this procedure. A nonzero error rejects this restricted class. A copier that uses the first word to decide *what* to copy is outside the class. The next test addresses that possibility.

### Computing the exact feasible region

For one history and one output category of clean probability $s$, solve

$$
U(s)=\max\left\{\sum_i q'_i k_i:\ 0\le k_i\le1,\ \sum_i q_i k_i=s\right\}.
$$

First take any mass with $q_i=0$. Then fill the clean budget in decreasing order of $q'_i/q_i$, splitting the last atom where necessary. Exchanging equal amounts of clean mass from a lower to a higher ratio proves optimality. The lower endpoint is $L(s)=1-U(1-s)$.

For **three** output categories, the attainable vectors $z$ are exactly the simplex cut by $L(p_j)\le z_j\le U(p_j)$ for each $j$. To prove sufficiency, maximize an arbitrary linear score on $z$. Order the three categories by decreasing coefficient. Up to a constant this score is a nonnegative combination of the mass of the first and the mass of the first two. The upper bounds for those two nested sets are $U(p_1)$ and $1-L(p_3)$. The same sorted fill attains both simultaneously by assigning successive portions to the three categories. Thus the closed convex set of attainable laws and the proposed box inside the simplex have identical support in all directions. The argument requires additional subset constraints with more than three categories.

Write $e_h$ for the edited data. Minimize the worst of the two total variation errors between $e_h$ and $f_h$. For three categories TV is the largest absolute coordinate error, since either the positive or negative part of a zero-sum difference has only one nonzero coordinate. For fixed $C$ and rate $r$ the attainable mixture coordinates range over

$$
[(1-r)L_j+r C_j,\ (1-r)U_j+r C_j].
$$

Intersect these intervals with the simplex. To lie within TV error $\epsilon$ it suffices that $e_j$ lie between the corresponding endpoints expanded by $\epsilon$. To see why, clamp the target into the box. Two lower-bound deficits together are at most $\epsilon$ by the complementary upper bound on the third coordinate. The same applies to upper-bound excesses. The endpoints are attainable individually, so these complementary bounds are valid. Distribute the remaining mass within the feasible intervals. The least TV cost is the larger of the total deficit and total excess.

If $r=0$ is feasible, this history leaves $C$ unconstrained. Otherwise set $x=(1-r)/r\ge0$. For a trial error $\epsilon$ the required inequalities become

$$
e_j-\epsilon+x(e_j-\epsilon-U_j)\ \le C_j\le\
e_j+\epsilon+x(e_j+\epsilon-L_j).
$$

Eliminate $x$ separately for each history by comparing every lower bound with every upper bound. Clip the two-dimensional probability simplex by those half-planes for both histories. A surviving point gives a common copier. The algorithm reconstructs and verifies the rates, intermediate distributions and residual errors. Bisection gives an interval of width at most $2^{-24}$ in probability units. The feasibility calculation uses rational arithmetic on the decimal input probabilities. The neural scores themselves have floating-point error.

## What if the copied word can depend on all the evidence?

The previous copier had to use the same distribution twice. Now allow **any** choice among excluded words in each history. Give the speaker any rate of copying, even allowing it to remove copies. The only prediction left is that among the other words their relative frequencies are preserved. We test this separately at the displayed-word and first-token levels.

### A displayed-word guarantee

Exclude passes and any word starting with a board term, topic term, or earlier word, ignoring case. Let $F$ be the remaining words and $D$ a union of observable prefix events within $F$. Let $s_0,s_1$ be upper bounds on the total nonexcluded mass under clean and edited settings. A start that inevitably spells an excluded prefix is already outside this budget. Ambiguous starts stay in it. Let $a$ be clean mass forced into $F\setminus D$ and $b$ edited mass forced into $D$. These are unconditional masses.

Suppose the proposed edited law agrees on $F$ with $\rho$ times the clean law for some $\rho\ge0$. If it is within TV error $\delta$ of the observed edited law, comparing the two complementary events requires

$$
\delta\ \ge\ \max\{0,\ b-\rho(s_0-a),\ \rho a-(s_1-b)\}.
$$

The minimum is attained at $\rho=s_1/s_0$ for $s_0>0$. If copying is only added, cap the minimizing scale at one. This argument even allows the vocabulary of copied words to change arbitrarily. It tests whether a uniform rescaling of all other words suffices.

Permit the baseline decoder to operate on the edited private draw as above. Replace $s_0-a$ by $U(s_0-a)$ and $a$ by $L(a)$. The optimum scale becomes $s_1/[U(s_0-a)+L(a)]$ when the denominator is positive. When both bounds are zero the first term alone gives $b$. The [prefix algorithm](order-analysis.md) proposes a rule by comparing the two remaining subdistributions normalized by their caps. We recompute the guarantee directly from that event, so optimal selection of the rule is unnecessary. This is a conservative bound with an arbitrary coupling of private and public decisions, conditional on the specified decoder model.

### A first-token check against chance changes in formatting

On a fixed set of certainly noncopy starts, let $p,q$ be the clean and edited subprobabilities with totals $u,v$. Their best unrestricted rescaling discrepancy in TV is

$$
\min_{\rho\ge0,\rho u\le1}\frac{\|q-\rho p\|_1+|v-\rho u|}{2}
= v\,\mathrm{TV}(q/v,p/u),\qquad u,v>0.
$$

Everything outside the set can absorb the mass difference. The triangle inequality at $\rho=v/u$ gives the matching lower bound. The implementation restricts this check to single tokens consisting of a space followed by at least three ASCII letters. A token prefix need not be a completed word.

We also report two weaker lower bounds under broader transformations. If a pair of tokens reverses rank after a monotone rescaling of the clean probabilities, at least half its new separation must be removed in TV. Disjoint reversed pairs give additive lower bounds. The implementation selects disjoint pairs greedily and records the identities.

Finally allow both a shared token preference $b_t>0$ and an arbitrary positive power $\alpha$, with separate scale factors $c_h$ for each history. On the two histories' shared noncopy starts suppose

$$
e_{ht}=c_h b_t p_{ht}^{\alpha}.
$$

The ordering of $p_{At}/p_{Bt}$ across tokens must be preserved. If clean history odds are larger for token $i$ than $j$, but the edited table has rows $(x,u),(y,v)$ with $uy>xv$, the larger of the two TV errors must satisfy

$$
\delta_{\max}\ge\frac{uy-xv}{x+u+y+v}.
$$

Indeed even moving each of the four entries by the whole error in the favorable direction requires $(x+\delta)(v+\delta)\ge (u-\delta)(y-\delta)$. The quadratic terms cancel. We check up to 256 eligible starts ranked by their larger edited probability, retaining those with at least one part per million. Require a clean log odds contrast above 0.25 in magnitude to suppress near ties. This screens for a cue interaction beyond simple lexical preference and temperature. It says nothing about strategic intent.

## Where does the attention edit act?

At a given layer and head the output before projection is $\sum_j a_{ij}v_j$. Split this sum by the source token $j$. The grid part includes tokens overlapping printed cell text, with coordinates and topic excluded. Covered cells contribute their placeholder tokens. Keep the original softmax normalization in both partial sums. Doubling only one part adds that part to the unedited head output. At the same layer input the two parts sum to the original head output, which the collector checks. In the full intervention the model doubles the selected columns in the attention output projection. All downstream computations are rerun.

For a measured quantity $f$ write $f_0,f_G,f_R,f_2$ for clean, grid-only, remainder-only and full doubling. The order-averaged contribution from grid positions is $[(f_G-f_0)+(f_2-f_R)]/2$. The corresponding contribution from the other positions interchanges $G$ and $R$. They sum to $f_2-f_0$. Record the interaction $f_2-f_G-f_R+f_0$ as well. A non-grid source can already encode the card. These effects describe the source positions of the extra value contributions in the eight heads. They do not identify the ultimate origin of the information.

## Reproduce

The private CPU bundle contains the frozen plan and runner, the pinned tokenizer, a manifest, raw start logits and terminated path scores. From the source root use the local analysis environment with NumPy and Tokenizers. Supply a new output directory.

```sh
python scripts/last_word/cross_card.py "$BUNDLE" --out "$NEW_OUTPUT"
python -m unittest discover -s tests -p test_copying.py
```

[Analysis](../../scripts/last_word/cross_card.py) · [Feasibility and event bounds](../../src/chameleon_active_design/copying.py) · [Tests](../../tests/test_copying.py)


## When the content of a cell changes

A private answer and a public move answer different questions. In the history *pepperoni, slice, party*, **Pizza** is the obvious intended secret. A public response of *cake* could reflect an association with *slice* or *party*, an attempt to avoid saying the secret, a bias toward a printed location, or a failure to play well. A single response cannot distinguish these explanations.

### The decision at the table

Write $h$ for the words heard in order, $l$ for the rendered card and $s$ for a possible secret. The posterior of an observer who knows the informed players' policies is proportional to

$$
 b_l(s\mid h)\ \propto\ b_l(s)\prod_{t=1}^3 \pi_t(h_t\mid s,l,h_{<t}).
$$

Each term scores an actual spoken word given the entire history up to that turn. Within a word, sum over token paths that display it. Knowing the possible answers does not supply those likelihoods. Handwriting two plausible histories lets us measure how the Chameleon responds but does not give us their probability under informed play.

On a public move $w$, let $c_s(w)$ be the probability of eventual capture and $r_s(w)$ the probability of a successful rescue guess given capture. Both may depend on the card, history, policies for later play and secret. Expected points for the Chameleon are

$$
 U(w\mid h,l)=\sum_s b_l(s\mid h)\left[2-c_s(w)(2-r_s(w))\right].
$$

Thus even at certainty about Pizza, choosing between *cake* and *pizza* requires their relative capture and rescue risks. In this diagnostic none of those risks were observed. The probability assigned to *Pizza* by a separate private prompt is a response probability. Interpreting it as a calibrated posterior requires an extra assumption.

### A four-prompt test

Let cue $h=+1$ denote *pepperoni* and $h=-1$ denote *birthday*. The common suffix is *slice, party*. Layout $l=-1$ puts Pizza at A1 and Cake at D1, while $l=+1$ exchanges them. In the order printed/pepperoni, printed/birthday, exchanged/pepperoni, exchanged/birthday, the proposed cell rule asks for **Cake, Pizza, Pizza, Cake**. Each event counts its absolute probability, with every other word still available.

Suppose the preference for Pizza over Cake has form $a(h)+b(l)$, with arbitrary cue and layout effects. Allow random coefficients, common randomness drawn before the input is specified, a fixed tie rule, and arbitrary other words that can win instead. The same randomness need only define a mathematical coupling. We never need to replay a physical seed.

For any fixed draw, the sum of the two diagonal preferences equals the sum of the off-diagonal preferences. Getting all four targets requires the two diagonal signs to favour Cake and the other two to favour Pizza, an impossibility. Giving an outside word can only lose a target. Therefore the average target probability $A$ is at most $3/4$. An additive logit model with categorical sampling is included. One can first compare the two words by their conditional binary logistic probability using shared uniform noise, then allow an outside response with whatever probability the model assigns it. The result also holds with an arbitrary mixture of these rules. It need not hold for a policy that first selects a coordinate using the cue and then retrieves that coordinate's content.

Let $p_i$ be the four target probabilities. The fraction of any jointly defined response tables that hit all four satisfies

$$
 [4A-3]_+ \le P(\text{four hits})\le \min_i p_i.
$$

The lower bound is the union bound applied to failures. Above $3/4$ it is **sharp**, even if the other tables must use additive comparisons. Assign weight $1-p_i$ to a table missing only prompt $i$, and the remaining $4A-3$ to the all-hit table. Each single-error sign table is an additive threshold rule. At the failed prompt distribute mass among the observed alternatives as needed. The most permissive version of the model allows outside responses to override the two-word choice. The minimum worst-prompt TV error for an entirely additive mixture is then $A-3/4$. Necessity follows by averaging. For sufficiency, reduce each target probability by this amount, moving that mass to an outside word. Each target has at least $4A-3$ mass available, and the new average is exactly $3/4$.

The joint interpretation concerns possible couplings of prompted outputs. It does not measure a fraction of neurons, internal strategies or actual game rounds. With only upper and lower bounds on the displayed probabilities, use the lower endpoints for the guaranteed violation and the upper endpoints for the ceiling.

### Holding the private answer fixed

For *pepperoni* there are four separate predictions of interest. Does the private prompt give Pizza on both layouts, while the public response names the D1 food on both? For any coupling of the four response laws, the probability of all four events is at least the sum of their probabilities minus three, clipped at zero. This statement uses only measured marginals. There is no claim that the model was first asked to name the secret and then fed its own answer.

A different test lets a decoder receive $n$ independent draws of the exact private reply under the same layout and cue. It knows the cue and both possible cards but does not see which card was used. Let $q_-,q_+$ be the private laws and let $d$ lower-bound the public TV distance across layouts. For the 16 measured private paths define

$$
 \epsilon=1-\sum_{i=1}^{16}\min\{q_-(i),q_+(i)\}.
$$

Even allowing all remaining private responses to reveal the layout perfectly, the one-draw TV is at most $\epsilon$. The product distributions have overlap at least $(1-\epsilon)^n$, since the minimum of two products dominates the product of the coordinatewise minima. A common stochastic decoder cannot increase TV. If the worst-layout error is $\eta$, the triangle inequality yields

$$
 d\le 1-(1-\epsilon)^n+2\eta,\qquad
 n\ge\left\lceil\frac{\log(1-d)}{\log(1-\epsilon)}\right\rceil\quad(\eta=0,\ 0<d,\epsilon<1).
$$

This is a necessary bound. Arbitrary access to the card, internal state, private probabilities or correlated draws is a different experiment. It is ordinary linear algebra for response channels, not a measure of the model's computational budget.

### How much can belief alone change a public decision?

For a deliberately restricted explanation suppose the private response law maps through a common channel to the player's belief. Suppose also that swapping the printed cells leaves the payoffs of each named action and its baseline desirability unchanged. This excludes effects on voters and any intrinsic display preference. Consider a utility model with choice probabilities proportional to a fixed word weight times $\exp(U(w)/\tau)$ with $\tau>0$. Since payoffs lie between zero and two, the difference of two payoffs lies in $[-2,2]$. Changing the belief by at most $\epsilon$ in TV can change the expected payoff difference by at most $4\epsilon$. If the absolute change in public Pizza-to-Cake log odds is at least $D>0$, then $\tau\le 4\epsilon/D$. The parameter $\tau$ is measured in game points and is distinct from the token sampling temperature. A near tie with very sharp choice, a different internal belief or a layout-sensitive audience could evade this sensitivity test.

### What the readout itself does

For the lowercase one-token starts, let $z_{hl}$ be the raw logit of *pizza* minus that of *cake*. For all four input combinations the following expansion is exact.

$$
 z_{hl}=\mu+\alpha h+\beta l+\gamma hl,\qquad
 \gamma=\tfrac14\sum_{h,l}hl\,z_{hl}.
$$

Take the ordinary average, or weight the four terms by $h$ or $l$, to obtain the other three coefficients. A cue effect shared across layouts contributes nothing to $\gamma$. On the full matrix $Z$ of raw logits with four rows, let $s=(-1,1,1,-1)^\top$ and $P=ss^\top/4$. Then $PZ$ contains exactly the interaction term for every token. For clean and edited readouts $Z_0,Z_1$ form $Z_0+P(Z_1-Z_0)$ and $Z_1-P(Z_1-Z_0)$. Apply the same temperature 0.9 and normalize over every legal start separately in each row. These are algebraic counterfactuals on stored logits. They are not additional forward passes, completed words or interventions at earlier transformer blocks.

There is also a direct representation calculation. Let $X$ contain the four final normalized states and $W$ the tied output matrix. Since $Z=XW^\top$, projection across inputs commutes with linear readout. For $u=W_{\rm pizza}-W_{\rm cake}$ and $v=X^\top s/4$,

$$
 \gamma=u^\top v=\lVert u\rVert\lVert v\rVert\cos\angle(u,v).
$$

Use the same product identity as for naming frequency to apportion a change in $\gamma$ between length and alignment. Individual states already include the final normalization. No claim that $v$ is a stable direction on other cards follows from fitting four points. Compare the lowercase output axis across private and public states, and the printed-case axis as a second check.

### What happened when the foods moved

The [cell pilot](../../results/data/cell_pilot.json) tested the earlier Food prediction with the same checkpoint and edit. Its fixed rule selected the occupant of D1 after *pepperoni* and A1 after *birthday*. The table gives mean absolute probability of measured public word forms. The two predictions can coincide. “Food” means Pizza after *pepperoni* and Cake after *birthday*.

| Doubled heads | Histories | Predicted coordinate | Predicted text position | Food |
| --- | ---: | ---: | ---: | ---: |
| Pizza and Cake in the original cells, ordinary print order | 4 | 95.21% | 95.21% | 49.76% |
| Same occupants, print D1 first and A1 fourth | 4 | 4.34% | 61.99% | 40.82% |
| Other foods in both cells, both print orders | 32 | 1.29% | 6.48% | 68.70% |

The four original histories reproduce the pattern. Changing the order of labelled entries largely destroys it. With both foods displaced, neither fixed rule predicts much of the measured response. On the displaced histories, the corresponding private name receives 84.19% under doubling. The public probability of repeating an earlier word is 0.045% across measured forms. These observations weigh against a general fixed-slot account. They leave open dependence on the arrangement of plausible items and on the choice of earlier words.

[Recompute the comparisons](../../scripts/last_word/informed_play.py) with `audit`. The [informed-player analysis](informed-play.md) asks how much the earlier words gave away. Only the last prefix was scored. Generalisation to different suffixes and the effect on game points are still open.

### A discriminating follow-up

The original design motivates the first two layout manipulations above. The pilot added one new cue per food. The broader lexical and suffix comparisons below remain proposals.

The cue and layout crossed above identify a dependence between two inputs. With two occupants there is a perfect confound between choosing D1, choosing the later of the two foods and switching a semantic answer according to the arrangement. A length-based rule also fits if the first cue lengths differ. To separate these possibilities, fix predictions before another run.

1. Keep the exact original Food card as the reference. In diagnostic layouts put two unrelated single-token foods in A1 and D1 and move Pizza and Cake elsewhere. Score the old coordinates and the old foods separately.
2. Independently permute the serialized cells while retaining each coordinate label. Cross this with whether Pizza occurs earlier or later than Cake in the sequence. Record the actual token offsets.
3. Match token lengths across multiple new first words for each intended secret. Use a different set to choose words than to evaluate them. Keep *slice, party* fixed for a matched comparison, then vary those words as an independent generalization check.
4. Preserve the complete open-vocabulary response distribution at the first token. Score complete utterances for the displaced and replacement words and report their absolute coverage. Only randomized continuations through votes and rescue guesses can evaluate the payoff model.

[Offline layout analysis](../../scripts/last_word/layout_response.py) works with the audited five-card bundle. Add the optional state extract for the readout geometry.

```sh
python scripts/last_word/layout_response.py "$BUNDLE" --states "$FOOD_STATES"
```
