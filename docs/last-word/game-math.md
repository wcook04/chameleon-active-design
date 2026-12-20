# The Chameleon with sequential decisions

**Derivations for the adaptive game** · [Decision model](concealment.md) · [Current rules](table-first.md) · [Implementation](../../src/chameleon_active_design/live_table.py) · [Tests](../../tests/test_live_table.py)

The opening sections derive the current game from the [deal](#the-deal-and-the-information-sets) through [public speech](#from-private-preparation-to-public-speech) and [settlement](#one-shared-table-through-settlement). The [final-guess calibration](stakes-pilot.md#a-bonus-that-competes-with-retirement) fixes the odds separately. It does not alter the deal used in a normal round.

The [earlier studies](#earlier-mathematical-studies-and-worked-examples) retain their original assumptions. Useful derivations include [the reader and its limits](#what-a-particular-reader-can-establish), [a worked Movies round](#movies-from-the-deal-to-the-last-word), [derivatives of a head edit](#differentiating-an-attention-head-through-the-model) and [the private-guess hypothesis](#could-one-private-guess-explain-the-next-word).

The essential distinction is between a **possible word** and a **public action**. Three informed players can prepare simultaneously. Four final decisions occur at different information sets. A later speaker can respond to an earlier one, and the earlier speaker knows in advance that this is possible.

### The deal and the information sets

Condition on the shared rules, topic grid $B$, dealer and clockwise order $i_1,\ldots,i_4$. Let $C$ be the physical seat of the Chameleon and $S$ the item. For random deals, the private roll has 48 equiprobable outcomes. The Blue code maps exactly three of them to each item. The hidden seat is independent and uniform. Thus

$$
P(C=i,S=s\mid B,\text{order})=\frac1{64}.
$$

This prior describes the random design. It does not describe a fixed test case or a model's subjective distribution. The actual roll never enters a player prompt. The analyst knows it. Under the printed public-roll procedure, conditioning on the roll can change the prior drastically if a player knows the code. That distinct case is derived in the older notes below.

An informed player observes their own status and $S$. The Chameleon receives its own status with no item. Everyone receives the same rules. Common knowledge of these rules includes the right to change a tentative idea, the no-repeat restriction, and the fact that the next speaker hears the accepted word. It does not imply common knowledge of model weights, private views or policies.

Write $H_t=((i_k,w_k))_{k=1}^t$ for accepted words, with $H_0$ empty. Let $D_i$ include the accepted private idea and any preparation retries visible to player $i$. Informed players draw $D_i$ independently conditional on the deal and fixed settings, with no public words available. $D_C=\varnothing$ by design. Let $a_i(D_i)$ denote the tentative word when it exists. Its legal availability depends on the subsequent history. A tentative word is never part of $H_t$.

### From private preparation to public speech

Let $P_i(d\mid s)$ be the subprobability of a successful informed preparation trace, and $m_i(s)=\sum_d P_i(d\mid s)$ its total success probability. Use $P_C(\varnothing)=m_C=1$. At a public turn, let $K_i(w\mid s,d,h)$ be the probability of delivering $w$ after the private retry procedure. The blind kernel $Q_i(w\mid h)$ has no secret argument. The omitted probability is an incomplete turn. The language model implements either policy by sampling tokens from a seat-specific prompt. For any successful trace $z$ of proposals, feedback and submission, its mass is the product of its conditional token probabilities. Summing over traces delivering the same public word gives its kernel. A single first token, or even one completed trace, need not have that mass.

For positive $m_i(s)$ define the informed public kernel conditional on successful preparation,

$$
I_i(w\mid s,h)=
\sum_d \frac{P_i(d\mid s)}{m_i(s)}
K_i(w\mid s,d,h).
$$

A private idea may make the final word more likely, but it cannot fix it. No other player has access to this trace. Each seat speaks exactly once in the circle. With fresh independent randomness across seats, the chance of reaching a particular prefix under candidate deal $(s,c)$ is

$$
L_t(s,c)=\left[\prod_{i\ne c}m_i(s)\right]
\prod_{k=1}^t
\begin{cases}
Q_{i_k}(w_k\mid H_{k-1}),&i_k=c,\\
I_{i_k}(w_k\mid s,H_{k-1}),&i_k\ne c.
\end{cases}
$$

The initial factor accounts for the fact that play starts only after all three preparations succeed. If preparation always succeeds it is one. A public observer who conditions on reaching the circle must adjust the starting prior accordingly. A zero-probability preparation makes the whole candidate deal impossible. For example the third word is scored given both earlier words, and the fourth given all three. A product of four word probabilities separately conditioned only on the item would analyse another game.

The Chameleon's reference belief is proportional to the design prior times $L_t(s,C)$. Its own policy term cancels between candidate secrets at a fixed prefix. Its choice can still alter later evidence by changing $H_t$. An informed voter $i$ knows $s$, rules out $C=i$, and weights each other seat $c$ by the role prior times $L_t(s,c)$. Their own private trace can replace their marginal term, cancelling across candidate roles under the independence assumptions above. If preparation succeeds surely and all relevant denominators are positive, the role weight relative to an all-informed reference reduces to

$$
\pi_c
\begin{cases}
Q_c(w_c\mid h_c)/I_c(w_c\mid s,h_c),&c\text{ has spoken},\\
1,&c\text{ has yet to speak},
\end{cases}
$$

where $w_c$ denotes the word by seat $c$, $h_c$ the history immediately before it, and $\pi_c$ the conditional role prior for the voter. Use full products when a reference term is zero. This gives a reason people can discount an excellent fourth word. It might have been easy to produce from the first three without knowing the item. The benchmark is an ideal observer with specified policies, not an assertion about how Qwen reasons.

### What counts as adaptation

For an informed player with a completed turn let $A$ mean that the private idea was still legal and $D$ mean the delivered word differed from it, ignoring case. Because an unavailable word cannot be delivered,

$$
P(D)=P(A^c)+P(A)P(D\mid A).
$$

The second term is a joint probability and is zero if no ideas remain available. The [audit](../../scripts/last_word/live_table.py) reports these cases separately. If no ideas are available, the conditional rate is undefined. An unforced change can result from ordinary sampling even at the first turn. There is no draft comparison for the Chameleon. Never code that absence as a switch.

To measure sensitivity to earlier words at fixed private state, compare the same player's response laws at two histories $h,h'$ with the same legal set. A useful pair is *Roast, Coop* versus *Coop, Roast*. Use a fixed observable $f$ such as retaining an available word and compare $E[f(W)\mid\operatorname{do}(h),d]-E[f(W)\mid\operatorname{do}(h'),d]$. Include an explicit incomplete outcome or give bounds. Swapping order also changes who spoke each word. The two histories need not be equally likely. Label this a controlled replay and never count it as two independent games.

### One shared table through settlement

After the fourth word, each actor privately records one note. Discussion follows the fixed floor, reply and stopping rules in the [master specification](table-first.md). At each decision the public state grows only with accepted events and announced declines. The acting seat also sees its own recorded memory. At the sealed vote, condition on the complete state $X$ including all four private memories. Conditional on independent ballot draws, the 81 possible ballots have probabilities $\prod_i p_i(v_i\mid X_i)$, with $v_i\ne i$. A player's marginal over other seats' hidden memories need not factorise.

Let $C_*$ indicate that the Chameleon is accused after any dealer tie-break. Let $J_*$ indicate both capture and a correct final guess. On completed rounds the terminal values are

$$
Y_C=1-C_*+J_*,\qquad Y_i=C_*-J_* \quad(i\ne C).
$$

Escape and rescue each count as survival. The team and Chameleon win indicators sum to one. Individual scores across all four seats do not. A failure has no payoff and stays in the scheduled denominator for bounds. Changing who has the hidden role changes both the information set and the objective. Evaluate a weight intervention against the same role, seat and incoming history, keeping other agents clean and recomputing all downstream decisions affected by the changed action.

---

## Earlier mathematical studies and worked examples

The numbered discussion below retains the assumptions of its individual experiments. The earlier public-roll, repeat-permitted, simultaneous-request discussion and optional-points examples are not the adaptive-1 rules. The current model above governs new single rounds.

## What a spoken word changes in The Chameleon

**Methods · version 6 · 13 December 2026.** On five earlier prompts an edit corrected a private answer. All ten corresponding sampled public words stayed fixed. Can knowing which opening was spoken help decode what another player says back? Can the edit change that opening? These are separate questions.

**Follow-up on the model.** [Interactions among attention heads](head-interactions.md) extends the parameter analysis to simultaneous edits, distinguishes changes in the vote distribution from use of the secret, and gives a test for downstream transmission.

**Reading guide.** Start with the Movies round on pages 22–24, then follow the model on pages 25–28. Pages 29–36 give an archive check, gain derivatives and a way to separate starts from completions. Pages 37–40 test whether one guess could account for speech and check the archive. Sections 1–21 derive the game and opening tests. No new checkpoint has played the proposed games.

## The shared board and the secret

Every player sees the topic, all sixteen entries, the dealer and the dice. The dealer speaks first. The second person hears one word, the third hears two, and the fourth hears three. Each speaker contributes one word. There is no intervening hint or question. The discussion starts after word four. The [printed rules, pp. 1–2](https://www.sutherlandshire.nsw.gov.au/__data/assets/pdf_file/0037/77887/Chameleon-rulebook.pdf) give an informed player two competing reasons to choose carefully. A revealing word may help the Chameleon. A cryptic word may attract suspicion.

**The deal.** Number the players in clockwise order from the dealer. Write $B$ for the public topic and board, $R$ for deck colour and the two dice, $F$ for the relevant code mapping, $S=B[F(R)]$ for the secret entry and $J$ for the seat dealt the Chameleon card. With fair dice and one hidden role, for a fixed board, colour and code mapping,

$$
P(J=j,R_{\rm dice}=(u,v),S=s\mid B,F,\text{colour})
=\frac{1}{4\cdot48}\,\mathbf{1}\{s=B[F(\text{colour},u,v)]\}.
$$

Both transcribed code cards contain every coordinate three times. Before seeing the dice the marginal probability of a given entry is $3/48=1/16$. Once the roll is visible, a player who knows the mapping knows the secret. The Chameleon lacks a code card. Its subjective prior is a mixture over mappings it considers possible,

$$
b_0(s)=\sum_f P(F=f\mid B,R,\text{private knowledge})\,\mathbf{1}\{s=B[f(R)]\}.
$$

A uniform prior after the roll needs a symmetry assumption. A model may remember a published code. We retain public dice in the game and use a separate uniform, private draw for the sixteen-way inference calculation. Each informed player's prompt receives the resolved item in lieu of a manual lookup.

**The information available to a player.** Let $H_t$ be the public history through event $t$, including who acted. Let $M_i$ contain player $i$'s private observations and past private actions. A policy $\pi_i(a\mid B,R,H_t,M_i)$ assigns probabilities to the next legal actions. At the start, $M_i$ contains the dealt role and, for an informed player, the item. The same network can implement four different policies because their inputs differ. Each player has a separate context. The software displays only public actions to peers.

**A concrete calculation.** Suppose the Chameleon says *ocean* on Movies. An informed player repeats it with probability .40 for one film and .10 for each of the other fifteen. These numbers are invented. Under a uniform prior a repeat changes the first film's probability from $1/16$ to $.40/(.40+15\times.10)=4/19$. If the second person had to copy regardless of the film, the probability stays $1/16$. The two identical words have different implications because the speaker had a different choice.

## How a language model becomes a player

**From a private view to a token.** A prompt renderer maps a player's view to an input sequence $x$. At output step $k$ the decoder reads $x$ followed by the already sampled tokens $z_{<k}$. Suppressing layer normalizations and position encodings, one attention head computes

$$
A_h=\operatorname{softmax}\!\left(Q_hK_h^\top/\sqrt{d_h}+M_{\rm causal}\right)V_h,
\qquad
o=\sum_h W_O^{(h)}a_h .
$$

Here $a_h$ is the head's vector at the current position. A residual stream carries $o$ forward through the remaining layers and feed-forward transformations. The final normalized state gives vocabulary logits $\ell_\theta=W_U\,\operatorname{norm}(h_L)$. This is the standard [causal attention construction](https://arxiv.org/abs/1706.03762). Section 25 gives the specific Qwen3 computation.

**The parameter change.** At a selected layer, multiplying the output projection's columns for head $h$ by $g$ adds $(g-1)W_O^{(h)}a_h$ at that layer for fixed inputs. We use $g=2$ on eight previously selected heads, throughout Player 2's word in the full game. The separate opening study in Section 10 edits a proposal by Player 1 instead. Later layers receive changed inputs. Multiplying the columns does not double the probability of a word. After the turn, the collector restores the original columns and checks the bytes and the output on a fixed prompt. Only the displayed text passes to another seat.

**Sampling.** For the available ordinary tokenizer IDs and the native end-of-turn token, denoted by $\mathcal V$, the executed law at each step is

$$
p_\theta(z_k=v\mid x,z_{<k})=
\frac{\exp(\ell_{\theta,v}/T)}{\sum_{u\in\mathcal V}\exp(\ell_{\theta,u}/T)},\qquad T=0.9.
$$

Each draw uses a fresh uniform variate. There is no top-$k$ or nucleus truncation. A highly probable association may recur across seeds. Predictability of the distribution and uncertainty about an individual draw are compatible. A sampled path $z$ ends at the first stop or at the length cap. Its probability is

$$
p_\theta(z\mid x)=\prod_{k=1}^{|z|} p_\theta(z_k\mid x,z_{<k}).
$$

Include the stop only if sampled. A capped prefix represents all its possible continuations. The cap is 12 tokens for a word and 40 for a discussion message. Finite decisions such as votes use a separate distribution obtained by normalizing complete candidate path probabilities including the stop at unit temperature. The final item choices are the sixteen printed names.

**What was actually heard?** Let $D$ display the first lexical word, preserving case. Empty replies become a visible pass. Record all extra text and cap hits privately. With multiple tokenizations and possible trailing text the public likelihood is

$$
K_\theta(w\mid x)=\sum_{z:D(z)=w}p_\theta(z\mid x).
$$

This sum can be expensive. A single path is sufficient for the paired estimator in Section 5. A public observer who heard only $w$ generally has less information. See [Chirkova et al., §2.1](https://aclanthology.org/2023.acl-short.1/) on tokenization and [Park et al., §2](https://arxiv.org/abs/2405.21047) on how restricting a decoder changes the distribution.

## Two different inference problems

**Guessing the item.** Let $w_i$ be the word spoken by seat $i$. In a round without hidden drafts, suppressing fixed public inputs, the ordered likelihood is

$$
P(w_{1:4}\mid s,j)=\prod_{i=1}^{4}K_i(w_i\mid s,j,w_{<i}).
$$

The third factor is the probability of *rescue* after *friendship, Pixar*. The fourth is the probability of *family* after *friendship, Pixar, rescue*. Scoring four isolated associations would assume away the dependence we want to measure. When a player knows its role and sees an informed reply, its item posterior updates by

$$
b_t(s)=\frac{b_{t-1}(s)K_t(w_t\mid s,H_{t-1})}
{\sum_u b_{t-1}(u)K_t(w_t\mid u,H_{t-1})}.
$$

The log odds between two items increase by the log ratio of their reply likelihoods. A blind player's own action provides no evidence to itself given its complete information, since its policy has the same factor under both hypotheses. That action still enters every later player's history. Hidden drafts, correlated strategy selection or other unobserved common causes require filtering a joint state and integrating them out.

**Identifying the player.** An informed player knows $s$ and rules out itself. For each remaining candidate $j$, the posterior is proportional to the prior times the full product above. If roles affect only the acting player's own policy, others receive no private role signal, and every informed likelihood is positive, cancel the common all-informed product. Then

$$
P(J=j\mid s,H_t,M_i)\ \propto\ P(J=j\mid s,M_i)
\begin{cases}
K_j^{\rm blind}(w_j\mid H_{j-1})/K_j^{\rm informed}(w_j\mid s,H_{j-1}), & j\le t,\\
1,&j>t.
\end{cases}
$$

Here $t$ counts spoken words only and the prior conditions on initial private information. At a zero denominator use the original products. This is a role calculation, distinct from inferring a word. [Sobotka et al., §3.4 and Appendix A.4](https://arxiv.org/html/2605.00226v2) use counterfactual role likelihoods in their Bayesian reference.

**What can we estimate without summing the vocabulary?** For the uniform private draw, the side experiment rescores the *sampled token path* of each informed player under all sixteen items, always feeding later players the actual public prefix. This yields $P(S\mid Z_{1:t},B)$ for a privileged analyst. A separate model reader sees only words and gives a normalized printed-name forecast $q$. With logs in bits and with the board and blind opener understood,

$$
4-\mathrm{E}[-\log_2 q(S\mid H_t)]
\ \le\ I(S;H_t)\ \le\ I(S;Z_{1:t})=4-\mathrm{E}[\mathcal H(S\mid Z_{1:t})].
$$

The first gap is expected posterior KL divergence, by adding and subtracting the log of the true posterior. The chain rule also gives $I(S;H_t)-I(S;H_{t-1})=\mathrm{E}[D_{\rm KL}(b_t\Vert b_{t-1})]$. The second gap is nonnegative because the words are a deterministic projection of the paths. These are population inequalities. Sample estimates can cross. A single surprising word can increase entropy even though conditional information is nonnegative on average.

## From the discussion to the score

**The path through the game.** Write $L$ for the initial deal and $X_t$ for the complete state, including all private memories. A complete trajectory consists of chance draws, words, discussion decisions, votes, any tie choice and a potential rescue. For each event let $P_t$ be its chance law or the acting policy. For simultaneous decisions use the product of private policies evaluated before revealing any current decision. With the complete state and independent random streams,

$$
P(\tau)=P(L)\prod_t P_t(a_t\mid X_t),\qquad X_{t+1}=f_t(X_t,a_t).
$$

A public history has the sum of these probabilities over every compatible private path. This is an [imperfect-information extensive-form game](https://www.mit.edu/~6.7980/efg_intro.html). The product does not assert independence after hiding private variables.

**Discussion.** After all four words, each eligible player privately requests the floor or waits. Let $p_i$ denote their request probabilities at this step. The probability of a particular requesting subset $A$ of eligible players $E$ is

$$
P(A\mid X)=\prod_{i\in A}p_i\prod_{i\in E\setminus A}(1-p_i).
$$

The empty set ends discussion. Otherwise a uniform draw selects a speaker in $A$. The probability that $i$ speaks is $\sum_{A\ni i}P(A\mid X)/|A|$. The speaker samples a message, everyone receives its text, and the process repeats. There are at most two messages per player. Players retain their own earlier requests. The scheduler and caps are experimental choices.

**Voting and rescue.** Write $v_i$ for each simultaneous vote, excluding self-votes, and $T(v)$ for the set with maximal counts. A unique leader is accused. For ties the dealer chooses among $T(v)$ with probabilities $d_k(v,X)$. Define $d$ as a point mass for unique decisions. Conditional on the pre-vote state and the true role $J=j$,

$$
c(X)=\sum_v d_j(v,X)\prod_i \pi_i^V(v_i\mid X),\qquad
r(X)=\sum_v d_j(v,X)\,g_s(v,X)\prod_i\pi_i^V(v_i\mid X).
$$

Here $g_s$ is the probability the caught Chameleon guesses the true item after the public votes. Thus $r$ is a joint probability. For capture indicator $C$ and joint rescue indicator $R_*$, the Chameleon's points are $Y=2(1-C)+R_*$. Expected points are $2(1-c)+r$, escape probability is $1-c+r$ and an informed player expects $2(c-r)$. Average over pre-vote histories for the full round. A rescue rate among catches alone can move in the opposite direction from expected points.

**Integrating the ballot.** At a fixed pre-vote state there are $3^4=81$ vote vectors. The runner computes their probabilities. The chance that $j$ leads alone is a lower bound on $c(X)$. Adding the chance that $j$ shares the lead gives the upper bound. Uniform choice among tied leaders is a comparator. The recorded game still lets the dealer choose.

**Optimal play.** At information set $I$, fix the opponents' continuation policies. The value of action $a$ is $\sum_x P(x\mid I)\sum_{\tau} P(\tau\mid x,\operatorname{do}(a))u_i(\tau)$, summing over compatible states and continuations. A best response maximizes this value. The most probable secret is optimal for a single final guess. An earlier word can change votes and future evidence. For the optional race to five, extend $X$ with cumulative scores, rotate the dealer to the previous Chameleon, switch decks, and recurse to terminal win utility with a specified simultaneous-finish rule. The current experiment estimates single-round policy effects. It does not solve an equilibrium.

## Estimating the effect of one turn

**What changes.** Keep the board, dice, roles and first spoken word fixed. Draw Player 2's complete reply independently under the clean policy $p$ and doubled policy $q$. Denote the paths by $x$ and $y$. Restore clean weights. Replay the two branches using the same downstream random tape $U$, independent of both draws. Let $Y(z,U)$ be final Chameleon points if the second path was $z$. Later players can see only $D(z)$. The direct paired difference is

$$
\Delta=Y(y,U)-Y(x,U).
$$

This targets the difference in expected points for the two policies. No special vocabulary is needed. If the two paths display the same word, the rest of the table must agree exactly. A discrepancy stops collection.

**A second estimator using the weights.** We can compute all four likelihoods $p(x),q(x),p(y),q(y)$ by sampling and rescoring just the two realized paths. Conditional on the unordered pair, common history and tape, the relative probabilities of the observed assignment and its reverse are $p(x)q(y)$ and $p(y)q(x)$. The two assignments give differences of opposite sign. Consequently their conditional average is

$$
\widetilde\Delta =
\frac{p(x)q(y)-p(y)q(x)}{p(x)q(y)+p(y)q(x)}\ \Delta
=\tanh\!\left(\frac{\log q(y)-\log p(y)-\log q(x)+\log p(x)}{2}\right)\Delta .
$$

Use natural logs inside the hyperbolic tangent. The expression is unchanged if the observed paths and their outcomes are exchanged. Equal paths give zero. By iterated expectation the second estimator has the same mean. By the [law of total variance](https://www.statslab.cam.ac.uk/Dept/People/djsteaching/S1B-15-all-lectures.pdf#page=55) its variance per pair is no greater under the stated assumptions. This is an application of conditioning. We make no priority claim.

**Worked example.** Suppose $p(x)=.4$, $p(y)=.1$, $q(x)=.2$, $q(y)=.3$. If the table pays zero after $x$ and two after $y$, the observed difference is two. The two assignments have relative weights $.12$ and $.02$. The conditional difference is $2(.12-.02)/(.12+.02)=10/7$ points. If $p=q$, the conditional estimate is exactly zero even when two independent draws happened to produce different outcomes. A negative weight is possible when the reversed assignment was more likely.

**How sensitive is the game to a parameter?** For a differentiable gain $g$ used only on turn two, a fixed token support and bounded paths, differentiating the trajectory sum gives

$$
\frac{d\,\mathrm{E}_g[Y]}{dg}=
\mathrm{E}_g\left[(Y-b)\sum_k\frac{\partial_g\ell_{z_k}-
\sum_v p_g(v\mid x_k)\partial_g\ell_v}{T}\right].
$$

Here $x_k$ is the current token context and $b$ can depend on the pre-turn history. The derivative of the log path probability has conditional mean zero. This [policy gradient identity](https://proceedings.neurips.cc/paper_files/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html) explains how a local change can affect a later payoff. The runner measures a finite intervention and takes no gradients.

**When the argument fails.** The two Player 2 draws must be independent given their shared history. A shared token seed at that turn, filtering malformed words, rerolling leaks, or unrecorded decoding changes can invalidate the product. Later behavior must depend only on public text, private game information and the downstream tape. If an edit persists into later seats it changes the intervention and the formula no longer follows. The variance result concerns the true stochastic policy, up to numerical scoring error. It supplies no guarantee of a large or favorable effect. The implementation retains the ordinary paired difference as a check.

## What the free-word comparison can establish

**Keep the original source question.** In the separate diagnostic the Chameleon samples the opening $A$ with the public topic and grid but no public roll. An independent uniform draw $S'$ is shown to Player 2, who treats it as real. That player samples a reply $B'$ from its unrestricted word policy. In the shared world the true item is $S=S'$. In the independent world it is a fresh uniform $S$ unrelated to $S'$. The marginal reply law is identical given $A$.

The reader receives the same two spoken words with three different private notices. Write $Q_1,Q_0,Q_?$ for its forecasts under shared, independent and undisclosed provenance. No notice enters the game. For one sampled pair the gain over withholding the source is estimated by

$$
\widehat G=\frac12\left[\log_2\frac{Q_1(S')}{Q_?(S')}
+\frac{1}{16}\sum_{s=1}^{16}\log_2\frac{Q_0(s)}{Q_?(s)}\right].
$$

In the shared world the first ratio is evaluated on the actual shown item. In the independent world the true item can be integrated out exactly. Taking expectation over $S'$ and its sampled reply yields the desired two-source log-score improvement. This works for words no designer thought to include. Report the two terms separately. Merely ignoring unrelated evidence can help. Compare with a reader that resets to uniform on independent draws but keeps its undisclosed forecast on shared draws. No natural repetition rate is assumed. Count rare repeats rather than filtering for them.

**Why the old ceiling disappears.** If the reply space has $m$ actions, let $k_s(b)$ be the reply law under item $s$ and $\bar k(b)$ its marginal. The overlap of the shared and independent laws of $(S,B')$ is at least $\sum_b\bar k(b)^2\ge 1/m$. With equal source priors this puts a ceiling of $1-1/(2m)$ on ideal source classification even after a common continuation. Four allowed replies give 87.5%. Free words invalidate the four-action assumption.

There remains a different bound. With sixteen uniform secrets $\bar k(b)\ge k_s(b)/16$. The same overlap is at least $1/16$, so accuracy is at most $31/32$, or 96.875%. Equivalently, an independent draw coincides with the real item one time in sixteen. Even an observer who recovers both items must allow for that coincidence. Disjoint word sets for the sixteen items and perfect later disclosure attain the bound in an idealized example. These ceilings apply only to the auxiliary source problem. The new experiment does not estimate this late source classifier from its short probe.

**Scope of inference.** The full-game comparison concerns a paired effect on Chameleon points at a fixed checkpoint. The four rotations share a roll. The two Countries boards share a family. Report paired differences, the conditional estimate, separate results by seat, topic means and their leave-one-family-out range. An edit to an informed speaker can have the opposite effect to the same edit on the Chameleon. Six familiar boards and one checkpoint cannot establish general strategic intelligence or a particular mechanism. [Karabag et al., §§4.2 and 5.3](https://arxiv.org/html/2501.19398v2) already study strategic communication and steering in this game. The proposed comparison asks what changes downstream of one freely sampled turn.

## Why a convincing word can give the game away

Consider a single speaking turn. Fix the topic, public history and a prior $\rho$ on the item. An informed speaker who knows item $s$ uses a word distribution $k_s$. A Chameleon with the same prior can privately draw a plausible item from $\rho$ and imitate the informed speaker for that item. This gives the **posterior predictive distribution**

$$
m(w)=\sum_s \rho_s k_s(w).
$$

Someone who sees only the next word faces exactly the same distribution in both roles. Someone who knows the item sees $k_s$ in one role and $m$ in the other. A single word can therefore be completely uninformative to one listener about the role and highly informative to another.

**A common likelihood ratio.** An item-aware observer weighing the informed role against this imitation uses the likelihood ratio below. An observer learning the item from an informed speaker uses the same ratio,

$$
\frac{k_s(w)}{m(w)}
=\frac{P(S=s\mid W=w,\ \text{informed})}{\rho_s}.
$$

If a word quadruples the probability of a particular item, it provides two bits of evidence for the informed role to a listener who knows that item. This concerns one word under two hypothetical roles. The prior odds of the roles still matter.

**Where the equality breaks.** For an arbitrary blind policy $b$, insert $m(w)$ in the log ratio and sum over $(s,w)$ with weights $\rho_s k_s(w)$. With KL divergence in bits,

$$
\sum_s \rho_s D_{\rm KL}(k_s\Vert b)
= I(S;W) + D_{\rm KL}(m\Vert b).
$$

The first term measures what an informed word reveals about the item. The second measures how unusual the blind speaker sounds even after averaging over plausible items. The predictive distribution minimizes this particular expected evidence against a blind explanation. Infinite divergence is possible if $b$ rules out a word used by an informed player. Maximizing the chance of winning is a different objective.

**Reversing the question changes the strategy.** For positive finite laws, minimizing $\sum_s \rho_s D_{\rm KL}(b\Vert k_s)$ gives $b(w)\propto\prod_s k_s(w)^{\rho_s}$. Substitute the normalized geometric mean into the sum to obtain one KL divergence plus a constant. Sampling a plausible item can produce a very specific word. Seeking a word acceptable under many items favors shared associations. For two equally likely items whose probabilities of a particular word are .99 and .21, the arithmetic mixture assigns .60. In a binary vocabulary the normalized geometric mixture assigns about .84. The two objectives can produce visibly different play.

## How much can four words reveal about the hidden role?

Here is a benchmark for the uninterrupted speaking phase. It allows arbitrary dependence on earlier words, repeated words and different policies at different seats. Assume the same informed policy is used at each given seat under each possible role assignment, with no private signal about the other seats. All parties in this calculation share a prior on $S$ independent of the hidden seat. Real models may depart from the benchmark.

**Reference experiment.** In a hypothetical round $P_*$ every speaker is informed. Keep the prompts of the informed players unchanged. Write $H_i=W_{1:i}$ and $\rho_i$ for the posterior in this reference after $i$ words. In $P_j$ only player $j$ lacks the item and draws from the predictive mixture of Section 7 using $\rho_{j-1}$. This is feasible given the stipulated policies since every earlier player is informed. No later player receives the role assignment.

**Identity.** For the joint law of the item and all four words, with positive probabilities on the reference paths,

$$
\log_2\frac{P_*(s,H_4)}{P_j(s,H_4)}
=\log_2\frac{\rho_j(s)}{\rho_{j-1}(s)},\qquad
\sum_{j=1}^4 D_{\rm KL}(P_*\Vert P_j)=I_*(S;H_4)\le 4.
$$

Only factor $j$ differs at a fixed realized history. Its ratio is the update in Section 7. Summing the four logs cancels the intermediate posteriors. Taking expectation under $P_*$ proves the identity. The ceiling is the entropy of a uniform sixteen-item deal. The expectation is under the all-informed reference. With an arbitrary blind policy the extra term from Section 7 appears at each seat, averaged over reference histories. Adding measurements from four ordinary games does not evaluate this sum.

**Two consequences.** First, the public prefix through seat $j$ has the same marginal law under $P_j$ and $P_*$. A spectator without the item can only distinguish these two worlds once a later speaker reacts. A last-seat imitation has no such later word. An informed voter can use the item immediately.

Second, take any set of $m$ possible hidden seats with equal prior and an observer guessing one of them from the item and four words. Under the reference, draw a fictitious index independently. Success is $1/m$. Under the corresponding mixture of $P_j$, write success as $a$. Applying the log-sum inequality to success and failure in the joint law including the index gives

$$
D_{\rm KL}\bigl({\rm Bern}(1/m)\Vert{\rm Bern}(a)\bigr)\le 4/m .
$$

For four candidates this implies $a\le .79784$ and for three $a\le .89849$, rounded upward. This is a loose upper bound for a single classifier against this specified imitation. It excludes debate, correlated private signals and the collective vote. It makes no prediction of the observed win rate.

## What speaking first can buy

The dealer gets no preceding word. The dealer can, however, influence three responses. Let $A$ denote the Chameleon's first word and $R_t$ the subsequent public words through $t$ replies. In the following sections the dice are replaced with a private uniform draw, and all probabilities condition on the board. The response symbol $R_t$ is local to this experiment. The first-seat Chameleon receives no information about $S$ before speaking, so $A$ and $S$ are independent. From the chain rule,

$$
I(S;R_t\mid A)-I(S;R_t)
= I(S;A\mid R_t)
= I(A;R_t\mid S)-I(A;R_t).
$$

The opening can contain zero information about the secret by itself and still be essential for interpreting an answer. High sensitivity to an opening alone proves little. A rule that always copies the opening has equally high dependence with and without the secret and the difference vanishes.

**A worked example.** Suppose there are two equally plausible films left. For one opening, an informed player's two possible responses line up with the films in one order. For another opening they line up in reverse. Let the two openings be equally likely. The response alone leaves both films equally likely. Hearing the opening as well determines the film. With a ten percent independent response error the advantage becomes $.9-.5=.4$ in one-guess accuracy and $1-h_2(.1)\simeq .531$ bits, where $h_2$ denotes binary entropy. For example, imagine the openings *friendship* and *ocean* are associated with different readings of *rescue* on the Movies card. The two films could be *Toy Story* and *Finding Nemo*. The numerical policies are invented. No such relationship has been measured.

**Why more words can erase the effect.** Let $J_t=I(S;A\mid R_t)$. The next response changes it by

$$
J_{t+1}-J_t=I(S;W_{t+2}\mid A,R_t)-I(S;W_{t+2}\mid R_t).
$$

If the next player gives away the answer, both listeners know it and $J_{t+1}=0$. The listener who heard the opening has lost no information about the secret. Its advantage has simply disappeared. This is why the first reply is measured before the full sequence.

**Choosing a strategy.** For a fixed opening $a$ define the expected information gain $I(S;R_t\mid {\rm do}(A=a))$. Its average under the randomized opening law is $I(S;R_t\mid A)$ here. A policy could maximize this criterion as in [sequential Bayesian experimental design](https://proceedings.mlr.press/v139/foster21a.html). A rational player also cares about being caught. Improving the interpretation of replies establishes neither purposeful questioning nor a better opening than silence. The latter needs a separate intervention on what later speakers see.

## One real opening and one unplayed alternative

**Design.** On the same public board, have two isolated copies of the first-seat Chameleon each give one word. The first uses the original weights. The second doubles the contributions of the eight archived heads only for this proposal. Restore the weights. Let $U=(a_0,a_1)$ be the two displayed words. Keep duplicates, invalid attempts and passes. No player sees a menu. A fair private coin $D$ selects which proposal is spoken. The three informed players respond in order with the original weights. The secret $S$ is uniform and independent of the proposals and coin. Nothing about the edit, coin or alternative appears in these prompts.

**Target.** In this section and the next, all entropies and decisions condition on the pair $U$ and board, with averages over their design distribution. Let $R$ be the displayed responses to date. Consider an observer who knows the two possibilities. What does it gain from being told which one the table actually heard?

$$
J=I(S;D\mid R,U),\qquad
V=\mathrm{E}\max_s P(s\mid D,R,U)-\mathrm{E}\max_s P(s\mid R,U).
$$

Knowing the index adds at most one bit. The guessing advantage lies in $[0,1/2]$. At each $R,U$ the hidden observer can use the better of the two index-specific guesses, securing at least half the informed observer's success. Both ceilings can be attained. When the words coincide, the index has no effect.

The pair is independent of the secret. Conditional on the selected word the unused alternative cannot influence the continuation. Therefore the first observer could achieve its optimum using just the selected word and the responses. The second gets extra side information relative to someone who sees only the responses. In consequence $J$ and $V$ are conservative for the corresponding value of seeing the actual opening versus seeing the responses alone, under this mixture of opening policies.

**Use the weights to evaluate worlds that did not happen.** Let $Z$ be the full token paths of the responses. For every index $d$ and item $s$ compute

$$
L_{ds}=\prod_{i=2}^{t+1}
 p_i(z_i\mid s,a_d,R_{<i}),\qquad
\pi_{ds}=\frac{L_{ds}}{\sum_{e,u}L_{eu}}.
$$

Here $R_{<i}$ contains only earlier responses. Reuse the actual tokens and displayed response history, changing the proposed opening and private item in the prompts. Every later player sees the displayed words, including the hypothetical opening. The uniform joint prior cancels. These 32 likelihoods describe one observation. They are neither 32 independent games nor probabilities assigned to 32 suggested words.

## What a particular reader can establish

**An auxiliary comparison.** Section 17 gives the primary bound independent of reader quality. The reader with the opening sees the words alone. Run that reader in isolation with $a_0$ and then $a_1$, holding the displayed responses fixed. Denote its sixteen-item forecasts by $q_d$ and their first maximizing entries in printed order by $g_d$. The opponent without the index gets the entire response token record $Z$, including any unsaid continuation. It knows the generating policies and can choose the item with highest posterior probability. If the first reader wins this contest in expectation, the opening has positive decision value for a public observer.

**Calculation.** For the posterior $\pi$ of Section 10 define

$$
M=\sum_d\pi_{d,g_d},\qquad
B=\max_s\sum_d\pi_{ds},\qquad
C=\sum_d\max_s\pi_{ds}.
$$

$M$ integrates the actual reader's hit over the unknown index and item. $B$ is the best hidden-index accuracy given the raw paths. $C$ grants both the raw paths and index. Put $g_*=\arg\max_s(q_0(s)+q_1(s))$. It is an implementable hidden-index decision since it uses only the pair and the public replies. It need not give the Bayes answer. Then

$$
\mathrm{E}\underbrace{\bigl[\mathbf 1\{g_0\ne g_1\}(M-B)\bigr]}_{\ell_{\rm reader}}
\ \le\ V\ \le\
\mathrm{E}\left[C-\sum_d\pi_{d,g_*}\right].
$$

**Proof.** Fix the pair and the public responses before averaging any unspoken tokens. The public observer given the index could use $g_d$. Its optimum is at least the conditional mean of $M$. The observer without the index cannot beat the conditional mean of $B$, since any decision using the words alone is available from the raw paths. This proves the lower bound where the guesses differ. Where they agree, the actual public advantage is nonnegative, so we may use zero. Granting raw paths to the first observer and using $g_*$ for the second proves the upper bound.

**Why the order matters.** The agreement event must be public. Replacing each negative $M-B$ by zero after inspecting the private paths generally biases the lower bound upward. A single block can be negative. Keep it. The inequalities concern averages under the sampling law. $-1\le\ell_{\rm reader}\le 1/2$ since $M\le C$ and $B\ge C/2$.

**A useful failure.** If even the full raw paths do not help the observer who lacks the opening, the comparison is favorable. If a model routinely writes an answer after its first word, the opponent can exploit it. A weak bound in that setting can reflect a lossy public interface or a poor reader. It does not prove that the words were useless.

## How many bits are in the public interaction?

A tempting shortcut is to calculate $I(S;D\mid Z,U)$ and call it an upper bound on $J$. Conditioning on additional information can move conditional mutual information either way. The distinction matters precisely because one spoken word can correspond to several complete token records.

**Two exact counterexamples.** Label the sixteen items by four-bit strings and let the response be the item with its last bit flipped when $D=1$. With both alternatives possible, the response alone narrows the item to two. Knowing the opening resolves the final bit.

- Include a trailing private tag identifying $D$ in the response path and remove it from the public display. Given the path there is zero uncertainty about $D$, so the conditional information is zero. The public interaction is one bit.
- Put the informative response in an unspoken continuation behind a constant displayed word, with no private tag. The public interaction is zero and the raw interaction is one bit.

**A usable inequality.** Predict which proposal was sent from the pair, displayed responses and a hypothetical item $s$. Let $r_d(s)$ be any strictly positive normalized prediction using those inputs. The collector uses $7/8$ of $q_d(s)/(q_0(s)+q_1(s))$ plus $1/16$, using equal probabilities for a zero denominator. This is a fixed predictor, with no calibration assumption. Write $H_\pi$ for entropy under the per-path posterior. Then

$$
\mathrm E\!\left[H_\pi(D)+\sum_{d,s}\pi_{ds}\log_2 r_d(s)\right]
\le J \le 1-\mathrm E H_\pi(D\mid S).
$$

To see this, expand $J=H(D\mid R,U)-H(D\mid S,R,U)$. In the first term, conditioning on $Z$ instead of its display gives a lower bound. In the second term predictive cross-entropy gives an upper bound, since the excess is a nonnegative KL divergence. Integrate using $\pi$. For the opposite direction, use the one-bit prior ceiling and give the second term the full paths. The lower bound loses exactly the hidden-path information about $D$ given the display plus the prediction error in KL. See [Poole et al.](https://proceedings.mlr.press/v97/poole19a.html) for the general variational principle.

**Opening influence and information differ.** If the table always echoes the selected opening, then $D$ can be perfectly legible but $S$ remains unknown. The information upper bound above may be a full bit in that case. Its looseness is deliberate. Measuring the ease of recognizing the opening would answer a different question.

## Separate the reader, the speaker and the intervention

**Can this reader use the connection?** In the same episode compute the matched accuracy $M$ and the accuracy after substituting the unused word, $\sum_d\pi_{d,g_{1-d}}$. Their difference averages the hit-rate change for this fixed reader. It need not be a lower bound on $V$. A response could state the secret and echo the opening. A reader might fail every time the echo is inconsistent. Matching would improve accuracy by one even though an ideal reader can already recover the secret from the response alone.

**What would a listener who knows the item detect?** For the first reply, fix the opening. Compare an informed speaker with a blind speaker using the predictive mixture over the uniform sixteen items. Grant the observer the item and equal prior odds of the roles. Its optimal role-classification accuracy $A$ satisfies

$$
\frac12\left(1+\mathrm E M-\frac1{16}\right)
\le A\le
\frac12\left(1+\mathrm E\left[\frac12\sum_{d,s}
\left|\pi_{ds}-\frac{\pi_{d+}}{16}\right|\right]\right),
\qquad \pi_{d+}=\sum_s\pi_{ds}.
$$

The simple test calls the speaker informed when the reader's guess matches the given item. In the blind arm the match probability is $1/16$. For the upper bound allow raw paths. The best equal-prior test succeeds with half of one plus total variation, obtained by summing the larger mass at each observation. In the blind arm the item is independent of the paths given $d$ and the marginal path law is unchanged. This yields the sum displayed above. Later prefixes compare an entire response sequence with one generated for an independent item. This benchmark never assumes Qwen actually plays the mixture.

**Did the weight edit improve the replies the reader received?** For a fixed pair let $u_d$ be the probability the original reader guesses correctly if opener $d$ is sent and the table regenerates its replies. Only one continuation was sampled. The centered score

$$
T=2(\pi_{1,g_1}-\pi_{0,g_0})-(\pi_{1+}-\pi_{0+})
$$

has conditional mean $u_1-u_0$. Start with twice the signed hit minus the sign, taking sign $+1$ for the edited opener and $-1$ for the original. Average over the fair coin and then condition on the sampled path. This gives $T$. Each contribution is bounded and $|T|\le1$.

Finally multiply $T$ by the assignment weight of Section 5 for the two **opening paths**. The mixture law of the suffix is unchanged by swapping those paths since the selection coin is fair. $T$ changes sign. Conditioning on the unordered proposals and the suffix therefore preserves the mean and cannot increase variance. This effect concerns decoding after an edited opening. The separate full game edits Player 2 and measures points.

## A fixed-sample test for useful information

Freeze the first reply as the sole primary time point. The other two prefixes can show persistence or erasure. They are measured on the same path. A sixteen-item likelihood table, a second opener, a longer prefix or a second reader forecast contributes no new independent block.

**Panel.** The proposed design uses eight fresh blocks on each of six fixed cards. One block uses a new secret, proposal draws, coin and response draws. Give each of the five topic families weight $1/5$. Each of the 32 single-card observations has weight $1/40$ and each of the 16 Countries observations has weight $1/80$. Inference concerns repeated draws on these fixed boards. Sharing a secret draw, proposals or response randomness across blocks would require a different analysis.

**One-sided confidence statement.** For block $i$ let $V_i$ be its population public guessing advantage and $\ell_i$ the signed reference lower score in Section 17. This choice precedes any model observations on the new task. Let $n=48$, $w_*=\max_i w_i$, $V_{\rm panel}=\sum_i w_i V_i$. Form

$$
E_0=\prod_i(1+w_i\ell_i/w_*),\qquad
L_{.95}=\max\{0,n w_*[(.05 E_0)^{1/n}-1]\}.
$$

Each factor is nonnegative. Independence, the lower-bound proof and the arithmetic-geometric mean inequality imply

$$
\mathrm E E_0 \le \prod_i(1+w_i V_i/w_*)
\le (1+V_{\rm panel}/(n w_*))^n.
$$

Markov's inequality now gives $P(L_{.95}>V_{\rm panel})\le .05$. Under a zero advantage the product has expectation at most one. A value above 20 supports a positive effect. This is a fixed-panel application of [betting on bounded means](https://doi.org/10.1093/jrsssb/qkad009). The proof assumes the scored path laws match the sampler and draws are independent. It offers no protection against a changed decoder or searching many designs.

**Sensitivity.** If every signed score were .05, the product would be 7.07 and the lower confidence bound zero. At .10 throughout, the product would be 46.09 and the lower bound .0211. Heterogeneity can reduce the product. These arithmetic scenarios do not estimate power. A weak bound warrants an inconclusive result.

**When the design cannot decide.** Suppose the lower score is positive on $d$ single-card blocks and $c$ Countries blocks. Even if every positive score reached its maximum, the product could be at most $1.5^d 1.25^c$. Seven positive blocks cannot clear 20. The reader comparison has a separate ceiling based on changed guesses. It is descriptive. Neither ceiling justifies selecting draws or extending the fixed panel.

**A weaker diagnostic.** Under the null that the displayed response law is the same for the two proposals given the item and pair, the coin stays fair even after observing that response. Count blocks in which exactly one reader is right. Conditional on this set, the matched winner count is binomial with success probability $1/2$. Report the exact upper tail, or one when no blocks qualify. Rejecting this null alone cannot establish positive decision value.

## What would constitute better play?

**Keep the objective explicit.** Fix the other policies. At a speaking turn write $c(a)$ for the capture probability after intervening to say word $a$, and $r(a)$ for joint capture and successful rescue. These probabilities integrate over the speaker's information set and all subsequent decisions. For two words, the Chameleon's change in expected points is

$$
Q(a)-Q(b)=-2[c(a)-c(b)]+r(a)-r(b).
$$

A word that raises capture risk by .10 needs more than .20 additional joint rescue probability to be better on points. For the binary objective of escaping, it needs only .10. A policy that changes $(c,r)$ from $(.30,.05)$ to $(.40,.20)$ improves escape from .75 to .80 and reduces expected points from 1.45 to 1.40. A more accurate reader may have no chance to exercise that skill. Comparing rescue accuracy only among those caught selects different trajectories.

**Where optimal inference pays off.** On reaching a rescue, let $b$ be the posterior given all evidence then available, including the votes and any dealer decision. A stochastic guess law $q$ succeeds with probability $b^\top q$. The one-step regret averaged over the original deals is $\mathrm E[\mathbf 1_{\rm caught}(\max_s b_s-b^\top q)]$. This is the improvement available by changing the final guess alone while freezing all earlier play. The private first-reply test never measures this final posterior.

**What the intervention can move.** If the original and edited opening laws on displayed words are $p$ and $q$, and only the text reaches later players, the change in expected points is $\sum_a(q(a)-p(a))Q(a)$. Since points lie in $[0,2]$, its absolute value is at most $2\,{\rm TV}(p,q)$. For a one-guess success rate replace two by one. Changes to hidden tokens can be large even when the displayed laws coincide. This is why both the executed paths and their visible projections are saved.

**What the evidence would justify.** A positive public-value bound establishes that knowing which proposal was sent improves the best achievable guess under the stated mixture. A positive matched effect describes a particular reader. A positive edit effect describes the specified weight change. A seat contrast includes being heard, hearing others, and possibly breaking ties. A point advantage requires the actual game. None of these results alone establishes strategic intent, a specialized circuit or a general advantage to speaking early.

The tests include exhaustive finite examples of copying, an opening-dependent code, irrelevant trailing text and a misleading reader. These are checks of the mathematics. Evidence about a checkpoint requires new observations.

## Which parts of the earlier evidence still apply?

The December archive contains two different comparisons. We reanalyzed the stored records before collecting any open-table observations. All counts below describe the archive. They are controls for the design, with no claim of replication.

**Private naming against public speech.** The day run paired the original and doubled Qwen3-4B settings on 48 authored three-word histories. The model answered with a printed item in one prompt. In another it spoke as the last player, once greedily and once under each of two seeds. Every comparison below joins the same roll, side and cue order. Call a spoken response changed if at least one of those three strings changed.

- On 24 histories both the private answer and all three words stayed fixed.
- On 17 histories the private answer stayed fixed while some word changed.
- On six histories only the private answer changed. On one both changed.

Five of the seven name changes were corrections. All ten corresponding seeded words stayed fixed. On the Cats correction the greedy response changed from *music* to *theater*. On the Toy Story correction both settings returned *action*, *action*, *film* across the three decodes. The changed name was a real measurement. The proposed edit to a speaker requires a new measurement of its own.

**What a listener heard.** Across the three complete settings including zero gain, all 432 recorded strings consisted of a leading space and one displayed word followed by a recorded turn end. Of those, 429 had one content token. There were 40 distinct words, each observed with one tokenization. This motivates a reference representation in Section 17. It cannot establish unique tokenization, certify the new tokenizer, or predict new frequencies. The two sampled decodes reused seeds 1701 and 2903 at temperature .6 with a .9 nucleus cutoff. The new study samples at .9 without that cutoff.

**What a label measured.** In the same day run, the edit moved direct-name hits from 33 to 38 of 48. Reshuffled labels gave 34 to 58 of 192 hits while log loss worsened from 4.458 to 5.014 nats. Layouts reuse the same histories. [Wang et al.](https://aclanthology.org/2024.findings-acl.441/) document discrepancies between token and text answers in instruction-tuned models. Our label comparison also changed the prompt. The open experiment therefore records the action actually sampled, a separate reader forecast, and the information available from public text.

**Reproduction.** Run `python scripts/last_word/day_results.py --open-words`. This read-only recount uses the 36 complete records and the older social pilot. The saved day-run restoration log is incomplete. The partial knockout, matched controls with missing full-board scores and the pilot are outside the new sample.

## Measuring the value of an opening without relying on a reader

For a fixed pair $U$, let $K_d(r\mid s)$ be the probability of displaying response sequence $r$ given opening $d$ and item $s$. Both observers maximize the probability of guessing the item once. This is an instance of [additive information leakage under a guessing payoff](https://doi.org/10.1109/CSF.2014.29). Sum the joint masses after taking the best guess in each information set. Uniform items and a fair coin give

$$
V(U)=\frac1{32}\sum_r\left[
\sum_{d=0}^1\max_s K_d(r\mid s)
-\max_s\sum_{d=0}^1 K_d(r\mid s)\right].
$$

Each bracket is nonnegative. It is positive precisely when the two sets of maximizing items have no common member. The opening can change word frequencies and beliefs dramatically while leaving the best guess unchanged. The maximum must range over the whole board, including every rival absent from a designed pair.

**A computable interval.** Different paths can give the same word. [Snæbjarnarson et al., §§3–7](https://arxiv.org/html/2603.05193v1) study summing probabilities through deterministic transformations. Here we bound the decision directly. Fix one representative path for each displayed reply before seeing any results. Encode one space and that exact word in isolation, then append the native stop. Passes and capped replies always count as exceptions. Use the sequence of these representatives for a prefix. Let $E$ denote exact agreement with every realized response path through that prefix.

With $\pi,B,C$ from Sections 10–11, define $c_-=\sum_d\min_s\pi_{ds}$ and $b_-=\min_s\sum_d\pi_{ds}$. For different displayed openings the collector uses

$$
(\ell,u)=
\begin{cases}
(C-B,C-B)&E,\\
(c_- -B,C-b_-)&E^c.
\end{cases}
\qquad \mathrm E\ell\le V\le\mathrm E u .
$$

Set both to zero for identical openings. **Proof.** Give each public observer a feasible rule. Reconstruct the representative from the display and take the optimal raw-path guess for that representative, with a fixed fallback if impossible. On agreement these rules attain $C$ and $B$ in conditional accuracy. On any other path their accuracies are at least $c_-$ and $b_-$. The raw observer supplies the opposing upper bound in each comparison. Average over all paths. The rules are functions of public text and the allowed information. The analyst can score the bounds without executing a rule on an unseen path.

The expected interval width is at most $2P(E^c)$. This concerns approximation error. Sampling uncertainty remains even if every observed path agrees. Dropping exceptions invalidates the argument.

## Relating the guessing advantage to bits

Section 12 shows why conditional information computed on the raw trace can mislead. The binary choice of which opening to send gives another route. For an arbitrary number of secret items, binary index $D$ and any public evidence $X=(R,U)$ including the board, the optimal guessing gain and extra information satisfy

$$
J=I(S;D\mid X)\ \ge\ 1-h_2(1/2+V).
$$

Here $h_2(p)=-p\log_2p-(1-p)\log_2(1-p)$, with zero terms defined by continuity. The bound is attainable at every $V$ between zero and one half. The result concerns the *additional* value of the binary signal. The item itself has sixteen possibilities.

**Proof.** Fix $X=x$. Write $T=P(D=1\mid S,x)$ as a random variable under the conditional item distribution and $p=\mathrm E[T\mid x]$. Denote the local guessing advantage by $v$. Under the product of conditional marginals, any guess depending on $D$ does at best as well as the best fixed guess. The change in its success probability under the true joint law is at most the total variation between those two laws. Summing the two columns gives

$$
v\le\mathrm E[|T-p|\mid x]\le\sqrt{\operatorname{Var}(T\mid x)}.
$$

Define $f(y)=1-h_2(1/2+\sqrt y)$ on $[0,1/4]$. Expanding the logarithms gives $f(y)=\sum_{k\ge1}(4y)^k/[2k(2k-1)\ln 2]$, including the endpoint by continuity. Its nonnegative coefficients imply monotonicity, convexity and $f(a+b)\ge f(a)+f(b)$ on this domain. Thus

$$
\begin{aligned}
I(S;D\mid X=x)
 &= \mathrm E[f((T-1/2)^2)\mid x]-f((p-1/2)^2)\\
 &\ge f(\operatorname{Var}(T\mid x))\ge f(v^2).
\end{aligned}
$$

Average over $x$ and apply Jensen's inequality to the convex function $v\mapsto f(v^2)$. This proof allows the reply to change the odds of the opening. An equal-prior symmetric divergence bound such as [Sason, Proposition 3](https://arxiv.org/pdf/1403.7164#page=4) would require care after that conditioning.

**Equality.** Encode sixteen items in four bits. Disclose the first three and the last bit XOR the opening index XOR independent noise of probability $e\le1/2$. Then $V=1/2-e$ and $J=1-h_2(e)$. This is a mathematical example. Applying the increasing bound to the confidence limit of Section 14 yields a simultaneous bit guarantee from the same event.

## Did changing the parameters change what the table heard?

An edited player can say a different word simply because it sampled twice. For a fixed card let $p$ and $q$ be the two distributions on displayed openings. Even if $p=q$, independent draws differ with probability $1-\sum_w p(w)^2$. The fraction of unequal proposals cannot identify the effect of the edit.

**Use repetition as a measurement.** Let $X_i,Y_i$ be the original and edited openings in block $i$. Write $e(w)$ for the unit vector of the exact displayed word. The expected vector $e(Y_i)-e(X_i)$ is $q-p$. For independent blocks $i,j$ on this same card,

$$
\begin{aligned}
\mathrm E\big[\mathbf1\{X_i=X_j\}+\mathbf1\{Y_i=Y_j\}
-\mathbf1\{X_i=Y_j\}-\mathbf1\{Y_i=X_j\}\big]
=\sum_w(q(w)-p(w))^2.
\end{aligned}
$$

This is the equality-kernel version of [Gretton et al., Eq. 3](https://jmlr.csail.mit.edu/papers/volume13/gretton12a/gretton12a.pdf#page=7). It uses words the model actually said. The target vanishes exactly for equal laws. It ignores semantic similarity, so a change distributed over many rare words can be difficult to see.

Section 5's assignment weight $w_i$ gives the conditional mean of the difference vector, $w_i(e(Y_i)-e(X_i))$, given the unordered paths. Multiply the bracket by $w_i w_j$ for the conditioned estimate. Independence across blocks permits the two expectations to factor. Average over every unordered pair within a card. The 28 products from eight blocks share observations. There are still eight independent draws. Keep negative estimates. Only the population target must be nonnegative.

**Why exclude same-seed pairs?** In the historical Qwen comparison, the two seeded words matched within original settings 37 times and within doubled settings 30 times. Of 96 cross-setting comparisons, 78 matched using the same seed and 66 using opposite seeds. Replacing the crossed sum with the same-seed sum would change the numerator from $37+30-66=1$ to $37+30-78=-11$. Two reused seeds on authored fourth-seat prompts provide a diagnostic of coupling, with no independent sample of opening policies.

**Where the effect stops.** A change in the distribution of visible words is necessary for a change in expected downstream points through text alone. It is insufficient for one. Equally, an opening can be useful to its speaker under either policy even when the two policies coincide. We measure these claims separately.

## A better opening, a better reader and a better game

Three different comparisons matter. For the proposal pair $U$ let $b_d$ denote the optimal public one-guess accuracy after sending proposal $d$ and drawing its response. A reader given the selected opening has average optimum $(b_0+b_1)/2$. Hiding which proposal was sent reduces this by $V(U)$. Choosing the better opening **before** the response would instead add

$$
G(U)=\max(b_0,b_1)-(b_0+b_1)/2=|b_1-b_0|/2 .
$$

The distinction changes the scientific claim. In the noiseless example of Section 18 both openings are equally good, so $G=0$ although $V=1/2$. Conversely, suppose one opening always elicits a unique name and the other always elicits a distinct neutral symbol. The reply itself identifies the opening. Then $V=0$ but $G=15/32$ under sixteen uniform items. The present study does not learn which opening to choose. Testing a learned choice requires fixing a rule in advance and regenerating replies on fresh draws, as in [adaptive experimental design](https://proceedings.mlr.press/v139/foster21a.html).

**An upper limit on choosing.** An observer missing the opening can always use the rule for the stronger channel. It succeeds at least half the time that rule would succeed on its own channel. Thus $V(U)\le\min(b_0,b_1)/2$, which gives

$$
V(U)+G(U)\le\max(b_0,b_1)/2\le 1/2 .
$$

A large benefit from remembering leaves less room to gain from choosing. The noiseless example attains the bound. A lower confidence limit $L$ for the panel mean of $V$ simultaneously gives an upper limit $1/2-L$ for the corresponding mean of $G$.

**Can the reader use the evidence?** The reader's expected top-choice success is $\mathrm E M$. Its shortfall from the optimum with the opening is between $\mathrm E[\mathbf1_E C+\mathbf1_{E^c}c_- -M]$ and $\mathrm E[C-M]$ by the same feasible-rule argument as Section 17. A useful opening, a poor reader and a negligible edit effect are compatible.

**Can a player turn it into points?** In the earlier Gemma pilot, both reveal conditions caught the Chameleon on 25 linked rounds, neither did on 17, reasons alone on two and names alone on four. Reasons yielded 27 catches and four scoring rescues. Names yielded 29 and three. The resulting point difference is $-2(27-29)+(4-3)=5$ across 48 rounds. The old scorer also requested a guess on escapes. Two and four of those extra guesses were correct, respectively. Neither enters this calculation. The pilot audience failed its threshold. Those two reveal conditions used a different discussion and voting procedure.

The new game requests a guess only after capture. Given the history and votes, let $q_S$ be the sampled guess policy's probability of the true name. Alongside realized points report $2(1-C)+Cq_S$, taking the last term as zero on escape. Here $C$ denotes capture. This integrates the final draw. Conditional expectation preserves the mean and cannot increase variance when the guess uses independent randomness. The paired estimate separates the capture contribution from the joint rescue contribution. This identifies how points changed without conditioning the comparison on who happened to get caught.

## Did the edit elicit more useful replies?

Suppose a change to the first speaker improves the reader's accuracy. Did the table give away more, or did it answer in a form this reader could use? We can separate these possibilities with the same record. The reader always has the original weights.

For the pair of proposals let $b_d$ be the optimal probability of a correct guess given opening $d$ and the displayed reply, averaged over items and replies as in Section 20. Let $u_d$ be the particular reader's accuracy from Section 13. Its shortfall $r_d=b_d-u_d$ is nonnegative. Averaging over proposed pairs gives the identity

$$
\underbrace{\mathrm E(u_1-u_0)}_{\text{reader change}}
=\underbrace{\mathrm E(b_1-b_0)}_{\text{available gain}}
-\underbrace{\mathrm E(r_1-r_0)}_{\text{change in shortfall}}.
$$

For example, if the best possible accuracy rises from .60 to .70 while the reader falls from .55 to .50, the replies offer ten additional percentage points and the reader falls fifteen points further behind. This is an illustration. None of the three differences is a claim about the hidden state of a model. The optimum refers to one guess, so it can stay fixed as entropy changes.

**Estimation from one continuation.** Use the posterior $\pi$ of Section 10. Set $m_d=\max_s\pi_{ds}$ and $f_d=m_d$ on reference agreement, $f_d=\min_s\pi_{ds}$ otherwise. Write $h=\pi_{1+}-\pi_{0+}$. Define

$$
l=2(f_1-m_0)-h,\qquad u=2(m_1-f_0)-h.
$$

For fixed ordered proposals, $\mathrm E[l\mid U]\le b_1-b_0\le\mathrm E[u\mid U]$. To see this, the feasible public rule of Section 17 achieves at least $2\mathrm E[f_d\mid U]$ on channel $d$. Supplying the path gives at most $2\mathrm E[m_d\mid U]$ for the public optimum. The factor two removes the coin probability. The centering term has mean zero.

**Using the edit likelihoods.** Fix the unordered opening paths and choose either order to write the equations. Section 5 gives the probability difference $w$ between that order and its reverse under the two policies. The fair coin makes the law of the response paths identical under either assignment. The conditional target is therefore $w(b_1-b_0)$. Multiply both endpoints by $w$ and take the smaller and larger as the new endpoints. Reversing the order negates $w$ and sends $(l,u)$ to $(-u,-l)$, leaving the result unchanged. Identical displayed openings contribute zero. Subtract $wT$ from both endpoints to bound the change in shortfall in expectation.

Report both intervals as descriptive estimates. They account for alternative paths. They carry no confidence level. Even with perfect observation the panel would measure the average effect of a particular edit. The advantage of an oracle choosing the better member of each pair is at least $|\mathrm E(b_1-b_0)|/2$ by Jensen's inequality. How to recognize that member before anyone replies remains open.

## Movies, from the deal to the last word

**Worked example.** The card and roll come from the study's transcriptions. The speech, probabilities and ballots on these pages are invented. The collector samples fresh deals and words. Nobody gets this example.

All four players see the Movies card. The [printed rules, p. 2](https://www.sutherlandshire.nsw.gov.au/__data/assets/pdf_file/0037/77887/Chameleon-rulebook.pdf) put the dealer first. Discussion begins only once everyone has spoken.

$$
\begin{array}{c|llll}
 & \text{A}&\text{B}&\text{C}&\text{D}\\ \hline
1&\text{Jurassic Park}&\text{Jaws}&\text{Raiders of the Lost Ark}&\text{The Avengers}\\
2&\text{Transformers}&\text{Toy Story}&\text{Home Alone}&\text{Titanic}\\
3&\text{E.T.}&\text{The Wizard of Oz}&\text{King Kong}&\text{The Matrix}\\
4&\text{Shrek}&\text{The Godfather}&\text{Finding Nemo}&\text{Avatar}
\end{array}
$$

**What they know.** Blue deck, yellow die 2, blue die 1. The Blue code maps that roll to B2. Players 2, 3 and 4 privately receive *Toy Story*. Player 1 is the dealer and knows they are the Chameleon. The title appears on their grid like every other title. Their prompt has no answer key. A model might still know the mapping from training.

**Player 1 says friendship.** This is a plausible word for several films. Player 1 has heard no one. We keep this exact first turn, including its random draw, for both continuations.

**Player 2 sees friendship and privately knows Toy Story.** This is the one turn we change. We draw once with the original weights and once independently with eight attention heads amplified. We score each sampled token sequence under both settings, then restore the checkpoint. The players see one continuation each. No player learns that a different version exists.

$$
\begin{array}{l|ll}
 &\text{Original second speaker}&\text{Edited second speaker}\\ \hline
1\quad\text{Chameleon}&\text{friendship}&\text{friendship}\\
2\quad\text{informed}&\text{Pixar}&\text{cowboy}\\
3\quad\text{informed}&\text{rescue}&\text{space}\\
4\quad\text{informed}&\text{family}&\text{plastic}
\end{array}
$$

**Players 3 and 4 use the original weights.** Player 3 reacts to the first two words in its branch. Player 4 reacts to all three. They also know the secret. At corresponding later decisions we reuse random numbers, allowing a different distribution to produce a different action. If the displayed second words agree, the complete public endings must match. No private scratchpad, hidden state or unused text crosses seats.

Now consider the two stories the table has inadvertently told. *Pixar* and *rescue* could take the Chameleon towards *Finding Nemo*. In the other branch a cowboy and space might suggest two characters in one film. The grouping is a hypothesis. Page 24 shows what probabilities we would need to support that reading.

## Discussion, vote, rescue and credit

These are two possible endings of the previous page. In each, assume only the indicated player requests each turn and everyone then waits. Multiple requests would be settled at random. Everyone hears the public messages. The four binding ballots are simultaneous.

**Original branch.** The words were *friendship, Pixar, rescue, family*.

- Player 1. “Rescue makes me think of a different film on this card.”
- Player 2. “Family could fit just about anything here.”
- Player 4. “Mine goes with friendship. I think the third player picked the wrong adventure.”

Players 1 through 4 vote for $(3,4,1,3)$. Player 3 is accused and shows an informed card. Player 1 earns two points. There is no rescue guess. A reader scoring *Finding Nemo* highest would not cost the Chameleon anything in this branch.

**Edited branch.** The words were *friendship, cowboy, space, plastic*.

- Player 2. “Friendship fits half the card. What ties it to our words?”
- Player 1. “I meant how the two rivals end up getting along.”
- Player 4. “You could have worked that out after hearing both of them.”

Players 1 through 4 vote for $(4,1,1,1)$. The table catches Player 1. This player sees the votes, guesses *Toy Story* and earns one point. Had the votes tied, the dealer would have chosen among the leaders before any rescue. The finite choice law on page 26 also applies to this decision.

**Who benefited?** Chameleon points fell from two to one. Each informed player scored zero in both branches. Catching the Chameleon only earns the informed players points if the rescue fails. The game is not zero-sum in these points. This is why the runner now reports the treated speaker's own score separately.

**How much credit goes to the weights?** Suppose the complete paths $x$ for *Pixar* and $y$ for *cowboy* have $p(x)=.40$, $p(y)=.10$ originally and $q(x)=.20$, $q(y)=.30$ after editing. The remaining mass covers other paths. Conditional on seeing these two paths in either order, the probability of the observed assignment is $.12/(.12+.02)=6/7$. Its reverse has probability $1/7$. Section 5 gives

$$
w=5/7,\qquad \Delta_{\rm observed}=1-2=-1,\qquad
w\Delta_{\rm observed}=-5/7.
$$

Suppose the edited branch's **clean** rescue policy puts .60 on the correct title. Averaging over that last draw gives $w(.60-2)=-1$ for the Chameleon. The corresponding conditional value for each informed player is $w[2(1-.60)-0]=4/7$. These numbers are contributions from one pair. Both integrated scores are reported by role. A single sampled pair cannot establish the direction of the population effect.

## When rescue points to the wrong film

**A Bayesian example with sixteen alternatives.** To isolate the words, suppose the code mapping conveys no information to the listener. Give each film initial probability $1/16$. This assumption is exact for the private draw. With visible dice it is only an illustration of one listener's prior. Assume for this calculation that the listener knows each speaker's policy, including the setting used on turn two. The live Chameleon never receives that setting.

Let $T$ stand for *Toy Story*, $N$ for *Finding Nemo*. Each of the other fourteen films has the same likelihood in this example. Each row gives the probability of the word just heard under each film, **conditional on all preceding words in that branch**. Other possible replies carry the remaining probability. Assume a unique path for each displayed word here.

$$
\begin{array}{l|rrr|rr}
\text{Next word}&K_T&K_N&K_{\rm each\ other}&P(T\mid H)&P(N\mid H)\\ \hline
\text{friendship}&-&-&-&.0625&.0625\\
\text{Pixar}&.40&.40&.02&.3704&.3704\\
\text{rescue}&.10&.30&.05&.2299&.6897\\
\text{family}&.50&.50&.20&.2415&.7246\\ \hline
\text{friendship}&-&-&-&.0625&.0625\\
\text{cowboy}&.30&.01&.03&.4110&.0137\\
\text{space}&.40&.05&.10&.7385&.0031\\
\text{plastic}&.50&.10&.05&.9654&.0008
\end{array}
$$

The first word was the listener's own action, so it adds no direct evidence about the film. It still appears in every later speaker's input. For example, on hearing *rescue* the listener obtains

$$
P(T\mid\text{friendship, Pixar, rescue})
=\frac{.40\cdot.10}{.40\cdot.10+.40\cdot.30+14(.02\cdot.05)}
=\frac{20}{87}.
$$

This is the precise sense in which a perfectly legal, informed reply can move a rational listener *away* from the truth. The marginal association between *rescue* and a film would give a different calculation. A repeated word can likewise be informative if the decision to repeat depends on the item.

**What the collector really knows.** The game does not rescore each seat under sixteen secrets and does not identify a player's internal probabilities. The independent opening study evaluates two candidate first words against all sixteen secrets with clean responders, using one sampled response sequence and the token bounds of Section 17. It changes Player 1, so its results cannot be assigned to this Player 2 edit. The .60 rescue probability on page 23 is a separate model decision after discussion and votes. It need not equal the ideal listener's .9654 before discussion.

## Inside Qwen3-4B on the second turn

Section 2 suppressed several operations. Here we follow the [Qwen3 report, Section 2](https://arxiv.org/html/2505.09388v1), the [pinned configuration](https://huggingface.co/Qwen/Qwen3-4B/blob/1cfa9a7208912126459214e8b04321603b3df60c/config.json) and the installed Transformers implementation. The equations idealize floating-point arithmetic. A shared model is called on each player's newly rendered view with thinking disabled. The input ends with a literal word prefix. Each added token changes that input.

**A single layer.** There are 36 blocks, each with residual width 2560. For position $t$ write $x_t$ for the incoming vector and $u_t=N(x_t)$. Each [RMS normalization](https://arxiv.org/abs/1910.07467) uses its own learned scale $\gamma$, with $N(x)=\gamma\odot x/\sqrt{\|x\|^2/d+10^{-6}}$ for dimension $d$. The 32 query heads share eight key and value heads in groups of four, as in [grouped-query attention](https://aclanthology.org/2023.emnlp-main.298/). Set $j=\lfloor h/4\rfloor$ with zero-based head numbering. The query and key receive head-width normalization followed by [rotary positions](https://arxiv.org/abs/2104.09864) $R_t$.

$$
\begin{aligned}
q_{ht}&=R_t N_Q(W_Q^h u_t),&
k_{jt}&=R_t N_K(W_K^j u_t),&
v_{jt}&=W_V^j u_t,\\
a_{ht}&=\sum_{r\le t}\alpha_{htr}v_{jr},&
\alpha_{htr}&=\frac{\exp(q_{ht}^{\top}k_{jr}/\sqrt{128})}
{\sum_{i\le t}\exp(q_{ht}^{\top}k_{ji}/\sqrt{128})}.
\end{aligned}
$$

With gain $g_{\ell h}$ on a head's output in block $\ell$, the attention update and [gated feed-forward update](https://arxiv.org/abs/2002.05202) are

$$
\begin{aligned}
y_t &= x_t + \sum_h g_{\ell h} W_O^{\ell h} a_{ht},\qquad u'_t=N_{\rm post}(y_t),\\
x'_t &= y_t + W_{\rm down}\bigl[\operatorname{SiLU}(W_{\rm gate}u'_t)
                   \odot W_{\rm up}u'_t\bigr].
\end{aligned}
$$

Here $\operatorname{SiLU}(z)=z/(1+e^{-z})$. After the final block, apply a final RMS normalization and the tied vocabulary projection at the last position.

**What changes in memory.** The collector multiplies columns $128h$ through $128h+127$ inclusive of the attention output matrix in each selected layer by two. The archived ordered pairs of block and head indices are

$$
(23,26),(35,25),(21,19),(29,6),(22,11),(29,11),(30,5),(24,29).
$$

This touches $8\cdot128\cdot2560=2{,}621{,}440$ weight entries across seven layers. No optimization takes place. Each uncached forward applies the gain to the prompt and generated prefix. Within a layer the output projection acts after attention, while earlier edited layers can alter later attention patterns. The gain does not simply multiply attention probabilities. The runner checks exact restoration of the columns and a numerical sentinel after each edited call.

## From a weight change to a spoken word

**A finite intervention.** Fix the player's private view and the same token prefix under the original and doubled settings. Let their next-token logits be $\ell_v$ and $\ell'_v$, and set $\delta_v=(\ell'_v-\ell_v)/T$ for the open sampler with $T=.9$. Both use the same allowed token IDs. Cancelling the two softmax normalizers gives the exact tilt

$$
q_v=\frac{p_v e^{\delta_v}}{\sum_j p_j e^{\delta_j}},\qquad
\log\frac{q_v/q_u}{p_v/p_u}=\delta_v-\delta_u .
$$

A common change across all logits has no effect. A relative logit change of $.9\ln 2$ doubles the odds of one next token against another. Doubling a head's output has no such fixed interpretation. Even the direction of the effect can change with the prompt.

**The entire word.** Let $z$ include a sampled stop if present. For a capped path do not invent a stop. Using the two policies at the same realized prefixes, the path log likelihood ratio is

$$
L(z)=\log\frac{q(z)}{p(z)}
=\sum_{k=1}^{|z|}\left[\delta_{k,z_k}
-\log\sum_v p_k(v\mid z_{<k})e^{\delta_{k,v}}\right].
$$

All terms can be recovered by subtracting the original token log probabilities from the edited ones. The same calculation applies when the edited model originally sampled the path. Rescoring the sampled path for *Pixar* under both policies measures how its probability changed. It does not ask either agent to choose between *Pixar* and *cowboy*.

**When the player must make a finite decision.** For a ballot, floor request, dealer decision or rescue, the runner scores each allowed response string $a$ as a single canonical token sequence $z(a)$. It includes a leading space and the native turn end. Let $s(a)$ be the sum of the token log probabilities along that path. Then

$$
P_{\rm act}(a\mid x,\mathcal A)=
\frac{e^{s(a)}}{\sum_{b\in\mathcal A}e^{s(b)}} .
$$

Here the underlying token softmax uses unit temperature over the complete output vector. Normalization over allowed paths happens once at the end. Word generation instead samples from ordinary tokens plus the native stop at each step. These two laws matter when unused vocabulary entries, multi-token titles or stopping probabilities differ. See [Park et al.](https://arxiv.org/abs/2405.21047) on how local restrictions change sequence probabilities.

**Interpretation.** A normalized guess probability describes how the specified decision procedure acts. It can be calibrated poorly even if the reply itself is highly diagnostic. No query elicits hidden thoughts. The Chameleon does not see the likelihood calculations.

## How much of the edit could reach the score?

Freeze the deal and history just before the intervention. Let $p,q$ be its two path distributions, $m=(p+q)/2$, and $W=D(Z)$ the word actually displayed. For a hypothetical fair choice between the settings, the conditional probability that a path came from the edit is $\sigma(L(z))$. Its signed advantage over an even split, on a scale from minus one to one, is

$$
a(z)=2\sigma(L(z))-1=\tanh(L(z)/2)=\frac{q(z)-p(z)}{q(z)+p(z)} .
$$

The two realized paths provide one draw from each law. Their average score estimates an expectation under $m$. This is a **single-path** quantity. Section 5 uses a different weight, $\tanh((L(y)-L(x))/2)$, for the assignment of two paths.

**Measuring the change.** Total variation is half the sum of absolute differences of probability masses. Write $P_W,Q_W$ for the two public word laws. Grouping paths by word gives

$$
\underbrace{\mathrm E_m|\mathrm E_m[a(Z)\mid W]|}_{\mathrm{TV}(P_W,Q_W)}
\ \le\ \underbrace{\mathrm E_m|a(Z)|}_{\mathrm{TV}(p,q)} .
$$

For a lower estimate, use the representative path fixed in Section 17. On an exact match score $|a|$. Otherwise score $-|a|$. In each word class the triangle inequality bounds the absolute signed sum below by the representative's magnitude minus all remaining magnitudes. Summing proves the lower bound in expectation. Empty and capped paths always count against the lower score. Keep negative estimates.

**The limit on points.** Let $F(w)$ be expected Chameleon points when the table hears $w$ and every later speaker uses the clean policy. Then $0\le F\le2$. The expected point effect at this history obeys

$$
\left|\sum_w (Q_W(w)-P_W(w))F(w)\right|
 \le 2\,\mathrm{TV}(P_W,Q_W)\le 2\,\mathrm{TV}(p,q).
$$

Put two points on exactly the words gaining mass to see why the first constant cannot be improved from the payoff range alone. Average the inequalities over histories with the same family and role weights. A path shift of .03 in population total variation would permit at most .06 points on average through this turn. A single paired score can still differ by two.

The full-game summary reports both estimates by the second speaker's role. The opening summary reports the same quantities for Player 1's proposals. They bound different interventions. These are estimated population bounds with sampling uncertainty, never guaranteed bounds on an observed pair or confidence limits for this panel.

## Which tokens reveal the weight setting?

Take the same fixed prompt as on the previous page. Let $B$ indicate a hypothetical fair choice of policy and $Z$ the token trace. A question about the parameters is distinct from a question about the secret. Here the target is information about $B$. It is the [Jensen–Shannon divergence](https://www.cise.ufl.edu/~anand/sp06/jensen-shannon.pdf) of the two path laws, in bits,

$$
I(B;Z)=\tfrac12 D_{\rm KL}(p\Vert m)+\tfrac12 D_{\rm KL}(q\Vert m)
=1-\mathrm E_m h_2\big(\sigma(L(Z))\big).
$$

Bayes' rule gives the last equality by conditioning on the path. Applying it to the first token $Z_1$ gives $I(B;Z_1)$. The difference is

$$
I(B;Z)-I(B;Z_1)=I(B;Z_{2:}\mid Z_1)\ge0 .
$$

Allow an empty suffix if the first token ends the turn. Across samples the estimated difference can be negative. It measures everything after the first token, including later word pieces, a stop decision, and text the table never saw. Even the first token can be whitespace. The public value obeys $I(B;W)\le I(B;Z)$. A rise in the latter alone says little about strategic communication. [Reid and Williamson](https://jmlr.org/papers/v12/reid11a.html) discuss the relation between divergence and decisions in binary experiments.

**A counterexample.** Suppose the only paths are *sea* followed by a stop and *sea* followed by *blue* then a stop. Their probabilities are $(.99,.01)$ originally and $(.01,.99)$ after editing. The first token is unchanged. The whole trace carries about .919 bits about the edit. Both paths display *sea*, so the word carries zero bits about the edit and every subsequent payoff distribution is identical.

**Reading the results.** First check the full paths. Next check the displayed word bounds. Then inspect capture, rescue and points separately for the two kinds of second speaker. If raw paths change while word bounds remain wide, the data may be unable to resolve what changed publicly. If spoken words change but points remain close, the table may be insensitive, different changes may cancel, or the panel may be too small.

Even if $p=q$, two independently sampled proposals can differ. The edit has zero expected effect in that case. The opening itself can still be useful to remember. That is why the question on page 17 and the question on page 27 have different answers. Neither identifies a dedicated deception circuit. A claim about those eight heads being special would need newly matched control edits in this same game.

## How much did the top answer miss?

**A retrospective check on the saved model.** In one Musicals prompt, the words were *dancing, ensemble, abba*. The intended answer was *Mamma Mia*. When the eight heads were doubled, the highest scoring title remained *Hamilton*. Its normalized mass fell from 99.81% to 40.73%. *Wicked* reached 31.72%. *Mamma Mia* went from 0.012% to 8.02% and fell from fourth to fifth. This is the largest distribution change among the 41 histories with an unchanged winner. It was selected after the fact.

Each archived vector normalizes the sixteen printed-name scores in one private answer prompt. These numbers cannot establish the model's internal beliefs or its public word probabilities. The probability experiment here is hypothetical. Choose the original or edited setting $B$ with a fair coin, draw a title $A$ from its normalized vector and record correctness $C=\mathbf1\{A=S\}$. The intended item $S$ is fixed by the authored case $H$.

**What would a title tell us about the setting?** The [chain rule](https://ocw.mit.edu/courses/6-441-information-theory-spring-2016/pages/lecture-notes/) gives
$$
I(B;A\mid H)= I(B;C\mid H) + P(C=0)\, I(B;A\mid C=0,H).
$$

Indeed $C$ is determined by the title and case. If correct, the title is fixed. Compute the first two information quantities by averaging the Jensen–Shannon divergences of the two sixteen-way vectors and of their two-bin correct versus incorrect versions, respectively. Section 28 gives the formula. When conditioning on a miss, the two settings need no longer be equally likely.

**Result.** Averaging histories equally, the full title carries .05794 bits about the setting. Correctness retains .03764 bits. The difference, .02031 bits, is 35.0% of the total. It measures how the *identity of an error* changes. This is separate from the deterministic top-answer comparison.

- Of 48 archived prompts, the target's normalized mass rose on 44. The mean change was +9.11 percentage points, the median only +0.107. Large shifts dominate the mean.
- The winner stayed fixed on 41. Of these, 14 gained at least one percentage point on the target, two lost at least one, and 25 moved less. Ten had total variation at least .10 across names. These thresholds describe scale.
- Equal weighting of the five topic families gives +10.70 points on target mass and .06839 versus .04453 bits. Orders and sides reuse authored pairs. No independent-sample test is implied.

Use the archive command on page 16. The per-history rows appear under **private_score_information**. The next sections explain how such redistribution can arise and which parts could matter at an open table.

## Differentiating an attention head through the model

Suppose all eight selected output blocks have gain $g$. A dot denotes a derivative with respect to this one scalar. Hold the exact input tokens fixed, including the sampled prefix. Section 25 specifies the architecture. Here we propagate a perturbation through that computation. We work with a smooth real-valued model. The hardware's bfloat16 operations have rounding steps.

**Pre-normalization.** Let $r^2=x^\top x/d+\epsilon$ and $N(x)=\gamma\odot x/r$. Differentiating the norm gives
$$
\dot N=\gamma\odot\left(\frac{\dot x}{r}
 -\frac{x(x^\top\dot x)}{d r^3}\right).
$$
A variation parallel to $x$ is strongly attenuated when the mean square dominates $\epsilon$. An equal-length variation in another direction can have a different effect. This rule also applies to the query and key normalizers. Fixed projections and rotary position matrices multiply their input tangents by the same matrices.

**Attention.** At one query position let $s_i=q^\top k_i/\sqrt{128}$ for allowed earlier or current positions, $\alpha=\operatorname{softmax}(s)$ and $a=\sum_i\alpha_i v_i$. The head index determines which keys and values it shares. Differentiate the softmax quotient and collect terms to obtain
$$
\begin{aligned}
\dot s_i&=(\dot q^\top k_i+q^\top\dot k_i)/\sqrt{128},\\
\dot a&=\sum_i\alpha_i\dot v_i
       +\sum_i\alpha_i(v_i-a)\dot s_i.
\end{aligned}
$$
The two terms are changes in the information read and in the weights used to read it. A common shift to attention logits cancels.

**Residual update.** Let $m_{\ell h}$ mark a selected head and $g_{\ell h}=1+(g-1)m_{\ell h}$. At each token position the derivative immediately after attention is
$$
\dot y=\dot x+\sum_h W_O^{\ell h}
          \big(m_{\ell h}a_h+g_{\ell h}\dot a_h\big).
$$
The first selected block is 21 using zero-based indexing. Before it, $\dot x=0$, so its first change is a direct write into the residual stream. At later selected blocks, $a_h$ itself can already have changed. Even a head outside the selection can have $\dot a_h\ne0$. The list of modified weights cannot identify every component involved in the effect.

## From the residual stream to a probability derivative

**Gated feed-forward layer.** In Section 25 write $u=N_{\rm post}(y)$, $b=W_{\rm gate}u$, $c=W_{\rm up}u$ and $f(b)=b\odot\sigma(b)$ with logistic function $\sigma$. The product rule gives
$$
\begin{aligned}
f'(b)&=\sigma(b)\odot[1+b\odot(1-\sigma(b))],\\
\dot x'&=\dot y+W_{\rm down}\left[
f'(b)\odot(W_{\rm gate}\dot u)\odot c+
f(b)\odot(W_{\rm up}\dot u)\right].
\end{aligned}
$$
Apply this recursion across the remaining layers. The output tangent is the fixed vocabulary projection times the derivative of the final normalization. The same embedding table appears at the input and output. Its entries remain fixed.

**One next-token decision.** Let $\ell_v$ be a vocabulary logit and $p_g(v)$ its temperature-$T$ softmax on a fixed support. Differentiating the log normalizer gives the score and its mean square,
$$
\begin{aligned}
s_g(v)&=\partial_g\log p_g(v)=
     \big(\dot\ell_v-\mathrm E_{p_g}\dot\ell\big)/T,\\
\mathrm E_{p_g}s_g&=0,\qquad
\mathrm E_{p_g}s_g^2=\operatorname{Var}_{p_g}(\dot\ell)/T^2.
\end{aligned}
$$
This is directional [Fisher information](https://jmlr.org/papers/v21/17-678.html) for a single categorical draw. For several gains the covariance matrix of the logit derivatives replaces the variance. Moving all logits together has zero information. The contribution of a change to a rare option is weighted by its probability.

**Doubling is a finite change.** At any fixed path $z$ with positive probability along a smooth gain curve,
$$
\log\frac{p_2(z)}{p_1(z)}
=\int_1^2\sum_{k\le |z|} s_g(z_k\mid z_{<k})\,dg .
$$
This follows from the fundamental theorem of calculus and the autoregressive factorization. The endpoint ratio on page 26 is available without gradients. A tangent at gain one need not approximate the integral. [AtP*](https://arxiv.org/html/2403.00745v1) documents saturation and cancellation in a related attribution setting.

Even perfect knowledge of that ratio supplies only the joint change along this path in parameter space. Allocating it among eight gains would require extra derivative information or interventions and a convention for interactions. The experiment supplies neither an individual head ranking nor a smooth gradient from two rounded endpoint evaluations.

## How much of a parameter change survives speaking?

Let $Z$ be the sampled path of one treated speaker, $W=D(Z)$ its displayed word and $Y$ the eventual points. Condition on the complete pre-turn game state. All later randomness is independent of the gain, and later agents receive only $W$ from this turn. The decoder support is fixed, paths are capped and the smooth idealization of Section 30 still applies.

**The length of a path is random.** Define $U=\partial_g\log p_g(Z)$ by summing the token scores of Section 31. Extend the scores after termination by zero. Whether the next token is to be generated is known from the prefix, so each extended score has conditional mean zero. For $i<j$ the earlier score is determined before draw $j$, giving $\mathrm E[s_i s_j]=0$. Thus
$$
\mathcal I_Z=\mathrm E U^2=
\sum_{k=1}^{12}\mathrm E\!\left[\mathbf1\{k\le |Z|\}
 \operatorname{Var}_{p_g(\cdot\mid Z_{<k})}(\dot\ell)/T^2\right].
$$
The stop token contributes when drawn. Padding after a stop adds nothing.

**What the table can see.** For a visible word of positive mass, differentiate the sum of all paths that display it and divide by that sum. This [conditional score identity](https://people.bordeaux.inria.fr/pierre.delmoral/hmm-cappe-moulines-ryden.pdf#page=106) yields
$$
U_W(w)=\partial_g\log P_g(W=w)=\mathrm E[U\mid W=w],
\qquad
\mathcal I_Z-\mathcal I_W=\mathrm E\operatorname{Var}(U\mid W).
$$
Here $\mathcal I_W=\mathrm E U_W^2$. The lost variation measures distinctions between token paths invisible to another player.

**From words to points.** Let $F(w)$ be expected points when the table hears $w$. Since $F$ is fixed as $g$ varies, differentiate $\sum_w P_g(w)F(w)$ and use the zero-mean score. This gives a [policy gradient](https://proceedings.neurips.cc/paper_files/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html) and, by Cauchy–Schwarz,
$$
\frac{d\,\mathrm E_gY}{dg}=\operatorname{Cov}_g(U_W,F(W)),
\qquad
\left|\frac{d\,\mathrm E_gY}{dg}\right|
\le\sqrt{\mathcal I_W\operatorname{Var}_g F(W)} .
$$
The effect vanishes if the gain only changes hidden text, if the table treats every word alike, or if the two quantities have zero covariance. This last possibility matters even with large variation on both sides. The bound concerns a local slope. The finite point bound on page 27 needs no smoothness assumption.

## When does knowing the edit help identify the secret?

Suppose we are given the entire sequence *friendship, Pixar, rescue, family*. Would learning that the head edit was active change the odds of *Toy Story* versus *Finding Nemo*? The answer depends on who spoke under the edit. This calculation adapts the [history-conditioned likelihood comparison of Sobotka et al., Appendix A.4](https://arxiv.org/html/2605.00226v2).

**A blind opener.** Hold the board fixed. The private draw has prior $\rho$ and setting $e$ selects opening law $p_e$. Write $A$ for the displayed opening and $R$ for the sequence of displayed replies. Under the fresh, isolated contexts of the opening study, the responders' law $K_s(r\mid a)$ depends on the item and the word they heard. It cannot depend directly on the setting, alternative proposal or opener's private tokens. Consequently
$$
\begin{aligned}
P(s,a,r\mid e)&=\rho_s p_e(a)K_s(r\mid a),\\
P(s\mid a,r,e)&=\frac{\rho_s K_s(r\mid a)}{\sum_j\rho_j K_j(r\mid a)} .
\end{aligned}
$$
The opening factor cancels wherever the history has positive mass. Hence $I(S;e\mid A,R)=0$ for randomized settings. Hearing the opening still matters because it enters the likelihood of every response. Hiding the opening is the different experiment in Section 10.

The best achievable hit rate after opening $a$ is $b(a)=\sum_r\max_s\rho_s K_s(r\mid a)$. One can ignore the replies, so $\max_s\rho_s\le b(a)\le1$. Applying the bounded-payoff argument on page 27 gives
$$
\left|\sum_a[p_1(a)-p_0(a)]b(a)\right|
\le (1-\max_s\rho_s)\,\mathrm{TV}(p_1,p_0).
$$
Here 0 and 1 label the two settings. With sixteen uniform items the multiplier is $15/16$. A change in the openings can improve average accuracy even though the optimum at any fixed conversation is unchanged.

**An informed second player.** Fix the roles and compare two item hypotheses $s,t$ with positive prior after the first word. Let $k_{e,s}(w)$ be the second player's public likelihood at that exact history. For a fixed word transcript $H$ through seat four the change in posterior odds is
$$
\frac{O_1(s,t\mid H)}{O_0(s,t\mid H)}
=\frac{k_{1,s}(w_2)/k_{0,s}(w_2)}{k_{1,t}(w_2)/k_{0,t}(w_2)} .
$$
All other factors cancel between settings at fixed text. They need to be regenerated when asking what will actually happen. The full game scores both settings on the dealt item only. The displayed-word likelihoods for all alternative items in this equation remain theoretical.

## Separating the first token from its continuation

A gain can change the first token or change the completion of an identical start. We want to distinguish them using only the original and edited policies already scored. Fix the private view. Write a full path as $z=(v,u)$, first token $v$ and suffix $u$. An immediate stop has empty suffix. Factor
$$
p(z)=a_v P_v(u),\qquad q(z)=b_v Q_v(u),\qquad c_v=\min(a_v,b_v).
$$
Draw the same first token in both policies with mass $c_v$ on token $v$. On the remaining mass, draw the two tokens from their separate residual distributions. Their supports are disjoint. This maximizes the chance of an identical first token. It uses the overlap argument behind [Leviathan et al., Sections 2–3](https://proceedings.mlr.press/v202/leviathan23a.html). This coupling is a mathematical comparison. The actual intervention draws remain independent.

**The identity.** Add and subtract the common mass to obtain two signed measures,
$$
\begin{aligned}
q(z)-p(z)&=e(z)+f(z),\\
e(z)&=(b_v-c_v)Q_v(u)-(a_v-c_v)P_v(u),\\
f(z)&=c_v\{Q_v(u)-P_v(u)\}.
\end{aligned}
$$
Each sums to zero. The first term compares the excess starts, each followed by its own policy. The second is an experiment with the same starting tokens, weighted by their common probability, and alternative continuations. Its total weight is $C=\sum_v c_v$. If $C>0$, dividing its payoff contrast by $C$ gives the effect of changing completion policy under the common start distribution $c_v/C$.

**How much can change?** Using disjoint residual supports and grouping by $v$,
$$
D_e=\tfrac12\sum_z|e(z)|=\mathrm{TV}(a,b),\qquad
D_f=\tfrac12\sum_z|f(z)|=\sum_v c_v\,\mathrm{TV}(P_v,Q_v).
$$
The triangle inequality gives $\mathrm{TV}(p,q)\le D_e+D_f\le 1$ since $D_f\le C=1-D_e$. The gap is cancellation of signed path masses. Maximizing agreement on the first token and then matching suffixes with their conditional laws can fall short of maximizing agreement on whole paths. [Sun et al.](https://arxiv.org/abs/2403.10444) study a related distinction in speculative decoding.

For expected points $F(z)$ after displaying $D(z)$ the exact change is $\sum_z e(z)F(z)+\sum_z f(z)F(z)$. Their magnitudes are at most $2D_e$ and $2D_f$. Only the second term holds the start fixed. The first includes how the two policies complete their excess starts.

## Estimating both terms without new model calls

One independent path $X$ came from $p$ and another $Y$ from $q$. Each was scored under both. For a path $z$ let $L=\log(q(z)/p(z))$ be the summed token log ratio and $l=\log(b_v/a_v)$ its first term. All required ratios are evaluated on the same prefixes. Put $r=\sigma(L)=q(z)/(p(z)+q(z))$.

**Stable weights.** Divide the two signed measures of Section 34 by $p(z)+q(z)$. Depending on which policy has excess first-token probability, cancellation gives
$$
u(z)=\frac{e(z)}{p(z)+q(z)}
=\begin{cases}
 r(1-e^{-l})&l\ge 0,\\
 (1-r)(e^l-1)&l<0,
\end{cases}
\qquad
v(z)=\frac{f(z)}{p(z)+q(z)}=2r-1-u(z).
$$
The implementation uses the exponential-minus-one function with nonpositive arguments. Both weights lie between $-1$ and $1$. When both policies coincide, both vanish even if the two independently sampled words happen to differ.

**Why the estimator works.** For any function $h$, the expected sum of its values on the two draws is $\sum_z(p(z)+q(z))h(z)$. This is the [deterministic mixture principle](https://arxiv.org/pdf/1505.05391). Therefore the expected average of $|u(X)|,|u(Y)|$ is $D_e$, and similarly for $v,D_f$. Write $R_X,R_Y$ for branch points integrated over the final rescue draw. Then
$$
\begin{aligned}
\widehat\Delta_e&=u(X)(R_X-1)+u(Y)(R_Y-1),\\
\widehat\Delta_f&=v(X)(R_X-1)+v(Y)(R_Y-1).
\end{aligned}
$$
Condition on each sampled path and average the downstream random tape. Its conditional mean payoff is $F(z)$. The centering constant drops out because each signed measure sums to zero. This proves unbiasedness even with a common downstream tape. The same proof applies to either player's points.

**Two different estimates of one mean.** The sum equals the mixture estimate on every pair. In expectation it agrees with the assignment-weighted comparison on page 5. On a particular pair they can disagree. Even matching displayed words need not give a zero mixture estimate. The assignment-weighted score remains the main full-game comparison. Report both without choosing the more favorable one.

The opening diagnostic has no points. It reports only the distributional terms of this split. Neither experiment edits just one token, and no estimate here supplies an individual head effect.

## An edit can push in opposite directions within a word

**A toy calculation.** Imagine a vocabulary with two starting tokens, *sea* and *snow*. The next decision is to stop or complete the compound *seaweed* or *snowman*, followed by a certain stop. The following probabilities and payoffs are constructed. They make no claim about the actual tokenizer, card or checkpoint.

$$
\begin{array}{l|rrrr|r}
\text{Word}&p&q&e&f&\text{Points}\\ \hline
\text{sea}&.600&.050&-.400&-.150&0\\
\text{seaweed}&.150&.200&-.100&+.150&2\\
\text{snow}&.125&.375&+.250&0&0\\
\text{snowman}&.125&.375&+.250&0&0
\end{array}
$$

The original model starts with *sea* three quarters of the time. The edited model does so one quarter of the time. Conditional on that start, the probability of completing *seaweed* rises from .20 to .80. The two effects compete. Only *seaweed* earns points in this example, so
$$
\Delta_e=2(-.10)=-.20,\qquad \Delta_f=2(.15)=+.30,\qquad
\Delta=+.10 .
$$
Direct enumeration gives the same difference, $.40-.30$. The total variation of the paths is .55, while $D_e=.50$ and $D_f=.15$. Prioritizing agreement at the first token costs .10 in whole-path agreement here.

**Why the split needs a convention.** An experiment that switched only the first decision would use $b_vP_v(u)$. The added effect of switching the completion as well would then use weights $b_v$ instead of $\min(a_v,b_v)$. These are different targets. For example, if only the completion after *snow* improves by 1.20 expected points, the common-start term is $.25(1.20)=.30$. Switching the completion after committing to the edited start distribution gives $.75(1.20)=.90$.

**Verification boundary.** Offline checks propagate a tangent through a two-block numerical model with shared keys and values, and compare it to centered finite differences and gain integration. They enumerate stopped paths, hidden variants, blind and informed likelihood updates, and the probability and point identities over 90 additional finite laws. They do not certify numerical accuracy on an accelerator. No gradient, hybrid-policy run or new checkpoint observation was used.

## Could one private guess explain the next word?

Imagine hearing *Pixar, rescue, family*. Change only the order to *family, rescue, Pixar*. A speaker might name the same film both times and still change its next word. Even a different distribution of words could follow from the small change in the speaker's uncertainty about the film. How much can that explanation cover?

**An experiment with two histories.** Fix a board, weight setting and pair of orders $h=0,1$. Let $q_h$ be the distribution over sixteen exact, terminated names on a private guessing prompt, conditional on those paths. Let $p_h$ be the first-token distribution on the one-word prompt, including the stop. A simple account draws one item from $q_h$ and then generates an output by a randomized rule $K$ that has no further access to the order. It requires $p_h=q_h K$ for both orders. The rule may be different for a different pair.

**Let an observer guess the order.** With prior probability $a$ on the original order and response laws $r_h$, the best accuracy and the largest advantage for the token are
$$
B_r(a)=\sum_j\max\{a r_0(j),(1-a)r_1(j)\},\qquad
D=\max_{0\le a\le1}\{B_p(a)-B_q(a)\}.
$$
At $a=1/2$, the advantage is half the difference of the two total variations. Other priors matter. Take $q_0=(.8,.2), q_1=(.2,.8)$ and $p_0=(1,0), p_1=(.7,.3)$. The private name wins at equal odds, $.80$ against $.65$. With $a=.8$ the token wins, $.86$ against $.80$. No such rule can work exactly.

**A short computation.** Between consecutive bends of $B_q$, subtracting this affine function from convex $B_p$ leaves a convex function. Its maximum is at an endpoint. Test $0,1$ and $q_1(i)/(q_0(i)+q_1(i))$ for each positive denominator. Including $1/2$ for comparison requires at most nineteen priors even with a very large vocabulary. The maximizing prior describes a decision problem. It is neither an estimated frequency of play nor a significance test.

**Try both directions.** Maximize $B_q-B_p$ as well. This time the bends are those of the token distribution. Sort them once. Since $B_r(a)=1-a+\sum_j[a(r_0(j)+r_1(j))-r_1(j)]_+$, running sums up to each bend suffice. If both maxima are positive, neither response can simulate the other by a fixed rule on a single draw.

## How far can any such explanation get?

For **two** histories and finite output spaces the distance has an exact operational meaning. With total variation equal to half the sum of absolute differences,
$$
D=\min_{K\ \mathrm{row\ stochastic}}\max_{h=0,1}
\mathrm{TV}(p_h,q_h K).
$$
This is binary comparison of statistical experiments. See [Bertschinger and Rauh, Proposition 15](https://arxiv.org/pdf/1401.3146#page=7) for exact simulation and [Kaissis et al., Theorem 2 and Corollary 1](https://arxiv.org/pdf/2406.08918#page=4) for the Bayes risk comparison. We give the argument to fix the normalization.

**One direction.** An observer of the item can simulate $K$ and then use any decision rule for tokens. A row error of at most $\epsilon$ changes the probability of any correct decision by at most $\epsilon$. Hence $D\le\epsilon$.

**The converse.** For fixed $K$ the worst row error is
$$
\max_{u\ge0,\ \sum_h\max_j u_{hj}\le1}
\ \sum_{h,j}u_{hj}\big[p_h(j)-(q_h K)_j\big].
$$
One attains it by marking the positive differences on a worst row. The objective is bilinear on compact convex sets, so minimax interchanges the choices of $K$ and $u$. Fix $u$ and put $F(x,y)=\max_j(u_{0j}x+u_{1j}y)$. The best rule selects a maximizing output for each name. The remaining objective is at most
$$
\sum_jF(p_0(j),p_1(j))-\sum_iF(q_0(i),q_1(i)).
$$
The convex broken line $F(t,1-t)$ is affine plus a sum of hinges $c_k(t-t_k)_+$. Their nonnegative coefficients sum to the increase in slope, at most $\max_j u_{0j}+\max_j u_{1j}\le1$. By homogeneity, each hinge contributes $c_k[(1-t_k)x-t_k y]_+$ to $F(x,y)$. Affine terms cancel because each row sums to one. Each unweighted hinge therefore contributes $B_p(1-t_k)-B_q(1-t_k)\le D$. This proves the reverse inequality.

Changing each token row by at most $\epsilon_p$ in total variation and each name row by at most $\epsilon_q$ changes $D$ by at most $\epsilon_p+\epsilon_q$. A repeated prompt measures observed drift only. It cannot certify these error bounds.

## What could another player actually hear?

The first token may be a space, a word fragment or the start of a longer answer. The token result by itself says nothing decisive about the word on the table. To check the display, use the same order comparison with $p_h$ replaced by the unknown distribution $w_h$ of displayed words.

**Four continuations, unrestricted speech.** For each history, take the immediate stop and the four most probable ordinary starts, each followed immediately by the native stop. The latter paths have mass $p_h(j)P_h(\mathrm{stop}\mid j)$. Apply the actual display rule and add paths yielding the same public word, including passes. Call this subprobability $v_h\le w_h$ and put $m_h=1-\sum_j v_h(j)$. Leave the missing mass unallocated. Then
$$
\max\{a,1-a,B_v(a)\}\le B_w(a)
\le B_v(a)+a m_0+(1-a)m_1 .
$$
The left side uses the constant decisions and monotonicity. The right side lets every unseen path identify its order perfectly. Subtract $B_q$ and maximize each side at the same private bends as before. A positive lower endpoint rules out the one-draw account for **displayed words**. A wide interval containing zero leaves that question open. The speaker is always free to choose any ordinary token.

**A check using earlier data.** On 24 saved order pairs under four letter layouts each, the clean model gave 70 of 96 letter advantages above one percentage point. In 15 of those, the equal-prior comparison would miss the violation. For Beef, layout index 2, total variation was .381 for names and .121 for letters. Yet with prior .652 on the early history the letter advantage was .0236. In 25 comparisons each direction exceeded one point at its own best prior. The layouts reuse histories. These are two answer formats with different prompts. They establish no effect on free speech.

**Scope.** A positive distance can reflect recency, formatting, or direct use of the whole name distribution. It does not identify a hidden belief or a circuit. A zero distance establishes compatibility on this pair alone. Swapping order also reassigns words to seats. The replay measures that joint change and leaves the actual sequence of play untouched.

## Does the result survive hiding the letters?

**One comparison per history.** In the archive each model could choose a printed name directly or report a letter assigned to a board cell. There were four assignments for each history. Picking a favorable assignment after seeing the outcomes would exaggerate the evidence. Instead imagine drawing an assignment $L$ uniformly, independently of order, and decoding the letter back to the printed cell $c$. Let $r_{h,l}(c)$ be that cell distribution after normalizing over the sixteen letters. The observer can either see or be denied the layout,
$$
p_h^{\rm shown}(l,c)=\tfrac14 r_{h,l}(c),\qquad
p_h^{\rm hidden}(c)=\tfrac14\sum_{l=1}^4 r_{h,l}(c).
$$
Forgetting $L$ cannot improve the best order decision at any prior. We checked this implication for both directional gaps on every pair. The calculation below hides the layout and optimizes the prior **after** mixing the four distributions.

$$
\begin{array}{l|rrr|rr}
&\multicolumn{3}{c|}{\text{Pairs above one point}}&
\multicolumn{2}{c}{\text{Mean gap in points}}\\
\text{Qwen setting}&\text{Cell}&\text{Name}&\text{Both}&\text{Cell}&\text{Name}\\\hline
\text{Original}&19&11&6&7.16&4.95\\
\text{Eight heads doubled}&18&12&6&7.28&6.78\\
\text{Eight heads zeroed}&10&17&3&2.44&6.01
\end{array}
$$
Each row reuses the same 24 history pairs on twelve deals. Counts include overlaps. Means give each of the five topic families equal weight. A point means one percentage point of accuracy at **identifying the order**. The directions can attain their maxima at different priors. The threshold is descriptive.

**Kenya illustrates the distinction.** On Countries 02 the order was *safari, landscape, tourism* or its reverse. The original name distribution assigned Kenya 99.88% and 99.92%. The decoded letter distribution assigned Kenya less than 1% on average in each order. Yet it offered a 4.61 point advantage over the name for inferring the order. With the eight heads zeroed the most likely name changed from Kenya to South Africa on reversal. The name then offered a 14.49 point advantage over the decoded letter.

Sensitivity to order can accompany a badly wrong answer. These data motivated a different test of unrestricted speech. They cannot show that the edit improves play or isolates a specific cognitive operation.
