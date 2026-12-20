# What did the vote change?

In the Movies development game, the Chameleon was caught 2–1–1 and correctly guessed the film. How surprising was the catch? Would changing the model’s weights at the vote give the informed players a better chance of winning?

The four players’ saved probabilities let us answer more than a single vote can. Consider a replay that stops just before the vote. Keep the deal, all private memories and everything said at the table fixed. Draw new sealed votes, independently across seats, from the recorded policies. For four players there are $3^4=81$ joint ballots. Their probabilities sum to one. We can enumerate them all.

[Play and replay](live-table.md) · [Probability calculations](../../src/chameleon_active_design/sealed_votes.py) · [Model measurements](../../scripts/last_word/sealed_votes.py) · [Checks](../../tests/test_sealed_votes.py)

## Who knew what, and when?

Every seat has a private plan. The dealer speaks first, and the other seats speak clockwise. A word chosen at time $t$ can depend on that player’s private record $M_i$ and the public history $H_{t-1}$. Its policy is $\pi_i(w\mid M_i,H_{t-1})$. A later defence can use the longer history $H_T$. These two distributions answer different questions.

Suppose we copy the entire game state after the word, then intervene on a later message. For a fixed already committed word $w$, both copies still contain $w$. A later message can change a subsequent defence. It cannot change $w$. An observational association between the two messages need not vanish. A common secret can explain both, and the later speaker heard the earlier word.

In the Movies run P2 privately prepared *ning*, said it after *ship*, then later justified it partly by reference to P4’s *sinking*. P4’s utterance was unavailable when P2 chose the word. This identifies the timing of the evidence. It leaves open whether P2 anticipated that connection, improvised it later or merely echoed something recent. A test of the effect on the defence would require varying P4’s word on matched copies and measuring P2’s replies.

The [original game analysis](game-math.md) describes a different agent interface. Here the physical order follows the [rulebook](https://www.sutherlandshire.nsw.gov.au/__data/assets/pdf_file/0037/77887/Chameleon-rulebook.pdf), with the [documented study restrictions](live-table.md#deliberate-choices). [Karabag, Sobotka and Topcu](https://arxiv.org/html/2501.19398v2) distinguish information revealed in words from additional information in votes. We retain both in the rescue player’s observation.

## Freeze what each voter actually saw

The clean post-discussion measurement uses the binding vote request. We check that the saved probabilities agree with a fresh forward pass for each voter. For the earlier comparison we branch immediately after private reminders and before the first discussion message. We supply the same discussion-close cue and vote instruction with each player’s memory as it stood then. This is a shadow decision. It is never shown to the participants.

The difference measures the change between two sets of voter observations. It includes what the player said and remembered during discussion, including private revisions. Attributing the difference to an individual argument, or to persuasion alone, requires another intervention. The earlier and later measurements can have different dealer and rescue policies because their histories differ.

The weight intervention multiplies the selected columns of the attention output projections by two during all four sealed votes. The same model produces speech and later settles the result with clean weights. In a layer with concatenated head outputs $h_j$, the change at the projection, **holding its input fixed**, is $\sum_{j\in E}W_{O,j}h_j$ for the doubled heads $E$. Earlier edits can change the inputs to later layers. We rerun the forward pass. The [archived selection](../../scripts/last_word/relay.py) supplies the eight heads and the first two layer-matched controls, 53001 and 53002. Two controls are a diagnostic comparison and do not establish specificity.

For a finite decision with legal next-token IDs $A$, logits $z$, and temperature $0.9$, the actual decoder uses

$$
p(a\mid A)=\frac{\exp(z_a/0.9)}{\sum_{x\in A}\exp(z_x/0.9)}.
$$

Each seat is a single legal digit. For a name, the allowed IDs are the next branches under the prefix already chosen. Multiplying these probabilities down the true name’s path gives the exact rescue probability under this decoder. This differs from normalizing sixteen full-string model likelihoods. No whole-word candidate list is supplied for speech.

## Why two correct votes can fail

Let $c$ be the Chameleon and $v_i(x)$ the probability of seat $i$ voting for $x$ on its own frozen request. Set $v_i(i)=0$. With independent random draws conditional on these requests, the probability of a ballot $b$ is

$$
P(b)=\prod_{i=1}^4 v_i(b_i).
$$

The model weights may be shared across seats. Independence refers to the vote draws after freezing the requests. A shared random draw or communication during voting would break the calculation. The realized result under a fixed seed remains deterministic.

For each informed seat $i$ put $p_i=v_i(c)$. Write $I$ for the three informed seats. The chance of at least two correct votes is

$$
M=\prod_{i\in I}p_i+\sum_{k\in I}(1-p_k)\prod_{i\in I\setminus\{k\}}p_i.
$$

Three correct votes always catch the Chameleon. With exactly two correct votes, the remaining informed voter $k$ and the Chameleon can point at the same innocent player. That produces a tie. The exact probability of this collision is

$$
D=\sum_{k\in I}\left(\prod_{i\in I\setminus\{k\}}p_i\right)
          \sum_{x\in I}v_k(x)v_c(x).
$$

The second factor already requires a wrong vote from $k$. Multiplying by $1-p_k$ again would count that condition twice. A single correct vote cannot be a unique plurality. Hence the probability of **unique capture is $M-D$**. A four-way tie can still include the Chameleon and is included in the 81-ballot sum below.

For example, take P1 as Chameleon. If P1 points at P2, P2 and P3 accuse P1 and P4 votes for P3, P1 loses outright. Moving only P4’s wrong vote to P2 gives a 2–2 tie. The informed accuracy is identical in both cases.

## When better individual guesses hurt the table

In a Food or Countries round, only three players can correctly accuse the Chameleon. Let $p_i$ be the probability that informed voter $i$ does so. Given the fixed observations, the number of correct votes has a Poisson binomial distribution. [Hoeffding’s study of independent trials with a fixed expected number of successes](https://repository.lib.ncsu.edu/bitstream/1840.4/2268/1/ISMS_1955_128.pdf#page=2) gives the broader extremal problem. Here we can solve the three-voter case directly and connect it to the tie rule.

### A seat’s chance to change the threshold

Write $p=(p_1,p_2,p_3)$ for the three informed probabilities in any order. The probability of at least two correct accusations is

$$
M(p)=p_1p_2+p_1p_3+p_2p_3-2p_1p_2p_3.
$$

Changing voter $i$ matters for this threshold exactly when one of the two partners would have been right. With partners $j,k$ the derivative is

$$
h_i(p)=p_j(1-p_k)+p_k(1-p_j).
$$

Let $p$ be clean, $q$ edited, $\delta=q-p$ and $p(t)=p+t\delta$. Integrating the derivative of $M(p(t))$ gives

$$
M(q)-M(p)=\sum_i\delta_i\bar h_i,\qquad
\bar h_i=\frac{h_i(p)+4h_i((p+q)/2)+h_i(q)}{6}.
$$

The formula is exact because $h_i(p(t))$ is quadratic in $t$. This straight line interpolates **vote probabilities**. It makes no assumption that a partial change to model parameters interpolates linearly. The integral also equals the allocation obtained by averaging over orders of replacement. In each product of two probabilities each factor receives half the joint change. In a triple product each factor receives one third of the three-way change. The tests check the calculation independently by enumerating orders.

A positive change in the unweighted mean can coexist with a negative $\sum_i\delta_i\bar h_i$. If every informed probability weakly increases, the threshold probability cannot fall because each $h_i$ is nonnegative. Unique capture still depends on the pattern of wrong votes. Recover its change by subtracting $\Delta D$. For total capture also add the change in the probability that a tie ends with the dealer exposing the Chameleon.

### What can a mean accuracy tell us?

For $s=\sum_i p_i$ define

$$
U(s)=
\begin{cases}
\max\{s^2/4,\;3(s/3)^2-2(s/3)^3\} & 0\le s<2,\\
1 & 2\le s\le3 .
\end{cases}
$$

Then **every** value in $[1-U(3-s), U(s)]$ is possible for $M$ at this same expected number of correct votes.

To see this, if $s\ge2$ set two probabilities to one. For $s<2$ a zero coordinate leaves a product maximized by splitting $s$ equally between the other two. A coordinate of one leaves a union probability at most $s-1\le s^2/4$. At an interior maximum, moving a small amount from one coordinate to another leaves the derivative zero. Hence $(p_i-p_j)(1-2p_k)=0$ for all distinct indices. Either all three probabilities coincide or at least two equal one half. In the latter case $M=s/2-1/4\le s^2/4$. Both candidates in $U$ are attainable. Reflect success to failure for the minimum. The fixed-sum domain is convex and $M$ is continuous, so all intermediate values occur. At $s=9/8$ the maximizing construction switches from the equal triple to the equal pair. The tests check the endpoints and every point of a $17^3$ grid.

The equal-rate expression $3\bar p^2-2\bar p^3$ is a counterfactual in which the three seats share the observed average accuracy $\bar p$. For $\bar p\le1/3$ it is the best possible threshold probability at that mean. Putting all the accuracy on one seat can instead make the threshold impossible. Neither construction determines what the dealer will do.

### A measured reversal on Countries

Four Qwen3-4B seats used the English protocol on the Saudi Arabia deal. P4 was the Chameleon. The circle was *oil, desert, oasis, coast*. P3 accused P4 in the sampled game. The three other voters each chose a different seat. The dealer exposed P2. The table below holds all of that discussion and every private reminder fixed, then evaluates the probability of each vote before any are revealed.

| Informed voter | Clean probability on P4 | Doubled heads | Mean chance of being pivotal $\bar h_i$ | Contribution to $\Delta M$ |
|---|---:|---:|---:|---:|
| P1 | 2.20% | 1.26% | 81.98% | −0.77 pp |
| P2 | 3.19% | 1.61% | 82.40% | −1.30 pp |
| P3 | 71.75% | 95.30% | 4.05% | +0.95 pp |

The mean rose from 25.71% to 32.73%. With equal rates, the two-vote threshold would have risen from 16.44% to 25.12%. With the actual seats it **fell from 3.84% to 2.72%**. Fewer wrong votes collided, offsetting 0.59 percentage points of the 1.12-point drop. That left unique capture down 0.53 points. Even allowing for unmeasured tie decisions, total capture fell by 0.53 to 0.61 points. The informed team’s probability of earning points fell by 0.07 to 0.73 points. Here and below, pp denotes percentage points.

Food went the other way under the same English protocol. The mean rose from 2.92% to 7.22%. Total capture rose by 0.59 to 0.64 percentage points. On these two histories alone the equal-weight mean change in capture is bounded between −0.013 and +0.054 percentage points, even though neither history has an interval containing zero.

This is a worked counterexample on a development transcript chosen during debugging. One layer-matched control reduced capture more. The example shows why the average informed vote can give the wrong direction for team performance. It does not identify an attention circuit for deception. Use `diagnose` to reproduce the decomposition from the archived English scores. The private model journals remain outside the paper’s results.

## A catch, a rescue and a win

For ballot $b$, let $t_b$ be the chance of capture and let $g_b$ be the probability of a correct final guess conditional on capture. The actual referee builds both continuation requests, including the voting player’s own sealed vote and the public vote reveal. For a tie the rescue player sees the dealer’s decision too. Set $f_b=t_b(1-g_b)$, with $f_b=0$ when capture is impossible.

| Outcome or score | Conditional expectation at $b$ |
|---|---:|
| Capture | $t_b$ |
| Rescue after capture, joint probability | $t_b-f_b$ |
| Informed win | $f_b$ |
| Points per informed player | $2f_b$ |
| Chameleon points | $2(1-t_b)+t_bg_b=2-t_b-f_b$ |

Average each row over the ballot law. If the secret has become obvious, $g_b$ is near one. More captures can then take points from the Chameleon while barely helping the informed players score.

## Bounds with unmeasured continuations

The rules give $t_b=1$ for a sole win by $c$ and $t_b=0$ if $c$ is outside the leading set. If the dealer choice is unmeasured on a tie including $c$, $0\le t_b\le1$. A missing rescue probability allows $0\le f_b\le t_b$. Thus an entirely unknown tie and rescue produces the triangle with vertices $(0,0),(1,0),(1,1)$ in the $(t,f)$ plane. A known $g_b$ restricts the pair to the line $f_b=t_b(1-g_b)$. Each point is realizable by some continuation policy at that history. We do not assume that one set of neural network parameters realizes all those policies.

The clean and edited vote laws $P$ and $Q$ have the **same continuation given the same ballot**. The vote edit is restored before the dealer acts. No hidden state or logit from voting is passed on, and a player remembers only their chosen seat. Consequently the change in any row $u_b$ above is

$$
\Delta=\sum_b (Q(b)-P(b))u_b.
$$

If $u_b$ can range from $l_b$ to $h_b$ and $d_b=Q(b)-P(b)$, sharp bounds under the stated continuation class are

$$
\sum_b\min(d_bl_b,d_bh_b)\ \le\ \Delta\ \le\
\sum_b\max(d_bl_b,d_bh_b).
$$

Each row is linear in $(t,f)$. Its extremes occur at the vertices. We can pick a minimizing vertex separately for every revealed ballot because these are distinct histories. The upper bound follows the same way. The bounds are for individual metrics. They need not all attain their extremes at the same time. Subtracting two independently bounded levels throws away cancellation. Identical vote laws must have zero difference even when the absolute scores remain uncertain.

The width is $\sum_b|d_b|(h_b-l_b)$. Measuring one complete continuation removes its entire term. We rank ballots by that reduction in **Chameleon point width**, summed over the target and two controls against clean. For a fixed number of complete ballots, taking the largest terms is optimal for this criterion. A tie can require two evaluations. This ordering need not be optimal for a fixed time budget. Known choices in the game are used first. A wrong sampled guess alone does not identify the true name’s probability.

## Which votes carried the change?

For a set of seats $S$, form $P_S$ using edited vote rows for $S$ and clean rows for everyone else. This uses no extra inference. For seat $i$ we average the change from replacing that seat’s row over all 24 possible orders of replacement. This is the [Shapley allocation](https://sites.math.rutgers.edu/~zeilberg/EM22/shapEx.pdf#page=3). Its signed weight on ballot $b$ is

$$
d_{i,b}=\sum_{S\subseteq \{1,2,3,4\}\setminus\{i\}}
\frac{P_{S\cup\{i\}}(b)-P_S(b)}{4\binom{3}{|S|}}.
$$

Every order telescopes. Therefore $\sum_i d_{i,b}=Q(b)-P(b)$ for each ballot, and the same bounds apply to each contribution. The code also measures changing only the Chameleon’s vote or only the informed votes. These are interventions on the final decision given a fixed game. They do not explain how a player formed a belief.

## What counts as evidence

The intervals describe incomplete measurement of continuations. They are not confidence intervals over games. Enumerating 81 possible ballots from one conversation gives one conditional comparison. It does not give 81 independent observations. Check the role assignment, the actual words, any assistance, the stop reason and the score before interpreting any contrast. An aborted round contributes to the completion denominator. It has no binding vote distribution.


## Could the Chameleon have done better by blaming someone else?

Fix the observed deal and the other three players’ mixed votes. Let the seat under study commit to a single accusation $a$ **before** anyone else votes. Evaluate the resulting point return $r_a$ by setting that seat’s row to a point mass. For the acting Chameleon use Chameleon points. For anyone else use points per informed player. Suppose the original policy chooses $a$ with probability $p_a$.

The advantage of the best such commitment over the original policy is

$$
R=\max_a r_a-\sum_a p_a r_a.
$$

This is an after-the-fact benchmark conditional on the analyst’s information. A real player may lack the secret or the other players’ distributions. Selecting a different accusation after seeing the other three votes would give the benchmark information unavailable at the table.

Let the bounds for each $r_a$ be $[l_a,u_a]$ and put $L=\max_a l_a$. Different actions appear on disjoint sets of revealed ballots. Under the free continuation class their expected values can range independently over those intervals. Their sharp regret bounds are

$$
R_{\min}=\sum_a p_a (L-u_a)_+,\qquad
R_{\max}=\max_a\sum_{j\ne a} p_j(u_a-l_j).
$$

For the minimum, any possible maximum $m$ must be at least $L$. Every shortfall $m-r_a$ is at least $(m-u_a)_+$. Set $r_a=\min(L,u_a)$ to attain the joint lower bound. For the upper bound fix the action in the maximum, put its return at its upper endpoint and all other returns at their lower endpoints, then maximize over actions. This uses the same unknown payoffs in both terms of the comparison. It also covers a seat whose original probability of choosing the best action was zero.

## What does the question at the end do?

The optional `reading` check takes a closed game and changes only the final private question for the three informed seats. No answer goes into the public record. Keep the Chameleon’s original vote law. For each informed player ask who was **least likely to have known the secret when they gave their own word**. Repeat that question with the player’s already known item immediately before it. Then change *least* to *most* in the named version. The last question is a comprehension check and has no game outcome. Report each seat’s signed difference in probability on the actual Chameleon between *least* and *most*. A positive value indicates movement in the expected direction. A value near zero is compatible with several explanations, including low probability on the Chameleon under both instructions.

Repeat the named *least* question with doubled heads at those same three seats. Write $P_{k,e}$ for the law over joint ballots, where $k$ denotes the original or named question and $e$ denotes clean or doubled informed votes. For every outcome use the same continuation at each ballot. Bound sensitivity to wording by applying the signed-weight calculation above once to

$$
(P_{\mathrm{named},1}-P_{\mathrm{named},0})-
(P_{\mathrm{original},1}-P_{\mathrm{original},0}).
$$

The comparison uses the original **informed-only** intervention. Changing all four voters in one arm would also change who is exposed to the edit. The named question also differs from the original in its role reminder and phrasing. The separate unnamed *least* question isolates adding the item to the prompt. A response to this prompt change cannot by itself establish a memory mechanism.

## How much help did the decoder give?

The strict version allows open vocabulary and rejects illegal drafts privately. An exhausted turn ends the game. The restricted version additionally excludes selected token starts from public card entries and, in the word circle, previous words. For a word it applies the ban on the first token only. For a discussion message it applies throughout. These are coarse restrictions. A shared prefix can exclude a legitimate continuation. Tokenization, spacing or a translation can still bypass the ban. Whole-draft checks still run.

The English version adds a fixed alphabet of printable ASCII excluding the escape character, plus curly quotation marks, en and em dashes and the ellipsis. This excludes single-token fragments that decode to replacement characters as well as alternate scripts and escaped code points. A final check runs on the decoded field. It also adds a reminder about the timing of spoken words. English transliterations, paraphrases and semantic giveaways remain possible. The character filter is a change to the policy and earns no credit for the model. Every version leaves private reminders, sealed votes, tie decisions and rescue guesses unfiltered by this text policy.

To audit a restriction, take a sampled token path $x_{1:n}$. At each prefix let $m_j$ be the total probability removed by the public restrictions under the original next-token distribution with the **identical prompt and prefix**. The filtered policy divides the remaining probabilities by $1-m_j$. Thus

$$
\log P_{\rm filtered}(x_{1:n})-\log P_{\rm original}(x_{1:n})
=-\sum_{j=1}^{n}\log(1-m_j).
$$

The audit reports this increase in nats per draft, with an unavailable value when a recorded mass rounds to one. It includes any completion tokens sampled before submission. This ratio is for the recorded token path. It does not give the probability of the resulting word across all spellings, retries or regenerated histories. A high value warns that an apparently fluent contribution was unlikely under the same prompt without the filter. Do not compare two whole games as if the messages were fixed after the first change.

## Run and verify

For setup, checkpoint requirements and the printed rules see [Live table](live-table.md). The [development runner](../../scripts/last_word/strict_table.py) fixes two deals, four seats, one clockwise word each, one discussion turn each plus direct replies, no public previews, no repeats in the circle and four attempts per action. The no-repeat rule and the bounded floor are study conventions. The seeds are fixed for debugging. The deals are not a sample of hidden test items. Use separate directories for each protocol. An exit status of 2 after both deals indicates a stopped round. Inspect `games.json` and the corresponding private journal.

```sh
export QWEN4="/path/to/local/Qwen3-4B"
python scripts/last_word/strict_table.py --out runs/plain --enable-inference
python scripts/last_word/strict_table.py --out runs/filtered --restricted --enable-inference
python scripts/last_word/strict_table.py --out runs/english --english --enable-inference
```

To run both deals, the vote intervention and the private instruction checks with a single model load, use the first command below **instead of** collecting the games and measurements separately. Use the second to check the saved series on CPU. It validates the additional private instructions, form prefixes, filter records and measurement summaries as well as the game histories. Re-running the first command on the same directories reuses closed games and matching measurements. Never reuse them for a changed policy.

```sh
python scripts/last_word/strict_table.py --english --out runs/english --measure runs/english-probes --reading --enable-inference
python scripts/last_word/strict_table.py --english --out runs/english --measure runs/english-probes --reading --verify-series
```

### Replay the same words with a different private reminder

In the Food game the Chameleon’s private note suggested that another player might be the Chameleon. The following comparison changes the instructions only when each person writes a private note. It reminds the uninformed player that everyone else is informed and suggests planning a defence. Informed players see their item again and are asked to look for a better alternative explanation of a word. This changes both role salience and suggested strategy. A change in behaviour cannot identify which part helped.

```sh
python scripts/last_word/strict_table.py --english --remind-from runs/english --out runs/role --measure runs/role-probes --enable-inference
python scripts/last_word/strict_table.py --english --remind-from runs/english --out runs/role --measure runs/role-probes --verify-series
```

The runner reuses each verified decision through the final word, checking the request, seat, seed and previous record. It then samples fresh notes, discussion and decisions with the original seed schedule. The two copies share the opening. Different replies can consume different numbers of later draws. Each shadow vote now includes its own branch’s note. Compare the levels with separate bounds across these histories. Only comparisons on a single shared history use common continuation laws.

### Check a single round

A completed folder contains `settings.json`, the ordered `calls`, `result.json` and a public `table.txt`. Journal files include private roles, reminders and rejected drafts. Never feed that folder to another player. To inspect an interrupted game omit `--out` from `diagnose`. On a completed game the following two commands are CPU only.

```sh
game=runs/english/food
python scripts/last_word/live_table.py replay --out "$game" --audit
python scripts/last_word/sealed_votes.py bounds --game "$game"
```

To measure a saved game, use a new output folder per game. Reusing that folder resumes a matching incomplete collection. The optional private instruction check requires a completed primary measurement.

```sh
out=runs/english-probes/food
python scripts/last_word/sealed_votes.py collect --game "$game" --out "$out" --profiles 8 --enable-inference
python scripts/last_word/sealed_votes.py reading --game "$game" --out "$out" --enable-inference
```

The remaining commands use saved scores and Python with NumPy. They do not load model weights. `verify` reconstructs the decision prompts, score paths, profile selection and summaries. `verify-reading` checks the optional instruction controls. `diagnose` adds changes by speaker, chronology, filter costs and bounds on the value of changing one vote. The chronology check counts literal normalized mentions. It cannot infer what a speaker intended. Verification checks internal consistency of the recorded data. Repeating the original neural network computation requires the checkpoint.

```sh
python scripts/last_word/sealed_votes.py verify --game "$game" --out "$out"
python scripts/last_word/sealed_votes.py verify-reading --game "$game" --out "$out"
python scripts/last_word/sealed_votes.py diagnose --game "$game" --out "$out"
python -m unittest discover -s tests -p 'test_sealed_votes.py'
```

## A decision with a known best answer

An accusation can be hard to grade. There is one decision we can grade without judging the meaning of a single word. Suppose the dealer is the Chameleon, in a single round, and is tied for the lead. The [printed rules, page 2](https://www.sutherlandshire.nsw.gov.au/__data/assets/pdf_file/0037/77887/Chameleon-rulebook.pdf) make the dealer decisive in a two-player tie. Our controller allows the dealer to point to any tied leader, including themselves, and extends the tie procedure to four-way ties. Those conventions are explicit so we can report the two cases separately.

Pointing to another tied player guarantees two points. Pointing to oneself earns at most one. Under these payoffs a Chameleon who maximizes expected points always selects a rival, even if certain of the secret. Holding all votes fixed, this policy reduces capture to $M-D$. For any set $B$ of such ties, the observed policy’s expected loss relative to this policy is

$$
\sum_{b\in B}P(b)t_b(2-g_b)=\sum_{b\in B}P(b)(t_b+f_b).
$$

Compute the loss using the same continuation vertices as above. We also report $\sum_{b\in B}P(b)t_b/\sum_{b\in B}P(b)$ when the denominator is positive. A high conditional error on rare ties can cost little on average. Both numbers are needed. A failure can come from misunderstanding who the dealer is, the role, the action labels or the score. It gives no direct evidence about a model’s motive. The audit never changes a player’s choice.


## Could the two private answers come from one ranking?

Let $p$ and $q$ be a voter’s three probabilities under *least* and *most* in the named question. Suppose a single distribution on strict rankings of the three other players explains both answers by reporting the two extremes. For every name $j$, the events that it is first and last are disjoint. This requires $p_j+q_j\le1$. More generally the smallest possible probability of agreement over **any** joint distribution of these two answers is

$$
\max(0,\max_j(p_j+q_j-1)).
$$

The union bound gives necessity. For a violating name, put the forced excess on its diagonal, all other row masses in its column and all other column masses in its row. Otherwise label the three options $a,b,c$. Set the joint mass on $(a,b)$ to $x=\max(0,q_b-p_c,p_a-q_c)$, the diagonal to zero and fill the other five entries from the margins. The inequalities give $x\le\min(p_a,q_b,1-q_c-p_c)$, so all entries are nonnegative. Each off-diagonal pair specifies a unique strict ranking, with the remaining name in the middle. The code returns the joint distribution as a witness. The largest possible agreement is $\sum_j\min(p_j,q_j)$, by first matching the common mass.

On English Countries, P3 put 85.95% and 95.93% on P2 under the two opposite questions. At least 81.88% agreement is forced. This rules out faithfully reporting extremes from the same strict ranking distribution for these prompts. It leaves open ties with different tie-breaking, prompt-induced changes in judgment, misreading the instruction and answer bias. The test was developed after inspecting the decisions.

## Completing the terminal outcomes

After the initial instruction checks, `complete` evaluates the two matched control sets on the named *least* task, doubles the selected heads on the unnamed *least* and named *most* tasks, restores clean weights, and measures outstanding tie and rescue probabilities. There are 15 outright captures, 6 two-way ties involving the Chameleon and 9 four-way ties among the 81 ballots. No other ballot can produce a rescue. The original summaries stay fixed. The separate report in `complete/report.json` includes the original and revised questions, the interaction with the item reminder, control comparisons, ranking checks and the single-round cost of a hidden dealer voting for themselves. The validation requires every completed level to lie within its earlier bounds where available.

```sh
python scripts/last_word/sealed_votes.py complete --game "$game" --out "$out" --enable-inference
python scripts/last_word/sealed_votes.py verify-complete --game "$game" --out "$out"
```
