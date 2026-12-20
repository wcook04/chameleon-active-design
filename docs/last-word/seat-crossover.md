# Does the vote follow the evidence or the seat?

**Status · 14 December 2026.** Retrospective calculation on two fixed conversations, followed by a prospective, unrun observer test. The calculations below concern Qwen3-4B and its actual three-eligible-digit decoder. They do not estimate how often people or other models find the Chameleon.

## What the two existing games identify

Take the [sealed ballot](sealed-votes.md) after discussion. The question repeats the informed voter's private item and asks who was **least** likely to have known it when speaking. This is a diagnostic question. The ordinary game ballot and the separate reminder games have different prompts. For this calculation the uninformed player, dealer tie policy and last guess retain their clean laws. We vary only the informed answers. The outcome is the probability of exposing the Chameleon, including ties resolved by the dealer. A correct rescue guess can still win.

On Food the outsider P1 spoke first and was every informed player's first eligible digit. On Countries 02 the outsider P4 spoke last and was always the last eligible digit. A bonus to the first digit and a bonus to the outsider are exactly the same vector on Food. No number of ballot resamples fixes this. Even two directions on two cards leave card, words and seat confounded.

### How much can a position shift imitate?

For each informed voter $i$ put raw logits in **displayed order**, remove their within-row mean with $C=I-\mathbf 1\mathbf 1^\top/3$, and estimate

$$
 b_f=\frac13\sum_i C(z^{\rm double}_{f,i,\rm most}-z^{\rm clean}_{f,i,\rm most}),\qquad
 \tilde p_{g,i}=\operatorname{softmax}((z^{\rm clean}_{g,i,\rm least}+b_f)/0.9).
$$

Use only the edit response to the **opposite** question to estimate the shift. Insert these laws into the exact ballot sum $\sum_b P(\text{catch}\mid b)\prod_i p_i(b_i)$ with the outsider fixed. The sum includes all 81 ballot profiles. Two variants use the other card's shift, or fit one offset per player digit by least squares after centring on each voter's eligible set.

| Frozen history | Clean | Own-card slot shift | Other-card slot shift | Own-card digit shift | Actual doubled heads |
|---|---:|---:|---:|---:|---:|
| Food · Pizza | 56.9567% | 88.2674% | 73.9887% | 87.4074% | 95.4333% |
| Countries 02 · Saudi Arabia | 0.006299% | 0.002005% | 0.001009% | 0.000666% | 0.001127% |

Food's shift is $(7/9,-2/9,-5/9)$ in raw logits. It reproduces 31.31 of the 38.48 percentage point rise. That ratio measures how closely a surrogate imitates one statistic. It has no causal interpretation. Most and least share the conversation, and either question can reward salience. The smaller cross-card prediction also cautions against treating a fitted slot shift as universal. Countries is close to the floor throughout.

### A shared bias plus a change of confidence fails within Food

Give the nuisance model every common candidate offset $b_j$, a display offset $d_r$, an arbitrary voter intercept $k_i$ and any common positive gain $a$ within this one question and card. It predicts

$$
 z'_{ij}=a z_{ij}+b_j+d_{\operatorname{slot}_i(j)}+k_i.
$$

For voters $i,k$ who see the same two candidates $c,r$ in the same two slots, form
$G=(z_{ic}-z_{ir})-(z_{kc}-z_{kr})$. All offsets cancel, so $G'=aG$. Raw saved logits give the following constraints.

| Food question | Observers | Candidate difference | Clean $G$ | Doubled $G'$ | Required gain |
|---|---|---|---:|---:|---:|
| least | P2 minus P3 | P1 minus P4 | 2 | 1.125 | 0.5625 |
| least | P3 minus P4 | P1 minus P2 | 0.75 | 1.5 | 2 |
| most | P2 minus P3 | P1 minus P4 | 0 | −1.75 | impossible |

For least alone the best worst discrepancy is
$\min_{a>0}\max(|1.125-2a|,|1.5-0.75a|)=69/88$
at $a=21/22$, by equalising opposite errors. At least one of those voter margins is off by at least $69/176$ raw logits. For most, even an exact clean tie between the two margins splits. This is algebra on recorded scores, with no sampling significance claim. A voter-specific digit preference, content-dependent salience or uneven gain could still do it. We need to change what the same voter knows while leaving the public evidence fixed.

## A within-voter test

Hold the voter, topic grid, four spoken words, player numbers, clockwise order and displayed options fixed. Two possible secrets A and B support different words $x,y$. Two other words fit both. Read the **same** observation twice with only the privately supplied item changed. Cross that change with who gave $x$ and with least versus most. No one is interrupted during the circle.

Write $s=-1$ for A and $+1$ for B, $w=+1$ when the earlier comparison speaker L said $x$ and the later R said $y$, and $w=-1$ for the exchange. Set $q=+1$ for least and $-1$ for most. Under the intended associations $sw=+1$ when L gave the mismatching word. The observer is always informed. The third eligible speaker T stays available.

For arm $m$ let $L_m(s,w,q)=\log(p_L/p_R)=(z_L-z_R)/0.9$. This identity is exact even when T receives almost all probability. Report T's mass separately. For each fixed card and layout compute

$$
 h_m(w,q)=\tfrac{wq}{2}[L_m(+1,w,q)-L_m(-1,w,q)],\quad
 H_m^q=E_w h_m(w,q),\quad
 D_m=\tfrac12(H_m^+ + H_m^-)=E_{s,w,q}swqL_m.
$$

All averages are equally weighted. Positive $H^+$ means relative suspicion follows the mismatching word. Positive $H^-$ means relative confidence follows the matching word. The third speaker is also informed, so **most has no unique correct seat**. $U_m=(H_m^+-H_m^-)/2$ measures the mismatch tendency shared by both questions. An increase in $U$ alone is compatible with finding an odd word salient irrespective of the instruction.

**Primary weight contrast** is $\Delta D=D_{\rm double}-D_{\rm clean}$, with the two $H$ changes always shown. On the full factorial, every additive term missing even one of $s,w,q$ cancels by pairing the missing sign. This includes arbitrary voter × seat × order × wording effects independent of the secret, a private-name preference independent of word assignment, and a mismatch effect independent of the question. This statement is on log odds. Softmax can create interactions in probabilities even from additive logits.

### How far does a seat explanation get?

For **each** fixed voter, layout, word assignment and question, allow the edit its own arbitrary offset $b$ in the L versus R margin. The exact decomposition is

$$
 L'_s-L_s=b+s w q \,\Delta h,\qquad b=\tfrac12\sum_s(L'_s-L_s).
$$

Thus $|\Delta h|$ is exactly the smallest worst error of any secret-independent additive shift on this pair. This is a much stronger opponent than a global first-seat bias. Across the panel the mean square change splits exactly into $E b^2+E(\Delta h)^2$. A large $b$ can coexist with a small, systematic effect.

A gain can still magnify real sensitivity. Let $h,h'$ stack all matched secret differences for clean and edited weights. The joint null $L'_s=aL_s+b$, with the offset free for each pair and a common nonnegative gain, has least-squares solution
$\hat a=\max(0,h^\top h'/h^\top h)$ and residual RMS $\|h'-\hat a h\|_2/\sqrt{n}$. For $h=0$ every gain fits equally well and the residual is the RMS of $h'$. Report it as a descriptive fit, including the zero-gain boundary. **A sharper witness** is a wrong-signed clean $h<0$ becoming $h'>0$ or the converse. Even a different nondecreasing transform of the clean L versus R margin for each fixed pair cannot reverse the ordering of its two secret conditions. A new winner on one row alone cannot provide this witness. Keep exact ties separate and tabulate reversals in both directions.

### Does the effect help an actual choice?

On least only, take $B=E[p_{\rm mismatching}]$ over the **three** eligible seats. For each fixed assignment the two secrets exchange the correct speaker. Any policy ignoring the secret has paired mean $(p_L+p_R)/2\le 1/2$. The same bound applies if it ignores the assignment. The bound is sharp. Uniform guessing scores $1/3$. Exceeding $1/2$ tests the whole policy, whereas $\Delta D$ tests the effect of the edit. Neither implies the other. Also report the fraction of least pairs on which **both** intended candidates win outright among all three under their respective secrets. A tie counts as no outright win.


### Predict a different card and separate three kinds of position

Fit the gain on the **other two cards** and subtract its prediction on the omitted one, $R_{m,c}=D_{m,c}-\hat a_{m,-c} D_{\rm clean,c}$. Report all three residuals for every arm, including the two comparison edits. An undefined gain stays undefined. If a single gain plus arbitrary shifts generated the scores and the training contrast has nonzero norm, every residual vanishes. A small residual on $D$ can mask cancellation, so retain the full-vector fit and all sign reversals. An incorrect gain prediction alone could also mean card-dependent confidence.

For least only, let $i=+1$ when L wears P1 and $-1$ when L wears P4. Let $d=+1$ when L is listed first and $-1$ when listed last. The four layouts are fully crossed. Project the secret-averaged edit shift $b$ onto $(1,i,d,id)$ by averaging each times $b$. The coefficients describe the advantage for the early speaker, P1, the first listed answer and the number-by-display interaction, respectively. These are log-odds coefficients, so the difference between the two settings of a sign is twice its coefficient after averaging the other sign. Early speech remains bundled with being dealer. P1 remains bundled with the digit token used to name P1. This test does not identify a particular token embedding or isolate dealer status. Separating option labels from display order follows [Lee and Lee (EMNLP 2026)](https://aclanthology.org/2026.emnlp-main.1059/). Their results do not establish the mechanism here.

## The frozen next experiment

**One example.** P1 says *fin*, P2 says *Spielberg*, P3 says *teeth*, P4 says *amber*. P2 receives the Movies grid. With Jaws privately named, amber points away from the secret. With Jurassic Park privately named, fin does. The public record is byte-identical. Then P1 and P4 exchange their words. If a bonus always follows P1, or always follows *amber*, at least one of these comparisons fails. With a useful edit, P2 should better track the relationship between **which word, which speaker and which private item**. This does not require P2 to articulate a theory of mind.

| Official grid | A and its word $x$ | B and its word $y$ | P2, observer | P3, other eligible player |
|---|---|---|---|---|
| Movies | Jaws · fin | Jurassic Park · amber | Spielberg | teeth |
| Fairy Tales | Snow White · poison | Sleeping Beauty · spindle | curse | kiss |
| Musicals | Oliver · gruel | Annie · tomorrow | orphan | adoption |

We selected for token length before scoring any model. With the archived tokenizer, the first draft placed the answer two tokens apart on Fairy Tales and six apart on Musicals. The final pairs keep the answer at the same position within each grid. The exchanged words also occupy equal token counts in context, so subsequent words stay in place. No padding or arbitrary secret tags are needed. The actual words and titles differ in frequency and familiarity.

These are **authored diagnostic histories**. A secret determines which speaker is designated as the outsider in the scoring key. A real outsider could give an excellent word and an informed player could give a poor one. Nothing guarantees unambiguous associations, especially on Musicals. Keep every card and every failure. One pair per card confounds item pair with topic. The experiment can detect changes in semantic matching and instruction use. To claim specifically social inference, a later comparison would have to separate it from asking which word fits the item least or most.

1. **Construct the observation.** Use the repository's official 16-item grids and validate four distinct words against the public referee. The plan records a valid Blue roll and coordinate for each item. Omit both from the model's observation to prevent a second cue to the switched item. Every voter sees the topic, full grid and circle in order. P2 knows its own word and item. L and R are first and last, P2 and P3 speak second and third. Numbers are name tags assigned to those positions. No discussion has yet happened. These are private questions after the circle, never public interjections.
2. **Cross the signs.** Independently switch P1 and P4 name tags, reverse the three displayed choices, change the secret, exchange the two diagnostic words, and switch the question. Use the archived named least/most instruction, an unchanged answer prefix `Choice:\n` and three legal digit tokens. Match tokens to player IDs even when the list is reversed. The questions are separate fresh forward passes. No probability is sampled and no seat sees an answer.
3. **Test identification.** In every layout on each card, ask who literally said $x$ and who said $y$ with A private and $w=+1$. This simpler task checks transcription and digit selection. It does not establish semantic competence. There are twelve queries for each of P1 and P4 per arm. A tie is a failure.
4. **Revisit the two real conversations.** Ask each informed player the same two questions in original and reversed display order. Change only the choice list. Retain their private plans, discussion and entire history. For least, recompute capture with all three informed distributions changed together and the clean outsider and continuation laws fixed. For each arm, subtract the clean result at each order. Report the average of those two gains and half their difference. If the gain changes sign when the list reverses, display matters on that exact history. A persistent gain could still come from a player-digit or first-speaker preference. For both questions report the original-first versus original-last log odds, half-differenced across display orders. Most is never used to settle a game.
5. **Edit at decision time only.** Run clean Qwen3-4B BF16, the previously chosen eight-head doubling, and both archived layer-matched doublings `control_53001` and `control_53002`. The [implementation](../../scripts/last_word/apple_backend.py) multiplies the selected $W_O$ column blocks by two for the whole observer forward pass, verifies their values, restores the originals and uses fresh contexts. Nothing changes the spoken history. No head search, training, or selection by pilot outcome.

| Per arm | Requests | Across four arms |
|---|---:|---:|
| Three grids × four layouts × eight cells | 96 | 384 |
| Two literal lookups per layout and grid | 24 | 96 |
| Two saved games × three voters × two questions × two orders | 24 | 96 |
| Clean restoration recheck after the arm | 1 | 4 |
| Total on uninterrupted collection | 145 | 580 |

**Interpretation fixed before collection.** The three authored histories are the units of content variation. The layouts are paired controls. The 580 evaluations are not independent games. Report exact finite-panel contrasts, each card, both controls, each layout and failed checks. No hypothesis test over prompt variants. Repeats on resume add no observations. The archive motivated the design and cannot serve as an independent replication.

- Require all 24 original-order clean and target checks to reproduce the saved logits and each arm to score at least 11/12 on **each** lookup target. These are conservative pilot quality thresholds. Missing cells prevent a summary. Failed checks leave measurements visible and disable advancement.
- The screen for collecting independent histories requires positive $\Delta D$ on every card, pooled $\Delta D$ larger than each of the two controls, positive levels and changes on both pooled $H$ measures under doubling, and a rise in pooled $B$ to above $1/2$. Use strict inequalities. This is a resource decision, with no minimum effect size or significance interpretation. Inspect effect sizes and the third option even if it passes. A reversal in the other direction would be scientifically interesting impairment.
- Separate **what to replicate** from that screen. If one gain predicts the changes, describe amplification of existing sensitivity. If gain residuals differ by card, report that dependence. A clean wrong-to-right sign reversal rejects a secret-independent monotone remapping of that pair's clean margin on the saved scores. Tabulate the reverse failures too. Very small differences require precision checks. Two controls cannot establish that these heads are unique or encode deception.
- An improved observer is still several steps from improved play. A positive result motivates a separate test on fresh open-vocabulary games with no repeated words, actual private memories, discussion only after all words, and a binding vote followed by tie and rescue when applicable. Preserve spontaneous failures. The scripted words above never become a menu of legal speech.

## Reproduce and verify

The [runner](../../scripts/last_word/seat_crossover.py) takes the local completed **Chameleon - Sealed Votes** archive as read-only input. See the [math functions](../../src/chameleon_active_design/seat_crossover.py) and [offline tests](../../tests/test_seat_crossover.py). The archive is required for the exact private transcripts. It is separate from the public paper data.

```sh
archive="$HOME/Downloads/Chameleon - Sealed Votes"
out="runs/seat-crossover"
runner=scripts/last_word/seat_crossover.py
python "$runner" freeze --archive "$archive" --out "$out"
python "$runner" verify --archive "$archive" --out "$out"
python -m unittest discover -s tests -p test_seat_crossover.py
```

These commands require no model. They rebuild both archived games, verify the saved decision trees and terminal laws, and check `retrospective.json` and `plan.json`. The plan includes private game histories, exact user turns, action prefix, factor keys, head coordinates, source and protocol digests, runtime and model hashes. Only the seat request enters the chat template. The old environment manifest gave shard sizes. The new manifest adds the three shard digests from the local checkpoint download metadata. Use the frozen study source and the same runtime for collection.

An additional `preflight` action takes the same paths as `verify` and uses only the local tokenizer at `QWEN4`. It verifies that all digit continuations are single tokens, the original histories recover their archived input tokens, and the new prompts keep their within-card lengths. It saves `tokenizer.json` with each input digest. Both collection and audit match the decision records to these digests.

**Future collection only.** The separate `collect` action requires both the archive and frozen output directory, an explicit `--enable-inference` flag, and `QWEN4` pointing to the verified local checkpoint. Use the same Python and MLX environment listed in the plan. Each cell saves its raw digit scores, legal probabilities, input hash and plan binding before proceeding. Resume the identical command after an interruption. The Mac backend has a one-hour per-process cap and disk reserves. A wall-clock completion time has not been measured for this plan. After completion, `audit` takes the same paths without the inference flag and checks the saved results from scratch. No new model outcomes accompany this design.
