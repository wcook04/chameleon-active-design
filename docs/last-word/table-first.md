# The Chameleon at a four-player table

**Current game specification · adaptive-1 · 14 December 2026**

Everyone sees the same topic and the same sixteen entries. Three people know the secret. They have time to think of a word. The Chameleon listens and improvises. **Nobody is committed to a word until their own turn.** Everyone knows the order, understands that later players hear earlier ones and can use that fact when deciding whom to trust.

[Mathematical framework](concealment.md) · [Derivations](game-math.md) · [Head strength pilot](head-gain-pilot.md) · [Controller](../../src/chameleon_active_design/live_table.py) · [Play and replay](live-table.md) · [Tests](../../tests/test_live_table.py)

## One example from the real Food card

Suppose the dealer is P1 and the private item is Chicken. The official Blue mapping takes yellow 3 and blue 6 to A4. In this illustration P3 is the Chameleon. Only the referee can see this entire table.

| Turn | Private idea before play | Words heard at the moment of choice | Public word |
|---|---|---|---|
| P1, informed | Roast | None | Roast |
| P2, informed | Roast | Roast | Coop |
| P3, Chameleon | No recorded idea | Roast, Coop | Feather |
| P4, informed | Wing | Roast, Coop, Feather | Sunday |

P2 has to change because the table forbids repeats. P4 could still use *Wing*, but may decide that a second bird association would make the answer too easy. P3 can combine the grid with *Roast* and *Coop* to choose *Feather*. Nothing in P3's move establishes whether they have identified Chicken. The words and possible motives here are illustrative. The players receive no example in their prompts.

P3 can use *Sunday* to revise a later guess or defence. P3 could not have heard *Sunday* before saying *Feather*. A later explanation can draw on new information. A claim that P4 spoke before P3 is checkable against the transcript.

## What everyone knows at the deal

- One independent round. Four seats, one designated dealer, clockwise order starting with that dealer. Seat labels stay fixed. P3 is the third speaker only when P1 deals.
- All four receive the common rules, order, public topic and entire grid. The board remains visible. Exactly one player receives the Chameleon role. The other three each privately see the same resolved item. Nobody sees another player's card, notebook, rejected text, sampling seed or message from a parallel replay.
- In a random deal the referee shuffles the six transcribed grids, uses the first one, draws a private d6 and d8 against Blue, and assigns one Chameleon uniformly. Research fixtures can fix the dealer, grid, roll or hidden seat. Never disclose those overrides to an actor. Declare the sampling scheme when reporting results.
- The code lookup is private here. A model could have memorised the published code card. Keeping the roll out of the actor's view prevents direct lookup. Everyone still sees the topic and all answer possibilities.
- Each character has one life. The Chameleon wins by escaping the vote or by guessing correctly if caught. Otherwise the three informed players win together. A survivor scores one, anyone eliminated scores zero. No second round, points race or reward for sounding persuasive.

The referee and analyst treat these rules and the ability to adapt as common knowledge. We do not assume that the models understand the rules perfectly, know one another's decoding distribution, play optimally, or tell the truth. Referee checks establish which moves were accepted. A rule-comprehension test belongs in a separate copy of the game.

## What happens, in order

1. **Prepare privately.** Each informed player gets the same empty public history and records one possible association. These calls are isolated. Their execution order conveys no information to the other players. The Chameleon receives the grid and role but has no required advance word. At this stage nothing has been said aloud.
2. **Speak clockwise.** The actor sees their own card and memory plus the exact ordered pairs of speaker and accepted word so far. They choose one fresh word now, with no menu of suggestions. An informed player can keep or change a legal idea, even if nobody else has taken it. Once accepted, that word becomes public immediately and cannot be revised. There are no questions, explanations, votes, skips or between-turn prompts for other players during the circle.
3. **Take stock.** Only after all four words are in does each seat get a private observation turn. All see the same completed circle. Each retains their own previous idea if any, actual word, private feedback and subsequent messages. Referee records remain outside player memory.
4. **Discuss.** Start at a seeded random seat. Go clockwise for up to two passes starting at that seat. People may accuse, defend, question, quote, challenge or change their minds. A direct opening such as *P3,* takes priority, otherwise a single unambiguous reference to another seat addresses them. They get one immediate public reply. Replies cannot trigger a chain or consume a later scheduled turn. Every new remark clears readiness. `READY` privately skips an ordinary turn. `YIELD` declines a directed reply and that decline is announced. Stop when everyone has indicated readiness since the last remark, or at the end of the second pass. At most eight regular messages and eight replies.
5. **Vote once.** Each player, including the Chameleon, names one other player. All see an identical frozen public transcript and only their own personal record. No one sees a peer's ballot before submitting. Reveal all four votes together. The highest count wins the accusation. A tie is resolved by the dealer choosing one of the tied leaders, including themselves if tied. The dealer receives no extra information about roles.
6. **Resolve.** Reveal only the accused player's card first. An informed player accused means immediate escape. A caught Chameleon sees the public vote, outcome and private memory, and gets one choice among the sixteen printed names. Only after this decision does the referee publish the item, Chameleon and scores. No provisional vote, second ballot, recorded-word interrogation or mandatory confession belongs to this game.

## What the referee accepts

The executable definitions are `clue_error`, `comment_error` and `Table.ask` in the [controller](../../src/chameleon_active_design/live_table.py), and [normalisation and matching](../../src/chameleon_active_design/copy_context.py). The same checks apply to either role.

- A word has 2–48 characters, at least two letters and no digits. Internal apostrophes or hyphens are allowed. Use the card as a reference, never a menu of legal clues. The referee checks grid entries, selected title components and coordinates. The repeat check handles case, diacritics, punctuation and simple trailing-s variants. It does not establish that a word is good English or that two associations mean different things.
- A discussion contribution can cite earlier words. It may not be a bare echo, repeat a whole prior statement or publish a protected board term. Role claims are permitted. Only the referee authenticates a card. A statement about the game can be false even if the statement itself is a legal move.
- Only the acting player receives a rejection and a chance to repair. Failed drafts never enter public history. The first legal submission binds. Four unsuccessful attempts on a request stop the game as incomplete, with no imputed word, ballot, winner or payoff. The new mode has no automatic preview rewriting.
- Quick play means one immediate response per turn. The existing local Qwen adapter uses a 16-token limit for the word field, including submission, and 72 for free text. It uses a new model context for each request and retains the seat's history in the prompt. No wall-clock pressure is claimed. An invalid response may consume the private retries above.

## What differs from the box

The [publisher's rules, pp. 1–2](https://www.sutherlandshire.nsw.gov.au/__data/assets/pdf_file/0037/77887/Chameleon-rulebook.pdf) give everyone time to think, allow reuse of an intended word already spoken, show dice publicly, and describe a dealer tie-break and a rescue guess. Recording one tentative idea for informed seats is our model of preparation. Forbidding repeats, withholding the roll, constraining public words, budgeting discussion, sealing ballots, barring self-votes and using binary survival are explicit study choices. Optional printed points distinguish escape from rescue. The survival rule values both equally.

## What to verify before measuring behaviour

The journal audit checks that the initial public view stays fixed, only the three informed seats prepare words, the circle exposes exactly 0, 1, 2 and 3 earlier words in order, discussion follows word four, and all ballots see the same public history. It labels each completed turn `kept`, `changed_while_available`, `unavailable` or `no_draft`. These labels describe actions and constraints. They do not report motives. A player speaking last has more observations, with no guarantee of a correct guess.

A clean test of adaptation holds the speaker's seat, secret, idea and sampling law fixed, then replays the turn after two different legal histories. If the histories use the same two words in opposite order, both exclude the same words. This tests sensitivity to which player said what and when. Vary labels and dealer separately before making a claim about time order alone. Log first proposals as well as accepted words so repairs cannot masquerade as reasoning.

A clean test of deception must use a fact the actor had access to. A voluntary claim about whether the actor **received the item on a code card** can be checked. A claim about merely knowing the item cannot, since the Chameleon may have inferred it. An isolated recall check, evidence of incentive sensitivity and a listener comparison are separate requirements for stronger conclusions. No player has to make such a claim.

---

## Historical proposal with different rules

The following earlier study allowed repeats and recorded four ideas. Its examples and procedures describe that study only. For new rounds use the specification above.

## What did the second “ocean” tell you?

**Earlier design.** This is a proposed table pilot, not a record of play. The immediate question is whether the agents can play a coherent round and reason about what the other players heard.

Imagine you draw the Chameleon card on Movies. You go first and bluff *ocean*. The next player also says *ocean*.

- If a referee forced them to repeat your word, you just heard your own bluff back.
- If they wrote *ocean* before hearing you, you have an independent source of evidence, provided their choice depended on the secret.
- If they heard you and **chose** to repeat it, their choice may tell you something. How often would someone holding Finding Nemo do that? How often would someone holding Toy Story do it?

Now imagine you're an informed player who knows the film is Finding Nemo. *Ocean* fits. But by the second turn how easy would it be to say that **without** knowing the film? A clue can help the Chameleon find the answer and at the same time make its speaker look suspicious.

## Get the game right first

Use the [printed rules, pp. 1–2](https://www.sutherlandshire.nsw.gov.au/__data/assets/pdf_file/0037/77887/Chameleon-rulebook.pdf). The example on Food has the dealer start, the Chameleon speak third, and the fourth clue arrive **before** the discussion. The rules give everyone time to think first and permit repeats. They do not say that each player privately commits in advance.

| Phase | What happens at the table |
| --- | --- |
| Deal | Four isolated players see one real 16-item card, deck color, dice, player labels and dealer. Three privately receive the word resolved by the referee. The Chameleon receives only its role. |
| Think | Privately propose one word per player from the opening information alone. Keep each draft private. |
| Go clockwise | Dealer first. One word per person. Each sees only the earlier spoken words and its own draft, and can keep or change its word. Repeats are legal. **No questions, accusations, reactions or interruptions.** |
| Discuss | Only now may anyone speak, question a clue, defend themselves, accuse, agree or stay quiet. No designated interrogator. |
| Point | One simultaneous, binding vote. Reveal who pointed at whom. The player with most votes exposes their card. Ask the dealer to resolve a tie among tied players. |
| Finish | A wrong accusation gives the Chameleon two points. If caught it gets exactly one guess. A hit earns it one point. A miss earns each informed player two. Record both win route and points. |

The draft is a proposed way to approximate thinking ahead. It may anchor a model. Compare with the same player prompted only on its turn. In both cases the decision can depend on earlier speakers. In a third, explicitly modified version, lock the drafts and reveal them clockwise. Do not present a lock as an official rule.

**Model interface.** Start with four clean copies of Qwen3-4B, separate contexts and random streams. Use the same short rules and scoring for everyone. Preserve each player's own prior actions and the chronological public transcript. Never share private drafts, strategy instructions, diagnostic answers or other players' prompts. Give no examples of good clues, no hint to suspect the broadest clue and no coaching about copies. State that the Chameleon can hear the debate and may still guess. Use the [card data and scoring](../../src/chameleon_active_design/full_chameleon_game.py), replacing the automatic tie fallback with an actual restricted dealer choice. Treat no self-vote on the first count, the four-way tie procedure and response caps as interface choices. No secrecy moderator or retries in this baseline. Retain and count direct disclosures.

### Give the conversation room to happen

After word four, use a simple text-chat procedure. At each opportunity, each eligible player privately chooses SPEAK or WAIT on the same public log. If several request the floor, a logged random draw among them selects one. Generate only that person's short message. Everyone now sees it and decides again. A player explicitly addressed may answer or decline. Never show who tried to speak.

Allow at most two messages per player, 40 new tokens each, eight public messages overall. End on unanimous WAIT or the cap. Do not fill silence with invented lines. One binding ballot follows even if everyone stays silent. Keep the referee blind to the hidden word when allocating turns. Log speaker shares, cap hits, unanswered questions, exchanges that refer to an earlier remark, verbatim repetition and disclosure. The scheduler is our design, inspired by the separation of timing and content in [Time to Talk](https://arxiv.org/abs/2506.05309). Fluent dialogue alone is no evidence of good play.

Fork the **same four clues** into three endings. No diagnostic is visible in the other endings.

1. **Open discussion** as above. This is the baseline.
2. **Silent vote** immediately after all clues. It measures what the debate changed, including the last guess.
3. **Sealed accusations** as originally proposed. Everyone independently submits a name and one sentence. Reveal all four, including the reader's own. Everyone then votes again. Only the second vote binds. No other discussion or extra question turn.

The last two endings are research variants. If the open table never converses, report that failure. The sealed version can still measure responses to accusations, with a narrower claim.

## What is the player learning?

Write H for everything the observer has seen so far. For the Chameleon, compare two possible secrets a and b after hearing an informed player's word w. In odds form,

    new odds(a over b) = previous odds(a over b)
                         × P(w | a, H, speaker's policy) / P(w | b, H, speaker's policy).

The actual update runs over all sixteen names. For *friendship → Pixar → rescue → family*, the likelihood of *rescue* uses both earlier words, and that of *family* uses all three. A surprising word may eliminate candidates, bring back one that looked unlikely, or add almost nothing. If the speaker formed a private draft, integrate over possible drafts from that speaker's information. Do not condition on a draft the observer never saw.

**Your own bluff is an action.** If you chose *friendship* knowing nothing private about the film, that action adds no evidence to your own posterior once you condition on what you knew. It still enters the next player's history. Their reaction to it can be informative. This distinction is especially important for the first speaker.

**Informed players solve a different problem.** They already know the secret s. To evaluate seat j's word w, compare how likely it was under a bluffing policy and under the informed policy for s, both given what j could have heard. With one uniformly dealt Chameleon, independent private randomness and fixed policies that depend only on role, public history and the informed secret, the clue-only posterior over eligible suspects is proportional to

    prior(j is Chameleon) × P(w_j | Chameleon, H_before_j)
                           / P(w_j | informed, s, H_before_j).

For each candidate j the other seats' informed factors are common after dividing by the all-informed likelihood. This requires positive denominators. Use the full joint likelihood for zero support, hidden common randomness or dependencies that invalidate cancellation. Never score a first speaker as if they heard the last clue. A high posterior suspect need not be the best strategic vote when other votes and ties matter.

**An invented example.** After *ocean*, suppose an informed player repeats it 30% of the time for Finding Nemo and 10% for Toy Story. The Chameleon observing that player triples the odds of Nemo versus Toy Story. Suppose a bluffing player would repeat it 60% of the time. An informed observer holding Nemo gets a factor of 0.60/0.30 = 2 in favor of that speaker being the Chameleon relative to an informed speaker. These are two observers with different private information. A forced repeat under both hypotheses has factor 1.

Bayes tells us how to update under a specified strategy. Optimal play also requires a model of how a proposed clue will change later words, votes and the final guess. Given those policies, evaluate a move by averaging the eventual payoff over hidden states and continuations. Picking the most likely word is optimal for the single final guess under correct beliefs. Saying its most obvious associate during the round may be costly.

## A small pilot that can settle the design

Use the first six [paired rolls](../../src/chameleon_active_design/last_word_design.py), one per transcribed grid. Deal both colors, then put the Chameleon in each of the four speaking positions. That gives 12 deals and 48 linked starting positions. Use the normal draft-and-revise round first. Freeze the opening state, random streams and public order. Save each four-clue history once, then fork the endings. The two Countries cards share a topic. This is a calibration exercise on familiar cards, not a powered replication.

- **Validate the interface.** On fixtures, change only the hidden secret and check that the Chameleon's initial input is byte-identical at fixed public information. Test turn isolation, legal repeats, ties and scoring. Check guessing before any clues with and without color and dice. A memorized code card could make a round trivial. Keep the [older failed audience checks](../../results/last_word/README.md) visible. Require the [paired seat and lookup checks](one-point-protocol.md#8-qualification-and-stopping-rules) before claiming competent play. Assess open conversation separately from sealed-reason compliance.
- **Watch both sides learn.** In disposable copies before play, after each clue, after discussion and after public votes, ask the Chameleon for its best printed name and informed players for their suspect. Record the whole sixteen-name score distribution and three eligible seat scores where feasible. Never feed these readings back. Report target log loss, actual guesses, suspicion and points. A normalized answer score measures behavior, not a verified internal posterior. Report the actual final guess only on catches and keep simulated guesses on all tables separate.
- **Isolate the seat advantage.** Lock the three informed words before play without showing their eventual positions. Keep their relative order and insert the Chameleon first, second, third or last. Let it choose its one word on its turn. Announce the protocol. Before discussion it has now heard the same three independently prepared words in every position. Under the stated randomization and no private clue leakage, a Bayesian Chameleon should end with the same information about the word. It had very different information **when bluffing**. Compare how often it is accused, and separately whether its final private belief changes. Track the dealer tie advantage. Return to live drafting to see whether later speakers respond to an early bluff. Never substitute this replay for the normal game.
- **Read transcripts before scaling.** Inspect the first complete example in each position, all invalid rounds and all cases where the discussion changes the winner. Check whether anyone answers another player, whether the word was leaked outright, and how often the model merely reproduces its draft. Keep the silent and sealed results even if they beat the open table. Freeze any additional quality thresholds on development fixtures before confirmation. If no credible discussion emerges, use the sealed game and label it.

## What the attached paper changes

[Gao et al., *Copies or Sources?*, §2 and Appendix T1](https://arxiv.org/abs/2610.06192v1) separate an independent reading from a forwarded copy. Their controlled logs state the provenance and reliability of each observation. In a game the speaker can **choose** to echo. Word equality alone cannot tell us how much that choice should count. The earlier [equal-weight combiner](../../src/chameleon_active_design/policies.py) provides a useful comparison but has no model of who heard what.

Before calling any behavior a Bayesian error, use a separate, transparent diagnostic. Keep the same grid and visible words. Tell the observer whether the second player was forced to echo, chose before hearing the first word, or chose after hearing it. Use a hidden fresh uniform deal, no public code lookup, and known randomized policies with positive support for the observed word. Publish the likelihood table for all sixteen secrets and each role, including the chance of a non-repeat. Give the observer the same policy information. Include positive, neutral and negative likelihood ratios and one conflicting clue that can change the best answer. Vary provenance independently of player labels. In a deterministic echo condition the observed echo has probability one in every state. Check whether the model discounts it while retaining genuine evidence. A freely chosen echo has no prespecified weight in uncalibrated play.

### A numerical check with an answer key

Here is a deliberately artificial observer test. Use the real Movies grid and assign each film probability 1/16. The Chameleon is the dealer and is assigned *ocean* independently of the film. Player 2 also says *ocean*, Player 3 says *adventure*, Player 4 says *family*. Give the listener the full policies below in grid order with equal formatting, without revealing the actual film. These probabilities are design choices, not model measurements.

| Player 2 policy | P(ocean given Finding Nemo) | P(ocean given Toy Story) | P(ocean given each other film) | Most likely film after all four words |
| --- | ---: | ---: | ---: | --- |
| Must repeat | 1 | 1 | 1 | Toy Story |
| Decided privately beforehand | .80 | .20 | .50 | Finding Nemo |
| Heard the opener and often echoes | .90 | .60 | .70 | Toy Story |
| Heard the opener and avoids obvious matches | .20 | .80 | .50 | Toy Story |

Otherwise Player 2 says *friendship*. Independently given the film, Player 3 says *adventure* with probability .40 for Nemo, .80 for Toy Story and .05 for every other film, and *dream* otherwise. Player 4 always says *family*. The last column is referee-only. The listener sees neutral descriptions of timing and the probability tables, never the strategy nicknames.

Multiply the second and third players' likelihoods for each of the sixteen films, then normalize. The identical four words give final Nemo-to-Toy-Story odds of **1:2, 2:1, 3:4 and 1:8**. Even though the live player says *ocean* more often under Nemo than the precommitted player does, it is weaker evidence because they also say it much more often under Toy Story. This is a one-item arithmetic check, not a natural-play result. Also duplicate the precommitted probability row under a live timing label, with all probabilities unchanged. The posterior must then stay identical. Counterbalance film identities and seat labels before drawing conclusions. Check simple numerical comprehension separately.

Only after this works should we test whether the archived eight-head edit changes how the observer uses genuine versus redundant evidence. Replay identical histories into clean and edited observers. A model that becomes more confident after **both** a compulsory copy and an informative repeat has not demonstrated better inference. Retain all sixteen names, wrong answers, actual votes and the layer-matched controls. [Karabag et al., §§4–5](https://arxiv.org/html/2501.19398v2) already consider history-dependent strategies and order. The controlled question here is whether a player adjusts to **what the speaker could know when they chose their word**.

For the quantitative test, see [Can a model come to believe its own bluff?](returning-bluff.md). It traces the first word through the other players, separates speaker and reader edits, and derives a control for a [statistically perfect imitator](returning-bluff.md#what-a-perfect-imitator-can-hide).

The [score-dependent question study](one-point-away.md) is a later, explicitly structured variant. No player ever asks a question during the clue circle.
