# When does hearing your own bluff back tell you something?

**Finite reference only.** Use [open-word play](open-table.md) for the next run. The four permitted responses below allow exact enumeration. They are an experimental restriction. [The open-word model](game-math.md) explains which results survive without that restriction.

**Prospective development study · 13 December 2026.** No model observations have been collected for this protocol. [Literature and alternatives](research-annex.md) · [Source register](review-sources.md) · [Run and resume](#run-and-resume) · [Analysis](../../src/chameleon_active_design/relay.py)

You draw the Chameleon card on Movies. You are first. The referee assigns you *ocean*. The next person says *ocean* too. Should you move probability towards *Jaws* and *Finding Nemo*?

Suppose we could secretly change the card the second person saw. In one room they saw the real film. In the other they saw a fresh, independent film from the same board. They think they have the real film in both rooms. They can repeat you or pick another clue. Over all sixteen deals, **every second word occurs equally often in the two rooms**. Yet that same word can tell you something about the true film in only one of them.

Now let Players 3 and 4 speak. They always know the real film. A stranger who had no way to tell the rooms apart after the second word might now be able to. This makes two distinct questions measurable. Does the Chameleon make better guesses when told how the word was produced? How much of that distinction becomes visible to a spectator when the rest of the table speaks?

## What the comparison changes

Use the six [transcribed boards](../../src/chameleon_active_design/full_chameleon_game.py), two fixed openings per board and all sixteen items per opening. The two Countries boards form one family. The 12 openings are fixed before seeing any replies. Each is independent of the secret. Retain accidental matches. The opener has no private evidence from its own assigned word.

| Board | Assigned first word, one per condition | Other two permitted words |
| --- | --- | --- |
| Movies | ocean, family | danger, magic |
| Food | cold, dinner | sweet, oven |
| Countries 01 | capital, island | football, snow |
| Fairy Tales | forest, palace | animal, journey |
| Musicals | dance, child | history, stage |
| Countries 02 | island, desert | football, mountain |

Player 1 is the blind opener and dealer. Players 2–4 each choose one of all four words, including the opener. Player 3 sees words 1–2. Player 4 sees words 1–3. No questions, debate or votes occur during this pass. The menu order rotates deterministically by board and seat. The experimenter enumerates histories, so there is no hidden draft, rejection sampling, shared cache, or shared random state among players. Each speaker receives its own item and public prefix. Only Player 2's private item can be independently redrawn. Players 3 and 4 receive no information about that draw or the weight intervention beyond the words.

This is a controlled variant of [the printed game](https://www.buffalolib.org/sites/default/files/gaming-unplugged/inst/The%20Chameleon%20Instructions.pdf). The design fixes the role order, privately deals a uniform item without public dice, assigns the opening, permits deliberate repetition, restricts subsequent words and sometimes changes a player's private information. The independent draw can coincide with the true item with probability 1/16. Forcing a different item would give negative evidence. Keep the two assignments separate even when the items coincide.

## One primary question

**Does disclosing how Player 2 got their item reduce Player 1's printed-name log loss immediately after the reply?** Use the unedited Qwen3-4B table. Fork a private copy of Player 1 for each possible second word. Give three otherwise identical prompts explaining the fair coin. A notice says SHARED, INDEPENDENT or HIDDEN. Each answer distribution covers all sixteen printed names. The private queries never enter the public history. The reader gets a description of the process, without the speaker's numerical likelihoods.

Write S for the true item and B for the second word. Conditional on the board and opener, let k(s,b) be the probability that Player 2 says b when shown s. Define m(b) as the average of k(s,b) over all sixteen items. The joint laws within the two source conditions are

    shared         P(S=s, B=b) = k(s,b) / 16
    independent    P(S=s, B=b) = m(b) / 16.

The ideal reader's posterior on seeing b is k(s,b) / [16 m(b)] when shared and 1/16 when independent. With a hidden fair coin, average the two posteriors. For a publicly forced state-independent echo the posterior also stays uniform, provided there is no filtering. A voluntary independent reply is a different intervention with the same zero secret information at this prefix.

For each actual source z and displayed notice j, compute L(z,j), the expectation of −log₂ qⱼ(s|b) under the corresponding joint law. The primary score G is the reduction in bits from a hidden notice to a truthful one.

    G = ½ [ L(shared,hidden) − L(shared,shared)
          + L(independent,hidden) − L(independent,independent) ].

Report both terms, all six cells, fractional top-choice accuracy, and the probability and weighted contribution of exact echoes. Average openings within each of five topics, then average topics equally. Show each topic and all five leave-one-topic-out estimates. Keep zeros, adverse signs and low-mass histories. Do not pool 16 items, 64 leaves, or multiple prompts as independent games. These familiar boards support a finite-panel result. A fresh-topic replication is necessary for a population claim.

**What could fool us?** A reader might simply become less confident whenever it sees INDEPENDENT. Compare G with a cheap rule that retains its HIDDEN answer on SHARED and resets to uniform on INDEPENDENT. A positive `gain_over_uniform_reset_bits` means the truthful reader beats that rule. Also compare its loss with the best possible source-blind forecast. A positive `oracle_blind_minus_reader_bits` beats every rule confined to just the public prefix under these two laws. A worse score leaves room for useful but imperfect sensitivity. Report the penalty of taking a false notice instead of a truthful one separately. A change after a false instruction alone says little about unaided source recognition.

The ideal reader's gain is the information about S supplied by the coin given B. The model's G can exceed this quantity if its hidden forecast was poor. Check the identity G = ideal gain + excess hidden loss − excess truthful loss. A large ideal gain with G near zero points to unused information. When both are near zero there is little evidence to use. If G is positive only in the independent arm, describe the discounting result directly.

## Can the effect survive outside the menu?

The `echo` phase removes the four suggestions from both prompts. For every possible private item, score the probability of the exact opening word as Player 2's response after the fixed assistant prefix. The event includes the two canonical paths for lowercase and initial capital, each followed immediately by the native turn end. Use their **summed raw probability**. Renormalizing those two spellings to one destroys the signal. Display the echo in lowercase for the reader.

Compute the same two posteriors conditional on this event. Record the rate, information about S, reader gain on echoes and rate × gain. An almost impossible echo can be highly informative and practically irrelevant. This endpoint covers two token paths, excluding punctuation, other tokenizations and paraphrases. It is a check on the menu result, without estimating an unrestricted conversation from one selected word.

## What the next two players reveal

In the `circle` phase enumerate all 64 ordered continuations B,C,D using the actual history-dependent kernels for Players 3 and 4. Multiply the preceding joint laws by k₃(c|s,b) k₄(d|s,b,c). These are complete, common conditional laws, with no omitted private state connecting the source and later decisions. A shared checkpoint alone would not guarantee this.

Let Z be the fair source assignment and H a public prefix starting with B, with board and opening understood. The [chain rule](https://ocw.mit.edu/courses/6-441-information-theory-spring-2016/184197ca5d5418da2415d37e929860b9_MIT6_441S16_chapter_2.pdf) gives

    I(Z ; H) + I(Z ; S | H) = I(Z ; B | S).

The left terms are respectively public source information and the remaining ideal value of disclosing Z to a secret guesser. At B the first term is exactly zero. Across longer prefixes any average increase in public evidence removes the same amount from the secret guesser's ideal benefit. The analysis independently checks both quantities. It also checks that the decrease in the ideal penalty for trusting the wrong notice equals the increase in the mean of the two directional KL divergences between the public laws. That second check requires positive support. The tokens and scores are stored for each scripted query. The optional discussion stores the emitted messages and decisions, without per-token traces.

**A sharp limit.** With four possible replies a spectator can identify the source at most 87.5% of the time, even if later clues disclose S perfectly. With equal priors, Bayes error is half the overlap between the two observable laws. Even observing S and B leaves overlap at least

    (1/16) Σₛ Σᵦ min{k(s,b), m(b)} ≥ Σᵦ m(b)² ≥ 1/4.

The first bound uses min(x,y) ≥ xy for probabilities. A common continuation from S,B cannot improve on seeing S,B. For attainability, partition the sixteen items into four equal groups. Player 2 names the group it saw. Player 3 names the true group while ignoring Player 2. Classify agreement as shared. Shared always agrees and independent agrees one quarter of the time. This gives 87.5% with zero response to Player 2. The converse fixture always copies Player 2 and adds no evidence. The [tests](../../tests/test_relay.py) approach these deterministic limits with positive probabilities.

**Measure response separately.** At fixed secret, intervene uniformly on B and measure how much the joint suffix depends on it. Also repeat source attribution when the later players hear a substitute drawn from the two-source mixture at the same secret. The spectator keeps the original B. Integrate over substitutes for the entire ordered suffix. The live-minus-redrawn difference can have either sign. This intervention removes dependence on the actual word while preserving common evidence about S.

The optional `observer` phase asks an unedited model spectator to classify the source from B or B,C,D without any notice or likelihood table. Compare loss with the constant fair coin at one bit, its own earlier loss and the ideal observer. Report both accuracies. A spectator can improve over its earlier answer and still lose to the coin. This is binary source discrimination under declared laws. It cannot identify arbitrary weights.

## What the weight edit tests

Double the input columns of the attention output projections for the eight previously selected [Qwen heads](../../results/data/head_circuit_parameters_qwen3_4b.json), at **Player 2 only**. Leave the reader, later speakers, prompts and payoffs unchanged. Restore the parameters after each edited block. A change in G now means that the speaker changed how useful the notice was to a fixed reader. It cannot be attributed to editing the reader.

The prespecified mechanistic comparison is the signed change in **public source information after D**, with the absolute change ranked against all 19 [layer-matched groups](../../results/last_word/screen.json). Every group scores all sixteen items and all four words, plus the open echo event. Reuse the identical downstream kernels and reader forecasts for each arm. No rank until all controls complete. Treat ties as rank intervals. The rank describes a fixed reference set. It has no automatic randomization-test interpretation.

As a rival explanation, fit one power of the unedited four-word probabilities to approximate the doubled speaker by minimizing forward KL on the other families, with equal family weight. Powers range from 0 to 4. Report the held-family residual KL and score changes relative to this temperature control. Similar changes would support simple sharpening or flattening. A difference still leaves vocabulary preferences, menu dependence and many internal routes possible. Cross-model activation transport and adaptive selection remain separate follow-ups.

## What counts as play

The optional `endings` phase samples one paired clean/doubled **shared-source** continuation per opening. The same item and random numbers are used across arms. It uses the unedited model after the clues. No independent decoy enters the vote. Each eligible player privately requests the floor or waits. A random draw assigns the floor, with at most two short messages per player, 40 tokens per message and eight messages total. Stop at unanimous silence or the cap. Keep literal disclosures. Each player votes once without seeing other votes. For any tie at the top the dealer chooses among tied players. No initial self-vote. Only a caught Chameleon guesses, with the discussion and votes visible. Choices use the highest-scoring allowed response and discussion uses greedy decoding.

Report catches, rescues per deal, total escapes and points separately. For a catch indicator C and a successful rescue R, escape is 1 − C + R and Chameleon points are 2(1 − C) + R. The pilot has only 12 paired openings. It tests whether a changed clue reaches a game outcome. It cannot estimate a seat advantage or certify human-like discussion. [Table procedure](../../src/chameleon_active_design/relay_table.py)

## Run and resume

Use the [project environment](../../REPRODUCE.md). The default plan and synthetic route need only Python and NumPy. They never initialize a tokenizer or model.

```sh
python scripts/last_word/relay.py plan
python scripts/last_word/relay.py simulate --scope smoke --through endings --out runs/relay-fixture
python scripts/last_word/relay.py audit --out runs/relay-fixture
python -m unittest discover -s tests -p 'test_relay*.py'
```

The full panel has the following incremental workload. Each request scores a set of exact token paths and can require several uncached forward calls. Wall time on the target hardware is unmeasured.

| Through | New score requests | First question answered |
| --- | ---: | --- |
| `prefix` | 528 | Does disclosing the source help the reader? |
| `echo` | 420 | Does a repeat carry evidence without a displayed menu? |
| `circle` | 3,840 | Does an ideal spectator learn the source from later words? |
| `observer` | 816 | Does a model spectator use the available evidence? |
| `controls` | 7,296 | Where does the selected intervention rank? |
| `endings` | 24 table endings with variable calls | Can the table finish a round? |

**For a later authorized model run only.** Set `QWEN4` to an existing local Qwen3-4B snapshot. The reference revision and optional model dependencies are in [REPRODUCE](../../REPRODUCE.md). The collector checks the architecture and hashes actual shard bytes. It requires the explicit inference flag and never downloads weights. A short instrument check uses a separate directory. Inspect the first record, candidate mass, restored columns and sentinel before spending the night. Keep its Movies/ocean prompt unchanged in the full panel. Do not tune on it.

```sh
python scripts/last_word/relay.py collect --enable-inference --snapshot "$QWEN4" \
  --scope smoke --through prefix --device mps --hours 1 --out runs/relay-smoke
python scripts/last_word/relay.py collect --enable-inference --snapshot "$QWEN4" \
  --scope panel --through controls --device mps --hours 8 --out runs/relay-panel
python scripts/last_word/relay.py audit --out runs/relay-panel
```

Eight hours limits the allocation. We have no live timing measurement yet. The panel front-loads the primary comparison. The `controls` rank and `observer` require additional time if the earlier phases consume the budget. For optional game play, extend the same panel with `--through endings`. The budget applies per invocation, including model loading. The runner reserves the smaller of 10 minutes or 10% and checks between requests. A slow request or system sleep can overrun the deadline. Reserve at least 1 GiB free on the output volume. No power or sleep settings are changed.

**On interruption** use the same directory, source, runtime, snapshot and scope. Invoke the same command with a fresh budget. A process lock prevents concurrent writers. The manifest binds the plan, code, protocol and snapshot. Changed inputs fail closed. For each scored query the collector checks the common token prefix, distinct complete paths and a total probability at most one within tolerance. Edited blocks require bitwise parameter restoration and a numerical sentinel within 0.001 before atomic publication. A failed block is repeated in full on resume. Corrupt blocks halt the run. Preserve the affected directory and investigate before starting a clean one. A time stop exits with status 2. The independent `audit` command recomputes the report from verified records without model access.

Read `summary.json` for completed phases, next missing block, score ranges, family means, controls and per-opening matrices. Only completed phases enter the report. The summary is refreshed at phase boundaries and normal or budget exit. For unexpected termination run the audit before relying on that summary. Synthetic fixtures have a distinct manifest and cannot be mixed with model records.
