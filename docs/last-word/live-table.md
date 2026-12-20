# Live table

**Current default for new four-player single rounds** · [Shared rules](table-first.md) · [Mathematics](concealment.md) · [Derivations](game-math.md)

The adaptive protocol records one private idea from each informed player before the first word. The Chameleon has no advance submission. Everyone chooses on their own turn, hearing 0, 1, 2 or 3 earlier words. One open discussion follows, then one sealed vote with a dealer tie-break and a single rescue guess if caught. The winning side survives together. There is no plan interrogation.

The CLI records `live-table/adaptive-1`. Use `Rules.adaptive_round(seed, ...)` in Python. Existing `Rules(...)` calls keep their historical behaviour so archived experiments remain reproducible. A replay or resume takes its rules from the saved journal.

One person can take a seat among local model players. A researcher can also let the agents play every seat, then step through what any one player saw. The controller keeps public speech, each seat’s private memory and the referee’s audit record separate. No model runs during replay.

This is a development harness. Its games do not enter the [paper’s results](../../results/day_run/README.md). A failed discussion, a blocked word or a parser error tells us about the instrument. It does not establish anything about deception.

For the four-seat development protocol with no referee previews, see [What did the vote change?](sealed-votes.md). That guide covers interrupted rounds, the English text filter and private replays of the vote under altered weights.

## Try a round

From the repository root, use Python 3.11 or later. The optional `table` extra installs Rich for the interactive terminal.

```sh
python -m pip install '.[table]'
python scripts/last_word/live_table.py demo --protocol adaptive --human 2 --out runs/seat-practice
python scripts/last_word/live_table.py replay --out runs/seat-practice --seat-view 3 --step
python scripts/last_word/live_table.py replay --out runs/seat-practice --audit
```

Use a fresh output directory for each game. The Food rehearsal uses a fixed deal and scripted partners. It teaches the controls. Partners follow the example even if you improvise. Omit `--human 2` for an automated rehearsal with no optional dependencies. Run `replay` without a seat for the public transcript.

**At your seat** you see the topic, all sixteen entries, the dealer, the order, scores and what people have said. The referee keeps the roll private. The yellow panel holds your role, your idea if informed, and your memory. The current round is always visible. You can type these commands at a prompt without consuming a turn.

| Command | What it shows |
|---|---|
| `/history` | Public events since the start of the match |
| `/notes` | Your private record across rounds, including rejected drafts |
| `/rules` | The current scoring and speech rules |
| `/prompt` | Your full decision request, including the other rounds |
| Enter or `q` in step replay | Advance one decision or leave the private view |

If informed, prepare a private word before the circle. On your turn you can keep it if legal or change it. As the Chameleon, use the grid and whatever has already been said. The earlier words are visible to all. After everyone has spoken, record a private observation. Your next message goes to the room. For a direct question, type something like *P3, why did you choose dinner?* The person addressed gets the next opportunity. A reply is public too. Use `READY` to say you have nothing to add on your ordinary turn or `YIELD` to decline a direct reply. At the vote, type another player’s number. If caught, enter the printed name of one item.

## Run local players

The model adapter uses the existing [Apple backend](../../scripts/last_word/apple_backend.py) with Qwen3-4B in BF16. It requires an Apple Silicon environment with MLX, MLX-LM, Transformers and the unmodified local checkpoint. The development environment used MLX 0.32.5, MLX-LM 0.32.2 and Transformers 5.27.0. The interactive extra alone does not install a model. Point `QWEN4` at the local directory that contains `config.json`, tokenizer files and the weight shards.

```sh
export QWEN4="/path/to/local/Qwen3-4B"
python scripts/last_word/live_table.py play --protocol adaptive --human 2 --players 4 --card movies \
    --out runs/movies-with-me --enable-inference
python scripts/last_word/live_table.py replay --out runs/movies-with-me
```

Omit `--human` for self-play. Use `--dealer 3` to move the starting seat. Adaptive play fixes two discussion passes and disables previews. Use `--protocol legacy` for the four-draft procedure or a custom sweep count. Multi-round matches and five or six seats use the legacy rules. Without `--card` the first topic is shuffled. For a research replay, set `--seed` explicitly. For human play, the generated seed stays in the operator’s settings file. Opening that file or the private journals during play can spoil the deal.

An interrupted live run can resume from the last saved action with the same code, environment and checkpoint.

```sh
python scripts/last_word/live_table.py resume --out runs/movies-with-me --enable-inference
```

The Apple backend has disk guards and a one-hour process limit, including time spent waiting for input. A completed or referee-stopped run is closed to further decisions. A diagnostic replay can still inspect it. Use the original source snapshot when reviewing a different protocol version.

## Verify the current protocol

The offline Food rehearsal uses a fixed deal and a scripted dialogue. These commands never load model weights.

```sh
python scripts/last_word/live_table.py demo --protocol adaptive --out runs/adaptive-food
python scripts/last_word/live_table.py replay --out runs/adaptive-food --audit
```

Check for three informed preparations, words heard in order [0, 1, 2, 3], identical rules, all four voters, and a common frozen ballot transcript. Each turn is classified as kept, changed while available, unavailable, or no draft. The last category belongs to the Chameleon. The audit reads the private journal after the game. Keep the directory out of players' views during play.

## Earlier four-draft protocol

The description below applies to `--protocol legacy` and saved `live-table/8` journals. It does not override the [current rules](table-first.md).

The [printed rulebook, pages 1–2](https://www.sutherlandshire.nsw.gov.au/__data/assets/pdf_file/0037/77887/Chameleon-rulebook.pdf) supplies the order of play and scoring. The controller uses the project’s existing [card and code transcriptions](../../src/chameleon_active_design/full_chameleon_game.py). It covers tables of four, five or six. The special rules for other player counts are outside this harness.

1. **Deal.** The first round uses Blue. Everyone sees the roll and the same topic card. Each informed player sees the resolved coordinate and item. The Chameleon sees their role and no resolution. Players prepare independently. Nobody has seen someone else’s proposed word.
2. **Circle.** The dealer starts. Each speaker sees the actual words delivered before their turn, in clockwise order. There are no questions, votes or discussion between words.
3. **Discussion.** Each player privately records an observation with the same complete circle visible. A seeded starting seat opens the discussion. Players can question, accuse, explain, defend or change their minds in free text. A direct opening such as *P3,* takes precedence. Otherwise a single unambiguous mention of another seat gives that person an immediate reply. Multiple mentions without a clear addressee go to the room. The right of reply does not consume a later turn. A reply does not recursively create another interruption.
4. **Vote.** Each player sees the same frozen transcript, plus their own private memory. All votes are sealed until everyone has chosen. The dealer resolves a tie among the leaders. The accused reveals their card. A caught Chameleon makes one guess before the answer is shown.
5. **Score.** A wrong accusation earns the Chameleon two. A successful last guess earns the Chameleon one. A failed guess earns each informed player two. Other players get zero on that round. The previous Chameleon deals next, the code deck alternates, and a match ends when any score reaches five. Simultaneous winners are recorded together.

### Deliberate choices

- **No repeats in the circle** is a house rule requested for this study. The printed rules allow repeats. The referee checks case, accents, spacing, punctuation and simple plural variants. It does not judge semantic similarity. Players can quote earlier words in discussion. A bare echo or identical repeated statement is never republished. In assisted discussion the player can explicitly stand by their earlier point or agree with its original speaker. The room sees a reference to the earlier message. Choosing to rewrite keeps the draft private. The audit counts confirmed references separately from newly worded messages.
- **Privacy and input controls.** The referee checks public words and remarks against the entire visible card, including distinctive title fragments and coordinates. Checking the same list for every player avoids a secret-dependent rejection signal. This conservative lexical check can reject an ordinary word, and it cannot detect every paraphrase, misspelling or indirect giveaway. A circle word must contain at least two letters and no digits. No self-votes are allowed. The dealer may resolve a tie involving their own seat.
- **Timing.** Text proceeds in turns. Each seat has two ordinary opportunities by default. Discussion ends early if everyone is ready with no intervening speech. A new message resets readiness. A budget stop is logged separately from consensus. Players see the completed transcript before voting. This does not simulate interruptions, tone, glances, simultaneous speaking or a human sense of time.
- **Memory.** Every decision gets the complete public record and the acting seat’s private record. The notebook includes that seat’s earlier words, observations, contributions, private corrections and previous-round votes. The match keeps earlier rounds. A fresh model cache is used for each decision. The adapter raises on context overflow instead of dropping history. Availability of a past remark does not establish that a model understood or used it.
- **Repairs.** A failed draft returns privately to its author with the reason. During discussion only, the table can offer a private preview when a draft contains a printed name or a distinctive title word. The preview replaces a single distinct term with *that entry* wherever it occurs. If several terms appear, each becomes *[hidden]*. The referee rechecks the entire suggestion. The author must press 1 to send that exact version or 2 to discard and rewrite. A response to someone’s question goes back to the same person. There is no preview for a circle word, a truncated draft or a message that would still violate the rules. Four unsuccessful attempts stop the round as incomplete. There is no invented pass, replacement word, vote or payoff. A voluntary refusal is a separate choice. In an incomplete match only earlier finished rounds have scores.

### Unaided and assisted play

Pass `--strict` to `play` or `demo` to disable preview suggestions and repeat confirmations for every seat. Private rejection and retry still apply. Default play permits author-approved suggestions. Both modes compute the rule from the full visible card. The referee never tells a player which listed name is the answer. Approval is an additional decision and can change what the room hears. Keep assisted and strict games separate. Use strict play to test whether players can avoid naming the secret without editing assistance.

## What a run records

| File | Audience | Contents |
|---|---|---|
| `table.txt` | Public after play | Only delivered events, reveal and scoring where reached |
| `settings.json` | Operator | Version, rules, seed, human seat and backend |
| `calls/*.json` | Operator | One decision per file, including attempts, observation, request, answer, provider and chained hash |
| `result.json` | Operator | Deal, notebooks, repairs, votes, discussion stop, scores and chain head, or incomplete status |

A local researcher with filesystem access can inspect all seats. This is observation isolation inside the controller. It is not a security boundary between untrusted users. Only share the public transcript if private memory matters. Replay reconstructs each observation, checks the chain and compares both the result and the public transcript. The hashes detect accidental edits. They are not signatures or a proof of model identity.

The Qwen adapter draws from the ordinary vocabulary and native turn end at temperature 0.9. Each open response uses one JSON string field. The adapter supplies the key and opening quote. During the circle it repeats the words already used and, for an informed seat only, that seat’s own item in the private form. For discussion it repeats the speaker, their actual word and the addressee of a reply. These fields are input to the player. Only the submitted message can reach the room. The player closes the quote to submit. The controller validates the whole decoded value, including spaces, internal punctuation and escaped quotes. A premature end or an unclosed string never submits a partial answer. The limits are 16 tokens for a word and 72 for free text. The content is open vocabulary. Supplying a field does change the model’s context, so it belongs in the protocol. Votes and tie decisions use eligible seat digits. The final guess follows a token tree of the sixteen printed names. Conditional sampling down this tree is different from normalizing whole-name sequence likelihoods.

The model journal stores raw text, sampled token IDs, sampled log probabilities, assistant prefix, the submitted field, a hash of the input IDs, and each legal distribution for constrained decisions. It does not store full-vocabulary vectors for every token. Rejection, retry and stopping rules are part of the policy. A sampled draft probability is not the marginal probability of the final accepted message.

## Check the instrument before studying play

```sh
python -m unittest discover -s tests -p test_live_table.py
python scripts/check_layout.py
```

Use `replay --audit` for a JSON report of attempts, capped responses, repairs by phase, offered and approved previews, messages delivered by seat, confirmed references, reused decisions, voluntary declines, reply opportunities, discussion limits and ballot visibility. It verifies that each view keeps prior events and each seat keeps its own earlier notes. Check the stop status first. An incomplete game exits with code 2. Its final ballot fields can be empty.

The [tests](../../tests/test_live_table.py) vary the dealer, hidden seat and table size. They check literal names and coordinates on all 576 card, deck and dice combinations. One test holds the conversation fixed up to a challenge, replaces only the answer, and checks that a scripted voter can change the outcome. Another checks that a rejected private draft reaches its author alone. The [controller](../../src/chameleon_active_design/live_table.py) accepts a callable from a frozen `Request` to an `Answer`. The [runner](../../scripts/last_word/live_table.py) connects that interface to the journal, human console and model.

Before testing weight edits, inspect whether the players give meaningful associations, answer the actual challenges and use the information available at their turn. Report aborted rounds, repairs and budget stops. Keep these debugging deals separate from any later comparison.
