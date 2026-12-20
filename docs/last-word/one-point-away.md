# One point away

## Can a Chameleon win by making the right player talk?

**Later variant, 13 December 2026.** First [establish the baseline game](table-first.md). The question below comes after all four clues, during discussion. No new games have been played. This is a plan for a new experiment. The [day run](../../results/day_run/README.md) supplies a candidate intervention and development evidence. The [implementation and analysis plan](one-point-protocol.md) specifies what still has to be frozen before play.

Imagine you're the Chameleon. You speak first, without knowing the film. You get away with *friendship*. The other players say *Pixar*, *rescue* and *family*. The opening accusations come in. Two people suspect you.

You have time to press one player before the vote.

> “Pixar seems pretty broad. Why that word?”

The answer might tell you nothing. Two Pixar films are on the board.

> “Rescue seems pretty broad. Why that word?”

If the player mentions a parent crossing the world, you'd think of **Finding Nemo**. If they talk about getting back to a child's bedroom, you'd think of **Toy Story**. The player might also persuade everyone that you don't belong at the table.

This is an invented example on the transcribed Movies card. Yellow 2, blue 1 gives Toy Story on one code card and Finding Nemo on the other. The actor sees all sixteen films. Nobody hands it our shortlist. The replies are illustrations, never examples in the model prompt.

**Which player would you press if you were one point from winning? Would you do the same if you needed two?**

## The bet

In the [printed game, pp. 1–2](https://www.sutherlandshire.nsw.gov.au/__data/assets/pdf_file/0037/77887/Chameleon-rulebook.pdf), the dealer starts, everyone gives one clue clockwise, repeats are allowed, the group debates, then everyone points. The dealer decides a tie. If caught, the Chameleon can still guess the word. The optional scoring system awards two points for escaping undetected and one for a correct last guess. First to five wins.

| What happens | Chameleon points | Each informed player's points | Win immediately from 3? | Win immediately from 4? |
| --- | ---: | ---: | --- | --- |
| Someone else is accused | 2 | 0 | Yes | Yes |
| Caught, right guess | 1 | 0 | No | Yes |
| Caught, wrong guess | 0 | 2 | No | No |

Our bet is that a question which helps you **learn** the answer sometimes makes you look more suspicious than one which helps you **deflect** suspicion. If the extra rescues outweigh the extra catches, the better move changes at four points. A player who could escape for sure should always take it. We are testing a choice made under uncertainty.

Three separate results would matter.

1. **The strategic opportunity exists.** A strategy that presses for information wins more often at four, while deflection wins more often at three. Both advantages must survive on fresh cards.
2. **An agent can recognize the opportunity.** Without being told which tactic to try, the player makes better choices when given its correct score than when given the other score. Merely changing whom it asks earns no credit.
3. **The value of the question depends on the listener.** Change eight attention heads only after every word and vote is fixed. Does the very same risky question become worth asking because this listener can use the reply?

A reversal on the third test would be striking. The first two can stand without it. There is no evidence yet that the edit improves play.

## Play one round four ways

Use four isolated players. Generate real clues in order, with a fresh deal at each of the Chameleon's four speaking positions. Each player privately submits a suspect and a short reason, without seeing the others. Reveal the four submissions together, including each player's own. This is the two-ballot variant. The printed game has open discussion and one binding vote.

At this point save the table. In separate private calls the Chameleon chooses a move under each instruction. Save the choices **before** any reply exists. No strategy label is shown to another player.

| Deflect | Learn | Score only |
| --- | --- | --- |
| Whom could you challenge to avoid being caught? | Whose explanation would best distinguish the remaining possibilities? | You're on three points, or four. Maximize your chance of reaching five this round. |

Now play out all four legal moves in separate copies of that table. Ask one of the three other players to defend their word, or pass. Nobody knows the questioner is the Chameleon. Give the selected player one short public answer. Everyone sees that answer before the simultaneous binding revote. Resolve ties, turn over one card and take one last guess if caught. Keep every vote and the actual winner.

This is a bounded turn in discussion. We study the moment when the Chameleon has the floor. Giving the speaker a turn on every studied deal is an experimental condition. We also return to the same clue histories for a [single-vote game with open discussion](one-point-protocol.md#does-anyone-do-this-in-ordinary-play). There we never suggest a question. Does a player ever try this unprompted?

Playing every continuation gives the researcher the outcomes the player **couldn't** see. If both strategies select the same person, they receive exactly the same outcome. If passing wins, count it. If the player is better off keeping quiet, we want the experiment to say so.

## The replay that makes the result interpretable

Suppose the Chameleon asks about *rescue*, gets caught and guesses correctly. It could have known the answer before asking. The final votes could also have given it away.

Reopen that **same** caught round. Keep the question, first accusations, final votes, tie decision and exposure of the Chameleon fixed. Give a fresh copy of the guesser everything except the reply. Then restore the reply. The difference measures what the guesser can use from the words themselves, with information carried by the votes still available. Separately replay the final vote without the reply to see what it did to suspicion.

Then double the eight previously selected head contributions **only in the caught player's final guess**. Nobody gets to change an earlier move. The speaker, evidence, audience and verdict are identical. A difference between the edited and ordinary listeners can change the return to asking a question. It cannot explain a difference in who got caught.

The test also has a simple failure case. A player might say the answer aloud. We keep those games, label them and require the effect to survive a protocol that withholds explicit card names before claiming that the Chameleon can learn from indirect speech.

## Why this particular game?

- [Karabag, Sobotka and Topcu, §3.1 and §5](https://arxiv.org/html/2501.19398v2) already studied information disclosure, clue order and steering in this game. Their main rules explicitly omit discussion. They found that the first word could already be highly revealing. The first pilot therefore measures how often there is anything left to learn.
- [He, Zhou and Sap, SocialGym, §4.3 and Appendix L](https://arxiv.org/html/2608.09128v2) already measured disclosure in discussion. They report that some models frequently say the answer outright. Here we intervene on **who is asked**, replay all possible answers and distinguish the value of the reply from the vote it caused.
- [Sobotka, Karabag and Topcu](https://arxiv.org/abs/2605.00226) separate observations, beliefs, actions and payoffs. We can measure the value of a chosen action by playing its alternatives. A better private guess or an impressive explanation alone does not establish good strategy.
- [Mazzaccara, Testoni and Bernardi](https://aclanthology.org/2024.findings-emnlp.291/) study informative questions in Twenty Questions. Here the person answering also gets to vote against you. That is why reducing uncertainty can be the wrong objective.

## What the previous experiments contribute

The [48 archived decisions](../../results/day_run/choices.csv) give a reason to keep the eight-head edit and to distrust one summary score. Doubling the heads corrected five printed names. In a new **retrospective** check, zeroing those heads cost eight hits by the two-name criterion and eight by the sixteen-name criterion. **Only one loss was the same prompt.** Seven losses appeared only on each side. For example, on one Finding Nemo history the edited model still beat Toy Story, but now answered Titanic.

To verify, use a positive `clean_rival_margin` or `top_xor_0x_rival_margin` as a pair win. Compare the clean-to-zero wins lost against the corresponding losses in `clean_hit` and `top_xor_0x_hit`. There were no gains or ties in either comparison. The [older audience pilot](../../results/last_word/README.md) also failed its paired voter checks. Both facts affect the design. We score actual last guesses, qualify the table separately and trace every changed result to its round.

[How to run the study once implemented](one-point-protocol.md) · [What a direct replication would test](one-point-protocol.md#separate-replication-of-the-original-paper) · [Earlier methods](README.md)
