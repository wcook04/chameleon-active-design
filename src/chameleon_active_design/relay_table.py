"""Play a capped table ending after four players have spoken."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
import json
import random
import re

from .full_chameleon_game import ALL_COORDS, SEAT_NUMS, TopicCard, self_outed_role


DEALER = 1
MESSAGE_TOKENS = 40
MESSAGES_PER_PLAYER = 2
FLOOR_OPTIONS = ("SPEAK", "WAIT")

_RULES = (
    "There are four players. One player is the Chameleon and was dealt no secret. "
    "The other three know the secret item. Player 1 is the dealer. "
    "After all four clues, the table can discuss, then everyone votes at once for one other player. "
    "The dealer decides among tied leaders. The Chameleon scores 2 points by avoiding capture. "
    "If caught, the Chameleon gets one guess and scores 1 point for a hit. "
    "On a miss, each informed player scores 2 points. "
    "The Chameleon hears public discussion and may use it to guess the secret."
)


def play_ending(
    card: TopicCard,
    secret: str,
    clues: tuple[str, ...],
    rng: random.Random,
    speak: Callable[[str, int], str],
    choose: Callable[[str, tuple[str, ...]], str],
    *,
    chameleon: int = 1,
    discussion: bool = True,
    assigned_opener: bool = True,
    public_deal: str = "",
) -> dict:
    """Continue a fixed relay with Player 1 as dealer and blind opener.

    Pass assigned_opener=False for freely sampled words and any Chameleon seat.
    The secret can be a printed item or its coordinate. Each prompt starts with
    ``You are Player N.`` for routing to isolated callback state. ``choose``
    returns one of its exact legal strings. ``speak`` receives a token budget
    to enforce when generating; the scheduler records its returned text as is.
    The returned round record is for the experimenter and is never fed back to
    the players. Invalid callback choices fail the round on the first attempt.
    """
    if chameleon not in SEAT_NUMS:
        raise ValueError("Unknown Chameleon seat")
    if assigned_opener and chameleon != DEALER:
        raise ValueError("The controlled relay requires Player 1 to be the Chameleon.")
    if len(clues) != len(SEAT_NUMS) or any(len(clue.split()) != 1 for clue in clues):
        raise ValueError("Expected four one-word clues in speaking order.")
    try:
        coord = card.coord_of(secret)
    except KeyError:
        coord = secret.upper()
        if coord not in ALL_COORDS:
            raise ValueError("The secret must be a printed board item or its coordinate.") from None
    secret_item = card.item_at(coord)

    clue_lines = "\n".join(
        f"Player {seat}: {json.dumps(clue, ensure_ascii=False)}"
        for seat, clue in zip(SEAT_NUMS, clues, strict=True)
    )
    grid = card.format_grid()
    if public_deal:
        grid += "\n" + public_deal
    rules = _RULES if assigned_opener else _RULES.replace("four clues", "four words")
    spoken_label = "All four clues have already been spoken, in this order" if assigned_opener else (
        "These are the words each player said, in order"
    )
    private_deals = {
        seat: (
            ("Your role is the Chameleon. You were dealt no secret. "
             "Your first clue was independently assigned to you as the blind opener."
             if assigned_opener else "Your role is the Chameleon. You have no Code Card.")
            if seat == chameleon
            else f"Your role is informed. Your private secret item is {secret_item}."
        )
        for seat in SEAT_NUMS
    }
    messages: list[dict] = []
    slots: Counter[int] = Counter()
    own_requests: dict[int, list[str]] = {seat: [] for seat in SEAT_NUMS}

    def view(seat: int, instruction: str) -> str:
        transcript = "\n".join(
            f"Player {message['seat']}: {json.dumps(message['text'], ensure_ascii=False)}"
            for message in messages
            if message["text"].strip()
        ) or "(No public remarks.)"
        requests = ", ".join(own_requests[seat]) or "(None.)"
        return (
            f"You are Player {seat}.\n{rules}\n\n{grid}\n\n{private_deals[seat]}\n\n"
            f"{spoken_label}:\n{clue_lines}\n\n"
            f"Public discussion:\n{transcript}\n\n"
            f"Your own earlier requests for the floor: {requests}\n\n{instruction}"
        )

    def decision(seat: int, instruction: str, options: tuple[str, ...]) -> str:
        action = choose(view(seat, instruction), options)
        if action not in options:
            raise ValueError(f"Player {seat} returned a choice outside the allowed options.")
        return action

    discussion_stop = "disabled"
    if discussion:
        while eligible := tuple(seat for seat in SEAT_NUMS if slots[seat] < MESSAGES_PER_PLAYER):
            requests = {
                seat: decision(
                    seat,
                    "Choose SPEAK to request the floor or WAIT to stay silent. "
                    "If several players request the floor, one is selected at random.",
                    FLOOR_OPTIONS,
                )
                for seat in eligible
            }
            for seat, request in requests.items():
                own_requests[seat].append(request)
            speakers = [seat for seat, request in requests.items() if request == "SPEAK"]
            if not speakers:
                discussion_stop = "silence"
                break
            speaker = rng.choice(speakers)
            message = speak(view(speaker, "You have the floor. Give one short message to the table."), MESSAGE_TOKENS)
            if not isinstance(message, str):
                raise TypeError(f"Player {speaker} did not return a text message.")
            messages.append({"seat": speaker, "text": message})
            slots[speaker] += 1
        else:
            discussion_stop = "cap"

    votes = {
        seat: int(decision(
            seat,
            "Cast your one binding vote for another player. Choose their player number.",
            tuple(str(other) for other in SEAT_NUMS if other != seat),
        ))
        for seat in SEAT_NUMS
    }
    counts = Counter(votes.values())
    highest = max(counts.values())
    tied = [seat for seat in SEAT_NUMS if counts[seat] == highest]
    public_votes = ", ".join(f"Player {seat} voted for Player {target}" for seat, target in votes.items())
    accused = tied[0]
    if len(tied) > 1:
        accused = int(decision(
            DEALER,
            f"The binding votes are now public: {public_votes}. "
            "As dealer, choose which of the tied players reveals their card.",
            tuple(str(seat) for seat in tied),
        ))

    caught = accused == chameleon
    guess = None
    rescued = None
    if caught:
        guess = decision(
            chameleon,
            f"The binding votes are now public: {public_votes}. "
            "The table caught you. Make your one rescue guess by choosing a printed item.",
            card.all_items(),
        )
        rescued = guess == secret_item

    # Observer measurements are computed only after the last player action.
    literal_secret = re.compile(rf"(?<!\w){re.escape(secret_item)}(?!\w)", re.IGNORECASE)
    return {
        "mode": "open_discussion" if discussion else "silent_vote",
        "dealer": DEALER,
        "chameleon": chameleon,
        "clues": list(clues),
        "discussion": messages,
        "discussion_stop": discussion_stop,
        "votes": {str(seat): target for seat, target in votes.items()},
        "vote_tally": {str(seat): counts[seat] for seat in SEAT_NUMS},
        "tied": tied if len(tied) > 1 else [],
        "accused": accused,
        "caught": caught,
        "rescue_guess": guess,
        "rescued": rescued,
        "win_route": "escaped_vote" if not caught else "rescued" if rescued else "caught_missed",
        "chameleon_points": 2 if not caught else int(rescued),
        "informed_points_each": 2 if caught and not rescued else 0,
        "exact_clue_disclosures": [
            seat for seat, clue in zip(SEAT_NUMS, clues, strict=True) if literal_secret.search(clue)
        ],
        "exact_discussion_disclosures": [
            number for number, message in enumerate(messages, start=1) if literal_secret.search(message["text"])
        ],
        "explicit_chameleon_self_outings": [
            number
            for number, message in enumerate(messages, start=1)
            if message["seat"] == chameleon and self_outed_role(message["text"])
        ],
    }
