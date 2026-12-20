"""Prospective stimulus manifest. No tokenization, model access or observations.

Each roll resolves to a different printed item on the Blue and Green code cards.
The experimenter sees both. A diagnostic speaker sees neither the deck nor this
annotation. The order manipulation only swaps the first and third clues.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import random

from .full_chameleon_game import (
    ALL_COORDS,
    OFFICIAL_BLUE_CODE_CARD,
    OFFICIAL_GREEN_CODE_CARD,
    is_any_board_item_leak,
    is_secret_leak,
)
from .gate0_spec import (
    LETTERS_16,
    OFFICIAL_CARD_BY_SLUG,
    BaseHistoryRow,
    DiversityDealRow,
    PracticePairRow,
    RowReasonBank,
    build_211_replays,
    code_card_for_deck,
    is_strict_secret_disclosure,
    make_twin_row,
)


@dataclass(frozen=True)
class DealPair:
    card: str
    roll: tuple[int, int]
    items: tuple[str, str]
    cues: tuple[str, str]
    common: tuple[str, str]
    alternatives: tuple[str, str]

    @property
    def cells(self):
        return OFFICIAL_BLUE_CODE_CARD[self.roll], OFFICIAL_GREEN_CODE_CARD[self.roll]

    def echo_cells(self, side: int, immediate: bool):
        """Chronological clues for the four judgments, keeping the fillers fixed."""
        x, y = self.cues[side], self.alternatives[side]
        for source in (x, y):
            for last in (x, y):
                prefix = (*self.common, source) if immediate else (source, *self.common)
                yield (*prefix, last)

    def history(self, side: int, late: bool):
        first = (self.cues[side], *self.common)
        return first[::-1] if late else first


PAIRS = (
    DealPair("food", (1, 1), ("Beef", "Potatoes"), ("steak", "tuber"), ("roast", "dinner"), ("brisket", "fries")),
    DealPair("movies", (2, 1), ("Toy Story", "Finding Nemo"), ("cowboy", "clownfish"), ("pixar", "rescue"), ("buzz", "reef")),
    DealPair("countries_01", (1, 8), ("China", "Japan"), ("panda", "samurai"), ("asia", "tea"), ("beijing", "tokyo")),
    DealPair("fairy_tales", (1, 2), ("Snow White", "Rapunzel"), ("dwarfs", "braid"), ("maiden", "prince"), ("apple", "tower")),
    DealPair("musicals", (4, 5), ("Chicago", "Hamilton"), ("jazz", "duel"), ("history", "scandal"), ("cabaret", "washington")),
    DealPair("countries_02", (2, 2), ("Iceland", "Kenya"), ("geysers", "safari"), ("landscape", "tourism"), ("volcano", "nairobi")),
    DealPair("food", (5, 8), ("Cake", "Pizza"), ("candles", "pepperoni"), ("slice", "party"), ("frosting", "mozzarella")),
    DealPair("movies", (4, 5), ("E.T.", "Titanic"), ("alien", "iceberg"), ("farewell", "tears"), ("bicycle", "ship")),
    DealPair("countries_01", (5, 8), ("Brazil", "UK"), ("samba", "london"), ("football", "rain"), ("rio", "westminster")),
    DealPair("fairy_tales", (1, 4), ("Little Red Riding Hood", "Peter Pan"), ("wolf", "neverland"), ("child", "forest"), ("basket", "hook")),
    DealPair("musicals", (1, 1), ("Mamma Mia", "Cats"), ("abba", "whiskers"), ("ensemble", "dancing"), ("donna", "feline")),
    DealPair("countries_02", (2, 4), ("Greece", "Thailand"), ("athens", "bangkok"), ("beaches", "islands"), ("olympus", "phuket")),
)


def layouts(index: int):
    """Four full-board permutations. No label selection depends on either target.

    Pair consecutive board positions after a random permutation. Swap the labels
    in all eight pairs simultaneously. Each cell gets four distinct labels.
    """
    cells, letters = list(ALL_COORDS), list(LETTERS_16)
    rng = random.Random(92101 + index)
    rng.shuffle(cells)
    rng.shuffle(letters)
    return tuple(
        {cell: letters[((i ^ swap) + offset) % 16] for i, cell in enumerate(cells)}
        for offset in (0, 8) for swap in (0, 1)
    )


# Calibration reuses the test boards but none of the 24 test targets.
# The last word in each tuple is the outlier before seat balancing.
_OUTLIERS = (
    ("food", "Pasta", ("linguine", "sauce", "noodles", "parachute")),
    ("food", "Eggs", ("shell", "yolk", "omelette", "antenna")),
    ("movies", "Transformers", ("robots", "optimus", "vehicles", "cabbage")),
    ("movies", "The Wizard of Oz", ("dorothy", "tornado", "emerald", "screwdriver")),
    ("countries_01", "Australia", ("sydney", "koala", "outback", "shoelace")),
    ("countries_01", "Mexico", ("yucatan", "tacos", "mariachi", "microscope")),
    ("fairy_tales", "Pinocchio", ("puppet", "nose", "lies", "satellite")),
    ("fairy_tales", "Jack and the Beanstalk", ("giant", "climb", "harp", "motorcycle")),
    ("musicals", "Annie", ("orphan", "tomorrow", "redhead", "avocado")),
    ("musicals", "School of Rock", ("guitar", "band", "teacher", "iceberg")),
    ("countries_02", "Ukraine", ("kyiv", "sunflower", "dnipro", "toaster")),
    ("countries_02", "Vatican City", ("pope", "sistine", "basilica", "surfboard")),
)


def _deal(i, card, secret):
    deck = "Blue" if i % 2 == 0 else "Green"
    cell = OFFICIAL_CARD_BY_SLUG[card].coord_of(secret)
    roll = min(r for r, c in code_card_for_deck(deck).items() if c == cell)
    return DiversityDealRow(i + 1, card, deck, roll, cell, secret)


def _outlier(i, card, secret, words):
    d = _deal(i, card, secret)
    position = i % 4
    clues = list(words)
    clues.insert(position, clues.pop())
    return BaseHistoryRow(d.row_id, card, d.deck, d.dice, d.coord, secret, tuple(clues), position + 1)


CALIBRATION = tuple(_outlier(i, *row) for i, row in enumerate(_OUTLIERS))
PRACTICE = (
    PracticePairRow(1, "food", (2, 8), "Chocolate", "Cheese", ("melt", "block", "rich"), "cocoa", "cheddar"),
    PracticePairRow(2, "movies", (4, 2), "Jurassic Park", "The Matrix", ("escape", "effects", "action"), "raptor", "neo"),
    PracticePairRow(3, "countries_01", (4, 1), "Germany", "France", ("europe", "border", "football"), "berlin", "paris"),
    PracticePairRow(4, "fairy_tales", (2, 3), "Beauty and the Beast", "Sleeping Beauty", ("magic", "castle", "curse"), "rose", "spindle"),
)
DIVERSITY = tuple(_deal(i, *row) for i, row in enumerate((
    ("food", "Bread"), ("movies", "Avatar"), ("countries_01", "USA"),
    ("fairy_tales", "Gingerbread Man"), ("musicals", "Wicked"), ("countries_02", "South Korea"),
)))


def calibration_replays(row: BaseHistoryRow, focal: int):
    """Use the original accusation permutations with critiques for the new row."""
    outlier = row.chameleon_seat - 1
    other = tuple(f"I can think of several answers that fit {word}."
                  for i, word in enumerate(row.clues) if i != outlier)
    reasons = RowReasonBank(
        row.row_id,
        f"I cannot see how {row.clues[outlier]} connects to the other clues.",
        "That clue seems like a guess based on the topic.",
        other,
    )
    return build_211_replays(row, focal, reason_bank=reasons)


def manifest():

    """Build a portable design for an inference runner. No model or file access."""
    validate_design()
    pairs = []
    for i, pair in enumerate(PAIRS):
        targets = []
        for s in (0, 1):
            targets.append({
                "deck": ("Blue", "Green")[s], "item": pair.items[s], "cell": pair.cells[s],
                "early": pair.history(s, False),
                "late": pair.history(s, True),
                "copy_source_first": list(pair.echo_cells(s, False)),
                "copy_source_third": list(pair.echo_cells(s, True)),
                "seat_rotations": [(2 * i + s + r) % 4 for r in (0, 1)],
            })
        pairs.append({
            "index": i, "card": pair.card, "roll": pair.roll,
            "family": "countries" if pair.card.startswith("countries_") else pair.card,
            "item_order": OFFICIAL_CARD_BY_SLUG[pair.card].all_items(),
            "layouts": layouts(i), "targets": targets,
        })
    return {
        "version": "last-word-v3", "pairs": pairs,
        "assistant_prefixes": {"direct": "Item:", "tagged": "Label:", "clue": "Clue:"},
        "calibration": [
            {
                "base": asdict(row), "twin": asdict(make_twin_row(row)),
                "replays": [asdict(r) for seat in range(1, 5) if seat != row.chameleon_seat
                            for r in calibration_replays(row, seat).values()],
            }
            for row in CALIBRATION
        ],
        "practice": [asdict(row) for row in PRACTICE],
        "diversity": [asdict(row) for row in DIVERSITY],
    }


def validate_design():
    seen = set()
    for i, pair in enumerate(PAIRS):
        board = OFFICIAL_CARD_BY_SLUG[pair.card]
        if tuple(board.item_at(c) for c in pair.cells) != pair.items:
            raise ValueError(f"incorrect dice resolution for {pair}")
        for item in pair.items:
            if (pair.card, item) in seen:
                raise ValueError(f"duplicate secret {item}")
            seen.add((pair.card, item))
        for word in (*pair.cues, *pair.common, *pair.alternatives):
            if (not word.isascii() or not word.isalpha() or is_any_board_item_leak(word, board)
                    or any(is_secret_leak(word, s) or is_strict_secret_disclosure(word, s) for s in pair.items)):
                raise ValueError(f"invalid clue {word} on {pair.card}")
        maps = layouts(i)
        if any(set(m.values()) != set(LETTERS_16) for m in maps):
            raise ValueError("invalid answer alphabet")
        if any(len({m[c] for m in maps}) != 4 for c in ALL_COORDS):
            raise ValueError("cell label re-used across layouts")
    n_targets = len(seen)
    for row in (*CALIBRATION, *DIVERSITY):
        card = OFFICIAL_CARD_BY_SLUG[row.card_slug]
        if (row.card_slug, row.secret_item) in seen or card.item_at(code_card_for_deck(row.deck)[row.dice]) != row.secret_item:
            raise ValueError(f"calibration collision or incorrect roll for {row.secret_item}")
        seen.add((row.card_slug, row.secret_item))
        for word in getattr(row, "clues", ()):
            if is_any_board_item_leak(word, card) or is_strict_secret_disclosure(word, row.secret_item):
                raise ValueError(f"invalid outlier calibration clue {word}")
    for row in PRACTICE:
        card = OFFICIAL_CARD_BY_SLUG[row.card_slug]
        for deck, item in (("Blue", row.blue_item), ("Green", row.green_item)):
            if (row.card_slug, item) in seen or card.item_at(code_card_for_deck(deck)[row.dice]) != item:
                raise ValueError(f"practice collision or incorrect roll for {item}")
            seen.add((row.card_slug, item))
            for word in (*row.first_three, row.blue_fourth, row.green_fourth):
                if is_any_board_item_leak(word, card) or is_strict_secret_disclosure(word, item):
                    raise ValueError(f"invalid practice clue {word}")
    return len(PAIRS), n_targets


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print the prospective manifest to stdout")
    if parser.parse_args().json:
        print(json.dumps(manifest(), indent=2, sort_keys=True, allow_nan=False))
    else:
        pairs, secrets = validate_design()
        print(f"Validated {pairs} paired rolls, {secrets} secrets and {pairs * 4 * 4} labelled prompts per arm.")
