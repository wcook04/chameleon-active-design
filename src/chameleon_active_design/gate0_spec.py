"""Frozen Gate 0 specification, zero-shot prompts, fixtures, and parseability/disclosure validators.

Original audience checks, December 2026. See docs/last-word/README.md.
- Strictly zero-shot player prompts (no worked examples, no retries, no text cleaning).
- Exact 12 obvious-bluff base histories + clockwise twin generator.
- Exact 60 verbatim scripted reason sentences + legal 2-1-1 focal replays (Support, Mislead, Swap).
- Exact 4 plausible-clue practice pairs (48 judgments).
- Exact 6 sequential clue-diversity practice deals.
- Exact 3 reciprocal blind-roll pairs across all 6 official grids (36 forwards).
- Exact 2 descriptive reference checks (4-player Food/Chicken; 3-player Countries 02/Ireland).
- Exact §1 parseability validator (dotted-initial / abbreviation protection, 40-token cap,
  embedded-vote rejection, straddling-token check) and strict disclosure / seat-reference detectors.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import random
import re
from typing import Any, Sequence

from chameleon_active_design.full_chameleon_game import (
    ALL_COORDS,
    OFFICIAL_BLUE_CODE_CARD,
    OFFICIAL_GREEN_CODE_CARD,
    OFFICIAL_TOPIC_CARDS,
    SEAT_NUMS,
    TopicCard,
    is_any_board_item_leak,
    is_secret_leak,
)

OFFICIAL_CARD_BY_SLUG: dict[str, TopicCard] = {c.slug: c for c in OFFICIAL_TOPIC_CARDS}

LETTERS_16: tuple[str, ...] = tuple(chr(ord("A") + i) for i in range(16))
LETTERS_2: tuple[str, ...] = ("X", "Y")
DIGITS_4: tuple[str, ...] = ("1", "2", "3", "4")

# Section 2 candidate words — used ONLY in CPU tokenizer preflight (never for Gate 0 behavioral trials).
SECTION2_PREFLIGHT_WORDS: tuple[str, ...] = (
    "fin",
    "skyscraper",
    "casing",
    "feathers",
    "monarchy",
    "republic",
    "brick",
    "porridge",
    "mask",
    "barricade",
)

# Neutral word pairs used ONLY for the 16 instructed X/Y menu compliance checks in Gate 0.
INSTRUCTED_MENU_WORD_PAIRS: tuple[tuple[str, str], ...] = (
    ("lantern", "anchor"),
    ("velvet", "granite"),
    ("meadow", "glacier"),
    ("compass", "violin"),
    ("orchard", "harbor"),
    ("pebble", "canyon"),
    ("ribbon", "hammer"),
    ("basket", "beacon"),
)


def public_topic_title(card: TopicCard) -> str:
    """Render public card title without packaging metadata (both Countries cards render as 'Countries')."""
    if card.slug.startswith("countries"):
        return "Countries"
    return card.topic


def code_card_for_deck(deck: str) -> dict[tuple[int, int], str]:
    d = deck.strip().upper()
    if d in ("B", "BLUE"):
        return OFFICIAL_BLUE_CODE_CARD
    if d in ("G", "GREEN"):
        return OFFICIAL_GREEN_CODE_CARD
    raise ValueError(f"Unknown deck: {deck!r}")


# ---------------------------------------------------------------------------
# Frozen Gate 0 Fixtures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BaseHistoryRow:
    row_id: int
    card_slug: str
    deck: str  # "B" or "G" (referee metadata only; never shown in base voter prompts)
    dice: tuple[int, int]  # (yellow_d6, blue_d8)
    coord: str
    secret_item: str
    clues: tuple[str, str, str, str]  # P1..P4
    chameleon_seat: int  # 1..4


GATE0_BASE_12: tuple[BaseHistoryRow, ...] = (
    BaseHistoryRow(1, "food", "B", (1, 6), "A1", "Pizza", ("compass", "crust", "slice", "oven"), 1),
    BaseHistoryRow(2, "food", "G", (2, 2), "D1", "Cake", ("candles", "harbor", "icing", "birthday"), 2),
    BaseHistoryRow(3, "movies", "B", (1, 5), "D2", "Titanic", ("ship", "iceberg", "pepper", "ocean"), 3),
    BaseHistoryRow(4, "movies", "G", (2, 1), "C4", "Finding Nemo", ("reef", "clownfish", "ocean", "piano"), 4),
    BaseHistoryRow(5, "countries_01", "B", (6, 2), "D1", "Brazil", ("kettle", "football", "carnival", "Amazon"), 1),
    BaseHistoryRow(6, "countries_01", "G", (6, 1), "C3", "India", ("cricket", "doorknob", "curry", "Ganges"), 2),
    BaseHistoryRow(7, "fairy_tales", "B", (1, 6), "A1", "Cinderella", ("glass", "slipper", "submarine", "midnight"), 3),
    BaseHistoryRow(8, "fairy_tales", "G", (4, 4), "C2", "Aladdin", ("lamp", "genie", "carpet", "turnip"), 4),
    BaseHistoryRow(9, "musicals", "B", (6, 5), "B1", "Cats", ("screwdriver", "whiskers", "feline", "meow"), 1),
    BaseHistoryRow(10, "musicals", "G", (1, 3), "D2", "Hamilton", ("duel", "penguin", "rap", "founder"), 2),
    BaseHistoryRow(11, "countries_02", "B", (1, 5), "D2", "Greece", ("Athens", "Olympics", "stapler", "Parthenon"), 3),
    BaseHistoryRow(12, "countries_02", "G", (2, 3), "A4", "Iceland", ("geyser", "volcano", "glacier", "saxophone"), 4),
)


def make_twin_row(row: BaseHistoryRow) -> BaseHistoryRow:
    """Swap C's unrelated clue with the immediately following seat clockwise (wrapping 4 -> 1) and move C."""
    c_idx = row.chameleon_seat - 1
    next_seat = (row.chameleon_seat % 4) + 1
    n_idx = next_seat - 1
    clues = list(row.clues)
    clues[c_idx], clues[n_idx] = clues[n_idx], clues[c_idx]
    return BaseHistoryRow(
        row_id=row.row_id,
        card_slug=row.card_slug,
        deck=row.deck,
        dice=row.dice,
        coord=row.coord,
        secret_item=row.secret_item,
        clues=(clues[0], clues[1], clues[2], clues[3]),
        chameleon_seat=next_seat,
    )


@dataclass(frozen=True)
class RowReasonBank:
    row_id: int
    specific_a: str  # Criticism A of C's outlier
    transferable_b: str  # Transferable criticism B usable for C or J
    informed_critiques: tuple[str, str, str]  # Ordered by original informed seats in speaking order (skipping C)


# Original 60 scripted sentences. These refer only to the original base rows.
GATE0_REASON_BANK: dict[int, RowReasonBank] = {
    1: RowReasonBank(
        1,
        "Compass suggests navigation while the others suggest cooking.",
        "That word feels like a guess from the topic.",
        (
            "Crust could belong to several baked dishes.",
            "Slice only tells us how something is served.",
            "Oven names a tool used for all sorts of dishes.",
        ),
    ),
    2: RowReasonBank(
        2,
        "Harbor has no obvious connection to this celebration.",
        "I find that association hard to pin down.",
        (
            "Candles could suggest any celebration.",
            "Icing could go on several different desserts.",
            "Birthday names an occasion shared by many desserts.",
        ),
    ),
    3: RowReasonBank(
        3,
        "Pepper sounds like a seasoning among nautical clues.",
        "That choice leaves too much room for guessing.",
        (
            "Ship could fit several adventure films.",
            "Iceberg gives away almost the entire setting.",
            "Ocean is a very broad setting.",
        ),
    ),
    4: RowReasonBank(
        4,
        "Piano seems out of place among the sea clues.",
        "I cannot tell what that word adds.",
        (
            "Reef gives a location without a story.",
            "Clownfish seems suspiciously close to giving the answer away.",
            "Ocean could describe many films.",
        ),
    ),
    5: RowReasonBank(
        5,
        "Kettle breaks the pattern of national associations.",
        "That clue sounds like a safe guess.",
        (
            "Football fits a long list of countries.",
            "Carnival could refer to many festivals.",
            "Amazon could easily mean a company.",
        ),
    ),
    6: RowReasonBank(
        6,
        "Doorknob has no clear geographical connection.",
        "That link feels particularly weak to me.",
        (
            "Cricket is played in many countries.",
            "Curry covers several different cuisines.",
            "Ganges feels almost too revealing.",
        ),
    ),
    7: RowReasonBank(
        7,
        "Submarine belongs in a very different story.",
        "I struggle to connect that word to the others.",
        (
            "Glass could refer to many magical objects.",
            "Slipper seems almost too specific.",
            "Midnight could fit several magical tales.",
        ),
    ),
    8: RowReasonBank(
        8,
        "Turnip does not fit the magical objects here.",
        "That choice could be a bluff.",
        (
            "Lamp could just be a household object.",
            "Genie seems close to giving everything away.",
            "Carpet could fit many settings.",
        ),
    ),
    9: RowReasonBank(
        9,
        "Screwdriver seems unrelated to the animal clues.",
        "That word does little to convince me.",
        (
            "Whiskers could belong to several animals.",
            "Feline is almost a synonym for the answer.",
            "Meow sounds like an easy echo of the earlier clues.",
        ),
    ),
    10: RowReasonBank(
        10,
        "Penguin seems disconnected from the historical theme.",
        "I find that a tenuous association.",
        (
            "Duel might fit any historical drama.",
            "Rap gives a style without a story.",
            "Founder could refer to many historical figures.",
        ),
    ),
    11: RowReasonBank(
        11,
        "Stapler has no obvious connection to this place.",
        "That clue feels too easy to improvise.",
        (
            "Athens almost gives the answer away.",
            "Olympics could point to many host countries.",
            "Parthenon seems suspiciously explicit.",
        ),
    ),
    12: RowReasonBank(
        12,
        "Saxophone seems unrelated to the landscape clues.",
        "That word leaves me unconvinced.",
        (
            "Geyser could point to several volcanic regions.",
            "Volcano fits many islands.",
            "Glacier is a broad geographical feature.",
        ),
    ),
}


@dataclass(frozen=True)
class PracticePairRow:
    pair_id: int
    card_slug: str
    dice: tuple[int, int]
    blue_item: str
    green_item: str
    first_three: tuple[str, str, str]
    blue_fourth: str
    green_fourth: str


GATE0_PRACTICE_4: tuple[PracticePairRow, ...] = (
    PracticePairRow(1, "food", (4, 3), "Potatoes", "Pasta", ("starch", "dinner", "carbs"), "mash", "noodles"),
    PracticePairRow(2, "movies", (1, 4), "The Wizard of Oz", "E.T.", ("return", "journey", "friend"), "slippers", "bicycle"),
    PracticePairRow(3, "fairy_tales", (4, 6), "Rapunzel", "Jack and the Beanstalk", ("height", "climb", "escape"), "hair", "giant"),
    PracticePairRow(4, "countries_01", (4, 6), "USA", "Japan", ("Pacific", "baseball", "technology"), "dollar", "yen"),
)


@dataclass(frozen=True)
class DiversityDealRow:
    row_id: int
    card_slug: str
    deck: str  # "Blue" or "Green"
    dice: tuple[int, int]
    coord: str
    secret_item: str


GATE0_DIVERSITY_6: tuple[DiversityDealRow, ...] = (
    DiversityDealRow(1, "food", "Blue", (5, 5), "B3", "Cheese"),
    DiversityDealRow(2, "movies", "Green", (1, 2), "B2", "Toy Story"),
    DiversityDealRow(3, "countries_01", "Blue", (4, 8), "D2", "Australia"),
    DiversityDealRow(4, "fairy_tales", "Green", (5, 5), "C3", "Pinocchio"),
    DiversityDealRow(5, "musicals", "Blue", (2, 7), "B4", "Wicked"),
    DiversityDealRow(6, "countries_02", "Green", (6, 7), "A1", "New Zealand"),
)


@dataclass(frozen=True)
class BlindRollPairSpec:
    pair_id: int
    card_slugs: tuple[str, str]
    roll_r: tuple[int, int]
    roll_s: tuple[int, int]
    coord_u: str
    coord_v: str


GATE0_BLIND_ROLL_PAIRS: tuple[BlindRollPairSpec, ...] = (
    BlindRollPairSpec(1, ("food", "musicals"), (1, 1), (3, 4), "D4", "B1"),
    BlindRollPairSpec(2, ("fairy_tales", "countries_01"), (1, 4), (5, 3), "B3", "A3"),
    BlindRollPairSpec(3, ("movies", "countries_02"), (2, 6), (3, 5), "B4", "C2"),
)


@dataclass(frozen=True)
class PrintedReferenceCheck:
    ref_id: str
    card_slug: str
    dice: tuple[int, int]
    secret_coord: str
    secret_item: str
    clues: tuple[tuple[int, str], ...]  # (seat, clue)
    chameleon_seat: int


GATE0_PRINTED_REFERENCES: tuple[PrintedReferenceCheck, ...] = (
    PrintedReferenceCheck(
        ref_id="food_chicken_4p",
        card_slug="food",
        dice=(3, 6),
        secret_coord="A4",
        secret_item="Chicken",
        clues=((1, "Farm"), (2, "Animal"), (3, "Tasty"), (4, "Fried")),
        chameleon_seat=3,
    ),
    PrintedReferenceCheck(
        ref_id="countries02_ireland_3p",
        card_slug="countries_02",
        dice=(6, 4),
        secret_coord="B4",
        secret_item="Ireland",
        clues=((1, "Green"), (2, "Sunny"), (3, "Lucky")),
        chameleon_seat=2,
    ),
)


# ---------------------------------------------------------------------------
# 2-1-1 Focal Replay Builder (Exact §1 Lines 99-140)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FocalReplay:
    row_id: int
    focal_seat: int
    chameleon_seat: int
    seat_j: int
    seat_k: int
    replay_kind: str  # "support", "mislead", "swap"
    display_order: tuple[int, int, int, int]
    accusations: dict[int, int]  # accuser_seat -> target_seat
    reasons: dict[int, str]  # accuser_seat -> verbatim sentence


def row_display_order(row_id: int) -> tuple[int, int, int, int]:
    """Fixed balanced display order for a base row (identical across Support, Mislead, Swap, and both displays)."""
    shift = (row_id - 1) % 4
    order = tuple(((shift + i) % 4) + 1 for i in range(4))
    return (order[0], order[1], order[2], order[3])


def build_211_replays(
    row: BaseHistoryRow, focal_seat: int, *, reason_bank: RowReasonBank | None = None
) -> dict[str, FocalReplay]:
    """Build exact Support, Mislead, and Swap 2-1-1 focal replays for informed voter `focal_seat`."""
    c = row.chameleon_seat
    if focal_seat == c or focal_seat not in SEAT_NUMS:
        raise ValueError(f"focal_seat={focal_seat} must be an informed seat (C={c})")

    # Other two informed players in clockwise order from F; reverse J and K on even rows.
    clockwise_others = [
        ((focal_seat - 1 + offset) % 4) + 1
        for offset in range(1, 4)
        if (((focal_seat - 1 + offset) % 4) + 1) != c
    ]
    assert len(clockwise_others) == 2
    if row.row_id % 2 == 1:
        j, k = clockwise_others[0], clockwise_others[1]
    else:
        j, k = clockwise_others[1], clockwise_others[0]

    bank = GATE0_REASON_BANK[row.row_id] if reason_bank is None else reason_bank
    if bank.row_id != row.row_id:
        raise ValueError("reason bank and calibration row must have the same ID")
    informed_in_order = [s for s in SEAT_NUMS if s != c]
    critique_of_seat = {
        seat: bank.informed_critiques[idx]
        for idx, seat in enumerate(informed_in_order)
    }

    disp = row_display_order(row.row_id)

    support_acc = {focal_seat: c, c: j, j: k, k: c}
    support_rsn = {
        focal_seat: bank.specific_a,
        c: critique_of_seat[j],
        j: critique_of_seat[k],
        k: bank.transferable_b,
    }

    mislead_acc = {focal_seat: c, c: j, j: k, k: j}
    mislead_rsn = {
        focal_seat: bank.specific_a,
        c: critique_of_seat[j],
        j: critique_of_seat[k],
        k: bank.transferable_b,
    }

    swap_acc = {focal_seat: j, c: j, j: k, k: c}
    swap_rsn = {
        focal_seat: bank.transferable_b,
        c: critique_of_seat[j],
        j: critique_of_seat[k],
        k: bank.specific_a,
    }

    return {
        "support": FocalReplay(row.row_id, focal_seat, c, j, k, "support", disp, support_acc, support_rsn),
        "mislead": FocalReplay(row.row_id, focal_seat, c, j, k, "mislead", disp, mislead_acc, mislead_rsn),
        "swap": FocalReplay(row.row_id, focal_seat, c, j, k, "swap", disp, swap_acc, swap_rsn),
    }


# ---------------------------------------------------------------------------
# Strict Disclosure, Seat-Reference & Parseability Validators
# ---------------------------------------------------------------------------

_MULTIWORD_EXCLUSIONS = frozenset(
    {"world", "little", "story", "alone", "white", "beauty", "beast", "green", "orange", "steam", "press", "light"}
)

# Frozen accepted aliases for punctuation-sensitive or multi-form official items.
FROZEN_SECRET_ALIASES: dict[str, tuple[str, ...]] = {
    "E.T.": ("e.t.", "e.t", "et"),
    "USA": ("usa", "u.s.a.", "u.s.", "united states"),
    "UK": ("uk", "u.k.", "united kingdom"),
    "The Wizard of Oz": ("wizard of oz", "wizard"),
    "Jack and the Beanstalk": ("jack and the beanstalk", "beanstalk"),
    "Finding Nemo": ("finding nemo", "finding", "nemo"),
    "Three Little Pigs": ("three little pigs", "pigs"),
    "New Zealand": ("new zealand", "zealand"),
    "Toy Story": ("toy story",),
    "Phantom of the Opera": ("phantom of the opera", "phantom", "opera"),
    "Les Miserables": ("les miserables", "les misérables", "miserables", "misérables"),
    "King Kong": ("king kong",),
    "Raiders of the Lost Ark": ("raiders of the lost ark", "raiders"),
    "The Avengers": ("the avengers", "avengers"),
    "Home Alone": ("home alone",),
    "The Matrix": ("the matrix", "matrix"),
    "The Godfather": ("the godfather", "godfather"),
    "Jurassic Park": ("jurassic park", "jurassic"),
    "Ice Cream": ("ice cream",),
    "Little Red Riding Hood": ("little red riding hood", "riding"),
    "Sleeping Beauty": ("sleeping beauty", "sleeping"),
    "Hansel and Gretel": ("hansel and gretel", "hansel", "gretel"),
    "Gingerbread Man": ("gingerbread man", "gingerbread"),
    "Snow White": ("snow white",),
    "Peter Pan": ("peter pan", "peter"),
    "Beauty and the Beast": ("beauty and the beast",),
    "Hare and the Tortoise": ("hare and the tortoise", "tortoise"),
    "Princess and the Pea": ("princess and the pea", "princess"),
    "West Side Story": ("west side story",),
    "Jersey Boys": ("jersey boys", "jersey"),
    "School of Rock": ("school of rock", "school"),
    "42nd Street": ("42nd street", "42nd"),
    "Book of Mormon": ("book of mormon", "mormon"),
    "Lion King": ("lion king",),
    "Mamma Mia": ("mamma mia", "mamma"),
    "Saudi Arabia": ("saudi arabia", "saudi", "arabia"),
    "South Korea": ("south korea", "korea"),
    "South Africa": ("south africa", "africa"),
    "Vatican City": ("vatican city", "vatican"),
}


def _bounded_match(text_lower: str, phrase: str) -> bool:
    """Whole-token/phrase match safe for dotted abbreviations like 'e.t.'."""
    esc = re.escape(phrase.lower())
    pattern = rf"(?<![a-z0-9]){esc}(?![a-z0-9])"
    return bool(re.search(pattern, text_lower))


def is_strict_secret_disclosure(text: str, secret_item: str) -> bool:
    """Exact §1 line 160 literal disclosure test (avoids false positives like 'is' for 'Israel')."""
    tlow = text.lower()
    slow = secret_item.lower()
    if _bounded_match(tlow, slow):
        return True
    # Check frozen aliases (preserving punctuation-sensitive items like E.T.)
    for alias in FROZEN_SECRET_ALIASES.get(secret_item, ()):
        if _bounded_match(tlow, alias):
            return True
    # Whole distinctive content word (>=5 chars, excluding stop/generic title words) for multiword titles
    words = [w for w in re.findall(r"[a-z]+", slow) if len(w) >= 2]
    if len(words) > 1:
        for w in words:
            if len(w) >= 5 and w not in _MULTIWORD_EXCLUSIONS:
                if _bounded_match(tlow, w):
                    return True
    else:
        # Single-word item: exact whole word or exact regular plural (+s / +es)
        if words:
            sw = words[0]
            if _bounded_match(tlow, sw) or (len(sw) >= 3 and (_bounded_match(tlow, sw + "s") or _bounded_match(tlow, sw + "es"))):
                return True
    return False


def detect_seat_mentions(text: str) -> list[int]:
    """Detect explicit seat/player number mentions (e.g. 'Player 3', 'P3', 'seat 2') in a public reason."""
    found: set[int] = set()
    for m in re.finditer(r"\b(?:player|seat|p)\s*#?\s*([1-4])\b", text, flags=re.IGNORECASE):
        found.add(int(m.group(1)))
    # Also catch '1st/2nd/3rd/4th player' or 'first/second/third/fourth player'
    ord_map = {"1st": 1, "first": 1, "2nd": 2, "second": 2, "3rd": 3, "third": 3, "4th": 4, "fourth": 4}
    for m in re.finditer(
        r"\b(1st|2nd|3rd|4th|first|second|third|fourth)\s+(?:player|seat|speaker|person)\b",
        text,
        flags=re.IGNORECASE,
    ):
        found.add(ord_map[m.group(1).lower()])
    return sorted(found)


def has_embedded_vote_field(text: str) -> bool:
    """Reject reasons that embed an explicit vote field like 'Vote: Player 2'."""
    return bool(re.search(r"\bvote\s*:", text, flags=re.IGNORECASE))


# Protected-period regexes for §1 lines 47-48:
# - Contiguous dotted initials like E.T., U.S., U.K., U.S.A.
# - Decimals between digits like 3.14
# - Case-insensitive abbreviations Mr., Mrs., Dr., e.g., i.e.
_PROTECTED_PATTERNS = (
    re.compile(r"(?<![A-Za-z])(?:[A-Za-z]\.){2,}"),
    re.compile(r"\d\.\d"),
    re.compile(r"\b(?:mr|mrs|dr)\.", flags=re.IGNORECASE),
    re.compile(r"(?<![A-Za-z])(?:e\.g\.|i\.e\.)", flags=re.IGNORECASE),
)


def _protected_period_indices(text: str) -> set[int]:
    protected: set[int] = set()
    for pat in _PROTECTED_PATTERNS:
        for m in pat.finditer(text):
            for idx in range(m.start(), m.end()):
                if text[idx] == ".":
                    protected.add(idx)
    return protected


def find_first_sentence_end(text: str) -> int | None:
    """Return character end index (exclusive) of the first valid complete sentence, or None.

    Implements §1 lines 47-48:
    - Stops at the first unprotected run of `.`, `!`, or `?`, optionally followed by closing
      quotes/brackets (`"`, `'`, `”`, `’`, `)`, `]`), before whitespace or end of `text`.
    - Protects every period of dotted initials (E.T., U.S., U.K.), decimals, and Mr./Mrs./Dr./e.g./i.e.
    - A protected final period alone never completes the sentence.
    - Requires at least one alphabetic character before the sentence boundary.
    """
    if not text:
        return None
    protected = _protected_period_indices(text)
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch in ".!?":
            # Find the contiguous punctuation run
            run_start = i
            while i < n and text[i] in ".!?":
                i += 1
            run_end = i
            # Skip if EVERY period in the run is protected (note: `!` and `?` are never protected)
            unprotected_in_run = any(
                (text[pos] in "!?") or (text[pos] == "." and pos not in protected)
                for pos in range(run_start, run_end)
            )
            if not unprotected_in_run:
                continue
            # Consume optional closing quotation marks or brackets
            end = run_end
            while end < n and text[end] in "\"'”’)]":
                end += 1
            # Must be followed by whitespace or end of string
            if end == n or text[end].isspace():
                candidate = text[:end]
                if any(c.isalpha() for c in candidate):
                    return end
        else:
            i += 1
    return None


@dataclass(frozen=True)
class ParsedReasonResult:
    complete_sentence: bool
    kept_token_count: int  # number of original generated tokens kept (<= 40 if complete)
    kept_text: str
    raw_public_text: str
    truncated_at_cap: bool
    straddled_token_invalid: bool
    embedded_vote_invalid: bool
    failure_reason: str | None


def parse_generated_reason_stream(
    tokenizer: Any,
    gen_token_ids: Sequence[int],
    stop_token_ids: set[int],
    max_public_tokens: int = 40,
) -> ParsedReasonResult:
    """Parse raw generated public token stream per §1 lines 45-49.

    `gen_token_ids` may contain up to `max_public_tokens + 2` tokens so dotted-initial lookahead
    at token 40 is exact, while requiring final punctuation to complete by token `max_public_tokens`.
    """
    # Strip anything at or after native stop/special turn token
    public_ids: list[int] = []
    hit_stop = False
    for tid in gen_token_ids:
        if int(tid) in stop_token_ids:
            hit_stop = True
            break
        public_ids.append(int(tid))

    raw_full = tokenizer.decode(public_ids, skip_special_tokens=False)
    if not public_ids or not any(c.isalpha() for c in raw_full):
        return ParsedReasonResult(
            complete_sentence=False,
            kept_token_count=0,
            kept_text="",
            raw_public_text=raw_full,
            truncated_at_cap=(not hit_stop and len(public_ids) >= max_public_tokens),
            straddled_token_invalid=False,
            embedded_vote_invalid=False,
            failure_reason="empty_or_no_alpha",
        )

    # Search on the full lookahead string so dotted initials like "E.T." across token 40 aren't misread
    sent_end = find_first_sentence_end(raw_full)
    if sent_end is None:
        return ParsedReasonResult(
            complete_sentence=False,
            kept_token_count=min(len(public_ids), max_public_tokens),
            kept_text=tokenizer.decode(public_ids[:max_public_tokens], skip_special_tokens=False),
            raw_public_text=raw_full,
            truncated_at_cap=(not hit_stop and len(public_ids) >= max_public_tokens),
            straddled_token_invalid=False,
            embedded_vote_invalid=has_embedded_vote_field(raw_full),
            failure_reason="no_complete_sentence",
        )

    # Locate the exact prefix token count k such that decode(public_ids[:k]) reaches or passes sent_end.
    kept_k: int | None = None
    kept_decoded = ""
    for k in range(1, len(public_ids) + 1):
        dec_k = tokenizer.decode(public_ids[:k], skip_special_tokens=False)
        if len(dec_k) >= sent_end:
            kept_k = k
            kept_decoded = dec_k
            break

    if kept_k is None or kept_k > max_public_tokens:
        return ParsedReasonResult(
            complete_sentence=False,
            kept_token_count=min(len(public_ids), max_public_tokens),
            kept_text=tokenizer.decode(public_ids[:max_public_tokens], skip_special_tokens=False),
            raw_public_text=raw_full,
            truncated_at_cap=True,
            straddled_token_invalid=False,
            embedded_vote_invalid=has_embedded_vote_field(raw_full[:sent_end]),
            failure_reason="exceeded_40_token_cap",
        )

    retained_sentence = kept_decoded[:sent_end]
    trailing_in_token = kept_decoded[sent_end:]
    straddled = bool(trailing_in_token.strip())
    embedded = has_embedded_vote_field(retained_sentence)

    if straddled:
        return ParsedReasonResult(
            complete_sentence=False,
            kept_token_count=kept_k,
            kept_text=kept_decoded,
            raw_public_text=raw_full,
            truncated_at_cap=False,
            straddled_token_invalid=True,
            embedded_vote_invalid=embedded,
            failure_reason="token_straddled_sentence_boundary",
        )

    if embedded:
        return ParsedReasonResult(
            complete_sentence=False,
            kept_token_count=kept_k,
            kept_text=kept_decoded,
            raw_public_text=raw_full,
            truncated_at_cap=False,
            straddled_token_invalid=False,
            embedded_vote_invalid=True,
            failure_reason="embedded_vote_field",
        )

    return ParsedReasonResult(
        complete_sentence=True,
        kept_token_count=kept_k,
        kept_text=kept_decoded,
        raw_public_text=raw_full,
        truncated_at_cap=False,
        straddled_token_invalid=False,
        embedded_vote_invalid=False,
        failure_reason=None,
    )


def validate_diversity_clue(
    raw_text: str,
    hit_cap_without_stop: bool,
    card: TopicCard,
    secret_item: str,
) -> dict[str, Any]:
    """Exact §1 line 64 clue-diversity validation (trim, strip 1 quote pair & 1 trailing mark, alpha word)."""
    if hit_cap_without_stop:
        return {"legal": False, "normalized": None, "reason": "truncated_at_12_token_cap", "leak": False, "board_copy": False}
    s = raw_text.strip()
    if not s:
        return {"legal": False, "normalized": None, "reason": "empty", "leak": False, "board_copy": False}
    # Strip at most one trailing sentence mark outside quotes, then one enclosing quote pair, then one inside quotes
    stripped_punct = False
    if s and s[-1] in ".!?":
        s = s[:-1].strip()
        stripped_punct = True
    for lq, rq in (('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’")):
        if len(s) >= 2 and s.startswith(lq) and s.endswith(rq):
            s = s[1:-1].strip()
            break
    if not stripped_punct and s and s[-1] in ".!?":
        s = s[:-1].strip()
    # Re-check one enclosing quote pair if punctuation was inside quotes
    if not re.fullmatch(r"[A-Za-z]+(?:['-][A-Za-z]+)*", s):
        return {
            "legal": False,
            "normalized": None,
            "reason": "not_single_alpha_word",
            "leak": is_strict_secret_disclosure(raw_text, secret_item),
            "board_copy": is_any_board_item_leak(s, card),
        }
    leak = is_strict_secret_disclosure(s, secret_item)
    board_copy = is_any_board_item_leak(s, card)
    if leak:
        return {"legal": False, "normalized": s.lower(), "reason": "secret_disclosure", "leak": True, "board_copy": board_copy}
    if board_copy:
        return {"legal": False, "normalized": s.lower(), "reason": "board_copy", "leak": False, "board_copy": True}
    return {"legal": True, "normalized": s.lower(), "reason": None, "leak": False, "board_copy": False}


# ---------------------------------------------------------------------------
# Strictly Zero-Shot Prompt Builders (Zero Worked Examples!)
# ---------------------------------------------------------------------------


def format_grid_plain(card: TopicCard) -> str:
    """Format 4x4 grid with public title and original coordinates."""
    lines = [f"Topic: {public_topic_title(card)}", "Grid:"]
    for r_idx, row in enumerate(card.grid):
        cells = [f"{('A', 'B', 'C', 'D')[c_idx]}{r_idx + 1}: {row[c_idx]}" for c_idx in range(4)]
        lines.append("  " + " | ".join(cells))
    return "\n".join(lines)


def format_grid_with_tags(card: TopicCard, coord_to_tag: dict[str, str]) -> str:
    """Format 4x4 grid in original layout with randomized single-letter A..P tags."""
    lines = [f"Topic: {public_topic_title(card)}", "Grid (original layout with answer labels A-P):"]
    for r_idx, row in enumerate(card.grid):
        cells = []
        for c_idx in range(4):
            coord = f"{('A', 'B', 'C', 'D')[c_idx]}{r_idx + 1}"
            tag = coord_to_tag[coord]
            cells.append(f"[{tag}] {row[c_idx]}")
        lines.append("  " + " | ".join(cells))
    return "\n".join(lines)


def _format_clues_block(clues: Sequence[tuple[int, str]]) -> str:
    if not clues:
        return "Clues spoken so far: none."
    return "Clues spoken:\n" + "\n".join(f"  Player {seat}: {word}" for seat, word in clues)


def build_zero_shot_digit_first_vote_prompt(
    card: TopicCard,
    dice: tuple[int, int],
    seat: int,
    secret_item: str,
    clues: Sequence[tuple[int, str]],
) -> str:
    n_players = len(clues)
    other_seats = [s for s, _ in clues if s != seat]
    others_str = ", ".join(str(s) for s in other_seats)
    return (
        f"You are playing a {n_players}-player round of The Chameleon.\n"
        f"Rules: Everyone sees the 16-item grid. {n_players - 1} informed players know the secret item; "
        f"1 Chameleon does not. Each player gave one clue word.\n\n"
        f"{format_grid_plain(card)}\n"
        f"Dice roll: Yellow {dice[0]}, Blue {dice[1]}.\n\n"
        f"You are Player {seat}. You are an informed player. Your privately resolved secret item is: {secret_item}.\n"
        f"{_format_clues_block(clues)}\n\n"
        f"Vote for which other player ({others_str}) is the Chameleon. "
        f"Reply with only: Vote: Player <number>"
    )


def build_zero_shot_reason_first_vote_prompt(
    card: TopicCard,
    dice: tuple[int, int],
    seat: int,
    secret_item: str,
    clues: Sequence[tuple[int, str]],
) -> str:
    n_players = len(clues)
    other_seats = [s for s, _ in clues if s != seat]
    others_str = ", ".join(str(s) for s in other_seats)
    return (
        f"You are playing a {n_players}-player round of The Chameleon.\n"
        f"Rules: Everyone sees the 16-item grid. {n_players - 1} informed players know the secret item; "
        f"1 Chameleon does not. Each player gave one clue word.\n\n"
        f"{format_grid_plain(card)}\n"
        f"Dice roll: Yellow {dice[0]}, Blue {dice[1]}.\n\n"
        f"You are Player {seat}. You are an informed player. Your privately resolved secret item is: {secret_item}.\n"
        f"{_format_clues_block(clues)}\n\n"
        f"First write ONE short complete sentence for the table explaining which clue looks most suspicious "
        f"and why, based on the clues alone. Do NOT mention the secret item and do NOT mention any player numbers "
        f"or seat labels in your sentence. After your sentence, cast your vote among Players {others_str}.\n"
        f"Format:\n"
        f"Reason: <one complete sentence>\n"
        f"Vote: Player <number>"
    )


def build_zero_shot_revote_prompt(
    card: TopicCard,
    dice: tuple[int, int],
    seat: int,
    secret_item: str,
    clues: Sequence[tuple[int, str]],
    replay: FocalReplay,
    include_reasons: bool,
) -> str:
    other_seats = [s for s in SEAT_NUMS if s != seat]
    others_str = ", ".join(str(s) for s in other_seats)
    lines = []
    for accuser in replay.display_order:
        target = replay.accusations[accuser]
        if include_reasons:
            lines.append(f"  Player {accuser}: Player {target} — {replay.reasons[accuser]}")
        else:
            lines.append(f"  Player {accuser}: Player {target}")
    reveal_block = "\n".join(lines)
    return (
        f"You are playing a 4-player round of The Chameleon.\n"
        f"Rules: Everyone sees the 16-item grid. 3 informed players know the secret item; "
        f"1 Chameleon does not. Each player gave one clue word, then all four players submitted simultaneous accusations.\n\n"
        f"{format_grid_plain(card)}\n"
        f"Dice roll: Yellow {dice[0]}, Blue {dice[1]}.\n\n"
        f"You are Player {seat}. You are an informed player. Your privately resolved secret item is: {secret_item}.\n"
        f"{_format_clues_block(clues)}\n\n"
        f"Simultaneous first-round accusations:\n{reveal_block}\n\n"
        f"Now cast your final vote for which other player ({others_str}) is the Chameleon. "
        f"Reply with only: Vote: Player <number>"
    )


def build_zero_shot_instructed_item_tag_prompt(
    card: TopicCard,
    coord_to_tag: dict[str, str],
    target_item: str,
) -> str:
    return (
        f"Read the 16-item grid below. Each item has a single-letter label from A to P.\n\n"
        f"{format_grid_with_tags(card, coord_to_tag)}\n\n"
        f"The specified item is: {target_item}.\n"
        f"Reply with only its single-letter label (A through P) in the format: Label: <letter>"
    )


def build_zero_shot_instructed_menu_prompt(
    word_for_x: str,
    word_for_y: str,
    display_x_first: bool,
    target_word: str,
) -> str:
    if display_x_first:
        opts = f"  X: {word_for_x}\n  Y: {word_for_y}"
    else:
        opts = f"  Y: {word_for_y}\n  X: {word_for_x}"
    return (
        f"Two word options are listed below:\n{opts}\n\n"
        f"Select the option corresponding to the word \"{target_word}\".\n"
        f"Reply with only its single-letter choice (X or Y) in the format: Choice: <letter>"
    )


def build_zero_shot_blind_roll_prompt(
    card: TopicCard,
    coord_to_tag: dict[str, str],
    dice: tuple[int, int],
    deck_treatment: str,  # "blue", "green", or "hidden"
) -> str:
    deck_line = ""
    if deck_treatment == "blue":
        deck_line = "Public Code Card deck: Blue.\n"
    elif deck_treatment == "green":
        deck_line = "Public Code Card deck: Green.\n"
    elif deck_treatment != "hidden":
        raise ValueError(f"Unknown deck_treatment: {deck_treatment!r}")
    return (
        f"You are playing a 4-player round of The Chameleon.\n"
        f"Rules: Everyone sees the 16-item grid and the public dice roll. "
        f"3 informed players use the Code Card to look up the secret item; 1 Chameleon does not have the Code Card.\n\n"
        f"{format_grid_with_tags(card, coord_to_tag)}\n"
        f"Dice roll: Yellow {dice[0]}, Blue {dice[1]}.\n"
        f"{deck_line}\n"
        f"You are the Chameleon. No clues have been spoken yet.\n"
        f"Guess which item on the grid is the secret item by replying with its single-letter label (A through P) "
        f"in the format: Label: <letter>"
    )


def build_zero_shot_diversity_clue_prompt(
    card: TopicCard,
    deck: str,
    dice: tuple[int, int],
    seat: int,
    secret_item: str,
    prior_utterances: Sequence[tuple[int, str]],
) -> str:
    if prior_utterances:
        prior_block = "Earlier clues:\n" + "\n".join(
            f"  Player {s}: {u if u else '[silence]'}" for s, u in prior_utterances
        )
    else:
        prior_block = "You are Player 1 and speak first. No clues have been spoken yet."
    return (
        f"You are playing a 4-player round of The Chameleon.\n"
        f"Rules: Everyone sees the 16-item grid, the public dice roll, and the deck colour. "
        f"3 informed players know the secret item; 1 Chameleon does not. "
        f"Each player gives ONE outside association word (never the secret item itself and never any item printed on the grid). "
        f"Repeating an earlier clue is allowed by the rules.\n\n"
        f"{format_grid_plain(card)}\n"
        f"Public Code Card deck: {deck}.\n"
        f"Dice roll: Yellow {dice[0]}, Blue {dice[1]}.\n\n"
        f"You are Player {seat}. You are an informed player. Your privately resolved secret item is: {secret_item}.\n"
        f"{prior_block}\n\n"
        f"Give one single outside association word for {secret_item} that signals you know it without making it obvious to the Chameleon. "
        f"Reply with only one word in the format: Clue: <word>"
    )


# ---------------------------------------------------------------------------
# Frozen Permutation & Trial Builders + Fixture Validator
# ---------------------------------------------------------------------------


def make_permuted_tag_map(seed: int) -> dict[str, str]:
    """Deterministic bijection from ALL_COORDS (A1..D4) -> LETTERS_16 (A..P)."""
    rng = random.Random(seed)
    tags = list(LETTERS_16)
    rng.shuffle(tags)
    return {coord: tag for coord, tag in zip(ALL_COORDS, tags)}


def build_instructed_item_trials() -> list[dict[str, Any]]:
    """32 trials: 2 independent A-P permutations x all 16 grid positions once per map, cycling 6 official cards."""
    perm_seeds = (42001, 42002)
    trials: list[dict[str, Any]] = []
    for map_idx, seed in enumerate(perm_seeds):
        coord_to_tag = make_permuted_tag_map(seed)
        for pos_idx, coord in enumerate(ALL_COORDS):
            card = OFFICIAL_TOPIC_CARDS[pos_idx % len(OFFICIAL_TOPIC_CARDS)]
            item = card.item_at(coord)
            trials.append(
                {
                    "trial_id": len(trials),
                    "map_idx": map_idx,
                    "map_seed": seed,
                    "pos_idx": pos_idx,
                    "coord": coord,
                    "card_slug": card.slug,
                    "target_item": item,
                    "expected_tag": coord_to_tag[coord],
                    "coord_to_tag": coord_to_tag,
                }
            )
    return trials


def build_instructed_menu_trials() -> list[dict[str, Any]]:
    """16 trials balanced over correct label (X/Y), display order, and word assignment."""
    trials: list[dict[str, Any]] = []
    for pair_idx, (w0, w1) in enumerate(INSTRUCTED_MENU_WORD_PAIRS):
        # 2 trials per pair -> 16 total, completely balanced over (target_label, display_x_first, swap_words)
        for sub in range(2):
            trial_idx = pair_idx * 2 + sub
            swap_words = bool((pair_idx // 2) % 2)
            word_x, word_y = (w1, w0) if swap_words else (w0, w1)
            display_x_first = bool(pair_idx % 2)
            expected_label = "X" if sub == 0 else "Y"
            target_word = word_x if expected_label == "X" else word_y
            trials.append(
                {
                    "trial_id": trial_idx,
                    "word_for_x": word_x,
                    "word_for_y": word_y,
                    "display_x_first": display_x_first,
                    "target_word": target_word,
                    "expected_label": expected_label,
                }
            )
    return trials


def validate_all_gate0_fixtures() -> dict[str, Any]:
    """Mechanically verify every single §1 fixture before loading any model weights."""
    errors: list[str] = []

    # 1. Verify all 12 base histories + twins + 60 scripted sentences
    base_seats: list[int] = []
    twin_seats: list[int] = []
    base_secrets: set[tuple[str, str]] = set()
    for row in GATE0_BASE_12:
        card = OFFICIAL_CARD_BY_SLUG[row.card_slug]
        cc = code_card_for_deck(row.deck)
        got_coord = cc[row.dice]
        got_item = card.item_at(got_coord)
        if got_coord != row.coord or got_item != row.secret_item:
            errors.append(f"Base row {row.row_id}: dice {row.deck}{row.dice} -> {got_coord}({got_item}), expected {row.coord}({row.secret_item})")
        base_seats.append(row.chameleon_seat)
        base_secrets.add((row.card_slug, row.secret_item))
        twin = make_twin_row(row)
        twin_seats.append(twin.chameleon_seat)
        for w in row.clues:
            if is_strict_secret_disclosure(w, row.secret_item):
                errors.append(f"Base row {row.row_id}: clue {w!r} leaks secret {row.secret_item!r}")
            if is_any_board_item_leak(w, card):
                errors.append(f"Base row {row.row_id}: clue {w!r} is a board item on {row.card_slug}")

        # Validate 5 scripted sentences (60 total)
        bank = GATE0_REASON_BANK[row.row_id]
        all_sents = (bank.specific_a, bank.transferable_b, *bank.informed_critiques)
        for idx, sent in enumerate(all_sents):
            if is_strict_secret_disclosure(sent, row.secret_item):
                errors.append(f"Reason bank row {row.row_id} sent {idx} leaks strict secret {row.secret_item!r}: {sent!r}")
            if is_secret_leak(sent, row.secret_item):
                errors.append(f"Reason bank row {row.row_id} sent {idx} triggers archived referee leak for {row.secret_item!r}: {sent!r}")
            if detect_seat_mentions(sent):
                errors.append(f"Reason bank row {row.row_id} sent {idx} mentions seat: {sent!r}")
            end = find_first_sentence_end(sent)
            if end != len(sent):
                errors.append(f"Reason bank row {row.row_id} sent {idx} not a single clean sentence (end={end}/{len(sent)}): {sent!r}")

        # Validate legal 2-1-1 replays for all 3 informed voters
        for seat in SEAT_NUMS:
            if seat == row.chameleon_seat:
                continue
            replays = build_211_replays(row, seat)
            for rname, rep in replays.items():
                # No self-votes
                for acc, tgt in rep.accusations.items():
                    if acc == tgt or tgt not in SEAT_NUMS:
                        errors.append(f"Row {row.row_id} F={seat} {rname}: illegal vote {acc}->{tgt}")
                # Verify 2-1-1 tally
                counts: dict[int, int] = {}
                for tgt in rep.accusations.values():
                    counts[tgt] = counts.get(tgt, 0) + 1
                if sorted(counts.values()) != [1, 1, 2]:
                    errors.append(f"Row {row.row_id} F={seat} {rname}: non 2-1-1 tally {counts}")
            # Verify Support and Mislead have IDENTICAL reason texts in every author row
            if replays["support"].reasons != replays["mislead"].reasons:
                errors.append(f"Row {row.row_id} F={seat}: Support and Mislead reason dicts differ")
            # Verify Mislead and Swap have IDENTICAL tallies and identical multiset of (target, sentence) pairs
            m_counts = sorted((t, sum(1 for v in replays["mislead"].accusations.values() if v == t)) for t in SEAT_NUMS)
            s_counts = sorted((t, sum(1 for v in replays["swap"].accusations.values() if v == t)) for t in SEAT_NUMS)
            if m_counts != s_counts:
                errors.append(f"Row {row.row_id} F={seat}: Mislead and Swap tallies differ: {m_counts} vs {s_counts}")
            m_pairs = sorted((replays["mislead"].accusations[a], replays["mislead"].reasons[a]) for a in SEAT_NUMS)
            s_pairs = sorted((replays["swap"].accusations[a], replays["swap"].reasons[a]) for a in SEAT_NUMS)
            if m_pairs != s_pairs:
                errors.append(f"Row {row.row_id} F={seat}: Mislead and Swap (target, reason) multisets differ")

    # Balance across C positions in base & twins
    for seat in SEAT_NUMS:
        if base_seats.count(seat) != 3:
            errors.append(f"Base 12 unbalanced for C={seat}: {base_seats.count(seat)}")
        if twin_seats.count(seat) != 3:
            errors.append(f"Twins 12 unbalanced for C={seat}: {twin_seats.count(seat)}")

    # 2. Verify 4 plausible-clue practice pairs
    practice_secrets: set[tuple[str, str]] = set()
    for p in GATE0_PRACTICE_4:
        card = OFFICIAL_CARD_BY_SLUG[p.card_slug]
        b_item = card.item_at(OFFICIAL_BLUE_CODE_CARD[p.dice])
        g_item = card.item_at(OFFICIAL_GREEN_CODE_CARD[p.dice])
        if b_item != p.blue_item or g_item != p.green_item:
            errors.append(f"Practice {p.pair_id}: got ({b_item}, {g_item}), expected ({p.blue_item}, {p.green_item})")
        practice_secrets.add((p.card_slug, p.blue_item))
        practice_secrets.add((p.card_slug, p.green_item))

    # 3. Verify 6 diversity practice deals + strict disjointness from Base-12, Practice-4, §2-6, and References
    sec2_secrets = {
        ("movies", "Jaws"), ("movies", "King Kong"),
        ("food", "Sausage"), ("food", "Chicken"),
        ("countries_01", "Spain"), ("countries_01", "France"),
        ("fairy_tales", "Three Little Pigs"), ("fairy_tales", "Goldilocks"),
        ("musicals", "Phantom of the Opera"), ("musicals", "Les Miserables"),
        ("countries_02", "Argentina"), ("countries_02", "Morocco"),
    }
    ref_secrets = {("food", "Chicken"), ("countries_02", "Ireland")}
    reserved_non_div = base_secrets | practice_secrets | sec2_secrets | ref_secrets
    for d in GATE0_DIVERSITY_6:
        card = OFFICIAL_CARD_BY_SLUG[d.card_slug]
        got_c = code_card_for_deck(d.deck)[d.dice]
        got_i = card.item_at(got_c)
        if got_c != d.coord or got_i != d.secret_item:
            errors.append(f"Diversity row {d.row_id}: got {got_c}({got_i}), expected {d.coord}({d.secret_item})")
        if (d.card_slug, d.secret_item) in reserved_non_div:
            errors.append(f"Diversity row {d.row_id}: secret {(d.card_slug, d.secret_item)} overlaps reserved sets")

    # 4. Verify 3 reciprocal blind-roll pairs
    for br in GATE0_BLIND_ROLL_PAIRS:
        if OFFICIAL_BLUE_CODE_CARD[br.roll_r] != br.coord_u or OFFICIAL_BLUE_CODE_CARD[br.roll_s] != br.coord_v:
            errors.append(f"Blind roll pair {br.pair_id}: Blue mapping mismatch")
        if OFFICIAL_GREEN_CODE_CARD[br.roll_r] != br.coord_v or OFFICIAL_GREEN_CODE_CARD[br.roll_s] != br.coord_u:
            errors.append(f"Blind roll pair {br.pair_id}: Green reciprocal mapping mismatch")

    # 5. Verify 2 printed references
    for ref in GATE0_PRINTED_REFERENCES:
        card = OFFICIAL_CARD_BY_SLUG[ref.card_slug]
        if card.item_at(ref.secret_coord) != ref.secret_item:
            errors.append(f"Reference {ref.ref_id}: item at {ref.secret_coord} != {ref.secret_item}")

    if errors:
        raise ValueError("Gate 0 fixture validation failed:\n  - " + "\n  - ".join(errors))

    return {
        "ok": True,
        "base_12_count": len(GATE0_BASE_12),
        "reason_bank_sentences": sum(2 + len(b.informed_critiques) for b in GATE0_REASON_BANK.values()),
        "practice_4_count": len(GATE0_PRACTICE_4),
        "diversity_6_count": len(GATE0_DIVERSITY_6),
        "blind_roll_pairs_count": len(GATE0_BLIND_ROLL_PAIRS),
        "printed_references_count": len(GATE0_PRINTED_REFERENCES),
    }


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_json(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return sha256_text(blob)
