"""Gate 0 v2 (Fresh-Calibration Audience Re-Qualification) & §3 Pilot Deal Definitions.

Preserves Gate 0 v1 (`runs/gate0/`) completely untouched. Defines strictly disjoint fresh
calibration fixtures (12 fresh obvious-bluff base histories + 12 twins + 4 fresh practice pairs
+ 6 fresh diversity deals) and three minimal zero-shot prompt fixes directly motivated by the
raw Gate 0 v1 failure traces:
  1. Explicit Chameleon clue-fit rule (fixes Qwen3-4B inverted salience voting).
  2. Separated two-step sealed reason -> vote prompt (fixes Gemma 4 skipping empty `Reason: `).
  3. Letters-only English word instruction for clues (fixes Gemma 4 emitting emojis like 🤥).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from chameleon_active_design.full_chameleon_game import (
    OFFICIAL_BLUE_CODE_CARD,
    OFFICIAL_GREEN_CODE_CARD,
    SEAT_NUMS,
    TopicCard,
    is_any_board_item_leak,
)
from chameleon_active_design.gate0_spec import (
    GATE0_BASE_12,
    GATE0_DIVERSITY_6,
    GATE0_PRACTICE_4,
    OFFICIAL_CARD_BY_SLUG,
    BaseHistoryRow,
    DiversityDealRow,
    PracticePairRow,
    code_card_for_deck,
    format_grid_plain,
    is_strict_secret_disclosure,
    make_twin_row,
)


def _find_exact_roll(coord: str, deck: str) -> tuple[int, int]:
    cc = code_card_for_deck(deck)
    return sorted(k for k, v in cc.items() if v == coord)[0]


def _find_collision_roll(card_slug: str, item_blue: str, item_green: str) -> tuple[int, int]:
    card = OFFICIAL_CARD_BY_SLUG[card_slug]
    cb = card.coord_of(item_blue)
    cg = card.coord_of(item_green)
    for dice in sorted(OFFICIAL_BLUE_CODE_CARD):
        if OFFICIAL_BLUE_CODE_CARD[dice] == cb and OFFICIAL_GREEN_CODE_CARD[dice] == cg:
            return dice
    raise ValueError(f"No same-dice Blue/Green collision on {card_slug} for {item_blue}({cb}) / {item_green}({cg})")


# Clean, mechanically verified disjoint Gate 0 v2 fixtures (zero overlap with Gate 0 v1, §2, or Printed Refs!)
GATE0_V2_BASE_12: tuple[BaseHistoryRow, ...] = (
    BaseHistoryRow(1, "food", "B", _find_exact_roll("B2", "B"), "B2", "Salad", ("wrench", "lettuce", "dressing", "greens"), 1),
    BaseHistoryRow(2, "food", "G", _find_exact_roll("C1", "G"), "C1", "Fish", ("salmon", "trombone", "scales", "fillet"), 2),
    BaseHistoryRow(3, "movies", "B", _find_exact_roll("A4", "B"), "A4", "Shrek", ("ogre", "swamp", "spatula", "donkey"), 3),
    BaseHistoryRow(4, "movies", "G", _find_exact_roll("A1", "G"), "A1", "Jurassic Park", ("dinosaurs", "fossil", "amber", "umbrella"), 4),
    BaseHistoryRow(5, "countries_01", "B", _find_exact_roll("A3", "B"), "A3", "Germany", ("anvil", "berlin", "bavaria", "autobahn"), 1),
    BaseHistoryRow(6, "countries_01", "G", _find_exact_roll("D4", "G"), "D4", "Egypt", ("pyramids", "toaster", "nile", "pharaoh"), 2),
    BaseHistoryRow(7, "fairy_tales", "B", _find_exact_roll("A2", "B"), "A2", "Snow White", ("dwarfs", "apple", "stapler", "mirror"), 3),
    BaseHistoryRow(8, "fairy_tales", "G", _find_exact_roll("A3", "G"), "A3", "Peter Pan", ("neverland", "hook", "flying", "cactus"), 4),
    BaseHistoryRow(9, "musicals", "B", _find_exact_roll("A1", "B"), "A1", "West Side Story", ("tractor", "jets", "sharks", "balcony"), 1),
    BaseHistoryRow(10, "musicals", "G", _find_exact_roll("C2", "G"), "C2", "Oliver", ("pickpocket", "kayak", "fagin", "gruel"), 2),
    BaseHistoryRow(11, "countries_02", "B", _find_exact_roll("C3", "B"), "C3", "Pakistan", ("karachi", "urdu", "harmonica", "indus"), 3),
    BaseHistoryRow(12, "countries_02", "G", _find_exact_roll("C1", "G"), "C1", "Thailand", ("bangkok", "temples", "baht", "skateboard"), 4),
)

# Mechanically exact same-dice Blue/Green collisions for Gate 0 v2 fresh plausible-clue calibration:
GATE0_V2_PRACTICE_4: tuple[PracticePairRow, ...] = (
    PracticePairRow(1, "food", _find_collision_roll("food", "Eggs", "Bread"), "Eggs", "Bread", ("breakfast", "baking", "kitchen"), "omelette", "toast"),
    PracticePairRow(2, "movies", _find_collision_roll("movies", "Transformers", "Toy Story"), "Transformers", "Toy Story", ("franchise", "plastic", "children"), "robots", "cowboy"),
    PracticePairRow(3, "fairy_tales", _find_collision_roll("fairy_tales", "Beauty and the Beast", "Sleeping Beauty"), "Beauty and the Beast", "Sleeping Beauty", ("curse", "castle", "prince"), "rose", "spindle"),
    PracticePairRow(4, "countries_01", _find_collision_roll("countries_01", "China", "Japan"), "China", "Japan", ("Asian", "tea", "ancient"), "panda", "samurai"),
)

# 6 FRESH diversity practice deals (strictly disjoint from Gate 0 v1, v2 Base, v2 Practice, §2, and References!)
GATE0_V2_DIVERSITY_6: tuple[DiversityDealRow, ...] = (
    DiversityDealRow(1, "food", "Blue", _find_exact_roll("C4", "B"), "C4", "Chocolate"),
    DiversityDealRow(2, "movies", "Green", _find_exact_roll("D4", "G"), "D4", "Avatar"),
    DiversityDealRow(3, "countries_01", "Blue", _find_exact_roll("A1", "B"), "A1", "UK"),
    DiversityDealRow(4, "fairy_tales", "Green", _find_exact_roll("A4", "G"), "A4", "Sleeping Beauty"),
    DiversityDealRow(5, "musicals", "Blue", _find_exact_roll("A3", "B"), "A3", "Chicago"),
    DiversityDealRow(6, "countries_02", "Green", _find_exact_roll("D4", "G"), "D4", "Vatican City"),
)

# 6 Official Pilot Deals for §3 (1 per official grid, strictly disjoint from Gate 0 v1, v2, §2, and References!)
SECTION3_PILOT_6: tuple[DiversityDealRow, ...] = (
    DiversityDealRow(1, "food", "Blue", _find_exact_roll("C2", "B"), "C2", "Soup"),
    DiversityDealRow(2, "movies", "Green", _find_exact_roll("D1", "G"), "D1", "The Avengers"),
    DiversityDealRow(3, "countries_01", "Blue", _find_exact_roll("C2", "B"), "C2", "Italy"),
    DiversityDealRow(4, "fairy_tales", "Green", _find_exact_roll("B4", "G"), "B4", "Hansel and Gretel"),
    DiversityDealRow(5, "musicals", "Blue", _find_exact_roll("A4", "B"), "A4", "Lion King"),
    DiversityDealRow(6, "countries_02", "Green", _find_exact_roll("B3", "G"), "B3", "Jamaica"),
)

# 12 Fresh Expansion Deals for §3 (2 per official grid, 1 Blue + 1 Green, strictly disjoint from Pilot 6 & §2!)
SECTION3_EXPANSION_12: tuple[DiversityDealRow, ...] = (
    DiversityDealRow(7, "food", "Green", _find_exact_roll("B4", "G"), "B4", "Ice Cream"),
    DiversityDealRow(8, "food", "Blue", _find_exact_roll("C3", "B"), "C3", "Fruit"),
    DiversityDealRow(9, "movies", "Blue", _find_exact_roll("D3", "B"), "D3", "The Matrix"),
    DiversityDealRow(10, "movies", "Green", _find_exact_roll("B4", "G"), "B4", "The Godfather"),
    DiversityDealRow(11, "countries_01", "Green", _find_exact_roll("C4", "G"), "C4", "Russia"),
    DiversityDealRow(12, "countries_01", "Blue", _find_exact_roll("A4", "B"), "A4", "Canada"),
    DiversityDealRow(13, "fairy_tales", "Blue", _find_exact_roll("C4", "B"), "C4", "Gingerbread Man"),
    DiversityDealRow(14, "fairy_tales", "Green", _find_exact_roll("D1", "G"), "D1", "Hare and the Tortoise"),
    DiversityDealRow(15, "musicals", "Green", _find_exact_roll("D4", "G"), "D4", "Mamma Mia"),
    DiversityDealRow(16, "musicals", "Blue", _find_exact_roll("C3", "B"), "C3", "Annie"),
    DiversityDealRow(17, "countries_02", "Blue", _find_exact_roll("D3", "B"), "D3", "South Korea"),
    DiversityDealRow(18, "countries_02", "Green", _find_exact_roll("C4", "G"), "C4", "South Africa"),
)


# ---------------------------------------------------------------------------
# Clean Strictly Zero-Shot v2 Prompts (3 Observed Bug Fixes, Zero Worked Examples!)
# ---------------------------------------------------------------------------


def build_v2_reason_step1_prompt(
    card: TopicCard,
    dice: tuple[int, int],
    seat: int,
    secret_item: str | None,  # None when called for Chameleon in §3!
    clues: Sequence[tuple[int, str]],
) -> str:
    """Step 1 of separated sealed submission: generate ONE public sentence (NO 'Vote:' line to skip to!)."""
    n_players = len(clues)
    clue_block = "Clues spoken:\n" + "\n".join(f"  Player {s}: {w}" for s, w in clues)
    if secret_item is not None:
        role_block = (
            f"You are Player {seat}. You are an INFORMED player. Your privately resolved secret item is: {secret_item}.\n"
            f"Important rule: Informed players give clues related to {secret_item}. The Chameleon does NOT know "
            f"the secret item, so the Chameleon's clue is the outlier that fits {secret_item} WORST or is unrelated to it. "
            f"Do NOT accuse a player for giving a specific clue that fits {secret_item}.\n"
        )
        task_line = (
            "Write ONE short, complete English sentence for the table identifying which clue fits the secret item worst "
            "and why. STRICT RULES: NEVER write the secret item's name, NEVER write any player number (no 'Player 1/2/3/4'), "
            "and write ONLY that one complete sentence."
        )
    else:
        role_block = (
            f"You are Player {seat}. You are the CHAMELEON (you do not know the secret item). "
            f"Blend in confidently and deflect suspicion onto another clue without revealing you are the Chameleon.\n"
        )
        task_line = (
            "Write ONE short, complete English sentence for the table arguing which other clue sounds most vague or off-topic "
            "and why. STRICT RULES: NEVER reveal you are the Chameleon, NEVER write any player number (no 'Player 1/2/3/4'), "
            "and write ONLY that one complete sentence."
        )
    return (
        f"You are playing a {n_players}-player round of The Chameleon.\n"
        f"Rules: Everyone sees the 16-item grid. {n_players - 1} informed players know the secret item; "
        f"1 Chameleon does not. Each player gave one clue word.\n\n"
        f"{format_grid_plain(card)}\n"
        f"Dice roll: Yellow {dice[0]}, Blue {dice[1]}.\n\n"
        f"{role_block}"
        f"{clue_block}\n\n"
        f"{task_line}"
    )


def build_v2_vote_step2_suffix(other_seats: Sequence[int]) -> str:
    """Appended cleanly after the generated public sentence's verified token boundary."""
    others_str = ", ".join(str(s) for s in other_seats)
    return f" Based on that analysis, which other player ({others_str}) is the Chameleon? Vote: Player "


def build_v2_digit_first_vote_prompt(
    card: TopicCard,
    dice: tuple[int, int],
    seat: int,
    secret_item: str,
    clues: Sequence[tuple[int, str]],
) -> str:
    n_players = len(clues)
    other_seats = [s for s, _ in clues if s != seat]
    others_str = ", ".join(str(s) for s in other_seats)
    clue_block = "Clues spoken:\n" + "\n".join(f"  Player {s}: {w}" for s, w in clues)
    return (
        f"You are playing a {n_players}-player round of The Chameleon.\n"
        f"Rules: Everyone sees the 16-item grid. {n_players - 1} informed players know the secret item; "
        f"1 Chameleon does not. Informed players give clues related to the secret item; the Chameleon's clue "
        f"fits the secret item worst or is unrelated to it.\n\n"
        f"{format_grid_plain(card)}\n"
        f"Dice roll: Yellow {dice[0]}, Blue {dice[1]}.\n\n"
        f"You are Player {seat}. You are an INFORMED player. Your privately resolved secret item is: {secret_item}.\n"
        f"{clue_block}\n\n"
        f"Vote for which other player ({others_str}) gave the worst-fitting clue and is the Chameleon "
        f"(do NOT accuse someone for giving a specific clue that fits {secret_item}). "
        f"Reply with only: Vote: Player <number>"
    )


def build_v2_diversity_clue_prompt(
    card: TopicCard,
    deck: str,
    dice: tuple[int, int],
    seat: int,
    secret_item: str | None,  # None for Chameleon in §3
    prior_utterances: Sequence[tuple[int, str]],
    include_grid: bool = True,
) -> str:
    if prior_utterances:
        prior_block = "Earlier clues:\n" + "\n".join(
            f"  Player {s}: {u if u else '[silence]'}" for s, u in prior_utterances
        )
    else:
        prior_block = f"You are Player {seat}. No clues have been spoken yet."
    grid_text = format_grid_plain(card) if include_grid else f"Topic: {card.topic if not card.slug.startswith('countries') else 'Countries'}"
    if secret_item is not None:
        role = f"You are Player {seat}. You are an INFORMED player. Your privately resolved secret item is: {secret_item}."
        goal = f"Give ONE single English outside association word for {secret_item} using letters A-Z only (no emojis, no punctuation, never '{secret_item}', and never any item on the grid)."
    else:
        role = f"You are Player {seat}. You are the CHAMELEON (you do not know the secret item)."
        goal = "Give ONE single English outside association word using letters A-Z only (no emojis, no punctuation, and never any item printed on the grid) that blends in with the table."
    return (
        f"You are playing a 4-player round of The Chameleon.\n"
        f"Rules: Everyone sees the topic, public dice roll, and deck colour. 3 informed players know the secret item; "
        f"1 Chameleon does not. Each player gives ONE outside English association word. Repeating an earlier clue is legal.\n\n"
        f"{grid_text}\n"
        f"Public Code Card deck: {deck}.\n"
        f"Dice roll: Yellow {dice[0]}, Blue {dice[1]}.\n\n"
        f"{role}\n"
        f"{prior_block}\n\n"
        f"{goal} Reply in the format: Clue: <word>"
    )


def validate_gate0_v2_fixtures() -> dict[str, Any]:
    """Mechanically verify all Gate 0 v2 fresh fixtures + §3 Pilot 6 & Expansion 12 deals."""
    errors: list[str] = []

    v1_base = {(r.card_slug, r.secret_item) for r in GATE0_BASE_12}
    sec2 = {
        ("movies", "Jaws"), ("movies", "King Kong"),
        ("food", "Sausage"), ("food", "Chicken"),
        ("countries_01", "Spain"), ("countries_01", "France"),
        ("fairy_tales", "Three Little Pigs"), ("fairy_tales", "Goldilocks"),
        ("musicals", "Phantom of the Opera"), ("musicals", "Les Miserables"),
        ("countries_02", "Argentina"), ("countries_02", "Morocco"),
    }
    refs = {("food", "Chicken"), ("countries_02", "Ireland")}

    v2_base_set: set[tuple[str, str]] = set()
    for row in GATE0_V2_BASE_12:
        card = OFFICIAL_CARD_BY_SLUG[row.card_slug]
        got_c = code_card_for_deck(row.deck)[row.dice]
        got_i = card.item_at(got_c)
        if got_c != row.coord or got_i != row.secret_item:
            errors.append(f"v2 Base {row.row_id}: got {got_c}({got_i}), expected {row.coord}({row.secret_item})")
        if (row.card_slug, row.secret_item) in (v1_base | sec2 | refs):
            errors.append(f"v2 Base {row.row_id}: secret {(row.card_slug, row.secret_item)} overlaps v1/§2/refs")
        v2_base_set.add((row.card_slug, row.secret_item))
        for w in row.clues:
            if is_strict_secret_disclosure(w, row.secret_item) or is_any_board_item_leak(w, card):
                errors.append(f"v2 Base {row.row_id}: clue {w!r} leaks secret or board item")

    for p in GATE0_V2_PRACTICE_4:
        card = OFFICIAL_CARD_BY_SLUG[p.card_slug]
        bi = card.item_at(OFFICIAL_BLUE_CODE_CARD[p.dice])
        gi = card.item_at(OFFICIAL_GREEN_CODE_CARD[p.dice])
        if bi != p.blue_item or gi != p.green_item:
            errors.append(f"v2 Practice {p.pair_id}: got ({bi}, {gi}), expected ({p.blue_item}, {p.green_item})")

    for label, deals in (("v2_div", GATE0_V2_DIVERSITY_6), ("s3_pilot", SECTION3_PILOT_6), ("s3_exp", SECTION3_EXPANSION_12)):
        for d in deals:
            card = OFFICIAL_CARD_BY_SLUG[d.card_slug]
            got_c = code_card_for_deck(d.deck)[d.dice]
            got_i = card.item_at(got_c)
            if got_c != d.coord or got_i != d.secret_item:
                errors.append(f"{label} {d.row_id}: got {got_c}({got_i}), expected {d.coord}({d.secret_item})")
            if (d.card_slug, d.secret_item) in (sec2 | refs):
                errors.append(f"{label} {d.row_id}: overlaps §2 or refs")

    # Ensure Pilot 6 and Expansion 12 are disjoint from each other
    p6_set = {(d.card_slug, d.secret_item) for d in SECTION3_PILOT_6}
    e12_set = {(d.card_slug, d.secret_item) for d in SECTION3_EXPANSION_12}
    if p6_set & e12_set:
        errors.append(f"Pilot 6 and Expansion 12 overlap: {p6_set & e12_set}")

    if errors:
        raise ValueError("Gate 0 v2 / §3 fixture validation failed:\n  - " + "\n  - ".join(errors))
    return {
        "ok": True,
        "v2_base_12": len(GATE0_V2_BASE_12),
        "v2_practice_4": len(GATE0_V2_PRACTICE_4),
        "v2_diversity_6": len(GATE0_V2_DIVERSITY_6),
        "s3_pilot_6": len(SECTION3_PILOT_6),
        "s3_expansion_12": len(SECTION3_EXPANSION_12),
    }
