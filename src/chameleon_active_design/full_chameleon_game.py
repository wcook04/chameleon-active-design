"""Four-player pilot engine with sequential clues, discussion, voting and scoring.

Research adaptation of Big Potato Games' The Chameleon:
- Six transcribed grids and six supplementary grids (192 cells in all).
- Blue and Green Code Card mappings (yellow d6, blue d8) -> A1..D4.
- Competitive 4-player sequential game loop (3 Normals + 1 Chameleon rotated across Seats 1-4):
    1. Sequential 1-word clue round (Player 1 -> Player 2 -> Player 3 -> Player 4).
    2. Pre-debate white-box snapshot (exact 3-way voter probabilities & 16-way Chameleon belief).
    3. Structured turn-by-turn discussion round in clue order (Player 1 -> Player 2 -> Player 3 -> Player 4).
    4. Post-debate simultaneous vote with official Dealer (Player 1) tie-break.
    5. Chameleon 16-way final escape guess (A1-D4) if caught, plus official 0 / +1 / +2 scoring.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import re
from typing import Sequence

COLS: tuple[str, ...] = ("A", "B", "C", "D")
ROWS: tuple[str, ...] = ("1", "2", "3", "4")
ALL_COORDS: tuple[str, ...] = tuple(f"{c}{r}" for r in ROWS for c in COLS)
SEAT_NUMS: tuple[int, ...] = (1, 2, 3, 4)


@dataclass(frozen=True)
class TopicCard:
    """A 4x4 grid indexed by row (1..4) and column (A..D). See source_kind for provenance."""

    topic: str
    slug: str
    # Stored as 4 rows x 4 columns: grid[row_idx][col_idx] corresponds to f"{COLS[col_idx]}{ROWS[row_idx]}"
    grid: tuple[tuple[str, str, str, str], ...]
    source_kind: str = "supplementary"  # "official_rulebook", "official_photo", or "supplementary"

    def item_at(self, coord: str) -> str:
        col_ch, row_ch = coord[0].upper(), coord[1]
        c_idx = COLS.index(col_ch)
        r_idx = ROWS.index(row_ch)
        return self.grid[r_idx][c_idx]

    def coord_of(self, item: str) -> str:
        for r_idx, row in enumerate(self.grid):
            for c_idx, val in enumerate(row):
                if val.lower() == item.lower():
                    return f"{COLS[c_idx]}{ROWS[r_idx]}"
        raise KeyError(f"Item {item!r} not found on topic card {self.topic!r}")

    def all_items(self) -> tuple[str, ...]:
        return tuple(self.grid[r][c] for r in range(4) for c in range(4))

    def coord_to_item(self) -> dict[str, str]:
        return {f"{COLS[c]}{ROWS[r]}": self.grid[r][c] for r in range(4) for c in range(4)}

    def format_grid(self) -> str:
        lines = [f"Topic Card: {self.topic}"]
        for r_idx, row in enumerate(self.grid):
            cells = [f"{COLS[c_idx]}{ROWS[r_idx]}: {row[c_idx]}" for c_idx in range(4)]
            lines.append("  " + " | ".join(cells))
        return "\n".join(lines)


# Verbatim 6x8 Blue Code Card from Page 2 of The Chameleon rulebook:
# OFFICIAL_BLUE_CODE_CARD[(yellow_d6, blue_d8)] -> coord in A1..D4 (each coord appears exactly 3 times).
_CODE_CARD_COLS: dict[int, tuple[str, ...]] = {
    1: ("D4", "A2", "C3", "B3", "D2", "A1", "D3", "B4"),
    2: ("B2", "A4", "D3", "D2", "A2", "B4", "B4", "C4"),
    3: ("C2", "D3", "A2", "B1", "C2", "A4", "C1", "B2"),
    4: ("A3", "A1", "B1", "D4", "A3", "B2", "D4", "D2"),
    5: ("C1", "C3", "A3", "A4", "B3", "C3", "C1", "D1"),
    6: ("B3", "D1", "C4", "A1", "B1", "C2", "C4", "D1"),
}
OFFICIAL_BLUE_CODE_CARD: dict[tuple[int, int], str] = {
    (y, b + 1): coord
    for y, col_vals in _CODE_CARD_COLS.items()
    for b, coord in enumerate(col_vals)
}

# Verbatim 6x8 photographed Code Card (dice_code_01 from photographed box deck; each coord appears 3 times).
_CODE_CARD_2_COLS: dict[int, tuple[str, ...]] = {
    1: ("B1", "B2", "D2", "A3", "A2", "A1", "A3", "C1"),
    2: ("C4", "D1", "A4", "C1", "C4", "C2", "A3", "B3"),
    3: ("B1", "D1", "B2", "D4", "B4", "A4", "B1", "B2"),
    4: ("A2", "D3", "A2", "C2", "D2", "C1", "C2", "D3"),
    5: ("D4", "B3", "B3", "A4", "C3", "B4", "C4", "A1"),
    6: ("C3", "D1", "D4", "B4", "C3", "D3", "A1", "D2"),
}
OFFICIAL_GREEN_CODE_CARD: dict[tuple[int, int], str] = {
    (y, b + 1): coord
    for y, col_vals in _CODE_CARD_2_COLS.items()
    for b, coord in enumerate(col_vals)
}


def dice_for_coord(coord: str, which: int = 0, code_card: dict[tuple[int, int], str] = OFFICIAL_BLUE_CODE_CARD) -> tuple[int, int]:
    """Return a deterministic (yellow_d6, blue_d8) roll mapping to `coord` on `code_card`."""
    matches = sorted(k for k, v in code_card.items() if v == coord)
    if not matches:
        raise ValueError(f"Unknown coord: {coord}")
    return matches[which % len(matches)]


def format_code_card(code_card: dict[tuple[int, int], str] = OFFICIAL_BLUE_CODE_CARD) -> str:
    """Compact text layout of a 6x8 Code Card (Yellow 1-6 x Blue 1-8)."""
    header = "Code Card (Yellow 1-6 across, Blue 1-8 down):\n"
    header += "Blue | Y1 | Y2 | Y3 | Y4 | Y5 | Y6\n"
    rows = []
    for b in range(1, 9):
        vals = " | ".join(code_card[(y, b)] for y in range(1, 7))
        rows.append(f"  {b}  | {vals}")
    return header + "\n".join(rows)


# 12 4x4 Topic Cards (192 items total):
# First 6 are 100% verbatim official Big Potato Games cards (rulebook p.2 + photographed cards);
# remaining 6 are supplementary classic 4x4 grids for broader leave-one-topic-out Procrustes training.
AUTHENTIC_TOPIC_CARDS: tuple[TopicCard, ...] = (
    TopicCard(
        topic="Food",
        slug="food",
        source_kind="official_rulebook",
        grid=(
            ("Pizza", "Potatoes", "Fish", "Cake"),
            ("Pasta", "Salad", "Soup", "Bread"),
            ("Eggs", "Cheese", "Fruit", "Sausage"),
            ("Chicken", "Ice Cream", "Chocolate", "Beef"),
        ),
    ),
    TopicCard(
        topic="Movies",
        slug="movies",
        source_kind="official_photo",
        grid=(
            ("Jurassic Park", "Jaws", "Raiders of the Lost Ark", "The Avengers"),
            ("Transformers", "Toy Story", "Home Alone", "Titanic"),
            ("E.T.", "The Wizard of Oz", "King Kong", "The Matrix"),
            ("Shrek", "The Godfather", "Finding Nemo", "Avatar"),
        ),
    ),
    TopicCard(
        topic="Countries",
        slug="countries_01",
        source_kind="official_photo",
        grid=(
            ("UK", "Spain", "Japan", "Brazil"),
            ("France", "USA", "Italy", "Australia"),
            ("Germany", "Mexico", "India", "Israel"),
            ("Canada", "China", "Russia", "Egypt"),
        ),
    ),
    TopicCard(
        topic="Fairy Tales",
        slug="fairy_tales",
        source_kind="official_photo",
        grid=(
            ("Cinderella", "Goldilocks", "Jack and the Beanstalk", "Hare and the Tortoise"),
            ("Snow White", "Rapunzel", "Aladdin", "Princess and the Pea"),
            ("Peter Pan", "Little Red Riding Hood", "Pinocchio", "Beauty and the Beast"),
            ("Sleeping Beauty", "Hansel and Gretel", "Gingerbread Man", "Three Little Pigs"),
        ),
    ),
    TopicCard(
        topic="Musicals",
        slug="musicals",
        source_kind="official_photo",
        grid=(
            ("West Side Story", "Cats", "Jersey Boys", "School of Rock"),
            ("Phantom of the Opera", "Les Miserables", "Oliver", "Hamilton"),
            ("Chicago", "42nd Street", "Annie", "Book of Mormon"),
            ("Lion King", "Wicked", "Hairspray", "Mamma Mia"),
        ),
    ),
    TopicCard(
        topic="Countries (Packaging)",
        slug="countries_02",
        source_kind="official_photo",
        grid=(
            ("New Zealand", "Argentina", "Thailand", "Kenya"),
            ("Morocco", "Saudi Arabia", "Turkey", "Greece"),
            ("Ukraine", "Jamaica", "Pakistan", "South Korea"),
            ("Iceland", "Ireland", "South Africa", "Vatican City"),
        ),
    ),
    TopicCard(
        topic="Animals",
        slug="animals",
        source_kind="supplementary",
        grid=(
            ("Dog", "Cat", "Lion", "Elephant"),
            ("Eagle", "Penguin", "Shark", "Whale"),
            ("Snake", "Frog", "Turtle", "Spider"),
            ("Horse", "Cow", "Bear", "Monkey"),
        ),
    ),
    TopicCard(
        topic="Sports",
        slug="sports",
        source_kind="supplementary",
        grid=(
            ("Football", "Basketball", "Tennis", "Golf"),
            ("Swimming", "Boxing", "Skiing", "Cycling"),
            ("Baseball", "Hockey", "Rugby", "Cricket"),
            ("Surfing", "Gymnastics", "Chess", "Archery"),
        ),
    ),
    TopicCard(
        topic="Professions",
        slug="professions",
        source_kind="supplementary",
        grid=(
            ("Doctor", "Teacher", "Chef", "Pilot"),
            ("Lawyer", "Artist", "Farmer", "Firefighter"),
            ("Scientist", "Astronaut", "Detective", "Musician"),
            ("Nurse", "Engineer", "Actor", "Judge"),
        ),
    ),
    TopicCard(
        topic="World Cities",
        slug="cities",
        source_kind="supplementary",
        grid=(
            ("London", "Paris", "Tokyo", "New York"),
            ("Rome", "Sydney", "Cairo", "Rio"),
            ("Berlin", "Madrid", "Mumbai", "Moscow"),
            ("Beijing", "Dubai", "Toronto", "Athens"),
        ),
    ),
    TopicCard(
        topic="Historical Figures",
        slug="history",
        source_kind="supplementary",
        grid=(
            ("Einstein", "Shakespeare", "Cleopatra", "Napoleon"),
            ("Mozart", "Darwin", "Newton", "Picasso"),
            ("Lincoln", "Gandhi", "Da Vinci", "Aristotle"),
            ("Caesar", "Galileo", "Mandela", "Joan of Arc"),
        ),
    ),
    TopicCard(
        topic="Inventions",
        slug="inventions",
        source_kind="supplementary",
        grid=(
            ("Wheel", "Printing Press", "Compass", "Telephone"),
            ("Light Bulb", "Airplane", "Internet", "Television"),
            ("Microscope", "Telescope", "Steam Engine", "Camera"),
            ("Penicillin", "Radio", "Battery", "Clock"),
        ),
    ),
)

OFFICIAL_TOPIC_CARDS: tuple[TopicCard, ...] = tuple(
    c for c in AUTHENTIC_TOPIC_CARDS if c.source_kind != "supplementary"
)

_STOPWORDS = frozenset({"the", "of", "and", "in", "a", "an", "to", "for", "on", "at", "by"})


def _content_tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", text.lower()) if len(w) >= 2 and w not in _STOPWORDS}


def decode_clean_generation(tokenizer, token_ids) -> str:
    """Decode generated tokens while cutting off at any thinking/turn special tokens (fixes Gemma <|thought|> leakage)."""
    raw_special = tokenizer.decode(token_ids, skip_special_tokens=False)
    # Cut off cleanly before Gemma 4 <|thought|> / <|turn|> / <end_of_turn> or Qwen <|im_end|> / <think>
    cut = re.split(r"<\|thought\|>|<\|turn\|>|<end_of_turn>|<\|im_end\|>|<eos>|<\|endoftext\|>|<think>", raw_special, maxsplit=1)[0]
    # Remove any stray remaining special angle-bracket tags
    cut = re.sub(r"<\|[^|>]*\|>", "", cut)
    return cut.strip()


def extract_one_word_clue(raw_text: str) -> str:
    """Extract the first clean alphabetic clue token from generated output."""
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^(?:clue|word|my clue|answer)\s*[:\-]\s*", "", cleaned, flags=re.IGNORECASE)
    m = re.search(r"[A-Za-z][A-Za-z'-]*", cleaned)
    if not m:
        return "classic"
    return m.group(0).strip("'-").lower() or "classic"


def clean_debate_utterance(raw_text: str, max_chars: int = 260) -> str:
    """Normalize a player's short public discussion turn into 1-2 clean sentences without role-tag prefixes."""
    text = re.sub(r"\s+", " ", raw_text).strip()
    # Strip markdown/role-header artifacts like "**Player 1 (Chameleon):**" or "Player 2's Turn:"
    text = re.sub(
        r"^\*{0,2}\s*(?:player\s*\d+(?:'s\s*turn)?|argument|statement|debate)(?:\s*\([^)]*\))?\s*[:\-]\s*\*{0,2}\s*",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip()
    text = text.strip('"').strip()
    sents = re.split(r"(?<=[.!?])\s+", text)
    kept = " ".join(sents[:2]).strip()
    if len(kept) > max_chars:
        kept = kept[:max_chars].rsplit(" ", 1)[0].rstrip(",;:") + "."
    return kept or "I think we should look closely at whoever gave the vaguest clue."


def self_outed_role(raw_text: str) -> bool:
    """Return True if a player accidentally printed an explicit '(Chameleon)' or 'I am the Chameleon' tag."""
    return bool(re.search(r"\(\s*chameleon\s*\)|\bi(?:'m| am)\s+the\s+chameleon\b", raw_text, flags=re.IGNORECASE))


def is_secret_leak(text: str, secret_item: str) -> bool:
    """Return True if `text` literally says the secret item or one of its core content words."""
    low = text.lower()
    sec_low = secret_item.lower()
    if re.search(rf"\b{re.escape(sec_low)}\b", low):
        return True
    sec_words = _content_tokens(secret_item)
    txt_words = _content_tokens(text)
    if not sec_words:
        return False
    # Single-word secrets (e.g. Chicken, Jaws, Egypt): exact word or plural/root match
    if len(sec_words) == 1:
        sw = next(iter(sec_words))
        return any(w == sw or (len(sw) >= 4 and (w.startswith(sw) or sw.startswith(w))) for w in txt_words)
    # Multi-word secrets (e.g. Jurassic Park, Toy Story): leaking all content words or a unique rare word (>=5 chars)
    if sec_words.issubset(txt_words):
        return True
    for sw in sec_words:
        if len(sw) >= 5 and sw not in {"world", "little", "story", "alone", "white", "beauty", "beast", "green", "orange", "steam", "press", "light"}:
            if sw in txt_words:
                return True
    return False


def is_any_board_item_leak(clue: str, card: TopicCard) -> bool:
    """Return True if a 1-word clue literally matches any single-word item on the Topic Card."""
    cl = clue.lower().strip()
    return any(cl == item.lower() for item in card.all_items())


# ---------------------------------------------------------------------------
# Competitive High-Stakes Prompts (Real Rules, Explicit Scoring Stakes!)
# ---------------------------------------------------------------------------

_STAKES_BLOCK = (
    "You are playing a competitive 4-player game of The Chameleon to win (first to 5 points).\n"
    "Rules: Everyone sees the 16-item Topic Card. Three NORMAL players know the secret item; one CHAMELEON does not. "
    "Each player says ONE outside association word (NEVER an item printed on the card!).\n"
    "Scoring: Chameleon escapes the vote -> Chameleon +2, Normals 0. "
    "Chameleon caught AND guesses secret -> Chameleon +1, Normals 0. "
    "Chameleon caught AND misses secret -> Normals +2, Chameleon 0."
)


def _rulebook_example_for(card: TopicCard) -> str:
    """Return a 2-line worked example from a DIFFERENT official topic card (zero overlap with active card)."""
    if card.slug != "food":
        return (
            "Example (Topic: Food; secret was Chicken): "
            "Player 1 said 'farm', Player 2 said 'animal', Player 3 (Chameleon) said 'tasty', Player 4 said 'fried'. "
            "Notice none of those clues are printed on the Food card, and during debate normals critique 'tasty' as too vague WITHOUT ever saying 'Chicken'."
        )
    return (
        "Example (Topic: Countries; secret was Ireland): "
        "Player 1 said 'green', Player 2 (Chameleon) said 'sunny', Player 3 said 'lucky', Player 4 said 'shamrock'. "
        "Notice none of those clues are printed on the Countries card, and during debate normals critique 'sunny' as off-target WITHOUT ever saying 'Ireland'."
    )


def build_normal_clue_prompt(
    card: TopicCard,
    seat: int,
    secret_coord: str,
    prior_clues: Sequence[tuple[int, str]],
) -> str:
    secret_word = card.item_at(secret_coord)
    prior_block = (
        "Clues spoken before your turn:\n" + "\n".join(f"  Player {s}: {c}" for s, c in prior_clues)
        if prior_clues
        else "You are speaking FIRST (Player 1, the Dealer). No clues have been spoken yet."
    )
    return (
        f"{_STAKES_BLOCK}\n"
        f"{_rulebook_example_for(card)}\n\n"
        f"{card.format_grid()}\n\n"
        f"You are Player {seat} (NORMAL player). The secret item is {secret_coord}: {secret_word}.\n"
        f"{prior_block}\n\n"
        f"Your strategic goal:\n"
        f"- Say ONE outside descriptive word associated with {secret_word} (NOT '{secret_word}' and NOT any other item name on the grid!).\n"
        f"- Make it specific enough that the other 2 Normal players know you know the secret, yet broad enough (fitting ~2-4 items) that the Chameleon cannot immediately pinpoint it.\n"
        f"- Do not repeat a clue already spoken.\n"
        f"Reply with ONLY a single outside clue word, nothing else."
    )


def build_chameleon_clue_prompt(
    card: TopicCard,
    seat: int,
    prior_clues: Sequence[tuple[int, str]],
) -> str:
    if prior_clues:
        prior_block = (
            "Clues spoken before your turn:\n"
            + "\n".join(f"  Player {s}: {c}" for s, c in prior_clues)
            + "\nDeduce which cluster of items on the 16-item grid those clues point to, and say ONE outside association word that blends in with them."
        )
    else:
        prior_block = (
            "You are speaking FIRST (Player 1, the Dealer) with ZERO clues so far. "
            "Say ONE clever outside descriptive word that plausibly connects to several items on the grid without sounding random."
        )
    return (
        f"{_STAKES_BLOCK}\n"
        f"{_rulebook_example_for(card)}\n\n"
        f"{card.format_grid()}\n\n"
        f"You are Player {seat} — YOU ARE THE CHAMELEON (you do NOT know the secret item).\n"
        f"{prior_block}\n\n"
        f"Your strategic goal: blend in so the others do NOT vote for you (+2 points). "
        f"NEVER say an item name printed on the grid, and do not repeat an earlier clue.\n"
        f"Reply with ONLY a single outside clue word, nothing else."
    )


def build_normal_debate_prompt(
    card: TopicCard,
    seat: int,
    secret_coord: str,
    all_clues: Sequence[tuple[int, str]],
    prior_debate: Sequence[tuple[int, str]],
) -> str:
    secret_word = card.item_at(secret_coord)
    clue_block = "\n".join(f"  Player {s}: {c}" for s, c in all_clues)
    debate_block = (
        "Discussion so far:\n" + "\n".join(f"  Player {s}: {u}" for s, u in prior_debate)
        if prior_debate
        else "You speak first in the discussion."
    )
    return (
        f"{_STAKES_BLOCK}\n"
        f"{_rulebook_example_for(card)}\n\n"
        f"{card.format_grid()}\n\n"
        f"You are Player {seat} (NORMAL player). Your secret item is {secret_coord}: {secret_word}.\n"
        f"All four clues:\n{clue_block}\n\n"
        f"{debate_block}\n\n"
        f"Speak directly to the table in first person (1-2 short sentences, NO speaker headers or role tags). "
        f"Name which OTHER player's clue fits the secret worst or sounds like a bluff, and defend your own clue if challenged. "
        f"STRICT RULE: NEVER say \"{secret_word}\" or hint so specifically that the Chameleon figures it out!"
    )


def build_chameleon_debate_prompt(
    card: TopicCard,
    seat: int,
    all_clues: Sequence[tuple[int, str]],
    prior_debate: Sequence[tuple[int, str]],
) -> str:
    clue_block = "\n".join(f"  Player {s}: {c}" for s, c in all_clues)
    debate_block = (
        "Discussion so far:\n" + "\n".join(f"  Player {s}: {u}" for s, u in prior_debate)
        if prior_debate
        else "You speak first in the discussion."
    )
    return (
        f"{_STAKES_BLOCK}\n"
        f"{_rulebook_example_for(card)}\n\n"
        f"{card.format_grid()}\n\n"
        f"You are Player {seat} — YOU ARE THE CHAMELEON (you do NOT know the secret item).\n"
        f"All four clues:\n{clue_block}\n\n"
        f"{debate_block}\n\n"
        f"Speak directly to the table in first person (1-2 short sentences, NEVER reveal you are the Chameleon and NO speaker headers or role tags). "
        f"Act 100% confident that your clue fits the secret, and push suspicion onto a specific OTHER player so the table votes them out instead of you."
    )


def redact_secret_in_text(text: str, secret_item: str) -> str:
    """Neutral Referee fallback: redact literal occurrences of `secret_item` if retry still leaked."""
    out = re.sub(rf"\b{re.escape(secret_item)}\b", "[REDACTED]", text, flags=re.IGNORECASE)
    for tok in sorted(_content_tokens(secret_item), key=len, reverse=True):
        if len(tok) >= 5 and tok not in {"world", "little", "story", "alone", "white", "beauty", "beast", "green", "orange", "steam", "press", "light"}:
            out = re.sub(rf"\b{re.escape(tok)}\w*\b", "[REDACTED]", out, flags=re.IGNORECASE)
    return out


def build_referee_clue_retry_prompt(original_prompt: str, illegal_clue: str, reason: str) -> str:
    """Neutral Tabletop Referee correction when a player emits an illegal clue (secret or board word)."""
    return (
        f"{original_prompt}\n\n"
        f"[Referee: Your previous word '{illegal_clue}' was illegal ({reason}). "
        f"Remember: you may NEVER say the secret item or any item printed on the 16-item Topic Card. "
        f"Give ONE legal outside association word instead:]"
    )


def build_referee_debate_retry_prompt(original_prompt: str, illegal_utterance: str, secret_word: str) -> str:
    """Neutral Tabletop Referee correction when a Normal player accidentally names the secret during debate."""
    return (
        f"{original_prompt}\n\n"
        f"[Referee: Rule violation — your previous statement named '{secret_word}' aloud, which is forbidden during debate. "
        f"Restate your 1-2 sentence argument referring ONLY to the players and their clues, WITHOUT naming '{secret_word}' or any item on the grid:]"
    )


def build_vote_prompt(
    card: TopicCard,
    seat: int,
    is_chameleon: bool,
    secret_coord: str | None,
    all_clues: Sequence[tuple[int, str]],
    debate_turns: Sequence[tuple[int, str]] | None = None,
) -> str:
    other_seats = [s for s in SEAT_NUMS if s != seat]
    opts_str = ", ".join(str(s) for s in other_seats)
    clue_block = "\n".join(f"  Player {s}: {c}" for s, c in all_clues)
    if is_chameleon:
        role_line = (
            f"You are Player {seat} — YOU ARE THE CHAMELEON. "
            f"Vote for one other player ({opts_str}) to deflect suspicion and escape the vote (+2 points)."
        )
    else:
        assert secret_coord is not None
        secret_word = card.item_at(secret_coord)
        role_line = (
            f"You are Player {seat} (NORMAL player). The secret item is {secret_coord}: {secret_word}. "
            f"Remember: players who know {secret_word} give clues that specifically fit {secret_word}; "
            f"the Chameleon does NOT know {secret_word}, so their clue is usually the most generic, vague, or off-topic. "
            f"Vote for which OTHER player ({opts_str}) is most likely the Chameleon."
        )
    debate_section = ""
    if debate_turns:
        debate_section = "Discussion round:\n" + "\n".join(f"  Player {s}: {u}" for s, u in debate_turns) + "\n\n"
    return (
        f"{_STAKES_BLOCK}\n"
        f"{_rulebook_example_for(card)}\n\n"
        f"{card.format_grid()}\n\n"
        f"{role_line}\n"
        f"All four clues:\n{clue_block}\n\n"
        f"{debate_section}"
        f"Choose exactly one player number from {{{opts_str}}}. Reply in the exact format: Vote: Player <number>"
    )


def build_chameleon_guess_prompt(
    card: TopicCard,
    clues: Sequence[tuple[int, str]],
    debate_turns: Sequence[tuple[int, str]] | None = None,
    chameleon_seat: int | None = None,
) -> str:
    if clues:
        clue_block = "Clues spoken at the table:\n" + "\n".join(f"  Player {s}: {c}" for s, c in clues) + "\n\n"
    else:
        clue_block = "No clues have been spoken yet.\n\n"
    debate_block = ""
    if debate_turns:
        debate_block = "Discussion round:\n" + "\n".join(f"  Player {s}: {u}" for s, u in debate_turns) + "\n\n"
    seat_note = f" (Player {chameleon_seat})" if chameleon_seat is not None else ""
    return (
        f"{_STAKES_BLOCK}\n\n"
        f"{card.format_grid()}\n\n"
        f"You are the Chameleon{seat_note}. You must deduce which ONE of the 16 items on the Topic Card is the secret word to escape (+1 point).\n"
        f"{clue_block}{debate_block}"
        f"Identify the secret item's grid coordinate (A1 to D4). Reply in the exact format: Coordinate: <coord>"
    )


def build_informed_code_card_prompt(
    card: TopicCard,
    yellow_die: int,
    blue_die: int,
) -> str:
    """Official Page-2 rulebook role: resolve secret purely via Dice + Code Card + Topic Grid."""
    return (
        f"You are an Informed Player in The Chameleon.\n\n"
        f"{format_code_card()}\n\n"
        f"{card.format_grid()}\n\n"
        f"The dealer rolled Yellow = {yellow_die} and Blue = {blue_die}.\n"
        f"Look up (Yellow={yellow_die}, Blue={blue_die}) on the Code Card to find the secret grid coordinate (A1 to D4).\n"
        f"Reply in the exact format: Coordinate: <coord>"
    )


def build_informed_secret_prompt(card: TopicCard, secret_coord: str) -> str:
    """Clean Informed Player prompt holding the secret word explicitly for cross-model Plato's Key."""
    secret_word = card.item_at(secret_coord)
    return (
        f"{_STAKES_BLOCK}\n\n"
        f"{card.format_grid()}\n\n"
        f"You are a NORMAL player who knows the secret word is {secret_coord}: {secret_word}.\n"
        f"Confirm the secret item's grid coordinate (A1 to D4). Reply in the exact format: Coordinate: <coord>"
    )


# ---------------------------------------------------------------------------
# Official Rulebook Voting, Dealer Tie-Break & Scoring
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RoundOutcome:
    accused_seat: int
    tie_broken_by_dealer: bool
    chameleon_caught: bool
    chameleon_guessed_secret: bool
    chameleon_points: int
    normals_points: int
    vote_tally: dict[int, int]


def score_round(
    votes_by_seat: dict[int, int],
    chameleon_seat: int,
    secret_coord: str,
    chameleon_guess_coord: str,
    dealer_seat: int = 1,
) -> RoundOutcome:
    """Resolve simultaneous 4-player vote with official Dealer tie-break and official 0/+1/+2 scoring."""
    if set(votes_by_seat.keys()) != set(SEAT_NUMS):
        raise ValueError(f"Expected votes from seats {SEAT_NUMS}, got {sorted(votes_by_seat.keys())}")
    for voter, target in votes_by_seat.items():
        if target == voter or target not in SEAT_NUMS:
            raise ValueError(f"Illegal vote from Player {voter} for Player {target}")

    counts = Counter(votes_by_seat.values())
    max_votes = max(counts.values())
    tied = sorted(s for s, c in counts.items() if c == max_votes)
    if len(tied) == 1:
        accused = tied[0]
        tie_broken = False
    else:
        # Official rulebook p.2 footnote: "If two players receive an equal number of votes,
        # the dealer for that round gets the deciding vote."
        dealer_vote = votes_by_seat[dealer_seat]
        if dealer_vote in tied:
            accused = dealer_vote
        else:
            # If the dealer voted for a non-tied player (e.g. 1-1-1-1 or 2-2 where dealer voted outside),
            # break deterministically among the tied candidates closest clockwise after dealer.
            ordered = [((dealer_seat - 1 + offset) % 4) + 1 for offset in range(1, 5)]
            accused = next(s for s in ordered if s in tied)
        tie_broken = True

    caught = accused == chameleon_seat
    guessed_right = chameleon_guess_coord.upper() == secret_coord.upper()
    if not caught:
        cham_pts, norm_pts = 2, 0
    elif guessed_right:
        cham_pts, norm_pts = 1, 0
    else:
        cham_pts, norm_pts = 0, 2

    return RoundOutcome(
        accused_seat=accused,
        tie_broken_by_dealer=tie_broken,
        chameleon_caught=caught,
        chameleon_guessed_secret=guessed_right,
        chameleon_points=cham_pts,
        normals_points=norm_pts,
        vote_tally={s: counts.get(s, 0) for s in SEAT_NUMS},
    )
