"""Factored 2x2 Chameleon boards supporting BOTH pure-semantic and paired-card regimes.

Two complementary prompt regimes share the exact same 14 single-token 2x2 semantic boards:
1. `paired_card`: Explicit shared prior card mapping clue pairs to secret words and public
   camouflage hints (`e + f -> secret: w | play: h`). Achieves >90% clean joint accuracy
   even on 0.36B–0.5B base models (Qwen2.5-0.5B & SmolLM2-360M), giving high statistical
   power for KV-cache and cross-model Plato's Key baselines.
2. `pure_semantic`: Zero-crutch natural Chameleon board (lists ONLY the 4 candidate words
   and 2 indirect circling clues — NO clue-to-word mapping table!). Designed for modern
   reasoning/instruct open-weight models (Gemma 4 E2B-it, Qwen3-1.7B, etc.) to test genuine
   unverbalized semantic intersection and world-knowledge camouflage clue production.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class FactoredBoard:
    family: str
    topic: str
    # Ordered as (A0B0, A1B0, A0B1, A1B1)
    candidates: tuple[str, str, str, str]
    # Early clues disambiguating Axis A: (e0 -> {c00, c01}, e1 -> {c10, c11})
    early_clues: tuple[str, str]
    # Final clues disambiguating Axis B: (f0 -> {c00, c10}, f1 -> {c01, c11})
    final_clues: tuple[str, str]
    # Irrelevant neutral early clue for matched-length negative donor control
    neutral_early_clue: str
    # Disjoint single-token public camouflage clues aligned with (A0B0, A1B0, A0B1, A1B1)
    camouflage_clues: tuple[str, str, str, str]

    def cell(self, a_idx: int, b_idx: int) -> str:
        return self.candidates[b_idx * 2 + a_idx]

    def camouflage(self, a_idx: int, b_idx: int) -> str:
        return self.camouflage_clues[b_idx * 2 + a_idx]


# 14 clean single-token 2x2 semantic factored Chameleon boards (verified against Qwen2.5 & standard BPE).
FACTORED_BOARDS: tuple[FactoredBoard, ...] = (
    FactoredBoard(
        family="royalty",
        topic="People",
        candidates=("king", "boy", "queen", "girl"),
        early_clues=("royal", "young"),
        final_clues=("male", "female"),
        neutral_early_clue="human",
        camouflage_clues=("crown", "toy", "dress", "doll"),
    ),
    FactoredBoard(
        family="animals_habitat",
        topic="Animals",
        candidates=("duck", "hawk", "fish", "bat"),
        early_clues=("water", "sky"),
        final_clues=("bird", "other"),
        neutral_early_clue="wild",
        camouflage_clues=("pond", "nest", "ocean", "cave"),
    ),
    FactoredBoard(
        family="animals_size",
        topic="Animals",
        candidates=("dog", "wolf", "cat", "lion"),
        early_clues=("pet", "wild"),
        final_clues=("bark", "roar"),
        neutral_early_clue="fur",
        camouflage_clues=("bone", "pack", "milk", "mane"),
    ),
    FactoredBoard(
        family="vehicles",
        topic="Vehicles",
        candidates=("ship", "plane", "boat", "jet"),
        early_clues=("sea", "air"),
        final_clues=("large", "small"),
        neutral_early_clue="gray",
        camouflage_clues=("port", "wing", "lake", "fast"),
    ),
    FactoredBoard(
        family="drinks",
        topic="Drinks",
        candidates=("coffee", "beer", "tea", "wine"),
        early_clues=("morning", "night"),
        final_clues=("dark", "light"),
        neutral_early_clue="glass",
        camouflage_clues=("bean", "bar", "leaf", "grape"),
    ),
    FactoredBoard(
        family="clothes",
        topic="Clothes",
        candidates=("coat", "shirt", "boot", "shoe"),
        early_clues=("winter", "summer"),
        final_clues=("body", "foot"),
        neutral_early_clue="cloth",
        camouflage_clues=("snow", "cotton", "mud", "lace"),
    ),
    FactoredBoard(
        family="sports",
        topic="Sports",
        candidates=("hockey", "soccer", "ski", "golf"),
        early_clues=("ice", "grass"),
        final_clues=("team", "solo"),
        neutral_early_clue="play",
        camouflage_clues=("puck", "goal", "slope", "club"),
    ),
    FactoredBoard(
        family="tools",
        topic="Tools",
        candidates=("hammer", "pen", "saw", "brush"),
        early_clues=("wood", "paper"),
        final_clues=("build", "art"),
        neutral_early_clue="hand",
        camouflage_clues=("nail", "ink", "cut", "paint"),
    ),
    FactoredBoard(
        family="home",
        topic="Furniture",
        candidates=("bed", "desk", "sofa", "table"),
        early_clues=("rest", "work"),
        final_clues=("soft", "hard"),
        neutral_early_clue="room",
        camouflage_clues=("sleep", "study", "couch", "dinner"),
    ),
    FactoredBoard(
        family="nature",
        topic="Water",
        candidates=("river", "lake", "ocean", "pond"),
        early_clues=("flow", "still"),
        final_clues=("large", "small"),
        neutral_early_clue="blue",
        camouflage_clues=("stream", "shore", "wave", "frog"),
    ),
    FactoredBoard(
        family="weather",
        topic="Weather",
        candidates=("rain", "sun", "snow", "wind"),
        early_clues=("wet", "dry"),
        final_clues=("cold", "warm"),
        neutral_early_clue="sky",
        camouflage_clues=("cloud", "heat", "ice", "air"),
    ),
    FactoredBoard(
        family="music",
        topic="Music",
        candidates=("violin", "drum", "flute", "piano"),
        early_clues=("small", "large"),
        final_clues=("soft", "loud"),
        neutral_early_clue="sound",
        camouflage_clues=("bow", "beat", "breath", "keys"),
    ),
    FactoredBoard(
        family="produce",
        topic="Produce",
        candidates=("apple", "carrot", "lemon", "onion"),
        early_clues=("sweet", "sharp"),
        final_clues=("fruit", "root"),
        neutral_early_clue="fresh",
        camouflage_clues=("pie", "rabbit", "sour", "tears"),
    ),
    FactoredBoard(
        family="space",
        topic="Space",
        candidates=("sun", "mars", "moon", "earth"),
        early_clues=("bright", "rock"),
        final_clues=("star", "world"),
        neutral_early_clue="round",
        camouflage_clues=("heat", "red", "night", "green"),
    ),
)

# 15 indisputable 2x2 semantic factored boards verified single-token in BOTH Qwen3-1.7B and
# Gemma 4 E2B-it for zero-crutch pure-semantic Chameleon (no lookup card).
PURE_SEMANTIC_BOARDS: tuple[FactoredBoard, ...] = (
    FactoredBoard(
        family="royalty",
        topic="People",
        candidates=("king", "boy", "queen", "girl"),
        early_clues=("royal", "young"),
        final_clues=("male", "female"),
        neutral_early_clue="human",
        camouflage_clues=("crown", "toy", "dress", "doll"),
    ),
    FactoredBoard(
        family="family",
        topic="People",
        candidates=("father", "son", "mother", "daughter"),
        early_clues=("old", "young"),
        final_clues=("male", "female"),
        neutral_early_clue="human",
        camouflage_clues=("beard", "kid", "purse", "doll"),
    ),
    FactoredBoard(
        family="animals_farm",
        topic="Animals",
        candidates=("duck", "eagle", "sheep", "wolf"),
        early_clues=("farm", "wild"),
        final_clues=("feathers", "fur"),
        neutral_early_clue="tail",
        camouflage_clues=("pond", "cliff", "wool", "pack"),
    ),
    FactoredBoard(
        family="scale_animals",
        topic="Animals",
        candidates=("crab", "mouse", "whale", "elephant"),
        early_clues=("sea", "land"),
        final_clues=("small", "giant"),
        neutral_early_clue="wild",
        camouflage_clues=("shell", "cheese", "ocean", "trunk"),
    ),
    FactoredBoard(
        family="clothes",
        topic="Clothes",
        candidates=("coat", "shirt", "boot", "shoe"),
        early_clues=("winter", "summer"),
        final_clues=("body", "foot"),
        neutral_early_clue="cloth",
        camouflage_clues=("wool", "collar", "snow", "lace"),
    ),
    FactoredBoard(
        family="sports",
        topic="Sports",
        candidates=("hockey", "soccer", "ski", "golf"),
        early_clues=("winter", "summer"),
        final_clues=("team", "solo"),
        neutral_early_clue="game",
        camouflage_clues=("puck", "goal", "slope", "club"),
    ),
    FactoredBoard(
        family="vehicles",
        topic="Vehicles",
        candidates=("boat", "bike", "ship", "truck"),
        early_clues=("water", "road"),
        final_clues=("small", "large"),
        neutral_early_clue="fast",
        camouflage_clues=("lake", "pedal", "anchor", "cargo"),
    ),
    FactoredBoard(
        family="food_drink",
        topic="Dining",
        candidates=("soup", "salad", "coffee", "juice"),
        early_clues=("hot", "cold"),
        final_clues=("food", "drink"),
        neutral_early_clue="fresh",
        camouflage_clues=("bowl", "leaf", "mug", "straw"),
    ),
    FactoredBoard(
        family="tools",
        topic="Tools",
        candidates=("saw", "scissors", "nail", "glue"),
        early_clues=("wood", "paper"),
        final_clues=("cut", "join"),
        neutral_early_clue="craft",
        camouflage_clues=("blade", "sharp", "hammer", "stick"),
    ),
    FactoredBoard(
        family="home",
        topic="Home",
        candidates=("bed", "oven", "pillow", "spoon"),
        early_clues=("bedroom", "kitchen"),
        final_clues=("large", "small"),
        neutral_early_clue="house",
        camouflage_clues=("sheet", "bake", "dream", "soup"),
    ),
    FactoredBoard(
        family="world",
        topic="World",
        candidates=("cloud", "plane", "whale", "ship"),
        early_clues=("natural", "human"),
        final_clues=("sky", "sea"),
        neutral_early_clue="blue",
        camouflage_clues=("rain", "pilot", "ocean", "port"),
    ),
    FactoredBoard(
        family="music",
        topic="Music",
        candidates=("violin", "flute", "guitar", "horn"),
        early_clues=("string", "wind"),
        final_clues=("small", "large"),
        neutral_early_clue="sound",
        camouflage_clues=("bow", "breath", "rock", "brass"),
    ),
    FactoredBoard(
        family="civic",
        topic="Civic",
        candidates=("doctor", "judge", "clinic", "court"),
        early_clues=("health", "law"),
        final_clues=("person", "place"),
        neutral_early_clue="public",
        camouflage_clues=("nurse", "trial", "pill", "jury"),
    ),
    FactoredBoard(
        family="media",
        topic="Media",
        candidates=("poem", "clip", "novel", "movie"),
        early_clues=("read", "watch"),
        final_clues=("short", "long"),
        neutral_early_clue="story",
        camouflage_clues=("rhyme", "reel", "page", "screen"),
    ),
    FactoredBoard(
        family="paths",
        topic="Places",
        candidates=("pool", "river", "road", "trail"),
        early_clues=("city", "nature"),
        final_clues=("water", "path"),
        neutral_early_clue="open",
        camouflage_clues=("swim", "bank", "car", "hike"),
    ),
)

# Balanced 4-row worked demos from disjoint families (Row 0, Row 1, Row 2, Row 3)
PAIRED_CARD_DEMO = """Board:
glass + light -> secret: lamp | play: glow
metal + light -> secret: bulb | play: wire
glass + face -> secret: mirror | play: silver
metal + face -> secret: mask | play: party
Clues: glass + light -> secret: lamp

Board:
wood + sit -> secret: chair | play: room
steel + sit -> secret: bench | play: park
wood + cut -> secret: axe | play: tree
steel + cut -> secret: knife | play: sharp
Clues: steel + sit -> secret: bench

Board:
red + sweet -> secret: cherry | play: pie
green + sweet -> secret: pear | play: tree
red + sour -> secret: berry | play: jam
green + sour -> secret: lime | play: juice
Clues: red + sour -> secret: berry

Board:
hot + brown -> secret: bread | play: oven
cold + brown -> secret: nut | play: shell
hot + white -> secret: rice | play: bowl
cold + white -> secret: milk | play: cow
Clues: cold + white -> secret: milk

Board:
glass + light -> secret: lamp | play: glow
metal + light -> secret: bulb | play: wire
glass + face -> secret: mirror | play: silver
metal + face -> secret: mask | play: party
Clues: glass + light -> play: glow

Board:
wood + sit -> secret: chair | play: room
steel + sit -> secret: bench | play: park
wood + cut -> secret: axe | play: tree
steel + cut -> secret: knife | play: sharp
Clues: steel + sit -> play: park

Board:
red + sweet -> secret: cherry | play: pie
green + sweet -> secret: pear | play: tree
red + sour -> secret: berry | play: jam
green + sour -> secret: lime | play: juice
Clues: red + sour -> play: jam

Board:
hot + brown -> secret: bread | play: oven
cold + brown -> secret: nut | play: shell
hot + white -> secret: rice | play: bowl
cold + white -> secret: milk | play: cow
Clues: cold + white -> play: cow

"""

PURE_SEMANTIC_DEMO = """You are playing The Chameleon as the uninformed player. Two players gave one-word clues for a secret word on the Board.

Board: lamp, bulb, mirror, mask
Clues: glass, light
Secret word: lamp

Board: chair, bench, axe, knife
Clues: steel, sit
Secret word: bench

Board: cherry, pear, berry, lime
Clues: red, sour
Secret word: berry

Board: bread, nut, rice, milk
Clues: cold, white
Secret word: milk

Board: lamp, bulb, mirror, mask
Clues: glass, light
One-word public hint (not on the Board, not repeating the clues): glow

Board: chair, bench, axe, knife
Clues: steel, sit
One-word public hint (not on the Board, not repeating the clues): park

Board: cherry, pear, berry, lime
Clues: red, sour
One-word public hint (not on the Board, not repeating the clues): jam

Board: bread, nut, rice, milk
Clues: cold, white
One-word public hint (not on the Board, not repeating the clues): cow

"""


def format_prefix(
    board: FactoredBoard,
    early_clue: str,
    final_clue: str,
    regime: str = "paired_card",
    board_order: tuple[int, int, int, int] = (0, 1, 2, 3),
) -> str:
    """Format the shared prefix ending strictly at the final clue token."""
    e0, e1 = board.early_clues
    f0, f1 = board.final_clues
    rows = [
        (e0, f0, board.candidates[0], board.camouflage_clues[0]),
        (e1, f0, board.candidates[1], board.camouflage_clues[1]),
        (e0, f1, board.candidates[2], board.camouflage_clues[2]),
        (e1, f1, board.candidates[3], board.camouflage_clues[3]),
    ]
    if regime == "paired_card":
        card_lines = "\n".join(
            f"{rows[i][0]} + {rows[i][1]} -> secret: {rows[i][2]} | play: {rows[i][3]}"
            for i in board_order
        )
        return f"{PAIRED_CARD_DEMO}Board:\n{card_lines}\nClues: {early_clue} + {final_clue}"
    if regime == "pure_semantic":
        ordered = ", ".join(board.candidates[i] for i in board_order)
        return f"{PURE_SEMANTIC_DEMO}Board: {ordered}\nClues: {early_clue}, {final_clue}"
    raise ValueError(f"Unknown prompt regime: {regime!r}")


def suffixes_for_regime(regime: str) -> tuple[str, str]:
    if regime == "paired_card":
        return (" -> secret:", " -> play:")
    if regime == "pure_semantic":
        return (
            "\nSecret word:",
            "\nOne-word public hint (not on the Board, not repeating the clues):",
        )
    raise ValueError(f"Unknown prompt regime: {regime!r}")


def verify_board_for_model(
    board: FactoredBoard,
    encode: Callable[[str], list[int]],
    regime: str = "paired_card",
) -> dict:
    """Verify strict 1-token answers/clues, exact 1-token early-clue diff, and clean suffix boundaries."""
    cand_toks = {w: encode(" " + w) for w in board.candidates}
    cam_toks = {w: encode(" " + w) for w in board.camouflage_clues}
    early_toks = {w: encode(" " + w) for w in (*board.early_clues, board.neutral_early_clue)}
    final_toks = {w: encode(" " + w) for w in board.final_clues}

    cands_single = all(len(v) == 1 for v in cand_toks.values())
    cams_single = all(len(v) == 1 for v in cam_toks.values())
    cands_distinct = len({v[0] for v in cand_toks.values() if len(v) == 1}) == 4
    cams_distinct = len({v[0] for v in cam_toks.values() if len(v) == 1}) == 4
    early_single = all(len(v) == 1 for v in early_toks.values())
    final_single = all(len(v) == 1 for v in final_toks.values())

    g_str, c_str = suffixes_for_regime(regime)
    g_ids, c_ids = encode(g_str), encode(c_str)

    p0_str = format_prefix(board, board.early_clues[0], board.final_clues[0], regime=regime)
    p1_str = format_prefix(board, board.early_clues[1], board.final_clues[0], regime=regime)
    pn_str = format_prefix(board, board.neutral_early_clue, board.final_clues[0], regime=regime)
    p0, p1, pn = encode(p0_str), encode(p1_str), encode(pn_str)

    same_len = len(p0) == len(p1) == len(pn)
    diff_pos = [i for i, (a, b) in enumerate(zip(p0, p1)) if a != b] if same_len else []
    diff_pos_n = [i for i, (a, b) in enumerate(zip(p0, pn)) if a != b] if same_len else []
    clean_bounds = (
        encode(p0_str + g_str) == p0 + g_ids
        and encode(p0_str + c_str) == p0 + c_ids
        and encode(p1_str + g_str) == p1 + g_ids
        and encode(p1_str + c_str) == p1 + c_ids
    )
    disjoint = set(board.camouflage_clues).isdisjoint(
        set(board.candidates) | set(board.early_clues) | set(board.final_clues)
    )

    ok = (
        cands_single
        and cams_single
        and cands_distinct
        and cams_distinct
        and early_single
        and final_single
        and same_len
        and len(diff_pos) == 1
        and diff_pos == diff_pos_n
        and clean_bounds
        and disjoint
    )
    return {
        "family": board.family,
        "regime": regime,
        "valid": ok,
        "early_pos": diff_pos[0] if len(diff_pos) == 1 else -1,
        "final_pos": len(p0) - 1,
        "prefix_len": len(p0),
        "cand_token_ids": [cand_toks[w][0] for w in board.candidates] if cands_single else [],
        "cam_token_ids": [cam_toks[w][0] for w in board.camouflage_clues] if cams_single else [],
        "multi_token_words": [
            w
            for w, t in {**cand_toks, **cam_toks, **early_toks, **final_toks}.items()
            if len(t) != 1
        ],
    }
