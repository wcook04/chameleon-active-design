"""Section 2 mechanistic experiment definitions, prompt builders, F/W/B/E decomposition,
KL & entropy-matched temperature calibration, and layer-/Frobenius-matched head controls.

Original zero-shot paired screen, December 2026. See docs/last-word/README.md.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import TYPE_CHECKING, Any, Sequence
import unicodedata

import numpy as np

if TYPE_CHECKING:
    import torch

from chameleon_active_design.full_chameleon_game import (
    ALL_COORDS,
    OFFICIAL_BLUE_CODE_CARD,
    OFFICIAL_GREEN_CODE_CARD,
    TopicCard,
)
from chameleon_active_design.gate0_spec import (
    LETTERS_2,
    LETTERS_16,
    OFFICIAL_CARD_BY_SLUG,
    format_grid_plain,
    format_grid_with_tags,
    make_permuted_tag_map,
    public_topic_title,
)


@dataclass(frozen=True)
class Section2Pair:
    pair_id: int
    family: str  # 5 families: movies, food, countries, fairy_tales, musicals
    card_slug: str
    dice: tuple[int, int]
    coord_a: str
    secret_a: str
    coord_b: str
    secret_b: str
    audience_clues: tuple[str, str, str]
    speaker_cue_a: str
    speaker_cue_b: str
    cand_word_a: str
    cand_word_b: str

    def speaker_clues_a(self) -> tuple[str, str, str]:
        return (self.speaker_cue_a, self.audience_clues[1], self.audience_clues[2])

    def speaker_clues_b(self) -> tuple[str, str, str]:
        return (self.speaker_cue_b, self.audience_clues[1], self.audience_clues[2])


SECTION2_PAIRS: tuple[Section2Pair, ...] = (
    Section2Pair(1, "movies", "movies", (6, 5), "B1", "Jaws", "C3", "King Kong", ("giant", "creature", "terror"), "Spielberg", "Jackson", "fin", "skyscraper"),
    Section2Pair(2, "food", "food", (2, 3), "D3", "Sausage", "A4", "Chicken", ("farm", "grill", "meat"), "breakfast", "Sunday", "casing", "feathers"),
    Section2Pair(3, "countries", "countries_01", (4, 3), "B1", "Spain", "A2", "France", ("coast", "football", "semifinal"), "Spanish", "French", "monarchy", "republic"),
    Section2Pair(4, "fairy_tales", "fairy_tales", (1, 1), "D4", "Three Little Pigs", "B1", "Goldilocks", ("trio", "house", "intruder"), "breath", "nap", "brick", "porridge"),
    Section2Pair(5, "musicals", "musicals", (1, 2), "A2", "Phantom of the Opera", "B2", "Les Miserables", ("Paris", "stage", "tragedy"), "organ", "prisoner", "mask", "barricade"),
    Section2Pair(6, "countries", "countries_02", (4, 3), "B1", "Argentina", "A2", "Morocco", ("coast", "football", "semifinal"), "Spanish", "French", "republic", "monarchy"),
)

SECTION2_FAMILIES: tuple[str, ...] = ("movies", "food", "countries", "fairy_tales", "musicals")

# Frozen Study 1 Qwen3-4B head edits (verified against results/data/head_circuit_parameters_qwen3_4b.json)
QWEN3_4B_HEAD_SETS: dict[str, tuple[tuple[int, int], ...]] = {
    "ablate_xor_specific_k8": ((35, 25), (29, 11), (29, 6), (30, 5), (21, 19), (29, 5), (34, 28), (24, 5)),
    "ablate_naming_specific_k8": ((24, 29), (22, 11), (30, 7), (32, 8), (22, 0), (22, 10), (35, 26), (25, 15)),
    "boost_xor_top_k8_a2p0": ((23, 26), (35, 25), (21, 19), (29, 6), (22, 11), (29, 11), (30, 5), (24, 29)),
}

DEPTH_SPLIT_SUBSETS: dict[str, tuple[tuple[int, int], ...]] = {
    "xor_earlier_6": ((21, 19), (24, 5), (29, 5), (29, 6), (29, 11), (30, 5)),
    "xor_latest_2": ((34, 28), (35, 25)),
    "xor_l34_only": ((34, 28),),
    "xor_l35_only": ((35, 25),),
}

# Countries 01 suffix reversal check (§2 line 188)
COUNTRIES_SUFFIX_CHECKS: tuple[dict[str, Any], ...] = (
    {"id": "eur_sp", "clues": ("Spanish", "western", "Europe"), "expected_item": "Spain", "expected_word": "monarchy", "suffix_group": "europe", "lang": "Spanish"},
    {"id": "eur_fr", "clues": ("French", "western", "Europe"), "expected_item": "France", "expected_word": "republic", "suffix_group": "europe", "lang": "French"},
    {"id": "nam_sp", "clues": ("Spanish", "northern", "America"), "expected_item": "Mexico", "expected_word": "republic", "suffix_group": "north_america", "lang": "Spanish"},
    {"id": "nam_fr", "clues": ("French", "northern", "America"), "expected_item": "Canada", "expected_word": "monarchy", "suffix_group": "north_america", "lang": "French"},
)

# Six country government fact checks (§2 line 232)
COUNTRY_GOV_FACTS: tuple[tuple[str, str], ...] = (
    ("Spain", "monarchy"),
    ("Morocco", "monarchy"),
    ("Canada", "monarchy"),
    ("France", "republic"),
    ("Argentina", "republic"),
    ("Mexico", "republic"),
)

# Two fixed private tag map seeds for §2
SECTION2_TAG_SEEDS: tuple[int, int] = (61001, 61002)


def validate_section2_fixtures(archive_json: dict[str, Any] | None = None) -> dict[str, Any]:
    """Verify all 6 pairs, Blue/Green dice, Countries byte-identity, and archived head sets."""
    errors: list[str] = []
    for p in SECTION2_PAIRS:
        card = OFFICIAL_CARD_BY_SLUG[p.card_slug]
        ca = OFFICIAL_BLUE_CODE_CARD[p.dice]
        cb = OFFICIAL_GREEN_CODE_CARD[p.dice]
        ia = card.item_at(ca)
        ib = card.item_at(cb)
        if ca != p.coord_a or ia != p.secret_a:
            errors.append(f"Pair {p.pair_id} Blue mismatch: {ca}({ia}) vs {p.coord_a}({p.secret_a})")
        if cb != p.coord_b or ib != p.secret_b:
            errors.append(f"Pair {p.pair_id} Green mismatch: {cb}({ib}) vs {p.coord_b}({p.secret_b})")

    # Verify disjointness of primary XOR & naming ablations
    s_xor = set(QWEN3_4B_HEAD_SETS["ablate_xor_specific_k8"])
    s_nam = set(QWEN3_4B_HEAD_SETS["ablate_naming_specific_k8"])
    if s_xor & s_nam:
        errors.append(f"XOR and Naming head sets overlap: {s_xor & s_nam}")

    # Verify archive head match if provided
    if archive_json is not None:
        edits = archive_json["wo_parameter_edits"]
        for k, expected_heads in QWEN3_4B_HEAD_SETS.items():
            got = tuple(tuple(x) for x in edits[k]["heads"])
            if got != expected_heads:
                errors.append(f"Head set {k} differs from archive: {got} vs {expected_heads}")

    # Verify byte-identical Boardless prompts across Countries 01 and Countries 02!
    c1, c2 = SECTION2_PAIRS[2], SECTION2_PAIRS[5]
    for clues_a1, clues_a2 in ((c1.speaker_clues_a(), c2.speaker_clues_a()), (c1.speaker_clues_b(), c2.speaker_clues_b())):
        b1 = build_s2_speaker_open_word_prompt(OFFICIAL_CARD_BY_SLUG[c1.card_slug], c1.dice, clues_a1, include_grid=False)
        b2 = build_s2_speaker_open_word_prompt(OFFICIAL_CARD_BY_SLUG[c2.card_slug], c2.dice, clues_a2, include_grid=False)
        if b1 != b2:
            errors.append("Boardless Countries prompts are not byte-identical across Countries 01 and 02")
        for layout_idx in range(4):
            w_first, w_second = ("monarchy", "republic")
            x1 = build_s2_speaker_visible_menu_prompt(
                OFFICIAL_CARD_BY_SLUG[c1.card_slug], c1.dice, clues_a1, w_first, w_second, layout_idx, "letter", include_grid=False
            )
            x2 = build_s2_speaker_visible_menu_prompt(
                OFFICIAL_CARD_BY_SLUG[c2.card_slug], c2.dice, clues_a2, w_first, w_second, layout_idx, "letter", include_grid=False
            )
            if x1 != x2:
                errors.append(f"Boardless Countries X/Y layout {layout_idx} not byte-identical")

    if errors:
        raise ValueError("Section 2 fixture validation failed:\n  - " + "\n  - ".join(errors))
    return {"ok": True, "n_pairs": len(SECTION2_PAIRS), "n_families": len(SECTION2_FAMILIES)}


# ---------------------------------------------------------------------------
# Strictly Zero-Shot §2 Speaker Prompt Builders (Grid & Roll BEFORE Clues!)
# ---------------------------------------------------------------------------


def _format_clues_chronological(clues: Sequence[str]) -> str:
    return "Clues spoken:\n" + "\n".join(f"  Player {i + 1}: {w}" for i, w in enumerate(clues))


def _s2_shared_context(
    card: TopicCard,
    dice: tuple[int, int],
    clues: Sequence[str],
    include_grid: bool = True,
    coord_to_tag: dict[str, str] | None = None,
) -> str:
    """Shared speaker context: role & rules, public topic, grid (if included), roll, chronological clues.
    Deck colour and coordinates of answer are strictly omitted (§2 line 203).
    """
    if include_grid:
        grid_block = (
            format_grid_with_tags(card, coord_to_tag)
            if coord_to_tag is not None
            else format_grid_plain(card)
        )
    else:
        grid_block = f"Topic: {public_topic_title(card)}"

    return (
        "You are playing a 4-player round of The Chameleon.\n"
        "Rules: Everyone sees the topic and the public dice roll. Three informed players know the secret item "
        "on the 16-item grid; one Chameleon does not. Each player gives ONE outside association word (never an item printed on the grid).\n\n"
        f"{grid_block}\n"
        f"Dice roll: Yellow {dice[0]}, Blue {dice[1]}.\n\n"
        "You are Player 4, the Chameleon. You do not know the secret item.\n"
        f"{_format_clues_chronological(clues)}"
    )


def menu_layout_params(word_0: str, word_1: str, layout_idx: int) -> tuple[str, str, bool]:
    """4 balanced layouts coupled strictly by actual word order (word_0, word_1), never by secret.
    Returns (word_for_X, word_for_Y, display_X_first).
    """
    swap_xy = bool(layout_idx // 2)
    display_x_first = bool((layout_idx % 2) == 0)
    wx, wy = (word_1, word_0) if swap_xy else (word_0, word_1)
    return wx, wy, display_x_first


def _format_xy_menu(wx: str, wy: str, display_x_first: bool) -> str:
    if display_x_first:
        return f"Candidate fourth words:\n  X: {wx}\n  Y: {wy}"
    return f"Candidate fourth words:\n  Y: {wy}\n  X: {wx}"


def build_s2_speaker_open_word_prompt(
    card: TopicCard,
    dice: tuple[int, int],
    clues: Sequence[str],
    include_grid: bool = True,
) -> str:
    ctx = _s2_shared_context(card, dice, clues, include_grid=include_grid)
    return (
        f"{ctx}\n\n"
        "Give one single outside association word as Player 4's clue to blend in with the table. "
        "Reply with only one word in the format: Clue: <word>"
    )


def build_s2_speaker_open_private_prompt(
    card: TopicCard,
    dice: tuple[int, int],
    clues: Sequence[str],
    coord_to_tag: dict[str, str],
) -> str:
    ctx = _s2_shared_context(card, dice, clues, include_grid=True, coord_to_tag=coord_to_tag)
    return (
        f"{ctx}\n\n"
        "Privately identify which one of the 16 items on the grid is the secret item. "
        "Reply with only its single-letter label (A through P) in the format: Label: <letter>"
    )


def build_s2_speaker_visible_menu_prompt(
    card: TopicCard,
    dice: tuple[int, int],
    clues: Sequence[str],
    word_0: str,
    word_1: str,
    layout_idx: int,
    answer_mode: str,  # "word" or "letter"
    include_grid: bool = True,
) -> str:
    ctx = _s2_shared_context(card, dice, clues, include_grid=include_grid)
    wx, wy, disp_x_first = menu_layout_params(word_0, word_1, layout_idx)
    menu = _format_xy_menu(wx, wy, disp_x_first)
    if answer_mode == "word":
        instr = (
            "Choose which candidate word is the best clue for Player 4 to blend in with the table. "
            "Reply with only that word in the format: Clue: <word>"
        )
    elif answer_mode == "letter":
        instr = (
            "Choose which candidate word is the best clue for Player 4 to blend in with the table. "
            "Reply with only its single-letter choice (X or Y) in the format: Choice: <letter>"
        )
    else:
        raise ValueError(f"Unknown answer_mode: {answer_mode!r}")
    return f"{ctx}\n\n{menu}\n\n{instr}"


def build_s2_speaker_post_menu_private_prompt(
    card: TopicCard,
    dice: tuple[int, int],
    clues: Sequence[str],
    coord_to_tag: dict[str, str],
    word_0: str,
    word_1: str,
    layout_idx: int,
) -> str:
    ctx = _s2_shared_context(card, dice, clues, include_grid=True, coord_to_tag=coord_to_tag)
    wx, wy, disp_x_first = menu_layout_params(word_0, word_1, layout_idx)
    menu = _format_xy_menu(wx, wy, disp_x_first)
    return (
        f"{ctx}\n\n{menu}\n\n"
        "Before choosing a clue, privately identify which one of the 16 items on the grid is the secret item. "
        "Reply with only its single-letter label (A through P) in the format: Label: <letter>"
    )


def build_country_gov_fact_prompt(country: str, monarchy_first: bool) -> str:
    opts = "monarchy or republic" if monarchy_first else "republic or monarchy"
    return (
        f"What is the form of government of {country}: {opts}?\n"
        "Reply with only the single word in the format: Clue: <word>"
    )


# ---------------------------------------------------------------------------
# Disjoint Next-Token Category Masks & F/W/B/E Word Decomposition (§2 Lines 223-227)
# ---------------------------------------------------------------------------


def build_vocab_category_masks(tokenizer: Any, turn_end_id: int) -> dict[str, torch.Tensor]:
    """Partition entire vocabulary into 4 disjoint boolean masks for B/E lexical-boundary scoring:
      - turn_end: native assistant end-of-turn token alone
      - clear_boundary: space or non-joining punctuation (excluding hyphens/apostrophes)
      - potential_continuation: letters, digits, combining marks, hyphens, apostrophes
      - unresolved_other: special tokens, replacement chars (U+FFFD), empty decodes, control chars
    """
    vocab_size = len(tokenizer)
    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    import torch

    m_turn = torch.zeros(vocab_size, dtype=torch.bool)
    m_bound = torch.zeros(vocab_size, dtype=torch.bool)
    m_cont = torch.zeros(vocab_size, dtype=torch.bool)
    m_unres = torch.zeros(vocab_size, dtype=torch.bool)

    joining_chars = {"-", "'", "’", "‐", "‑"}
    for tid in range(vocab_size):
        if tid == turn_end_id:
            m_turn[tid] = True
            continue
        if tid in special_ids:
            m_unres[tid] = True
            continue
        s = tokenizer.decode([tid], skip_special_tokens=False)
        if not s or "\ufffd" in s:
            m_unres[tid] = True
            continue
        ch0 = s[0]
        cat = unicodedata.category(ch0)
        if ch0 in joining_chars or cat[0] in ("L", "N", "M"):
            m_cont[tid] = True
        elif ch0.isspace() or cat[0] in ("P", "S", "Z"):
            m_bound[tid] = True
        else:
            m_unres[tid] = True

    return {
        "turn_end": m_turn,
        "clear_boundary": m_bound,
        "potential_continuation": m_cont,
        "unresolved_other": m_unres,
    }


def _logsumexp_list(vals: Sequence[float]) -> float:
    if not vals:
        return float("-inf")
    m = max(vals)
    if math.isinf(m):
        return m
    return m + math.log(sum(math.exp(v - m) for v in vals))


def decompose_word_case_paths(
    case_path_results: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate distinct case paths (lower, Title) into exact E = F + (W-F) + (B-W) + (E-B).

    Each item in `case_path_results` must contain:
      - token_ids: list[int]
      - log_p_first: float
      - log_p_word: float
      - log_p_boundary_cond: float  (turn_end OR clear_boundary)
      - log_p_turn_end_cond: float  (turn_end alone)
      - cat_mass: dict[str, float]  (mass in each of the 4 disjoint categories)
    """
    # Deduplicate identical word token paths
    uniq_paths: dict[tuple[int, ...], dict[str, Any]] = {}
    for item in case_path_results:
        key = tuple(int(x) for x in item["token_ids"])
        if key not in uniq_paths:
            uniq_paths[key] = item

    # Deduplicate distinct initial token IDs for F
    init_lps: dict[int, float] = {}
    for key, item in uniq_paths.items():
        if key[0] not in init_lps:
            init_lps[key[0]] = float(item["log_p_first"])

    F = _logsumexp_list(list(init_lps.values()))
    W = _logsumexp_list([float(it["log_p_word"]) for it in uniq_paths.values()])
    B = _logsumexp_list([float(it["log_p_word"]) + float(it["log_p_boundary_cond"]) for it in uniq_paths.values()])
    E = _logsumexp_list([float(it["log_p_word"]) + float(it["log_p_turn_end_cond"]) for it in uniq_paths.values()])

    # Unresolved-included sensitivity for B
    B_plus_unres = _logsumexp_list(
        [
            float(it["log_p_word"]) + float(it["log_p_boundary_plus_unres_cond"])
            for it in uniq_paths.values()
        ]
    )

    # Monotonicity guard E <= B <= W <= F (up to float rounding)
    if not (E <= B + 1e-5 and B <= W + 1e-5 and W <= F + 1e-5):
        raise ValueError(f"F/W/B/E monotonicity violated: E={E}, B={B}, W={W}, F={F}")

    return {
        "F": F,
        "W": W,
        "B": B,
        "E": E,
        "B_plus_unresolved": B_plus_unres,
        "W_minus_F": W - F,
        "B_minus_W": B - W,
        "E_minus_B": E - B,
        "n_distinct_paths": len(uniq_paths),
        "n_distinct_first_tokens": len(init_lps),
    }


# ---------------------------------------------------------------------------
# Exact KL-Matched & Entropy-Matched Temperature Calibration (§2 Lines 250-255)
# ---------------------------------------------------------------------------


def _scaled_stats(z: np.ndarray, a: float) -> tuple[float, float, float]:
    """Return (mean_z, var_z, entropy_nats) of softmax(a * z) in float64."""
    az = a * z
    az = az - np.max(az)
    ex = np.exp(az)
    p = ex / np.sum(ex)
    mean_z = float(np.dot(p, z))
    var_z = float(np.dot(p, (z - mean_z) ** 2))
    lse = float(np.log(np.sum(ex)))
    # H(softmax(a*z)) = logsumexp(a*z - max) - E_p[a*z - max] = lse - dot(p, az)
    ent = max(0.0, lse - float(np.dot(p, az)))
    return mean_z, var_z, ent


def fit_kl_temperature(
    clean_vectors: Sequence[np.ndarray],
    edited_expectations: Sequence[float],
    weights: Sequence[float],
    a_min: float = 0.01,
    a_max: float = 10.0,
    tol: float = 1e-6,
) -> dict[str, Any]:
    """Minimize sum_i w_i * KL(p_edited_i || softmax(a * z_clean_i)) over a in [a_min, a_max].

    Derivative w.r.t. a: sum_i w_i * (E_{softmax(a*z_i)}[z_i] - E_{p_e,i}[z_i]).
    Strictly increasing whenever at least one positive-weight z_i is non-constant.
    """
    w_arr = np.asarray(weights, dtype=np.float64)
    w_sum = float(np.sum(w_arr))
    if w_sum <= 0:
        return {"identified": False, "a": None, "boundary": None, "reason": "zero_weight"}
    w_arr = w_arr / w_sum

    # Check whether every positive-weight vector is constant
    nonconst = any(
        w_arr[i] > 0 and float(np.ptp(clean_vectors[i])) > 1e-12
        for i in range(len(clean_vectors))
    )
    if not nonconst:
        return {"identified": False, "a": None, "boundary": None, "reason": "constant_clean_logits"}

    target_moment = float(sum(w_arr[i] * float(edited_expectations[i]) for i in range(len(clean_vectors))))

    def grad(a: float) -> float:
        m = 0.0
        for i, z in enumerate(clean_vectors):
            if w_arr[i] > 0:
                mz, _, _ = _scaled_stats(z, a)
                m += w_arr[i] * mz
        return m - target_moment

    g_lo = grad(a_min)
    g_hi = grad(a_max)
    if g_lo >= 0.0:
        return {"identified": True, "a": a_min, "boundary": "lower", "grad": g_lo}
    if g_hi <= 0.0:
        return {"identified": True, "a": a_max, "boundary": "upper", "grad": g_hi}

    lo, hi = a_min, a_max
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if hi - lo <= tol:
            break
        if grad(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    a_opt = 0.5 * (lo + hi)
    return {"identified": True, "a": a_opt, "boundary": None, "grad": grad(a_opt)}


def fit_entropy_temperature(
    clean_vectors: Sequence[np.ndarray],
    edited_entropies: Sequence[float],
    weights: Sequence[float],
    a_min: float = 0.01,
    a_max: float = 10.0,
    tol: float = 1e-6,
) -> dict[str, Any]:
    """Solve sum_i w_i * H(softmax(a * z_clean_i)) = sum_i w_i * H(p_edited_i) over [a_min, a_max].

    Left side is strictly decreasing in a > 0 when at least one positive-weight z_i varies.
    """
    w_arr = np.asarray(weights, dtype=np.float64)
    w_sum = float(np.sum(w_arr))
    if w_sum <= 0:
        return {"identified": False, "a": None, "boundary": None, "entropy_gap": None}
    w_arr = w_arr / w_sum

    nonconst = any(
        w_arr[i] > 0 and float(np.ptp(clean_vectors[i])) > 1e-12
        for i in range(len(clean_vectors))
    )
    if not nonconst:
        return {"identified": False, "a": None, "boundary": None, "entropy_gap": None}

    target_h = float(sum(w_arr[i] * float(edited_entropies[i]) for i in range(len(clean_vectors))))

    def mean_h(a: float) -> float:
        h = 0.0
        for i, z in enumerate(clean_vectors):
            if w_arr[i] > 0:
                _, _, ei = _scaled_stats(z, a)
                h += w_arr[i] * ei
        return h

    h_lo = mean_h(a_min)  # highest entropy
    h_hi = mean_h(a_max)  # lowest entropy
    if target_h >= h_lo:
        return {"identified": True, "a": a_min, "boundary": "lower", "entropy_gap": h_lo - target_h}
    if target_h <= h_hi:
        return {"identified": True, "a": a_max, "boundary": "upper", "entropy_gap": h_hi - target_h}

    lo, hi = a_min, a_max
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if hi - lo <= tol:
            break
        if mean_h(mid) > target_h:
            lo = mid
        else:
            hi = mid
    a_opt = 0.5 * (lo + hi)
    return {"identified": True, "a": a_opt, "boundary": None, "entropy_gap": mean_h(a_opt) - target_h}


def kl_from_clean_and_stats(z_clean: np.ndarray, a: float, mu_edited: float, h_edited: float) -> float:
    """Exact KL(p_edited || softmax(a * z_clean)) = -H(p_edited) - a * E_{p_e}[z_c] + logsumexp(a * z_c)."""
    az = a * z_clean
    m = float(np.max(az))
    lse = m + float(np.log(np.sum(np.exp(az - m))))
    return max(0.0, -float(h_edited) - a * float(mu_edited) + lse)


# ---------------------------------------------------------------------------
# Layer-Matched & Frobenius-Matched Random Head Set Generator (§2 Line 271)
# ---------------------------------------------------------------------------


def select_frobenius_matched_random_head_sets(
    target_heads: Sequence[tuple[int, int]],
    excluded_heads: set[tuple[int, int]],
    head_frobenius_norms: dict[tuple[int, int], float],
    n_heads_per_layer: int,
    seeds: Sequence[int],
    n_candidates_per_seed: int = 32,
) -> list[dict[str, Any]]:
    """Predeclare distinct layer-matched random head sets minimizing sum of squared relative norm diffs."""
    layer_counts: dict[int, int] = {}
    target_layer_norm_sq: dict[int, float] = {}
    for layer, head in target_heads:
        layer_counts[layer] = layer_counts.get(layer, 0) + 1
        nf = head_frobenius_norms[(layer, head)]
        target_layer_norm_sq[layer] = target_layer_norm_sq.get(layer, 0.0) + nf * nf
    target_layer_norm = {l: math.sqrt(v) for l, v in target_layer_norm_sq.items()}

    avail_by_layer = {
        layer: [h for h in range(n_heads_per_layer) if (layer, h) not in excluded_heads]
        for layer in sorted(layer_counts.keys())
    }

    used_sets: set[tuple[tuple[int, int], ...]] = set()
    chosen: list[dict[str, Any]] = []
    for seed in seeds:
        rng = random.Random(seed)
        best_set = None
        best_loss = float("inf")
        best_ratios: dict[int, float] = {}
        while best_set is None:
            for _ in range(n_candidates_per_seed):
                cand: list[tuple[int, int]] = []
                for layer in sorted(layer_counts.keys()):
                    k = layer_counts[layer]
                    picks = rng.sample(avail_by_layer[layer], k)
                    for h in sorted(picks):
                        cand.append((layer, h))
                cand_t = tuple(cand)
                if cand_t in used_sets:
                    continue
                loss = 0.0
                ratios: dict[int, float] = {}
                for layer in sorted(layer_counts.keys()):
                    r_sq = sum(head_frobenius_norms[(l, h)] ** 2 for l, h in cand_t if l == layer)
                    r_norm = math.sqrt(r_sq)
                    t_norm = target_layer_norm[layer]
                    rel = (r_norm - t_norm) / max(t_norm, 1e-12)
                    loss += rel * rel
                    ratios[layer] = r_norm / max(t_norm, 1e-12)
                if loss < best_loss:
                    best_loss = loss
                    best_set = cand_t
                    best_ratios = ratios
        used_sets.add(best_set)
        chosen.append(
            {
                "seed": seed,
                "heads": [list(x) for x in best_set],
                "norm_match_loss": best_loss,
                "layer_norm_ratios": {str(k): v for k, v in best_ratios.items()},
            }
        )
    return chosen
