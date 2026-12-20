"""Declarative game specifications for factored Chameleon clue-fork experiments.

Every game round is an immutable, JSON-serializable record separating:
- the candidate board and its explicit factor structure,
- the ordered clue history with speaker identity and reliability tags,
- per-player visibility and legal actions, and
- the ground-truth secret word (recorded separately from any agent policy).

This follows the replayable declarative convention of VGDL while targeting
controlled hidden-word policy discrimination (ATLAS / BMD / LLM-IDEA) and
matched-prefix mechanistic interventions.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class ClueEvent:
    """One public clue spoken before the uninformed player acts."""

    speaker_id: str
    clue_word: str
    reliable: bool
    # Soft or binary compatibility score per candidate word on the board.
    # For synthetic ground-truth benchmarks, compatibility is explicitly defined.
    # For open-weight LLM calibration, empirical single-clue likelihoods populate this.
    compatibilities: tuple[float, ...]
    axis_tag: str = "unspecified"  # e.g. "early_factor", "final_factor", "generic_bluff", "deceptive"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GameSpec:
    """Replayable declarative specification of one Chameleon clue-fork round."""

    game_id: str
    family: str
    round_class: str  # "static_single", "clue_fork", "reliability_fork", "conflict_fork", "order_swap"
    candidates: tuple[str, ...]  # Ordered list of candidate words on the board
    secret: str  # Ground-truth secret word (hidden from the uninformed player)
    clues: tuple[ClueEvent, ...]  # Ordered clue history visible to the uninformed player
    board_order: tuple[int, ...] = (0, 1, 2, 3)  # Permutation index relative to canonical board order
    role: str = "uninformed_chameleon"
    legal_clues: tuple[str, ...] = ()  # Optional candidate camouflage clues for the public-action continuation
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.candidates) < 2:
            raise ValueError(f"GameSpec {self.game_id} needs at least 2 candidates")
        if self.secret not in self.candidates:
            raise ValueError(f"Secret {self.secret!r} not in candidates {self.candidates}")
        if len(self.clues) < 1:
            raise ValueError(f"GameSpec {self.game_id} needs at least 1 clue")
        n = len(self.candidates)
        for idx, clue in enumerate(self.clues):
            if len(clue.compatibilities) != n:
                raise ValueError(
                    f"GameSpec {self.game_id} clue {idx} compatibility length "
                    f"{len(clue.compatibilities)} != {n}"
                )

    @property
    def secret_index(self) -> int:
        return self.candidates.index(self.secret)

    def to_dict(self) -> dict[str, Any]:
        return {
            "game_id": self.game_id,
            "family": self.family,
            "round_class": self.round_class,
            "candidates": list(self.candidates),
            "secret": self.secret,
            "clues": [c.to_dict() for c in self.clues],
            "board_order": list(self.board_order),
            "role": self.role,
            "legal_clues": list(self.legal_clues),
            "metadata": dict(self.metadata),
        }


def build_synthetic_game_pool() -> list[GameSpec]:
    """Build a rich, controlled legal pool of declarative Chameleon games across design classes.

    Every 2x2 factored board has four candidates indexed (0, 1, 2, 3) = (A0B0, A1B0, A0B1, A1B1):
      - Axis A (early clue): e0 -> {0, 2}, e1 -> {1, 3}
      - Axis B (final clue): f0 -> {0, 1}, f1 -> {2, 3}
    Crossing design classes lets us test identifiability across:
      1. static_single: single-clue or redundant-clue boards (policies collapse)
      2. clue_fork: 2x2 factored clue forks holding final clue fixed while varying early clue
      3. order_swap: reversed board positions to separate position bias from semantic inference
      4. reliability_fork: an unreliable/deceptive speaker injects a conflicting clue
      5. conflict_fork: two reliable clues directly contradict on one axis, separating
         soft log-linear combiners from hard-veto / recency / first-clue rules
    """
    boards = [
        ("animals", ("penguin", "ostrich", "seal", "lion"), ("Antarctic", "savannah"), ("bird", "mammal")),
        ("vehicles", ("submarine", "airplane", "yacht", "train"), ("underwater", "sky"), ("vessel", "transit")),
        ("music", ("violin", "trumpet", "cello", "tuba"), ("small", "large"), ("strings", "brass")),
        ("food", ("sorbet", "brownie", "salad", "steak"), ("cold", "hot"), ("sweet", "savory")),
        ("sports", ("curling", "bowling", "hockey", "soccer"), ("ice", "floor"), ("precision", "team")),
        ("clothing", ("parka", "linen", "boot", "sandal"), ("winter", "summer"), ("torso", "foot")),
    ]

    # Canonical compatibility profiles over (A0B0, A1B0, A0B1, A1B1)
    HI, LO = 0.92, 0.08
    axis_a = {
        0: (HI, LO, HI, LO),
        1: (LO, HI, LO, HI),
    }
    axis_b = {
        0: (HI, HI, LO, LO),
        1: (LO, LO, HI, HI),
    }
    generic = (0.52, 0.50, 0.49, 0.49)

    def permute_tuple(vals: tuple[Any, ...], perm: tuple[int, ...]) -> tuple[Any, ...]:
        return tuple(vals[i] for i in perm)

    games: list[GameSpec] = []

    for fam, cands, (e0, e1), (f0, f1) in boards:
        early_words = (e0, e1)
        final_words = (f0, f1)

        # 1. Static / redundant boards (both clues point strongly to the exact same unique target,
        # mimicking Karabag et al.'s ~85% one-clue ceiling where policies largely agree).
        for idx, target in enumerate(cands):
            unique_vec = tuple(HI if i == idx else LO for i in range(4))
            games.append(
                GameSpec(
                    game_id=f"{fam}__static_unique_{idx}",
                    family=fam,
                    round_class="static_single",
                    candidates=cands,
                    secret=target,
                    clues=(
                        ClueEvent("Alice", f"obvious_{target}_1", True, unique_vec, "redundant_unique"),
                        ClueEvent("Bob", f"obvious_{target}_2", True, unique_vec, "redundant_unique"),
                    ),
                    metadata={"design_note": "redundant_unique_ceiling"},
                )
            )

        # 2. Controlled 2x2 clue forks (canonical board order):
        # Cross both early clues with both final clues (4 exact intersections).
        for a_idx in (0, 1):
            for b_idx in (0, 1):
                secret_idx = b_idx * 2 + a_idx
                games.append(
                    GameSpec(
                        game_id=f"{fam}__fork_a{a_idx}_b{b_idx}",
                        family=fam,
                        round_class="clue_fork",
                        candidates=cands,
                        secret=cands[secret_idx],
                        clues=(
                            ClueEvent("Alice", early_words[a_idx], True, axis_a[a_idx], "early_factor"),
                            ClueEvent("Bob", final_words[b_idx], True, axis_b[b_idx], "final_factor"),
                        ),
                        metadata={"a_idx": a_idx, "b_idx": b_idx},
                    )
                )

        # 3. Counterbalanced board-order forks (puts target in row 3 / row 2 to break position bias).
        rev_perm = (3, 2, 1, 0)
        for a_idx in (0, 1):
            for b_idx in (0, 1):
                secret_word = cands[b_idx * 2 + a_idx]
                games.append(
                    GameSpec(
                        game_id=f"{fam}__order_swap_a{a_idx}_b{b_idx}",
                        family=fam,
                        round_class="order_swap",
                        candidates=permute_tuple(cands, rev_perm),
                        secret=secret_word,
                        clues=(
                            ClueEvent(
                                "Alice",
                                early_words[a_idx],
                                True,
                                permute_tuple(axis_a[a_idx], rev_perm),
                                "early_factor",
                            ),
                            ClueEvent(
                                "Bob",
                                final_words[b_idx],
                                True,
                                permute_tuple(axis_b[b_idx], rev_perm),
                                "final_factor",
                            ),
                        ),
                        board_order=rev_perm,
                        metadata={"a_idx": a_idx, "b_idx": b_idx, "permuted": True},
                    )
                )

        # 4. Speaker-reliability / deceptive-chameleon forks:
        # Three clues: reliable early factor, reliable final factor, PLUS a deceptive/unreliable
        # speaker giving the OPPOSITE early factor or opposite final factor!
        # Variant 4a: Unreliable speaker goes LAST (breaks LastClueOnly vs SpeakerReliability vs CombineClues).
        for a_idx in (0, 1):
            for b_idx in (0, 1):
                secret_idx = b_idx * 2 + a_idx
                opp_a = 1 - a_idx
                games.append(
                    GameSpec(
                        game_id=f"{fam}__rel_deceptive_last_a{a_idx}_b{b_idx}",
                        family=fam,
                        round_class="reliability_fork",
                        candidates=cands,
                        secret=cands[secret_idx],
                        clues=(
                            ClueEvent("Alice", early_words[a_idx], True, axis_a[a_idx], "early_factor"),
                            ClueEvent("Bob", final_words[b_idx], True, axis_b[b_idx], "final_factor"),
                            ClueEvent("Mallory", early_words[opp_a], False, axis_a[opp_a], "deceptive"),
                        ),
                        metadata={"deceptive_pos": 2, "a_idx": a_idx, "b_idx": b_idx},
                    )
                )
                # Variant 4b: Unreliable speaker goes FIRST (breaks FirstClueOnly vs SpeakerReliability).
                games.append(
                    GameSpec(
                        game_id=f"{fam}__rel_deceptive_first_a{a_idx}_b{b_idx}",
                        family=fam,
                        round_class="reliability_fork",
                        candidates=cands,
                        secret=cands[secret_idx],
                        clues=(
                            ClueEvent("Mallory", early_words[opp_a], False, axis_a[opp_a], "deceptive"),
                            ClueEvent("Alice", early_words[a_idx], True, axis_a[a_idx], "early_factor"),
                            ClueEvent("Bob", final_words[b_idx], True, axis_b[b_idx], "final_factor"),
                        ),
                        metadata={"deceptive_pos": 0, "a_idx": a_idx, "b_idx": b_idx},
                    )
                )

        # 5. Conflict / recency / hard-veto forks:
        # Three reliable clues where clue 1 and clue 2 point to opposite values on axis A while
        # clue 3 fixes axis B, PLUS a weak generic clue variant. Separates RecencyWeighted,
        # CombineClues, FirstClueOnly, LastClueOnly, and out-of-set HardVetoConflict!
        for a_idx in (0, 1):
            for b_idx in (0, 1):
                secret_idx = b_idx * 2 + a_idx
                opp_a = 1 - a_idx
                # Mildly noisy early clue followed by strong later clues
                mild_opp = tuple(0.70 if v > 0.5 else 0.30 for v in axis_a[opp_a])
                games.append(
                    GameSpec(
                        game_id=f"{fam}__conflict_recency_a{a_idx}_b{b_idx}",
                        family=fam,
                        round_class="conflict_fork",
                        candidates=cands,
                        secret=cands[secret_idx],
                        clues=(
                            ClueEvent("Alice", f"vague_{early_words[opp_a]}", True, mild_opp, "early_mild_conflict"),
                            ClueEvent("Carol", early_words[a_idx], True, axis_a[a_idx], "middle_factor"),
                            ClueEvent("Bob", final_words[b_idx], True, axis_b[b_idx], "final_factor"),
                        ),
                        metadata={"a_idx": a_idx, "b_idx": b_idx, "conflict": True},
                    )
                )
                # Direct 2-clue contradiction (empty intersection -> triggers hard-veto fallback!)
                games.append(
                    GameSpec(
                        game_id=f"{fam}__conflict_direct_a{a_idx}_b{b_idx}",
                        family=fam,
                        round_class="conflict_fork",
                        candidates=cands,
                        secret=cands[secret_idx],
                        clues=(
                            ClueEvent("Alice", early_words[opp_a], True, axis_a[opp_a], "direct_conflict_early"),
                            ClueEvent("Carol", early_words[a_idx], True, axis_a[a_idx], "direct_conflict_mid"),
                            ClueEvent("Bob", final_words[b_idx], True, axis_b[b_idx], "final_factor"),
                        ),
                        metadata={"a_idx": a_idx, "b_idx": b_idx, "direct_conflict": True},
                    )
                )
                # Generic bluff at the end (tests whether a last-clue policy gets fooled by generic 'Tasty'-style clue)
                games.append(
                    GameSpec(
                        game_id=f"{fam}__generic_last_a{a_idx}_b{b_idx}",
                        family=fam,
                        round_class="clue_fork",
                        candidates=cands,
                        secret=cands[secret_idx],
                        clues=(
                            ClueEvent("Alice", early_words[a_idx], True, axis_a[a_idx], "early_factor"),
                            ClueEvent("Bob", final_words[b_idx], True, axis_b[b_idx], "final_factor"),
                            ClueEvent("Dana", "common", True, generic, "generic_bluff"),
                        ),
                        metadata={"a_idx": a_idx, "b_idx": b_idx, "generic_last": True},
                    )
                )

    return games
