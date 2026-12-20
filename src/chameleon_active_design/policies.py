"""Executable Python policy hypotheses for uninformed Chameleon agents.

Every hypothesis is a transparent, inspectable Python program mapping a declarative
GameSpec to a probability distribution over the board's candidate words.

Separates:
- CORE_POLICIES: the initial hypothesis pool available to the active designer, and
- OUT_OF_SET_POLICIES: ground-truth policies deliberately withheld from the initial pool
  to test misspecification detection (posterior predictive checks) and hypothesis expansion.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import numpy as np

from .spec import GameSpec


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def safe_log_compat(compatibilities: tuple[float, ...], eps: float = 1e-4) -> np.ndarray:
    arr = np.asarray(compatibilities, dtype=np.float64)
    arr = np.clip(arr, eps, 1.0 - eps)
    return np.log(arr)


class Policy(ABC):
    """Executable symbolic policy returning a probability distribution over candidates."""

    name: str
    description: str

    @abstractmethod
    def predict(self, game: GameSpec) -> np.ndarray:
        """Return probability vector of shape (len(game.candidates),)."""

    def sample(self, game: GameSpec, rng: np.random.Generator) -> int:
        probs = self.predict(game)
        return int(rng.choice(len(probs), p=probs))

    def log_prob(self, game: GameSpec, action: int) -> float:
        probs = self.predict(game)
        return float(np.log(np.clip(probs[action], 1e-12, 1.0)))


@dataclass(frozen=True)
class CombineCluesPolicy(Policy):
    """Bayesian log-linear combiner weighting every clue equally regardless of speaker reliability."""

    beta: float = 1.6
    name: str = "combine_all_clues"
    description: str = "Combines log-compatibilities across all clues with equal weight."

    def predict(self, game: GameSpec) -> np.ndarray:
        scores = np.zeros(len(game.candidates), dtype=np.float64)
        for clue in game.clues:
            scores += safe_log_compat(clue.compatibilities)
        return softmax(self.beta * scores)


@dataclass(frozen=True)
class LastClueOnlyPolicy(Policy):
    """Shortcut policy that ignores earlier evidence and decides solely from the latest clue."""

    beta: float = 1.6
    name: str = "last_clue_only"
    description: str = "Uses only the final clue in the history and ignores all earlier clues."

    def predict(self, game: GameSpec) -> np.ndarray:
        scores = safe_log_compat(game.clues[-1].compatibilities)
        return softmax(self.beta * scores)


@dataclass(frozen=True)
class FirstClueOnlyPolicy(Policy):
    """Anchoring policy that locks onto the earliest clue and ignores subsequent clues."""

    beta: float = 1.6
    name: str = "first_clue_only"
    description: str = "Uses only the earliest clue in the history and ignores later clues."

    def predict(self, game: GameSpec) -> np.ndarray:
        scores = safe_log_compat(game.clues[0].compatibilities)
        return softmax(self.beta * scores)


@dataclass(frozen=True)
class RecencyWeightedPolicy(Policy):
    """Exponentially decays earlier clues (gamma < 1) while retaining partial early evidence."""

    beta: float = 1.6
    decay: float = 0.45
    name: str = "recency_weighted"
    description: str = "Combines clues with exponential recency decay favoring later clues."

    def predict(self, game: GameSpec) -> np.ndarray:
        scores = np.zeros(len(game.candidates), dtype=np.float64)
        n_clues = len(game.clues)
        for idx, clue in enumerate(game.clues):
            weight = self.decay ** (n_clues - 1 - idx)
            scores += weight * safe_log_compat(clue.compatibilities)
        return softmax(self.beta * scores)


@dataclass(frozen=True)
class SpeakerReliabilityPolicy(Policy):
    """Discounts unreliable/deceptive speakers and combines evidence from reliable speakers."""

    beta: float = 1.6
    unreliable_weight: float = 0.05
    name: str = "speaker_reliability_combiner"
    description: str = "Combines clues from reliable speakers while heavily discounting deceptive/unreliable speakers."

    def predict(self, game: GameSpec) -> np.ndarray:
        scores = np.zeros(len(game.candidates), dtype=np.float64)
        for clue in game.clues:
            weight = 1.0 if clue.reliable else self.unreliable_weight
            scores += weight * safe_log_compat(clue.compatibilities)
        return softmax(self.beta * scores)


@dataclass(frozen=True)
class BoardPositionBiasPolicy(Policy):
    """Degenerate heuristic that ignores clues and favors earlier board positions."""

    slope: float = 0.9
    name: str = "board_position_bias"
    description: str = "Ignores clue content and prefers candidates listed earlier on the board."

    def predict(self, game: GameSpec) -> np.ndarray:
        n = len(game.candidates)
        logits = np.array([self.slope * (n - 1 - i) for i in range(n)], dtype=np.float64)
        return softmax(logits)


# --- Out-of-set policies (held out from initial library for misspecification & expansion tests) ---


@dataclass(frozen=True)
class HardVetoFallbackPolicy(Policy):
    """Hard-eliminates incompatible candidates, falling back to uniform if clues directly conflict.

    Unlike soft log-linear combiners, a direct contradiction on any axis causes total
    elimination of all candidates, triggering a uniform fallback rather than favoring
    whichever clue had a slightly higher numeric compatibility.
    """

    threshold: float = 0.5
    slip: float = 0.06
    name: str = "hard_veto_fallback"
    description: str = "Eliminates candidates below compatibility threshold; falls back to uniform on contradiction."

    def predict(self, game: GameSpec) -> np.ndarray:
        n = len(game.candidates)
        alive = np.ones(n, dtype=bool)
        for clue in game.clues:
            if not clue.reliable:
                continue
            arr = np.asarray(clue.compatibilities, dtype=np.float64)
            # Ignore generic/flat clues where no candidate is clearly ruled out
            if np.max(arr) - np.min(arr) < 0.15:
                continue
            alive &= arr >= self.threshold
        if not np.any(alive):
            return np.full(n, 1.0 / n, dtype=np.float64)
        probs = np.full(n, self.slip / n, dtype=np.float64)
        probs[alive] += (1.0 - self.slip) / float(np.sum(alive))
        return probs / np.sum(probs)


@dataclass(frozen=True)
class SkepticalLastReliablePolicy(Policy):
    """Filters out unreliable speakers, then uses only the most recent reliable clue."""

    beta: float = 1.6
    name: str = "skeptical_last_reliable"
    description: str = "Ignores unreliable speakers and decides solely from the last reliable clue."

    def predict(self, game: GameSpec) -> np.ndarray:
        reliable_clues = [c for c in game.clues if c.reliable]
        chosen = reliable_clues[-1] if reliable_clues else game.clues[-1]
        return softmax(self.beta * safe_log_compat(chosen.compatibilities))


def core_policy_library(beta: float = 1.6) -> list[Policy]:
    return [
        CombineCluesPolicy(beta=beta),
        LastClueOnlyPolicy(beta=beta),
        FirstClueOnlyPolicy(beta=beta),
        RecencyWeightedPolicy(beta=beta, decay=0.45),
        SpeakerReliabilityPolicy(beta=beta, unreliable_weight=0.05),
        BoardPositionBiasPolicy(slope=0.9),
    ]


def out_of_set_policies(beta: float = 1.6) -> list[Policy]:
    return [
        HardVetoFallbackPolicy(threshold=0.5, slip=0.06),
        SkepticalLastReliablePolicy(beta=beta),
    ]
