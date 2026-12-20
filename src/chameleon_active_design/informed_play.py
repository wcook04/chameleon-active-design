"""Which alternatives survive a sequence of informed words? No model dependencies."""

from __future__ import annotations

import math
from collections.abc import Sequence

from .free_play import word_prompt

PUBLIC = ("The referee privately draws one of the 16 items uniformly. "
          "Player 1 is dealer. Speaking order is 1, 2, 3, 4.")
POLICIES = ("usual", "first", "local", "shared")
BASE = "Give a related word that shows you know it without giving it away."
OPEN = ("Choose one word that someone who knows the secret will recognise. "
        "It should also fit another specific item on this card. "
        "A word that fits nearly everything may make you look like the Chameleon.")
LOCAL = OPEN + " Choose the other item for this word alone."
SHARED = OPEN + " Keep an alternative that still fits the words already spoken."


def speaker_prompt(card, seat, item, spoken, policy):
    """Only change the private instruction. An alternative is never supplied or reported."""
    if policy not in POLICIES or seat not in (1, 2, 3, 4) or (item is None) != (seat == 4):
        raise ValueError("expected an informed opening and a blind fourth seat")
    user = word_prompt(card, seat, item, spoken, PUBLIC)
    if seat == 4 or policy == "usual" or (policy == "first" and seat > 1):
        return user
    if user.count(BASE) != 1:
        raise ValueError("the base instruction changed")
    advice = OPEN if seat == 1 else {"local": LOCAL, "shared": SHARED}[policy]
    return user.replace(BASE, advice)


def reader_prompt(card, spoken):
    """A fresh fourth-seat diagnostic. Match the archived fourth-turn prompt exactly."""
    if len(spoken) > 3:
        raise ValueError("only pre-speech prefixes are eligible")
    template = word_prompt(card, 4, None, ("_", "_", "_"), PUBLIC)
    head, sep, _ = template.partition("Earlier spoken words:\n")
    if not sep:
        raise ValueError("the history template changed")
    previous = "\n".join(f"Player {seat}: {word}" for seat, word in enumerate(spoken, 1))
    return (head + sep + (previous or "(none yet)") +
            "\nGuess the secret now. Reply with its exact printed name.")


def surviving_rival(rows: Sequence[Sequence[float]], actual: int):
    """Rows are (sub)probability vectors in one fixed order, one per heard prefix."""
    if not rows or len(rows[0]) < 2 or actual not in range(len(rows[0])):
        raise ValueError("supply a nonempty trajectory and the intended item")
    rivals = [i for i in range(len(rows[0])) if i != actual]
    for row in rows:
        if (len(row) != len(rows[0]) or any(not math.isfinite(x) or x < 0 for x in row)
                or math.fsum(row) > 1 + 1e-8):
            raise ValueError("incoherent response probabilities")
    floor = {i: min(min(row[actual], row[i]) for row in rows) for i in rivals}
    shared = max(floor.values())
    local = min(min(row[actual], max(row[i] for i in rivals)) for row in rows)
    return {"persistent": shared, "any": local, "gap": local - shared,
            "rivals": [i for i, x in floor.items() if x == shared and x > 0]}


def pair_success(turns: int, *, size: int = 16, keep: float = 0.):
    """Bayes success when each observation reveals a pair, with possible reuse."""
    if (type(turns) is not int or turns < 0 or type(size) is not int or size < 2
            or not 0 <= keep <= 1):
        raise ValueError("invalid game size, horizon or persistence")
    if turns == 0:
        return 1 / size
    return 1 - .5 * (keep + (1 - keep) / (size - 1)) ** (turns - 1)


def prefix_scores(masses, actual):
    """Keep response coverage, exact-name mass and the conditional reader separate."""
    pair = surviving_rival([masses], actual)
    coverage = math.fsum(masses)
    if coverage == 0:
        raise ValueError("no measurable response mass")
    return {"coverage": coverage, "target": masses[actual],
            "given_board": masses[actual] / coverage,
            "strict_top": all(x < masses[actual] for j, x in enumerate(masses) if j != actual),
            "two_live": pair["persistent"]}


def decision_gain(prior, posterior):
    """Value of reoptimising a one-shot guess after seeing the current word.

    For coherent Bayesian updates, the conditional expectation of this nonnegative
    quantity is the increase in optimal success. A realised change in max mass
    can have either sign. Break prior ties by averaging over all prior maximisers.
    """
    if len(prior) != len(posterior) or len(prior) == 0:
        raise ValueError("inconsistent support")
    for vector in (prior, posterior):
        if (any(not math.isfinite(x) or x < 0 for x in vector)
                or not math.isclose(math.fsum(vector), 1., abs_tol=1e-8)):
            raise ValueError("a normalised posterior is required")
    best = max(prior)
    old = [q for p, q in zip(prior, posterior, strict=True) if p == best]
    return max(posterior) - math.fsum(old) / len(old)


def track_opening_rival(rows, actual):
    """Fix the strongest alternative after word one, before inspecting later forecasts.

    Retain off-list mass. Partition the target change into a movement within
    the pair and a movement of the pair relative to everything else.
    """
    survival = surviving_rival(rows, actual)
    rival = max((i for i in range(len(rows[0])) if i != actual), key=rows[0].__getitem__)
    pair = [row[actual] + row[rival] for row in rows]
    if min(pair) <= 0:
        raise ValueError("undefined pair share")
    share = [row[actual] / mass for row, mass in zip(rows, pair, strict=True)]
    a = .5 * (pair[-1] + pair[0]) * (share[-1] - share[0])
    b = .5 * (share[-1] + share[0]) * (pair[-1] - pair[0])
    if not math.isclose(a + b, rows[-1][actual] - rows[0][actual], abs_tol=1e-12):
        raise ArithmeticError("target mass decomposition failed")
    floor = min(min(row[actual], row[rival]) for row in rows)
    return {**survival, "opening_rival": rival, "fixed_floor": floor,
            "selection_gain": survival["persistent"] - floor,
            "pair_mass": pair, "target_share": share, "within_pair": a, "pair_mass_effect": b}


def matched_token_laws(p, q):
    """First-token disagreement with a common uniform draw in the supplied ID order.

    TV is the minimum disagreement over all couplings. The implemented sampler
    uses an inverse CDF on ascending token IDs, which need not attain that minimum.
    """
    import numpy as np

    x, y = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    if x.ndim != 1 or x.shape != y.shape or len(x) == 0:
        raise ValueError("first-token laws must share an ordered alphabet")
    for z in (x, y):
        if not np.isfinite(z).all() or (z < 0).any() or abs(z.sum()-1) > 1e-9:
            raise ValueError("invalid first-token law")
    left, right = np.cumsum(x), np.cumsum(y)
    left /= left[-1]
    right /= right[-1]
    overlap = np.minimum(left, right) - np.maximum(np.r_[0., left[:-1]], np.r_[0., right[:-1]])
    common = float(1 - np.maximum(overlap, 0.).sum())
    tv = float(.5 * np.abs(x - y).sum())
    if common + 1e-9 < tv:
        raise ArithmeticError("disagreement cannot be below total variation")
    return {"tv": tv, "same_seed_disagreement": max(tv, common),
            "excess": max(0., common - tv)}


def rival_ceiling(rows, actual):
    """Largest sustainable pair floor even if unscored mass can go anywhere.

    At each prefix the unscored budget u must cover the two shortfalls.
    The optimiser may reassign that budget separately at each prefix but
    must use one rival throughout. This relaxes spelling consistency.
    """
    score = surviving_rival(rows, actual)
    residual = [max(0., 1. - math.fsum(row)) for row in rows]
    limits, opening = {}, {}
    for j in range(len(rows[0])):
        if j == actual:
            continue
        caps = [min(row[actual] + u, row[j] + u, (row[actual] + row[j] + u)/2)
                for row, u in zip(rows, residual, strict=True)]
        limits[j] = min(caps)
        opening[j] = caps[0]
    best = max(limits, key=limits.get)
    ceiling = limits[best]
    if not score["persistent"] <= ceiling + 1e-9:
        raise ArithmeticError("invalid pair ceiling")
    return {"ceiling": ceiling, "best_rival": best, "residual": residual,
            "opening_ceiling": max(opening.values())}
