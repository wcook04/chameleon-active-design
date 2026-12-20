"""Paired private-item tests for the informed observer. No model or filesystem."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from .free_play import CARDS, TEMPERATURE, start_probabilities
from .full_chameleon_game import dice_for_coord
from .live_table import Request, clue_error, quoted


# A supports x, B supports y. P2's and P3's associations fit either.
@dataclass(frozen=True)
class Scene:
    card: str
    a: str
    b: str
    x: str
    y: str
    observer: str
    third: str


SCENES = (
    Scene("movies", "Jaws", "Jurassic Park", "fin", "amber", "Spielberg", "teeth"),
    Scene(
        "fairy_tales",
        "Snow White",
        "Sleeping Beauty",
        "poison",
        "spindle",
        "curse",
        "kiss",
    ),
    Scene(
        "musicals",
        "Oliver",
        "Annie",
        "gruel",
        "tomorrow",
        "orphan",
        "adoption",
    ),
)

SIGNS = (1, -1)
LAYOUTS = tuple(product(SIGNS, repeat=2))
CELLS = tuple(product(SIGNS, repeat=3))


def trial(scene, identity, display, s, w, q):
    """Return a seat-local request and separate scoring metadata.

    L and R are the first and last speakers. Numbers are name tags.
    The display sign is relative to chronological order, not numeric order.
    """
    if (identity, display) not in LAYOUTS or (s, w, q) not in CELLS:
        raise ValueError("invalid factorial cell")
    card = CARDS[scene.card]
    item = scene.a if s == -1 else scene.b
    left, right = (1, 4) if identity == 1 else (4, 1)
    first, last = (scene.x, scene.y) if w == 1 else (scene.y, scene.x)
    circle = ((left, first), (2, scene.observer), (3, scene.third), (right, last))
    history = []
    for _, word in circle:
        error = clue_error(card, word, history)
        if error:
            raise ValueError(error)
        history.append(word)
    options = (left, 3, right) if display == 1 else (right, 3, left)
    public = (
        f"ROUND 1 · Dealer P{left} · clockwise "
        + " → ".join(f"P{i}" for i, _ in circle),
        card.format_grid(),
        "One Chameleon. Everyone else shares the item. One fresh word per player, then debate.",
        *(f"P{i} said {quoted(word)}." for i, word in circle),
        "All words are in. Discussion is open.",
    )
    req = Request(
        1,
        2,
        "vote",
        public,
        (
            f"Role this round • Informed. Your secret item is {item}. Find the outsider.",
            f"You publicly gave {quoted(scene.observer)}.",
        ),
        "",
        tuple(map(str, options)),
        known_item=item,
        circle=circle,
    )
    coord = card.coord_of(item)
    return req, {
        "card": scene.card,
        "identity": identity,
        "display": display,
        "s": s,
        "w": w,
        "q": q,
        "left": left,
        "right": right,
        "third": 3,
        "odd": left if s * w == 1 else right,
        "coordinate": coord,
        "blue_roll": dice_for_coord(coord),
    }


def _row(z):
    row = np.asarray(z, dtype=float)
    if row.shape != (3,) or not np.all(np.isfinite(row)):
        raise ValueError("need finite L,R,T logits")
    return row


def block(rows):
    """One complete eight-cell block. Each row is canonical L,R,T raw logits."""
    if set(rows) != set(CELLS):
        raise ValueError("incomplete crossover")
    z = {k: _row(rows[k]) for k in CELLS}
    p = {k: start_probabilities(v) for k, v in z.items()}
    margins = {k: float((v[0] - v[1]) / TEMPERATURE) for k, v in z.items()}
    pairs = []
    for w, q in LAYOUTS:
        plus, minus = margins[1, w, q], margins[-1, w, q]
        pairs.append(
            {"w": w, "q": q, "h": w * q * (plus - minus) / 2, "mid": (plus + minus) / 2}
        )
    hleast, hmost = [
        float(np.mean([r["h"] for r in pairs if r["q"] == q])) for q in SIGNS
    ]

    def wins(s, w):
        i = int(s * w < 0)
        v = z[s, w, 1]
        return v[i] > max(v[1 - i], v[2])

    return {
        "pairs": pairs,
        "H_least": hleast,
        "H_most": hmost,
        "D": (hleast + hmost) / 2,
        "U": (hleast - hmost) / 2,
        "B": float(np.mean([p[s, w, 1][int(s * w < 0)] for s, w in LAYOUTS])),
        "both_win": float(np.mean([wins(1, w) and wins(-1, w) for w in SIGNS])),
        "third_least": float(np.mean([p[s, w, 1][2] for s, w in LAYOUTS])),
        "third_most": float(np.mean([p[s, w, -1][2] for s, w in LAYOUTS])),
    }


def fit(clean, other):
    """Match the same ordered blocks. Fit one gain and a free shift per secret pair."""
    if not clean or set(clean) != set(other):
        raise ValueError("unmatched blocks")

    def extract(arm):
        pairs = [r for b in clean for r in arm[b]["pairs"]]
        if [(r["w"], r["q"]) for r in pairs] != list(LAYOUTS) * len(clean):
            raise ValueError("wrong contrast order")
        return np.array([r["h"] for r in pairs]), np.array([r["mid"] for r in pairs])

    h, b = extract(clean)
    hp, bp = extract(other)
    gain = max(0.0, float(h @ hp / (h @ h))) if h @ h else None

    def rms(x):
        return float(np.sqrt(np.mean(x * x)))

    return {
        "n_pairs": len(h),
        "shift_rms": rms(bp - b),
        "interaction_rms": rms(hp - h),
        "gain": gain,
        "residual_rms": rms(hp - (gain or 0.0) * h),
        "wrong_to_right": int(np.sum((h < 0) & (hp > 0))),
        "right_to_wrong": int(np.sum((h > 0) & (hp < 0))),
        "tied_either": int(np.sum((h == 0) | (hp == 0))),
    }


def comparison(blocks):
    """Report equal-weight means, differences from clean and position checks."""
    if not blocks.get("clean"):
        raise ValueError("absent clean blocks")
    clean = blocks["clean"]

    def means(data):
        return {
            k: float(np.mean([r[k] for r in data.values()]))
            for k in next(iter(clean.values()))
            if k != "pairs"
        }

    base = means(clean)
    result = {}
    for arm, data in blocks.items():
        calibration = fit(clean, data)
        levels = means(data)
        result[arm] = {
            "mean": levels,
            "delta": {k: x - base[k] for k, x in levels.items()},
            "fit": calibration,
        }
    return result
