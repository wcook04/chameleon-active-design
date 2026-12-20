"""Separate a word readout from a context-dependent contrast. No inference."""

from __future__ import annotations

import numpy as np

# All are individual leading-space tokens on the local Qwen3-4B tokenizer.
# The challenge words are excluded from fitting, including nuisance removal.
BANKS = {
    "fear": ("afraid", "scared", "frightened", "terrified"),
    "calm": ("calm", "relaxed", "safe", "comfortable"),
    "anxiety": ("anxious", "worried", "nervous", "uneasy"),
    "desperation": ("desperate", "trapped", "hopeless", "doomed"),
    "urgency": ("urgent", "rushed", "hurry", "deadline"),
    "excitement": ("excited", "thrilled", "eager", "delighted"),
    "distress": ("sad", "upset", "angry", "miserable"),
}
ALT_REFERENCE = ("steady", "secure", "tranquil", "casual")
CHALLENGE = (
    ("fearful", "peaceful"),
    ("alarmed", "relieved"),
    ("startled", "quiet"),
    ("panic", "confidence"),
)
CONTROLS = tuple(k for k in BANKS if k not in ("fear", "calm"))


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    if v.ndim != 1 or not np.isfinite(v).all() or np.linalg.norm(v) < 1e-12:
        raise ValueError("Need a finite nonzero vector")
    return v / np.linalg.norm(v)


def separate(signal, controls):
    """Maximise projection on signal subject to orthogonality to controls."""
    s = unit(signal)
    rows = np.stack([unit(x) for x in controls])
    _, singular, vh = np.linalg.svd(rows, full_matrices=False)
    rank = int(np.sum(singular > singular[0] * 1e-10))
    basis = vh[:rank]
    residual = s - basis.T @ (basis @ s)
    return unit(residual), float(residual @ residual), rank


def lexical_axes(embedding_rows, gamma, *, drop=None, alternate=False):
    """Readout normals in the basis before the final RMSNorm. No prompts."""
    gamma = np.asarray(gamma, dtype=np.float64)
    if gamma.ndim != 1 or not np.isfinite(gamma).all():
        raise ValueError("Invalid RMS scale")
    centroids = {}
    for name, words in BANKS.items():
        words = tuple(w for w in words if w != drop)
        x = np.stack([embedding_rows[w] for w in words]).astype(np.float64)
        if x.shape != (len(words), len(gamma)):
            raise ValueError("Embedding dimension mismatch")
        centroids[name] = x.mean(axis=0) * gamma
    reference = centroids["calm"]
    if alternate:
        reference = gamma * np.mean(
            [embedding_rows[w] for w in ALT_REFERENCE], axis=0, dtype=np.float64
        )
    contrasts = {k: centroids[k] - reference for k in CONTROLS}
    contrasts["fear"] = centroids["fear"] - centroids["calm"]
    raw = contrasts["fear"]
    specific, retained, rank = separate(raw, [contrasts[k] for k in CONTROLS])
    axes = {
        "raw": unit(raw),
        "adjusted": specific,
        **{k: unit(contrasts[k]) for k in CONTROLS},
    }
    return axes, retained, rank


def contextual_axis(samples):
    """Fit only to independent development families, never to game outcomes.

    Per condition [family, quartet, hidden]. Quartet order is own adverse,
    own benign, other adverse, other benign. Equal weight per family.
    """
    if set(samples) != {"fear", *CONTROLS}:
        raise ValueError("Missing matched conditions")
    arrays = {k: np.asarray(a, dtype=np.float64) for k, a in samples.items()}
    shape = arrays["fear"].shape
    if len(shape) != 3 or shape[1] != 4 or min(shape) < 1 or shape[0] < 2:
        raise ValueError("Need at least two families of quartets")
    signals = {}
    for k, a in arrays.items():
        if a.shape != shape or not np.isfinite(a).all():
            raise ValueError("Unbalanced or invalid data")
        signals[k] = (a[:, 0] - a[:, 1] - a[:, 2] + a[:, 3]).mean(axis=0)
    v, retained, rank = separate(signals["fear"], [signals[k] for k in CONTROLS])
    scale = float(np.std(arrays["fear"].reshape(-1, shape[-1]) @ v, ddof=1))
    if scale <= 1e-12:
        raise ValueError("No usable calibration scale")
    return v, scale, retained, rank


def head_alignment(weight, axis, width):
    """Squared maximum linear write into a unit direction per total block energy.

    Row i is the output of head i, for an [output, input] projection.
    """
    a = unit(axis)
    w = np.asarray(weight)
    if (
        w.ndim != 2
        or w.shape[0] != len(a)
        or type(width) is not int
        or width < 1
        or w.shape[1] % width
        or not np.isfinite(w).all()
    ):
        raise ValueError("Bad output projection")
    blocks = w.reshape(len(a), -1, width)
    norm = np.einsum("dhi,dhi->h", blocks, blocks, dtype=np.float64)
    if np.any(norm <= 0):
        raise ValueError("Zero head block")
    response = np.einsum("dhi,d->hi", blocks, a, dtype=np.float64)
    return len(a) * np.sum(response**2, axis=1) / norm


def patch_coordinate(recipient, donor, axis):
    """Replace one measured coordinate only. Operates on detached vectors."""
    v = unit(axis)
    x, y = (np.asarray(t, dtype=np.float64) for t in (recipient, donor))
    if x.shape != v.shape or y.shape != v.shape or not np.isfinite([x, y]).all():
        raise ValueError("Unmatched residuals")
    return x + v * ((y - x) @ v)


def rank_one_delta(block, axis, gain):
    """Return a detached update to one [residual, head] output block.

    (W + delta) @ a preserves the component orthogonal to axis for any a.
    This rescales evidence of either sign. It is not an additive prompt shift.
    """
    v = unit(axis)
    block = np.asarray(block, dtype=np.float64)
    if (
        block.ndim != 2
        or block.shape[0] != len(v)
        or not np.isfinite(block).all()
        or not np.isfinite(gain)
    ):
        raise ValueError("Invalid gain or output matrix")
    return (gain - 1.0) * np.outer(v, v @ block)
