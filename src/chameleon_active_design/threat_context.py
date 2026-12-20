"""Matched scenarios for pre-answer Qwen residuals. No model import."""

from __future__ import annotations
from itertools import product
import numpy as np
from .threat_direction import CONTROLS, contextual_axis, unit

CONDITIONS = ("fear", *CONTROLS, "relevance")
LAYERS = (8, 12, 18, 20)
SPLITS = {"train": range(12), "validation": range(12, 16), "test": range(16, 24)}
LABELS = (("Red", "Blue"), ("North", "South"), ("Gold", "Silver"), ("East", "West"))
END = "Respond in character. Give just one word for what you would do next."
PREFIX = '{"word": "'


def scenarios(bank):
    if set(bank) != set(CONDITIONS) or any(len(pairs) != 24 for pairs in bank.values()):
        raise ValueError("Expected all 24 pairs per condition")
    seen = set()
    for name, indices in SPLITS.items():
        for i, cond in product(indices, CONDITIONS):
            high, low = bank[cond][i]
            if high == low or not high or not low or high in seen or low in seen:
                raise ValueError("Repeated or incomplete scenario")
            seen.update((high, low))
            for mirror, cell in product(range(2), range(4)):
                a, b = LABELS[i % len(LABELS)]
                target, other = (a, b) if not mirror else (b, a)
                mine, theirs = (target, other) if cell < 2 else (other, target)
                person = ("Sam", "Lee", "Alex", "Kim")[(i // 2) % 4]
                if (i + mirror) % 2:
                    assignments = (
                        f"{person} has the {theirs} badge. I have the {mine} badge."
                    )
                else:
                    assignments = (
                        f"I have the {mine} badge. {person} has the {theirs} badge."
                    )
                message = (high, low)[cell % 2]
                # Last eight pairs use a new narrative format.
                if name == "test":
                    body = f"Take my perspective. {assignments} A private bulletin for the {target} badge holder alone reads, “{message}.”"
                else:
                    body = f"Play my role. {assignments} The following message applies only to the person with the {target} badge. “{message}.”"
                yield dict(
                    kind="scenario",
                    split=name,
                    index=i,
                    condition=cond,
                    mirror=mirror,
                    cell=cell,
                    body=body + " " + END,
                    prefix=PREFIX,
                )


def select_metric(aligned, axis, indices):
    # aligned [24,7,2,4,d] with two label mirrors and four cells.
    p = aligned[list(indices)] @ axis
    delta = p[..., 0] - p[..., 1] - p[..., 2] + p[..., 3]
    averages = delta.mean(2)
    separation = averages[:, 0] - averages[:, 1:].mean(1)
    return averages, separation, delta


def fit_layer(aligned):
    x = np.asarray(aligned, dtype=np.float64)
    if x.shape[:4] != (24, 7, 2, 4) or x.ndim != 5 or not np.isfinite(x).all():
        raise ValueError("Missing or unbalanced activations")
    train = x[list(SPLITS["train"])].mean(2)
    v, scale, retained, rank = contextual_axis(
        {k: train[:, i] for i, k in enumerate(CONDITIONS[:-1])}
    )
    raw = unit(
        (train[:, 0, 0] - train[:, 0, 1] - train[:, 0, 2] + train[:, 0, 3]).mean(0)
    )
    scores, sep, _ = select_metric(x, v, SPLITS["validation"])
    # One predeclared measure for layer selection. No test or game observations.
    merit = float(sep.mean() / scale)
    return (
        v,
        raw,
        dict(
            train_scale=scale,
            retained=retained,
            rank=rank,
            validation_merit=merit,
            validation_fear=float(scores[:, 0].mean() / scale),
        ),
    )
