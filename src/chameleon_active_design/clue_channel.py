"""Finite four-player clue rounds. The first player opens blind.

Work conditional on one fixed opening and grid. E is an independent fair
assignment to one of two policies for player 2. Players 3 and 4 see the
secret and the ordered public words, never E. The secret is uniform.
All inputs are probabilities of *displayed* clues. No model runtime is used.
"""

from __future__ import annotations

import numpy as np


def _probabilities(values, shape, name):
    p = np.asarray(values, dtype=float)
    if p.shape != shape or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError(f"{name}: expected finite nonnegative probabilities of shape {shape}")
    if not np.allclose(p.sum(axis=-1), 1, rtol=0, atol=1e-10):
        raise ValueError(f"{name}: every conditional distribution must sum to one")
    return p


def clue_tree(second, third, fourth):
    """Return joint distributions on (E, secret, flattened prefix) by seat.

    second[e,s,b], third[s,b,c], fourth[s,b,c,d] are stochastic kernels.
    The latter two cannot depend directly on the intervention. Different
    numbers of possible words for different seats are allowed.
    """
    second, third, fourth = (np.asarray(p) for p in (second, third, fourth))
    if (second.ndim, third.ndim, fourth.ndim) != (3, 3, 4):
        raise ValueError("expected two policies at seat 2 only, then two shared kernels")
    _, n, b = second.shape
    c, d = third.shape[-1], fourth.shape[-1]
    if min(n, b, c, d) < 1:
        raise ValueError("empty secret or word set")
    p = _probabilities(second, (2, n, b), "second") / (2 * n)
    u = p[..., None] * _probabilities(third, (n, b, c), "third")
    v = u[..., None] * _probabilities(fourth, (n, b, c, d), "fourth")
    return p, u.reshape(2, n, -1), v.reshape(2, n, -1)


def _entropy(p):
    positive = p[p > 0]
    return -float(positive @ np.log2(positive))


def evidence(joint):
    """Information in bits and best single-guess accuracy at one prefix."""
    p = np.asarray(joint, dtype=float)
    if p.ndim != 3 or p.shape[0] != 2 or min(p.shape) == 0:
        raise ValueError("expected a nonempty edit × secret × transcript joint")
    if not np.isfinite(p).all() or (p < 0).any() or not np.allclose(
        p.sum(axis=2), 1 / (2 * p.shape[1]), rtol=0, atol=1e-10
    ):
        raise ValueError("expected independent fair edit and uniform secret")
    eh, sh, h = p.sum(axis=1), p.sum(axis=0), p.sum(axis=(0, 1))
    # Compute separately so the chain-rule equality is a real check.
    public = 1 + _entropy(h) - _entropy(eh)
    known = 1 + _entropy(sh) - _entropy(p)
    price = (_entropy(sh) - _entropy(h)) - (_entropy(p) - _entropy(eh))
    return {
        "edit_bits_public": public,
        "edit_bits_given_secret": known,
        "secret_loss_from_hidden_edit_bits": price,
        "edit_accuracy_public": float(eh.max(axis=0).sum()),
        "edit_accuracy_given_secret": float(p.max(axis=0).sum()),
        "secret_bits_public": float(np.log2(p.shape[1]) + _entropy(h) - _entropy(sh)),
        "secret_accuracy_public": float(sh.max(axis=0).sum()),
        "secret_accuracy_given_edit": float(p.max(axis=1).sum()),
    }


def trajectory(second, third, fourth):
    """Check the conservation identity and return prefix diagnostics."""
    rows = [evidence(p) for p in clue_tree(second, third, fourth)]
    budget = rows[0]["edit_bits_given_secret"]
    previous = 0
    for row in rows:
        public = row["edit_bits_public"]
        if (abs(row["edit_bits_given_secret"] - budget) > 1e-9
                or abs(public + row["secret_loss_from_hidden_edit_bits"] - budget) > 1e-9
                or public < previous - 1e-9):
            raise ArithmeticError("inconsistent information accounting")
        previous = public
    return rows


def reader_losses(joint, forecasts):
    """Log losses (bits), rows for generating policy, columns for reader.

    forecasts[j, h, s] is a frozen reader's distribution on all secrets at h.
    Require full support so crossed log losses and their interaction are finite.
    """
    p = np.asarray(joint, dtype=float)
    evidence(p)
    q = _probabilities(forecasts, (2, p.shape[2], p.shape[1]), "readers")
    if (q <= 0).any():
        raise ValueError("reader probabilities must be positive")
    return -2 * np.einsum("esh,jhs->ej", p, np.log2(q))


def response_controls(second, third, fourth):
    """Separate response to a word from discovery of a hidden policy.

    Intervene uniformly on the word heard by the two later players to
    measure uptake. In a separate replay, send them a word redrawn from
    the pooled policy at the *same* secret. The observer still sees the
    real second word and the joint (not independently shuffled) suffix.
    """
    b, _, leaf = clue_tree(second, third, fourth)
    _, n, words = b.shape
    cd = np.asarray(third)[..., None] * np.asarray(fourth)
    cd = cd.reshape(n, words, -1)
    uptake = np.mean([
        _entropy(kernel.mean(axis=0)) - np.mean([_entropy(row) for row in kernel])
        for kernel in cd
    ])
    pooled_suffix = leaf.reshape(2, n, words, -1).sum(axis=(0, 2)) * n
    replay = (b[..., None] * pooled_suffix[None, :, None, :]).reshape(leaf.shape)
    replay_bits = evidence(replay)["edit_bits_public"]
    return {
        "uniform_word_uptake_bits": float(uptake),
        "same_secret_replay_edit_bits": replay_bits,
        "live_minus_replay_edit_bits": evidence(leaf)["edit_bits_public"] - replay_bits,
    }


def independent_secret(second):
    """Give seat 2 a fresh independent draw from the uniform secret prior.

    This preserves both arms' word frequencies while destroying the link to
    the actual secret. Conditional on seat 2's word, later speakers cannot
    reveal anything further about E in this control.
    """
    p = np.asarray(second, dtype=float)
    if p.ndim != 3 or p.shape[0] != 2 or min(p.shape) == 0:
        raise ValueError("expected two policies with secret and word axes")
    _probabilities(p, p.shape, "second")
    return np.broadcast_to(p.mean(axis=1, keepdims=True), p.shape).copy()


def example(copy_rate, accuracy=0.9):
    """An invented four-word code on sixteen items, conditional on an opener.

    Secret s has group g = s // 4 and within-group index s % 4.
    Seat 2 reports g or its paired neighbour (g XOR 1). E swaps those odds.
    Seat 3 copies with the stated probability and otherwise says g exactly.
    Seat 4 reveals the within-group index. These are artificial policies.
    """
    if not (0 <= copy_rate <= 1 and 0 <= accuracy <= 1):
        raise ValueError("expected rates in [0, 1]")
    s = np.arange(16)
    word = np.eye(4)
    true, other = word[s // 4], word[(s // 4) ^ 1]
    second = np.stack([accuracy * true + (1 - accuracy) * other,
                       accuracy * other + (1 - accuracy) * true])
    third = copy_rate * word[None, :, :] + (1 - copy_rate) * true[:, None, :]
    fourth = np.broadcast_to(word[s % 4, None, None, :], (16, 4, 4, 4))
    return second, third, fourth
