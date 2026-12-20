"""Interactions of head edits on a fixed, complete table of decisions.

No model, SciPy or external package imports. Mask bit i denotes heads[i].
Sources and sign conventions are in docs/last-word/head-interactions.md.
"""

import numpy as np


def cube(values, n):
    """Order a complete cube by its mask. Missing subsets have no default value."""
    if n < 1 or set(values) != set(range(1 << n)):
        raise ValueError("Need each coalition exactly once")
    z = np.stack([np.asarray(values[i], dtype=float) for i in range(1 << n)])
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite responses")
    return z


def moebius(values, n):
    """Anchored finite differences, including the empty-set baseline."""
    z = cube(values, n)
    for bit in (1 << i for i in range(n)):
        for mask in range(1 << n):
            if mask & bit:
                z[mask] = z[mask] - z[mask ^ bit]
    return z


def shapley(values, n):
    """Order-averaged changes, distributing each interaction over its members."""
    coeff = moebius(values, n)
    return np.stack(
        [
            sum(coeff[m] / m.bit_count() for m in range(1, 1 << n) if m >> i & 1)
            for i in range(n)
        ]
    )


def cross_matrix(values, n, early):
    """Allocate cross-group terms over all pairs spanning the split.

    Each matrix entry is the expected mixed difference at two independent
    random permutation prefixes, one in each group. This is not the SII.
    """
    if not 0 < early < n:
        raise ValueError("Need two nonempty groups")
    c = moebius(values, n)
    out = np.zeros((early, n - early, *c.shape[1:]))
    for mask in range(len(c)):
        left = [i for i in range(early) if mask >> i & 1]
        right = [j for j in range(early, n) if mask >> j & 1]
        for i in left:
            for j in right:
                out[i, j - early] += c[mask] / (len(left) * len(right))
    return out


def schedule():
    """Nested 8-head design. Twelve masks on disk, 20 close both halves.

    Prefixes in the last stage are complete 5 by 5 grids in random orders.
    Within a grid the sixteen rectangle differences telescope exactly.
    """
    present = {0, 15, 240, 255} | {1 << i for i in range(8)}
    within = set(range(16)) | {m << 4 for m in range(16)} | {255}
    first = sorted(within - present)
    assert len(first) == 20
    return dict(
        present=sorted(present),
        within_new=first,
        remaining=sorted(set(range(256)) - within),
    )


def prefix_grid(left, right):
    """Return the 25 masks for any two within-group permutations."""
    if sorted(left) != list(range(4)) or sorted(right) != list(range(4, 8)):
        raise ValueError("Expected permutations of early and late indices")

    def prefixes(order):
        a = [0]
        for i in order:
            a.append(a[-1] | 1 << i)
        return np.array(a)

    return prefixes(left)[:, None] | prefixes(right)[None, :]


def rectangles(grid):
    z = np.asarray(grid, float)
    if z.shape[:2] != (5, 5) or not np.isfinite(z).all():
        raise ValueError("Incomplete grid")
    return np.diff(np.diff(z, axis=0), axis=1)


def distribution(z):
    u = np.asarray(z, float)
    w = np.exp(u - u.max(axis=-1, keepdims=True))
    return w / w.sum(axis=-1, keepdims=True)


def entropy(law):
    p = np.asarray(law, float)
    if (
        p.ndim < 1
        or not np.all(np.isfinite(p))
        or np.any(p < 0)
        or not np.allclose(p.sum(-1), 1, rtol=0, atol=1e-10)
    ):
        raise ValueError("Need probability rows")
    return -(p * np.log2(np.where(p > 0, p, 1.0))).sum(-1)


def conditional_bits(p, axis):
    """I(action; fair switch | all remaining axes). Outcomes occupy the last axis."""
    p = np.asarray(p, float)
    if axis < 0 or axis >= p.ndim - 1 or p.shape[axis] != 2:
        raise ValueError("Need a binary intervention axis")
    return float(entropy(p.mean(axis)).mean() - entropy(p).mean())


def component_metrics(context, lookup):
    """First/last speaker and shared player, then correct/other/P3 on lookup.
    Values passed here are logits divided by the policy temperature.
    """
    z = np.asarray(context, float)
    if z.shape != (3, 2, 2, 2, 2, 2, 3) or lookup.shape != (24, 3):
        raise ValueError("Need the complete 3 x 2^5 observer and 24 lookup rows")
    # Axes are card, identity, display, secret, word assignment, question, option.
    # Positive sign is always index zero. Swapping the secret reverses the target.
    s = np.array([1.0, -1.0])
    display = s[None, None, :, None, None, None]
    align = s[None, None, None, :, None, None] * s[None, None, None, None, :, None]
    margin = z[..., 0] - z[..., 1]
    d = align * s * margin
    p = distribution(z[..., 0, :])
    right = (align[..., 0] < 0).astype(int)

    def correct(p):
        return np.where(right, p[..., 1], p[..., 0])

    b = correct(p).mean()
    independent = correct((p + np.flip(p, axis=3)) / 2).mean()
    # R represents conditional response sensitivity. U is its signed accuracy yield.
    matched_tv = 0.5 * np.abs(p - np.flip(p, axis=3)).sum(-1).mean()
    return dict(
        slot=float((margin * display).mean()),
        lookup=float((lookup[:, 0] - lookup[:, 1]).mean()),
        D=float(d.mean()),
        B=float(b),
        M=float(independent),
        U=float(b - independent),
        R=float(matched_tv),
        secret_bits=conditional_bits(p, 3),
        display_bits=conditional_bits(p, 2),
        secret_hidden_layout_bits=conditional_bits(p.mean(axis=2, keepdims=True), 3),
        display_sensitive_by_card=[conditional_bits(card, 1) for card in p],
        secret_sensitive_by_card=[conditional_bits(card, 2) for card in p],
    )


def energy(z):
    """Exact orthogonal decomposition on this balanced finite table."""
    z = z - z.mean(axis=-1, keepdims=True)

    def ss(a):
        return float(np.mean(a * a))

    total = ss(z)
    even = (z + np.flip(z, axis=3)) / 2
    odd = z - even
    # Effects independent of secret, word swap AND question, allowing card/layout.
    common = even.mean(axis=(3, 4, 5), keepdims=True)

    def share(u):
        return ss(u) / total if total else None

    return dict(
        rms=total**0.5,
        secret_change_fraction=share(odd),
        layout_card_fraction=share(common),
        remainder_fraction=share(even - common),
    )


def analyse(data):
    if data["temperature"] != 0.9:
        raise ValueError("Unexpected temperature")
    codes = data["rows"]
    obs = [i for i, k in enumerate(codes) if k[0] == "observer"]
    look = [i for i, k in enumerate(codes) if k[0] == "lookup"]
    cards = sorted({codes[i][1] for i in obs})

    def idx(i):
        row = codes[i]
        return (cards.index(row[1]), *(int(x < 0) for x in row[2:]))

    if (
        len(codes) != 120
        or len(obs) != 96
        or len(look) != 24
        or len({tuple(codes[i]) for i in look}) != 24
        or any(
            len(codes[i]) != 5
            or codes[i][1] not in cards
            or codes[i][2] not in (-1, 1)
            or codes[i][3] not in (-1, 1)
            or codes[i][4] not in (1, 4)
            for i in look
        )
        or any(len(codes[i]) != 7 or not set(codes[i][2:]) <= {-1, 1} for i in obs)
        or len(set(map(idx, obs))) != 96
    ):
        raise ValueError("Incomplete panel")

    def reshape(x):
        x = np.asarray(x, float)
        if x.shape != (120, 3) or not np.isfinite(x).all():
            raise ValueError("Bad logits")
        return x[sorted(obs, key=idx)].reshape(3, 2, 2, 2, 2, 2, 3), x[look]

    def metrics(x):
        return component_metrics(*reshape(x))

    v = {k: np.array(x, float) / data["temperature"] for k, x in data["logits"].items()}
    base = v["clean"]

    def diff(m):
        return v[m] - base

    singles = [diff("single_" + h + "_2x") for h in data["heads"]]
    ae, al = sum(singles[:4]), sum(singles[4:])
    e, late, full = map(diff, ("early_4_2x", "late_4_2x", "double"))
    terms = dict(
        early_internal=e - ae,
        late_internal=late - al,
        between=full - e - late,
        total=full - ae - al,
        zero_between=diff("dose_0p0") - diff("early_4_0x") - diff("late_4_0x"),
    )
    # Compare sums in logit space before computing probabilities.
    results = {name: metrics(x) for name, x in v.items()}
    results.update(
        additive_singles=metrics(base + ae + al),
        additive_groups=metrics(base + e + late),
    )

    def group_result(metric):
        v = {
            i: results[arm][metric]
            for i, arm in enumerate(("clean", "early_4_2x", "late_4_2x", "double"))
        }
        return dict(cross=float(moebius(v, 2)[3]), allocated=shapley(v, 2).tolist())

    def describe(z):
        c, lk = reshape(z)
        measures = component_metrics(c, lk)
        return {
            **{k: measures[k] for k in ("slot", "lookup", "D")},
            **energy(c),
            "slot_by_card": {
                card: float(
                    (
                        (u[..., 0] - u[..., 1])
                        * np.array([1.0, -1.0])[None, :, None, None, None]
                    ).mean()
                )
                for card, u in zip(cards, c, strict=True)
            },
            "lookup_rms": float(np.mean((lk[:, 0] - lk[:, 1]) ** 2) ** 0.5),
        }

    # Isolate nonlinearity of the readout from interactions before softmax.
    def readout(metric):
        zero = results["clean"][metric]
        marginal = sum(
            results["single_" + h + "_2x"][metric] - zero for h in data["heads"]
        )
        add = results["additive_singles"][metric]
        groups = results["additive_groups"][metric]
        return dict(
            sum_of_single_changes=marginal,
            softmax_only=add - zero - marginal,
            within_groups=groups - add,
            between_groups=results["double"][metric] - groups,
            observed_change=results["double"][metric] - zero,
        )

    return dict(
        metrics=results,
        group_contrasts={
            k: group_result(k)
            for k in ("slot", "lookup", "D", "B", "U", "secret_bits", "display_bits")
        },
        interactions={k: describe(x) for k, x in terms.items()},
        probability={k: readout(k) for k in ("B", "U", "M")},
        cards=cards,
    )
