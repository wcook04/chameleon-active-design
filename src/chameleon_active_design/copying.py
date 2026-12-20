"""Can a fixed copier plus a single private response explain an intervention?

Each of two histories supplies three public categories: name A, name B, other.
The reset frequency may vary freely by history. The reset law must be shared.
See docs/last-word/copying.md for the identification argument.
"""

from fractions import Fraction as F
import math


def _mass(items):
    values = tuple(x if isinstance(x, F) else F(str(float(x))) for x in items)
    if not values or min(values) < 0 or sum(values) > 1 + F(1, 10**10):
        raise ValueError("invalid subprobabilities")
    return tuple(x / max(F(1), sum(values)) for x in values)


def _public(items):
    p = _mass(items)
    if len(p) != 2:
        raise ValueError("expected two named event masses")
    return (*p, 1 - sum(p))


def private_envelope(clean, edited, events):
    """Sharp coordinate intervals after transporting a fixed clean public law.

    Entries of clean and edited are unconditional canonical private path masses.
    The remaining mass receives a different private label under each setting.
    """
    a, b = _mass(clean), _mass(edited)
    if len(a) != len(b):
        raise ValueError("mismatched private supports")
    p = _public(events)
    parts = sorted(
        [(x, y) for x, y in zip(a, b) if x] + [(1 - sum(a), F(0))] * (sum(a) < 1),
        key=lambda r: r[1] / r[0],
        reverse=True,
    )
    free = 1 - sum(y for _, y in parts)

    def upper(s):
        y = free
        for x0, x1 in parts:
            t = min(x0, s)
            y += x1 * t / x0
            s -= t
            if not s:
                break
        return y

    return tuple((1 - upper(1 - x), upper(x)) for x in p)


def _constraints(box, observed, tol):
    # A row (a,b,c,d) means a*C_A+b*C_B+c+d*x >= 0, x=(1-rate)/rate.
    # Rate zero is a separate feasible case if the observed target lies
    # within tol of the attainable box.
    if all(lo - tol <= e <= hi + tol for (lo, hi), e in zip(box, observed)):
        return []
    rows = [(F(0), F(0), F(0), F(1))]
    for (a, b, c), (lo, hi), e in zip(
        ((1, 0, 0), (0, 1, 0), (-1, -1, 1)), box, observed
    ):
        rows.append((F(a), F(b), c - e + tol, hi - e + tol))
        rows.append((F(-a), F(-b), e + tol - c, e + tol - lo))
    return rows


def _halfplanes(rows):
    """Eliminate the nonnegative mixing parameter by pairing lower and upper bounds."""
    for row in rows:
        if not row[3]:
            yield row[:3]
        if row[3] > 0:
            for other in rows:
                if other[3] < 0:
                    yield tuple(row[3] * other[i] - other[3] * row[i] for i in range(3))


def _clip(poly, plane):
    a, b, c = plane
    if not poly:
        return []
    result = []
    x, y = poly[-1]
    q = a * x + b * y + c
    for u, v in poly:
        w = a * u + b * v + c
        if (q < 0 < w) or (q > 0 > w):
            f = q / (q - w)
            result.append((x + f * (u - x), y + f * (v - y)))
        if w >= 0:
            result.append((u, v))
        x, y, q = u, v, w
    return result


def _fill(bounds):
    point = [a for a, b in bounds]
    assert all(a <= b for a, b in bounds)
    amount = 1 - sum(point)
    assert amount >= 0
    for i, (a, b) in enumerate(bounds):
        step = min(amount, b - a)
        point[i] += step
        amount -= step
    assert amount == 0
    return point


def _possible(boxes, observed, tol):
    poly = [(F(0), F(0)), (F(0), F(1)), (F(1), F(0))]
    conditions = [_constraints(b, e, tol) for b, e in zip(boxes, observed)]
    for rows in conditions:
        for plane in _halfplanes(rows):
            poly = _clip(poly, plane)
            if not poly:
                return None
    a, b = poly[0]
    copy = (a, b, 1 - a - b)
    rates = []
    before = []
    for box, e, rows in zip(boxes, observed, conditions):
        rate = F(0)
        if rows:
            x = max(-(u * a + v * b + c) / d for u, v, c, d in rows if d > 0)
            assert x >= 0 and all(u * a + v * b + c + d * x >= 0 for u, v, c, d in rows)
            rate = 1 / (1 + x)
        z = _fill(
            box
            if rate == 1
            else [
                (
                    max(lo, (y - rate * t - tol) / (1 - rate)),
                    min(hi, (y - rate * t + tol) / (1 - rate)),
                )
                for (lo, hi), y, t in zip(box, e, copy)
            ]
        )
        assert (
            max(abs(y - rate * t - (1 - rate) * w) for y, t, w in zip(e, copy, z))
            <= tol
        )
        rates.append(float(rate))
        before.append(list(map(float, z)))
    return dict(copier=list(map(float, copy)), rates=rates, pre_reset=before)


def copy_distance(clean, edited, private=None, steps=24):
    """Bracket the smallest maximum TV error among two cue-dependent mixtures.

    Rows of clean and edited give probabilities of A and B in a common order.
    Optional private[h] is (clean_masses, edited_masses) for the same cue h.
    Feasibility uses exact fractions for the decimal input values.
    """
    if (
        len(clean) != 2
        or len(edited) != 2
        or (private is not None and len(private) != 2)
    ):
        raise ValueError("expected exactly two histories")
    if type(steps) is not int or not 1 <= steps <= 60:
        raise ValueError("invalid bisection budget")
    obs = list(map(_public, edited))
    if private is None:
        boxes = [tuple((v, v) for v in _public(p)) for p in clean]
    else:
        boxes = [private_envelope(a, b, p) for p, (a, b) in zip(clean, private)]
    lo = F(0)
    hi = max(
        max(l - y, y - u, F(0))
        for box, e in zip(boxes, obs)
        for (l, u), y in zip(box, e)
    )
    witness = _possible(boxes, obs, lo)
    exact = witness is not None
    if exact:
        hi = lo
    else:
        witness = _possible(boxes, obs, hi)
        assert witness is not None
        for _ in range(steps):
            mid = (hi + lo) / 2
            found = _possible(boxes, obs, mid)
            if found is None:
                lo = mid
            else:
                hi = mid
                witness = found
    return dict(
        lower=max(0.0, math.nextafter(float(lo), -math.inf)),
        upper=min(1.0, math.nextafter(float(hi), math.inf)) if hi else 0.0,
        exact_fit=exact,
        box=[[[float(l), float(u)] for l, u in b] for b in boxes],
        witness=witness,
    )


def factorial(clean, grid, rest, double):
    """Two order-averaged effects and their non-additive interaction."""
    a = (grid - clean + double - rest) / 2
    b = (rest - clean + double - grid) / 2
    return dict(
        total=double - clean, grid=a, rest=b, interaction=double - grid - rest + clean
    )


def noncopy_law(atoms, blocked):
    """Separate forced exclusions from ambiguous displays. Retain their original mass."""
    from collections import defaultdict

    out = defaultdict(float)
    # Every blocked term and every extension of it is excluded.
    for raw, prob in atoms.items():
        key = raw.casefold()
        word = key.removesuffix("|")
        if key == "#" or any(word.startswith(b) for b in blocked):
            continue
        if not key.endswith("|") and any(b.startswith(word) for b in blocked):
            key = ""
        out[key] += prob
    return dict(out)


def exclusion_floor(
    s_clean, s_edit, forced_clean, forced_edit, private=None, addition_only=False
):
    """One displayed event versus the forced noncopy complement in the baseline.

    The edited rule can assign *arbitrary* probability to excluded words.
    On the remaining words it must be a scaled copy of the baseline distribution
    or, optionally, of a baseline decoder given the edited private response.
    """
    s0, s1, a, b = map(float, (s_clean, s_edit, forced_clean, forced_edit))
    if not (
        0 <= a <= s0 + 1e-10 and 0 <= b <= s1 + 1e-10 and max(s0, s1) <= 1.0 + 1e-10
    ):
        raise ValueError("invalid event bounds")
    u, l = max(0.0, s0 - a), a
    if private is not None:
        box = private_envelope(*private, [u, l])
        u, l = float(box[0][1]), float(box[1][0])
    scale = s1 / (u + l) if u + l else 0.0
    if addition_only:
        scale = min(1.0, scale)
    return max(0.0, b - scale * u - 1e-12)


def noncopy_certificate(clean, edited, blocked, private=None):
    """Find one rule and certify it directly against forced prefix masses."""
    from .order_evidence import event_range, witness

    left, right = [noncopy_law(p, blocked) for p in [clean, edited]]
    s0, s1 = [math.fsum(x.values()) for x in (left, right)]
    rule = []
    if min(s0, s1) > 1e-10:
        rule = witness(
            {k: p / s1 for k, p in right.items()},
            {k: p / s0 for k, p in left.items()},
            0.5,
        )

    def counts(law):
        known = {k: v for k, v in law.items() if k}
        mass = math.fsum(known.values())
        if not rule:
            return 0.0, mass
        known[""] = max(0.0, 1.0 - mass)
        lo, hi = event_range(known, rule)
        return min(mass, lo), max(0.0, 1.0 - hi)

    a = counts(left)[1]
    b = counts(right)[0]
    if not rule or not min(s0, s1) > 1e-10:
        a = b = 0.0
    obj = dict(
        rule=rule,
        allowed_caps=[s0, s1],
        mandatory=[a, b],
        direct=exclusion_floor(s0, s1, a, b),
        addition=exclusion_floor(s0, s1, a, b, addition_only=True),
    )
    if private is not None:
        obj.update(
            via_name=exclusion_floor(s0, s1, a, b, private),
            via_name_addition=exclusion_floor(s0, s1, a, b, private, True),
        )
    return obj


def token_certificate(clean, edited):
    """Minimum TV under arbitrary movement to or from excluded starts.

    Input vectors contain only guaranteed noncopy tokens. Do not renormalize.
    Return one set of disjoint rank inversions as a conservative certificate
    against any monotone rescaling, including any positive temperature.
    """
    import numpy as np
    import heapq

    p, q = np.asarray(clean, float), np.asarray(edited, float)
    if (
        p.ndim != 1
        or p.shape != q.shape
        or any(
            not np.isfinite(x).all() or (x < 0).any() or x.sum() > 1.0 + 1e-9
            for x in (p, q)
        )
    ):
        raise ValueError("invalid token vectors")
    u, v = float(p.sum()), float(q.sum())
    gap = float(np.abs(q - p * (v / u)).sum() / 2) if u > 0 else v
    # Greedy disjoint violations. Omitted tokens weaken the bound only.
    candidates = np.flatnonzero((q >= 1e-6) | (p >= 1e-6))
    order = candidates[np.argsort(-p[candidates], kind="stable")]
    earlier = []
    pairs = []
    for j in order:
        if earlier and earlier[0][0] < q[j] and p[earlier[0][1]] > p[j]:
            _, i = heapq.heappop(earlier)
            pairs.append((float(q[j] - q[i]), int(i), int(j)))
        else:
            heapq.heappush(earlier, (float(q[j]), int(j)))
    return dict(
        coverage=[u, v],
        scaling_floor=gap,
        monotone_floor=math.fsum(d for d, _, _ in pairs) / 2.0,
        violations=sorted(pairs, reverse=True),
    )


def preference_reversal(clean, edited):
    """Largest four-cell TV certificate against a common lexical multiplier.

    Inputs are two rows of strictly positive masses for the same retained
    token events. Column totals may be less than one. Never renormalize.
    """
    import numpy as np

    p, q = np.asarray(clean, float), np.asarray(edited, float)
    if (
        p.shape != q.shape
        or p.ndim != 2
        or len(p) != 2
        or any(
            not np.isfinite(x).all() or (x <= 0).any() or (x.sum(1) > 1.0 + 1e-9).any()
            for x in (p, q)
        )
    ):
        raise ValueError("expected two pairs of positive event vectors")
    best = dict(lower=0.0, columns=None)
    # Any pair with an edited entry on the positive diagonal below the
    # current bound cannot improve it. Start with the largest masses.
    order = np.argsort(-q.max(0))
    for ii, i in enumerate(order):
        if q[:, i].max() <= best["lower"]:
            break
        j = order[ii + 1 :]
        if not len(j):
            break
        a, b = p[:, i]
        x, y = q[:, i]
        # Positive means column i was more supportive of history 0.
        diff = a * p[1, j] - b * p[0, j]
        direction = np.sign(diff)
        clear = np.abs(diff) > math.tanh(.125) * (a * p[1, j] + b * p[0, j])
        loss = direction * (y * q[0, j] - x * q[1, j]) / (x + y + q[0, j] + q[1, j])
        loss[~clear] = 0.0
        pos = int(np.argmax(loss))
        if loss[pos] > best["lower"]:
            cols = [int(i), int(j[pos])]
            if direction[pos] < 0:
                cols.reverse()
            best = dict(
                lower=float(loss[pos]),
                columns=cols,
                before=p[:, cols].tolist(),
                after=q[:, cols].tolist(),
            )
    return best


def intersection_limits(probabilities):
    """Sharp intersection bounds when the joint distribution is unknown."""
    p = tuple(map(float, probabilities))
    if not p or not all(0 <= v <= 1 for v in p):
        raise ValueError("expected nonempty event probabilities")
    return max(0.0, 1 - math.fsum(1 - v for v in p)), min(p)


def crossover_certificate(target):
    """A specified checkerboard of word choices, one probability per cell.

    Every separable comparator with common randomness satisfies sum(target) <= 3.
    For a violation the excess is the sharp minimum exceptional mixture weight.
    A nonviolation of one orientation says nothing about the other orientation.
    """
    p = tuple(map(float, target))
    if len(p) != 4:
        raise ValueError("expected two cues crossed with two layouts")
    floor, ceiling = intersection_limits(p)
    return dict(
        score=math.fsum(p) / 4,
        all_four_lower=floor,
        all_four_upper=ceiling,
        worst_tv_lower=floor / 4,
    )


def private_channel_limits(before, after, distance):
    """Constraints on any shared decoder of private samples after a layout swap.

    Each array gives absolute masses of matched private paths, with unmeasured
    mass free to signal the layout. Distance lower-bounds public TV. The draw
    count is necessary only under conditionally independent sampling.
    """
    p, q = _mass(before), _mass(after)
    if len(p) != len(q) or not 0 <= distance <= 1:
        raise ValueError("incompatible channels")
    eps = float(1 - sum(map(min, p, q)))
    n = 0
    if distance > 0:
        if eps == 1:
            n = 1
        elif eps == 0 or distance == 1:
            n = None  # No finite number can reproduce this gap.
        else:
            n = max(1, math.ceil(math.log1p(-distance) / math.log1p(-eps)))
    return dict(
        private_tv_upper=eps,
        public_tv_lower=distance,
        one_draw_error_lower=max(0.0, distance - eps) / 2,
        independent_draws_lower=n,
    )


def crossed_projection(matrix):
    """Alternating component of the rows (original A, B, exchanged A, B)."""
    import numpy as np

    x = np.asarray(matrix, dtype=float)
    if x.ndim != 2 or x.shape[0] != 4 or not np.isfinite(x).all():
        raise ValueError("expected four finite rows")
    signs = np.array([-1.0, 1.0, 1.0, -1.0])
    return np.outer(signs, signs @ x / 4)
