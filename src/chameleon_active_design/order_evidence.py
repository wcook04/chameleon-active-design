"""A lower bound for displayed responses from ambiguous lexical prefixes."""

from collections import defaultdict
import math
import numpy as np
from chameleon_active_design.free_play import LEXEME, display


def first_constraint(text, stopped=False):
    """ASCII-only, append-stable single-token display constraint for Qwen ByteLevel.

    Use '#' only for the dedicated pass class. '|' is a terminal edge, since
    neither symbol occurs in any word accepted by the display expression.
    """
    if stopped:
        return "#"
    if not text.isascii():
        return ""
    m = LEXEME.search(text)
    if not m:
        return ""
    tail = text[m.end() :]
    # A joining apostrophe or hyphen can acquire a following letter.
    return m.group() + ("|" if tail and tail not in ("'", "-") else "")


def evidence_law(ids, prob, stop, decode, ends=None, limit=2048):
    """Place mass on sets of possible displays. Discarded starts remain unknown."""
    ends = {} if ends is None else ends
    if not math.isclose(math.fsum(prob), 1.0, abs_tol=1e-10) or min(prob) < 0:
        raise ValueError("invalid token law")
    n = min(limit, len(ids))
    if n <= 0 or len(ids) != len(prob):
        raise ValueError("invalid support")
    chosen = np.argpartition(-np.asarray(prob), n - 1)[:n]
    selected = set(map(int, chosen))
    selected.update(i for i, t in enumerate(ids) if t == stop or t in ends)
    atoms = defaultdict(float)
    for i in sorted(selected):
        t, p = int(ids[i]), float(prob[i])
        if t == stop:
            atoms["#"] += p
            continue
        text = decode(t)
        end = ends.get(t, 0.0)
        if not 0 <= end <= 1:
            raise ValueError("invalid stop")
        if end:
            word = display(text, False)["word"]
            atoms["#" if word == "[pass]" else word + "|"] += p * end
        atoms[first_constraint(text)] += p * (1.0 - end)
    atoms[""] += max(0.0, 1.0 - math.fsum(atoms.values()))
    return dict(atoms)


def prefix_curve(left, right, priors):
    """Best conservative success using unions of observable prefix events.

    All descendants of v imply prefix v. Local mass at an ancestor can
    choose either child in a worst-case allocation. Empty event is allowed.
    """
    for law in (left, right):
        if not math.isclose(
            math.fsum(law.values()), 1.0, rel_tol=0.0, abs_tol=1e-9
        ) or not all(math.isfinite(v) and v >= 0 for v in law.values()):
            raise ValueError("invalid prefix evidence")
    priors = np.asarray(priors, dtype=float)
    if not np.isfinite(priors).all() or priors.min() < 0 or priors.max() > 1:
        raise ValueError("invalid prior")
    # An edge chain carrying no masses can be contracted. If two events
    # overlap, the shorter of their occupied prefixes is their ancestor.
    nodes = sorted(set(left) | set(right) | {""}, key=lambda s: (-len(s), s))
    indices = {k: i for i, k in enumerate(nodes)}
    d = np.array([left.get(k, 0.0) for k in nodes])
    e = np.array([right.get(k, 0.0) for k in nodes])
    local_b = e[:, None] * (1.0 - priors)
    all_scores = d[:, None] * priors - local_b
    parts = -local_b
    for i, key in enumerate(nodes):
        best = np.maximum(0.0, np.maximum(all_scores[i], parts[i]))
        if not key:
            return 1.0 - priors + best
        parent = key[:-1]
        while parent not in indices:
            parent = parent[:-1]
        j = indices[parent]
        all_scores[j] += all_scores[i]
        parts[j] += best


def prefix_bound(private, left, right):
    q = np.asarray(private, dtype=float)
    if (
        q.ndim != 2
        or len(q) != 2
        or not np.allclose(q.sum(1), 1.0, rtol=0.0, atol=1e-9)
        or (q < 0).any()
    ):
        raise ValueError("invalid private laws")
    total = q.sum(0)
    priors = np.unique(np.r_[0.0, 0.5, 1.0, q[1, total > 0] / total[total > 0]])
    acc = prefix_curve(left, right, priors)
    base = np.maximum(priors[:, None] * q[0], (1 - priors[:, None]) * q[1]).sum(1)
    i = np.argmax(acc - base)
    tv = max(0.0, min(1.0, float(2 * acc[priors == 0.5][0] - 1.0)))
    return dict(
        word_gap_prefix=max(0.0, float(acc[i] - base[i])),
        word_tv_prefix=tv,
        prefix_prior=float(priors[i]),
        prefix_min_mass=1.0 - max(left.get("", 0.0), right.get("", 0.0)),
    )


def witness(left, right, prior):
    """A single concrete classifier. Return the disjoint cylinders saying original."""
    nodes = sorted(set(left) | set(right) | {""}, key=lambda s: (-len(s), s))
    subtree = {
        k: prior * left.get(k, 0.0) - (1 - prior) * right.get(k, 0.0) for k in nodes
    }
    split = {k: -(1 - prior) * right.get(k, 0.0) for k in nodes}
    selected = {k: [] for k in nodes}
    for key in nodes:
        gain = max(0.0, subtree[key], split[key])
        events = (
            [] if not gain else [key] if subtree[key] >= split[key] else selected[key]
        )
        if not key:
            assert abs(1 - prior + gain - prefix_curve(left, right, [prior])[0]) < 1e-9
            return sorted(events)
        parent = key[:-1]
        while parent not in subtree:
            parent = parent[:-1]
        split[parent] += gain
        subtree[parent] += subtree[key]
        selected[parent].extend(events)


def single_prefix(left, right):
    """Largest lower bound on TV certified by one prefix, including collisions."""
    best = {"advantage": 0.0, "event": None, "direction": None}
    for a, b, label in [(left, right, "original"), (right, left, "reversed")]:
        must = defaultdict(float)
        overlap = defaultdict(float)
        for law, out in ((a, must), (b, overlap)):
            for key, p in law.items():
                for i in range(1, len(key) + 1):
                    out[key[:i]] += p
        for key, floor in must.items():
            if not key:
                continue
            ceiling = overlap[key] + math.fsum(
                b.get(key[:j], 0.0) for j in range(len(key))
            )
            if floor - ceiling > best["advantage"]:
                best = {
                    "event": key,
                    "direction": label,
                    "advantage": floor - ceiling,
                    "at_least": floor,
                    "other_at_most": ceiling,
                }
    return best


def calibrated_name_tv(private, steps=4096):
    """Enclose the TV supremum over every common nonnegative inverse temperature.

    The transformation is a power on complete name scores. It does not change
    token temperatures upstream. The bounds include the uniform and greedy limits.
    """
    q = np.asarray(private, float)
    if q.ndim != 2 or len(q) != 2 or not (q > 0).all() or not np.isfinite(q).all():
        raise ValueError("temperature check needs strictly positive laws")
    if type(steps) is not int or steps < 2:
        raise ValueError("invalid grid")
    d = np.log(q.max(axis=1))[:, None] - np.log(q)
    pos = d[d > 0]
    if not len(pos):
        return {"attained": 0.0, "upper": 0.0, "beta": 1.0}
    beta = np.unique(
        np.r_[0.0, 1.0, np.geomspace(1e-6 / pos.max(), 40 / pos.min(), steps)]
    )
    w = np.exp(-beta[:, None, None] * d)
    probs = w / w.sum(2, keepdims=True)
    tv = abs(probs[:, 0] - probs[:, 1]).sum(1) / 2
    i = int(tv.argmax())
    # Every numerator decreases, so the next numerator divided by the
    # previous denominator lower-bounds the probability throughout the bin.
    endpoint = (d == 0)[None, :, :].astype(float)
    low = np.concatenate((w[1:], endpoint)) / w.sum(2, keepdims=True)
    upper = 1.0 - np.minimum(low[:, 0], low[:, 1]).sum(1)
    return {
        "attained": float(tv[i]),
        "upper": float(max(upper.max(), tv[i])),
        "beta": float(beta[i]),
    }


def comparisons(q, p, left, right):
    from .free_play import choice_frontier, reverse_frontier

    q = np.asarray(q, float)
    result = {**choice_frontier(q, p), **reverse_frontier(q, p)}
    # choice_frontier without the optional complete-path argument has no
    # useful display bounds. Use the draw constraints instead.
    for k in list(result):
        if k.startswith(("word_", "covered_")):
            del result[k]
    result.update(prefix_bound(q, left, right))
    result["single_prefix"] = single_prefix(left, right)
    q2 = (q[:, :, None] * q[:, None, :]).reshape(2, -1)
    result["two_draw_gap_lower"] = prefix_bound(q2, left, right)["word_gap_prefix"]
    result["calibration"] = calibrated_name_tv(q)
    result["uniform_temperature_lower"] = max(
        0.0, (result["word_tv_prefix"] - result["calibration"]["upper"]) * 0.5
    )
    return result


def mask_copies(law, forbidden, initials=False):
    """Give possible copies, passes and unknown starts to the adverse order.

    The blocklist contains case-folded lexical words. Also hide extensions
    of blocked words. An unfinished prefix might eventually complete to one.
    """
    out = defaultdict(float)
    for key, prob in law.items():
        key = key.casefold()
        word = key.removesuffix("|")
        if key in ("", "#") or any(
            word.startswith(b) or (not key.endswith("|") and b.startswith(word))
            for b in forbidden
        ):
            key = ""
        elif initials:
            key = word[0] + "|"
        out[key] += prob
    return dict(out)


def adverse_comparison(a, b, forbidden):
    """Keep all mass and give each off-list private response its true order."""
    q = np.stack([x["mass"] * x["q"] for x in (a, b)])
    full = np.column_stack([q, np.diag([1 - a["mass"], 1 - b["mass"]])])
    left, right = [mask_copies(x["atoms"], forbidden) for x in (a, b)]
    u, v = [mask_copies(x["atoms"], forbidden, initials=True) for x in (a, b)]
    overlap = float(np.minimum(q[0], q[1]).sum())
    best = prefix_bound(full, left, right)
    initial = prefix_bound(full, u, v)
    accuracy = (1 + initial["word_tv_prefix"]) / 2
    return {
        "robust_word_gap": best["word_gap_prefix"],
        "within_name": shared_name([a, b], [left, right]),
        "bits": order_bits(left, right, q),
        "initial_accuracy_floor": accuracy,
        "private_accuracy_ceiling": 1 - overlap / 2,
        "private_ten_ceiling": 1 - overlap**10 / 2,
        "initial_excess_over_ten": accuracy - (1 - overlap**10 / 2),
        "initial_rule": witness(u, v, 0.5) if accuracy > 0.5 + 1e-12 else [],
        "unknown_mass": [left.get("", 0.0), right.get("", 0.0)],
    }


def event_range(law, rule):
    """Lower and upper probabilities of a union of prefix events.

    Prefixes are in the evidence alphabet. A terminal | is an exact word.
    An unassigned start can match any nonempty rule.
    """
    rule = set(rule)
    if not rule:
        return 0.0, 0.0
    possible = {p[:i] for p in rule for i in range(len(p))}
    included = []
    ambiguous = []
    for key, mass in law.items():
        if any(key[:i] in rule for i in range(len(key) + 1)):
            included.append(mass)
        elif key in possible:
            ambiguous.append(mass)
    low = math.fsum(included)
    return low, min(1.0, low + math.fsum(ambiguous))


def event_contrast(positive, negative, masses=None):
    """Bound a difference of event probabilities, optionally within one name.

    One law on each side gives a TV lower bound. Two per side give the
    absolute difference-in-differences for one common event, on a 0-2 scale.
    Conditioning is robust over all couplings with the supplied name masses.
    """
    k = len(positive)
    laws = [*positive, *negative]
    if k not in (1, 2) or len(negative) != k:
        raise ValueError("need one or two equal-size pairs")
    m = np.ones(2 * k) if masses is None else np.asarray(masses, float)
    if (
        m.shape != (2 * k,)
        or not np.isfinite(m).all()
        or (m <= 0).any()
        or (m > 1).any()
    ):
        raise ValueError("need one positive event mass per law")
    for row in laws:
        if not math.isclose(
            math.fsum(row.values()), 1.0, rel_tol=0.0, abs_tol=1e-9
        ) or not all(math.isfinite(x) and x >= 0.0 for x in row.values()):
            raise ValueError("invalid evidence law")
    # Scale by the smallest mass. Tiny canonical probabilities should
    # weaken a certificate, never overflow the reciprocal calculation.
    weights = m.min() / m

    def mix(start):
        z = math.fsum(weights[start : start + k])
        result = defaultdict(float)
        for i in range(start, start + k):
            for key, prob in laws[i].items():
                result[key] += prob * (weights[i] / z)
        return result, z

    left, l = mix(0)
    right, r = mix(k)
    # The optimization proposes a rule. Its guarantee is recomputed from
    # individual bounds rather than differences of nearly equal mixture scores.
    rule = witness(left, right, l / (l + r))
    intervals = [event_range(row, rule) for row in laws]
    # Include rounding slack for the conditional calculation on small masses.
    inc = [
        max(0.0, 1.0 - (1.0 - lo + 1e-12) / float(t))
        for (lo, _), t in zip(intervals[:k], m[:k])
    ]
    dec = [
        min(1.0, (hi + 1e-12) / float(t)) for (_, hi), t in zip(intervals[k:], m[k:])
    ]
    return dict(
        lower=max(0.0, math.fsum(inc) - math.fsum(dec)),
        rule=rule,
        positive_floors=inc,
        negative_ceilings=dec,
    )


def shared_name(views, laws):
    """Report one name selected by its smallest unconditional mass across rows."""
    if len(views) != len(laws) or len(views) not in (2, 4):
        raise ValueError("mismatched views and evidence")
    q = np.stack([v["mass"] * np.asarray(v["q"]) for v in views])
    if (q < 0.0).any() or not np.isfinite(q).all() or (q.sum(1) > 1.0 + 1e-9).any():
        raise ValueError("invalid canonical probabilities")
    i = int(q.min(0).argmax())
    ms = q[:, i].tolist()
    if min(ms) == 0.0:
        return dict(index=None, masses=ms, lower=0.0, rule=[])
    k = len(views) // 2
    return dict(index=i, masses=ms, **event_contrast(laws[:k], laws[k:], ms))


def order_interaction(base, edit, forbidden):
    """Contrast two order responses on the same event, including copy uncertainty."""
    # (edited AB - edited BA) - (base AB - base BA)
    views = [edit[0], base[1], edit[1], base[0]]
    laws = [mask_copies(v["atoms"], forbidden) for v in views]
    token = views[0]["p"] + views[1]["p"] - views[2]["p"] - views[3]["p"]
    return dict(
        first_token=float(np.abs(token).sum() / 2.0),
        word=event_contrast(laws[:2], laws[2:]),
        within_name=shared_name(views, laws),
    )


def six_orders(laws, steps=48, tolerance=1e-11):
    """Six rows in permutation order 012 021 102 120 201 210.

    Return log-score costs in bits per draw. The additive logit projection
    has feasible primal and entropy-dual certificates at every iteration.
    """
    p = np.asarray(laws, float)
    if (
        p.ndim != 2
        or len(p) != 6
        or not np.isfinite(p).all()
        or (p <= 0).any()
        or not np.allclose(p.sum(1), 1.0, atol=1e-10, rtol=0.0)
        or type(steps) is not int
        or steps < 1
        or not 0 < tolerance < 1
    ):
        raise ValueError("need six strictly positive distributions and a valid budget")
    p = p / p.sum(1, keepdims=True)
    s = np.array([1.0, -1.0, -1.0, 1.0, 1.0, -1.0])[:, None]
    logp = np.log(p)

    def cost(logr):
        return float((p * (logp - logr)).sum() / (6.0 * math.log(2.0)))

    # Partner rows have the same first, middle or last word respectively.
    out = {
        name: max(0.0, cost(np.log((p + p[perm]) / 2)))
        for name, perm in (
            ("first_known", [1, 0, 3, 2, 5, 4]),
            ("middle_known", [5, 3, 4, 1, 2, 0]),
            ("last_known", [2, 4, 0, 5, 1, 3]),
        )
    }
    out["set_known"] = max(0.0, cost(np.log(p.mean(0))))
    # A predictor using just one slot is also an additive predictor.
    best_upper = min(out.values())
    best_lower = 0.0
    d = np.zeros(p.shape[1])
    for j in range(steps):
        q = p - s * d
        if (q <= 0.0).any() or abs(d.sum()) > 1e-12:
            raise ArithmeticError("entropy witness infeasible")
        lq = np.log(q)
        g = (s * lq).sum(0)
        # Remove the single forbidden direction, then normalize each row.
        z = lq - s * g / 6.0
        z -= z.max(1, keepdims=True)
        logr = z - np.log(np.exp(z).sum(1, keepdims=True))
        lower = float((p * logp - q * lq).sum() / (6.0 * math.log(2.0)))
        best_lower = max(best_lower, lower)
        best_upper = min(best_upper, max(0.0, cost(logr)))
        if best_upper < best_lower - 1e-10:
            raise ArithmeticError("inconsistent log loss bounds")
        if best_upper - best_lower < tolerance:
            break
        # Damped constrained Newton update for max H(p-s*d), sum d=0.
        h = 1.0 / (1.0 / q).sum(0)
        step = h * (g - (h * g).sum() / h.sum())
        delta = np.clip(step, -0.9 * q[[1, 2, 5]].min(0), 0.9 * q[[0, 3, 4]].min(0))
        # Balance positive and negative parts by shrinking towards zero.
        pos = np.maximum(delta, 0.0)
        neg = np.maximum(-delta, 0.0)
        a, b = float(pos.sum()), float(neg.sum())
        if min(a, b) == 0.0:
            break
        d += min(1.0, b / a) * pos - min(1.0, a / b) * neg
    out.update(
        additive_lower=best_lower,
        additive_upper=best_upper,
        iterations=j + 1,
        units="bits per draw",
    )
    return out


def order_bits(left, right, canonical, bins=64):
    """Bounds on information about a fair order bit from speech and one name.

    Integrate the improvement in Bayes accuracy over constant decisions.
    Each log-odds bin uses its weighted mean prior to give a lower sum.
    """
    if type(bins) is not int or bins < 1:
        raise ValueError("invalid bin count")
    m = np.asarray(canonical, float)
    if (
        m.ndim != 2
        or len(m) != 2
        or not np.isfinite(m).all()
        or (m < 0.0).any()
        or (m.sum(1) > 1.0 + 1e-10).any()
    ):
        raise ValueError("invalid private name masses")
    edges = np.linspace(-16.0, 0.0, bins + 1)
    step = 16.0 / bins
    mid = np.diff(np.logaddexp(0.0, edges)) / step
    priors = np.r_[mid, 1.0 - mid]
    improvement = np.maximum(
        0.0, prefix_curve(left, right, priors) - np.maximum(priors, 1.0 - priors)
    )
    word = math.fsum(improvement) * step / (2.0 * math.log(2.0))
    # Off-list paths get zero posterior uncertainty.
    total = m.sum(0)
    uncertainty = 0.0
    for row in m:
        ok = row > 0.0
        uncertainty += float((row[ok] * np.log2(total[ok] / row[ok])).sum()) / 2.0
    return dict(word_lower=min(1.0, word), private_upper=max(0.0, 1.0 - uncertainty))
