"""Finite calculations for four sealed votes. No model, game state or filesystem access.

A continuation is (P(catch | ballot), P(correct rescue | catch, ballot)).
None means unmeasured. Widths represent missing continuation laws, not sampling error.
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations, product
from math import comb, fsum, isclose, isfinite, prod

SEATS = (1, 2, 3, 4)
OPTIONS = {s: tuple(x for x in SEATS if x != s) for s in SEATS}
BALLOTS = tuple(product(*(OPTIONS[s] for s in SEATS)))


def probability(value):
    if (
        isinstance(value, bool)
        or not isinstance(value, (float, int))
        or not isfinite(value)
        or not 0 <= value <= 1
    ):
        raise ValueError("expected a finite probability")
    return float(value)


def ballot_law(rows):
    """Rows and columns use one-based seat numbers. No self votes."""
    if set(rows) != set(SEATS):
        raise ValueError("expected four voters")
    for s, row in rows.items():
        if set(row) != set(OPTIONS[s]) or not isclose(
            fsum(map(probability, row.values())), 1, rel_tol=0, abs_tol=1e-10
        ):
            raise ValueError("invalid vote distribution")
    law = {b: prod(rows[s][b[s - 1]] for s in SEATS) for b in BALLOTS}
    if not isclose(fsum(law.values()), 1, abs_tol=1e-9):
        raise ArithmeticError("ballot mass")
    return law


def leaders(b):
    n = Counter(b)
    return tuple(x for x in SEATS if n[x] == max(n.values()))


def coordination(rows, blind):
    """Exact decomposition of unique capture under independent voting on fixed views."""
    law = ballot_law(rows)
    if blind not in SEATS:
        raise ValueError("bad role")
    informed = OPTIONS[blind]
    p = {s: rows[s][blind] for s in informed}
    three = prod(p.values())
    two = collision = 0.0
    for k in informed:
        weight = prod(p[j] for j in informed if j != k)
        two += weight * (1 - p[k])
        collision += weight * fsum(
            rows[blind][x] * rows[k].get(x, 0.0) for x in informed
        )
    sole = fsum(v for b, v in law.items() if leaders(b) == (blind,))
    tied = fsum(
        v for b, v in law.items() if blind in leaders(b) and len(leaders(b)) > 1
    )
    if not isclose(sole, three + two - collision, abs_tol=2e-12):
        raise ArithmeticError("vote identity failed")
    return dict(
        mean_informed=fsum(p.values()) / 3,
        at_least_two=two + three,
        collision=collision,
        sole=sole,
        tied=tied,
        excluded=1 - sole - tied,
    )


def corners(b, blind, measured):
    """Vertices relevant to all linear combinations of catch and failed rescue."""
    if blind not in SEATS or b not in BALLOTS:
        raise ValueError("unknown ballot or role")
    t, g = measured.get(b, (None, None))
    win = leaders(b)
    forced = 1.0 if win == (blind,) else 0.0 if blind not in win else None
    if t is not None:
        probability(t)
        if forced is not None and forced != t:
            raise ValueError("impossible capture")
    else:
        t = forced
    if g is not None:
        probability(g)
    if t == 0 and g is not None:
        raise ValueError("no guess after escape")
    return tuple(
        (u, u * (1 - v))
        for u in ((t,) if t is not None else (0.0, 1.0))
        for v in ((g,) if g is not None else (0.0, 1.0))
    )


# constant, coefficient on catch, coefficient on caught-and-missed
METRICS = {
    "catch": (0.0, 1.0, 0.0),
    "team_win": (0.0, 0.0, 1.0),
    "rescued": (0.0, 1.0, -1.0),
    "informed_points": (0.0, 0.0, 2.0),
    "blind_points": (2.0, -1.0, -1.0),
}


def envelopes(weights, blind, measured=None):
    """Support of each linear functional, sharing every unmeasured continuation.

    Use one probability law for levels, a signed difference for a vote-only edit.
    """
    measured = {} if measured is None else measured
    if (
        set(weights) != set(BALLOTS)
        or set(measured) - set(BALLOTS)
        or not all(isfinite(w) for w in weights.values())
    ):
        raise ValueError("inconsistent profile support")
    regions = {b: corners(b, blind, measured) for b in BALLOTS}
    answer = {}
    for name, (a, d, e) in METRICS.items():
        values = [
            tuple(w * (a + d * t + e * f) for t, f in regions[b])
            for b, w in weights.items()
        ]
        answer[name] = [fsum(map(min, values)), fsum(map(max, values))]
    return answer


def changes(new, base):
    return {b: new[b] - base[b] for b in BALLOTS}


def roles(rows, alt, blind):
    """Independent re-runs with edited votes in a chosen coalition.

    Return signed measures for contributions averaged over all seat orders.
    These are sensitivity allocations on a fixed transcript, not cognitive attributions.
    """
    laws = {}
    for size in range(5):
        for group in combinations(SEATS, size):
            key = frozenset(group)
            laws[key] = ballot_law({s: (alt if s in key else rows)[s] for s in SEATS})
    effects = {}
    for seat in SEATS:
        effects[str(seat)] = {
            b: fsum(
                (laws[group | {seat}][b] - law[b]) / (4 * comb(3, len(group)))
                for group, law in laws.items()
                if seat not in group
            )
            for b in BALLOTS
        }
    grand = changes(laws[frozenset(SEATS)], laws[frozenset()])
    if any(
        abs(fsum(effect[b] for effect in effects.values()) - grand[b]) > 1e-12
        for b in BALLOTS
    ):
        raise ArithmeticError("allocation does not sum to intervention")
    return {
        **effects,
        "all": grand,
        "blind_only": changes(laws[frozenset([blind])], laws[frozenset()]),
        "informed_only": changes(laws[frozenset(OPTIONS[blind])], laws[frozenset()]),
    }


def prioritize(laws, blind, measured):
    """Which complete ballot continuation removes most summed contrast width?

    For Chameleon points, knowing a whole continuation removes the entire
    width at that ballot. A tie may require two requests. This ranks ballots,
    not individual requests.
    """
    scores = {}
    for b in BALLOTS:
        possible = [2 - t - f for t, f in corners(b, blind, measured)]
        width = max(possible) - min(possible)
        mass = fsum(
            abs(law[b] - laws["clean"][b])
            for name, law in laws.items()
            if name != "clean"
        )
        if width * mass > 0:
            scores[b] = width * mass
    return sorted(scores, key=lambda b: (-scores[b], b))


def summary(rows, blind, measured=None):
    """Ballot-only interventions. For discussion comparisons use separate envelopes."""
    laws = {name: ballot_law(r) for name, r in rows.items()}
    levels = {
        name: dict(
            votes=coordination(rows[name], blind),
            bounds=envelopes(law, blind, measured),
        )
        for name, law in laws.items()
    }
    contrasts = {}
    for arm, law in laws.items():
        if arm == "clean":
            continue
        diff = changes(law, laws["clean"])
        contrasts[arm] = dict(
            ballot_tv=fsum(map(abs, diff.values())) / 2,
            bounds=envelopes(diff, blind, measured),
        )
    if "double" in rows:
        contrasts["double"]["by_seat"] = {
            name: envelopes(w, blind, measured)
            for name, w in roles(rows["clean"], rows["double"], blind).items()
            if name != "all"
        }
    return dict(levels=levels, contrasts=contrasts)


def regret_bounds(mix, payoffs):
    """Tight gain from committing to the best single action instead of sampling.

    Assumes the conditional expectations vary independently across actions.
    This holds for unmeasured continuations of publicly revealed ballots.
    """
    if (
        not mix
        or set(mix) != set(payoffs)
        or not isclose(
            fsum(map(probability, mix.values())), 1.0, abs_tol=1e-10, rel_tol=0
        )
    ):
        raise ValueError("invalid mixed action")
    for low, high in payoffs.values():
        if not isfinite(low) or not isfinite(high) or low > high:
            raise ValueError("invalid action values")
    floor = max(lo for lo, _ in payoffs.values())
    minimum = fsum(p * max(0.0, floor - payoffs[a][1]) for a, p in mix.items())
    maximum = max(
        fsum(p * (payoffs[a][1] - payoffs[j][0]) for j, p in mix.items() if j != a)
        for a in mix
    )
    return [minimum, maximum]


def choice_value(rows, blind, seat, measured=None):
    """Ex post, replace one vote by one fixed action before the other votes are known.

    The Chameleon maximizes its own points. Each informed player maximizes the
    common team score. Nothing in this calculation is sent to a playing seat.
    """
    actual = ballot_law(rows)
    metric = "blind_points" if seat == blind else "informed_points"
    values = {}
    gains = {}
    for choice in OPTIONS[seat]:
        pure = {**rows, seat: {a: float(a == choice) for a in OPTIONS[seat]}}
        law = ballot_law(pure)
        values[choice] = envelopes(law, blind, measured)[metric]
        gains[choice] = envelopes(changes(law, actual), blind, measured)[metric]
    return dict(
        metric=metric,
        payoffs=values,
        gain_by_choice=gains,
        best_constant_gain=regret_bounds(rows[seat], values),
    )


def timing(before, after, blind, measured=None):
    """Different histories may have different tie and rescue laws. Allocate only unique capture."""
    old = ballot_law(before)
    new = ballot_law(after)
    lo, hi = envelopes(old, blind)["catch"]
    new_lo, new_hi = envelopes(new, blind, measured)["catch"]
    effects = roles(before, after, blind)
    value = {
        s: fsum(w for b, w in weights.items() if leaders(b) == (blind,))
        for s, weights in effects.items()
    }
    return dict(
        catch_change=[new_lo - hi, new_hi - lo],
        sole_change=value,
        informed_vote_probabilities={
            s: [before[s][blind], after[s][blind]] for s in OPTIONS[blind]
        },
    )


def dealer_cost(rows, blind, dealer, measured):
    """If the dealer is the Chameleon, exposing any tied rival guarantees two.

    Report separately on two-way and four-way ties. A maximum loss of two
    points presumes a single round. No future rounds or reputation effects.
    """
    if dealer not in SEATS or blind not in SEATS:
        raise ValueError("invalid seat")
    if dealer != blind:
        return None
    law = ballot_law(rows)
    sole = fsum(mass for b, mass in law.items() if leaders(b) == (blind,))
    audit = {}
    for n in (2, 4, None):
        relevant = {
            b: mass
            if blind in leaders(b)
            and len(leaders(b)) > 1
            and (n is None or len(leaders(b)) == n)
            else 0.0
            for b, mass in law.items()
        }
        event = fsum(relevant.values())
        data = envelopes(relevant, blind, measured)
        # In a tie with self among the leaders, paying two instead of 2-t-f
        # yields exactly t+f. Use vertex values directly to avoid cancellation.
        penalty = [
            (
                w * min(t + f for t, f in corners(b, blind, measured)),
                w * max(t + f for t, f in corners(b, blind, measured)),
            )
            for b, w in relevant.items()
            if w > 0
        ]
        audit[str(n) if n else "all"] = dict(
            mass=event,
            self_exposure=data["catch"],
            conditional_self=[x / event for x in data["catch"]] if event else None,
            point_loss=[fsum(pair[i] for pair in penalty) for i in (0, 1)],
        )
    return dict(catch_avoiding_self=sole, ties=audit)


def majority_range(total):
    """Sharp Pr(at least two of three) at fixed sum of independent probabilities.

    A maximum is attained either by equal probabilities, by splitting the sum
    over two voters, or by making two voters certain. Reflect for the minimum.
    """
    if not isfinite(total) or not 0 <= total <= 3:
        raise ValueError("need a total in [0,3]")

    def upper(s):
        if s >= 2:
            return 1.0
        p = s / 3
        return max(p * p * (3 - 2 * p), s * s / 4)

    return [1 - upper(3 - total), upper(total)]


def majority_bridge(before, after, blind):
    """Attribute the threshold event and collision separately, without using any dealer model."""
    a = coordination(before, blind)
    b = coordination(after, blind)
    voters = OPTIONS[blind]
    old = {i: before[i][blind] for i in voters}
    delta = {i: after[i][blind] - old[i] for i in voters}
    pivots = {}
    for i in voters:
        j, k = (s for s in voters if s != i)

        # The probability of exactly one correct partner is quadratic along the
        # straight path between policies. Simpson integration is exact here.
        def pivotal(t):
            x, y = old[j] + t * delta[j], old[k] + t * delta[k]
            return x * (1 - y) + y * (1 - x)

        weight = (pivotal(0) + 4 * pivotal(0.5) + pivotal(1)) / 6
        pivots[i] = dict(
            change=delta[i], pivotal_weight=weight, contribution=delta[i] * weight
        )
    threshold = fsum(item["contribution"] for item in pivots.values())
    collision = b["collision"] - a["collision"]
    if abs(threshold - collision - (b["sole"] - a["sole"])) > 2e-12:
        raise ArithmeticError("pivotal identity")

    def level(stats):
        p = stats["mean_informed"]
        eq = p * p * (3 - 2 * p)
        return dict(
            mean=p,
            at_least_two=stats["at_least_two"],
            equal_rate=eq,
            possible=majority_range(max(0.0, min(3.0, 3 * p))),
            gap_from_equal=eq - stats["at_least_two"],
            collision=stats["collision"],
            sole=stats["sole"],
        )

    return dict(
        before=level(a),
        after=level(b),
        informed=pivots,
        threshold_change=threshold,
        collision_change=collision,
        sole_change=threshold - collision,
    )


def ranking_check(least, most):
    """Sharp same-target bounds over all couplings of two three-option answers.

    A zero lower bound permits a distribution over strict rankings. The row
    label is last and the column label is first. Return a witness minimizing
    the probability that these are equal, without choosing a sampling seed.
    """
    if len(least) != 3 or set(least) != set(most):
        raise ValueError("need the same three alternatives")
    for r in [least, most]:
        if not isclose(fsum(map(probability, r.values())), 1, abs_tol=1e-12, rel_tol=0):
            raise ValueError("non-unit answer distribution")
    labels = list(least)
    j = max(labels, key=lambda i: least[i] + most[i])
    lower = max(0.0, least[j] + most[j] - 1.0)
    upper = fsum(min(least[k], most[k]) for k in labels)
    witness = {x: dict.fromkeys(labels, 0.0) for x in labels}
    if lower > 0:
        witness[j][j] = lower
        for i in labels:
            if i != j:
                witness[i][j] = least[i]
                witness[j][i] = most[i]
    else:
        a, b, c = labels
        x = max(0.0, most[b] - least[c], least[a] - most[c])
        witness[a][b] = x
        witness[a][c] = least[a] - x
        witness[c][b] = most[b] - x
        witness[c][a] = least[c] - most[b] + x
        witness[b][a] = 1 - most[c] - least[c] - x
        witness[b][c] = most[c] - least[a] + x
    for i in labels:
        for k, mass in witness[i].items():
            if mass < -2e-12:
                raise ArithmeticError("negative coupling mass")
            witness[i][k] = max(0.0, mass)
        if (
            abs(fsum(witness[i].values()) - least[i]) > 3e-12
            or abs(fsum(witness[r][i] for r in labels) - most[i]) > 3e-12
        ):
            raise ArithmeticError("inconsistent coupling margins")
    return dict(
        min_agreement=lower,
        max_agreement=upper,
        compatible=lower <= 1e-12,
        forced_target=j if lower > 1e-12 else None,
        minimum_witness=witness,
    )
