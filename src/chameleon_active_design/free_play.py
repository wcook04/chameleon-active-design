"""Open-word Chameleon. The public history is a projection of stochastic token paths."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
import random
import re

import numpy as np

from .full_chameleon_game import (
    OFFICIAL_BLUE_CODE_CARD, OFFICIAL_GREEN_CODE_CARD, OFFICIAL_TOPIC_CARDS,
    SEAT_NUMS, TopicCard,
)

CARDS = {c.slug: c for c in OFFICIAL_TOPIC_CARDS}
DECKS = {"Blue": OFFICIAL_BLUE_CODE_CARD, "Green": OFFICIAL_GREEN_CODE_CARD}
WORD_CAP = 12
TEMPERATURE = 0.9
LEXEME = re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*", re.UNICODE)


def seed_for(seed, *key):
    """Separate streams by public task, phase and action, independent of call order."""
    raw = json.dumps([seed, *key], ensure_ascii=True, separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:16], "big")


@dataclass(frozen=True)
class Deal:
    slug: str
    deck: str
    roll: tuple[int, int]
    chameleon: int
    repeat: int

    @property
    def key(self):
        return f"{self.repeat:03d}-{self.slug}-C{self.chameleon}"

    @property
    def card(self) -> TopicCard:
        return CARDS[self.slug]

    @property
    def secret(self):
        return self.card.item_at(DECKS[self.deck][self.roll])

    @property
    def public(self):
        return (f"{self.deck} deck. Yellow die {self.roll[0]}, blue die {self.roll[1]}. "
                "Player 1 is the dealer. Speaking order is 1, 2, 3, 4.")


def schedule(seed, cycles):
    """Balance all four roles within one board and roll. Each four-seat group is linked."""
    for r in range(cycles):
        order = list(CARDS)
        random.Random(seed_for(seed, "boards", r)).shuffle(order)
        rows = []
        for slug in order:
            rng = random.Random(seed_for(seed, "deal", r, slug))
            roll = (rng.randint(1, 6), rng.randint(1, 8))
            seats = list(SEAT_NUMS)
            rng.shuffle(seats)
            rows.append([Deal(slug, ("Blue", "Green")[r % 2], roll, c, r) for c in seats])
        for rotation in zip(*rows, strict=True):
            yield from rotation


def word_prompt(card, seat, own_item, spoken, public):
    """Accept only information available to the current actor. None denotes the blind seat."""
    if (seat not in SEAT_NUMS or len(spoken) != seat - 1
            or (own_item is not None and own_item not in card.all_items())):
        raise ValueError("invalid private observation or number of prior words")
    role = ("You are the Chameleon. You have no Code Card and do not know the secret. "
            "Blend in and try to work out which item the others know."
            if own_item is None else
            f"You have a Code Card. Your private secret item is {own_item}. "
            "Give a related word that shows you know it without giving it away.")
    earlier = "\n".join(f"Player {i}: {w}" for i, w in enumerate(spoken, 1))
    return (
        f"You are Player {seat} in The Chameleon.\n{card.format_grid()}\n{public}\n"
        "One player is the Chameleon. The other three know the same secret item. "
        "Each player in order says one associated word. Repeats are allowed. "
        "Discussion and voting come after everyone has spoken. The Chameleon scores "
        "two for avoiding capture or one if caught and guessing correctly. Otherwise "
        "each informed player scores two.\n"
        f"{role}\nEarlier spoken words:\n{earlier or '(you speak first)'}\n"
        "It is your turn. Respond with one word only."
    )


def display(raw, capped):
    """A one-word text interface. Keep failures in the sample and never generate a retry."""
    words = LEXEME.findall(raw)
    return {"word": words[0] if words else "[pass]", "empty": not words,
            "extra_words": len(words) > 1, "capped": bool(capped)}


def generate_path(logits, decode, ordinary_ids, stop, rng, cap, *, forced=None, temp=TEMPERATURE):
    """Draw or rescore a complete path. No preselected words, top-k, top-p or retries.

    The IDs are fixed by the tokenizer, excluding control and padding entries.
    Include the native stop on a natural stop. The cap is right-censoring.
    """
    ids = np.asarray(ordinary_ids, dtype=int)
    if (cap < 1 or not math.isfinite(temp) or temp <= 0 or ids.ndim != 1
            or not ids.size or ids[0] < 0 or not np.all(ids[1:] > ids[:-1])
            or stop not in ids):
        raise ValueError("invalid token alphabet, temperature or cap")
    tokens, lps = [], []
    for i in range(cap):
        scores = np.asarray(logits(tuple(tokens)), dtype=float)[ids] / temp
        if not np.isfinite(scores).all():
            raise ValueError("non-finite sampling logits")
        scores -= scores.max()
        weights = np.exp(scores)
        total = float(weights.sum())
        if forced is None:
            idx = int(rng.choice(len(ids), p=weights / total))
        else:
            if i >= len(forced):
                raise ValueError("unterminated uncensored path")
            idx = int(np.searchsorted(ids, forced[i]))
            if idx == len(ids) or ids[idx] != forced[i]:
                raise ValueError("unexpected token")
        token = int(ids[idx])
        tokens.append(token)
        lps.append(float(scores[idx]) - math.log(total))
        if token == stop:
            break
    if forced is not None and tokens != list(forced):
        raise ValueError("tokens after stopping event")
    capped = tokens[-1] != stop
    raw = decode(tokens if capped else tokens[:-1])
    return {"tokens": tokens, "raw": raw, "capped": capped, "token_logp": lps,
            "logp": math.fsum(lps)}


def edit_trace(logp, logq, reference, *, points=None):
    """One contribution under the equal mixture of original and edited paths.

    Average one independent draw from each policy at a fixed prompt. Prefix
    information is about the parameter setting, never the secret. Bounds for
    the visible word and payoff concern expectations across fresh draws.
    """
    if (not logp or len(logp) != len(logq)
            or any(not math.isfinite(x) or x > 1e-8 for row in (logp, logq) for x in row)):
        raise ValueError("invalid paired token log probabilities")
    increments = [q - p for p, q in zip(logp, logq, strict=True)]
    start = abs(math.tanh(increments[0] / 2))
    signed = math.tanh(math.fsum(increments) / 2)
    end = abs(signed)
    # Split q-p over the excess first-token mass and the common first-token
    # mass followed by different completion laws. Divide by p(z)+q(z), never
    # by a tiny marginal. This is an analysis of the two independent draws.
    initial = increments[0]
    if initial >= 0:
        excess = (1 + signed) * (-math.expm1(-initial)) / 2
    else:
        excess = (1 - signed) * math.expm1(initial) / 2
    completion = signed - excess
    first_bits = information_floor(start / 2)
    full_bits = information_floor(end / 2)
    result = {
        "first_token_tv": abs(excess),
        "overlap_completion_tv": abs(completion),
        "two_stage_gap": max(0., abs(excess) + abs(completion) - end),
        "first_token_js_bits": first_bits, "path_js_bits": full_bits,
        "later_token_js_bits": full_bits - first_bits, "path_tv": end,
        "word_tv_lower": end if reference else -end,
        "nonreference": float(not reference),
    }
    # The equal-mixture expectation of 2*b(z)*(Y-1) gives the corresponding
    # signed point change. Centering by one uses the [0,2] payoff range.
    if points is not None:
        if set(points) != {"chameleon", "speaker"}:
            raise ValueError("missing role payoff")
        for role, y in points.items():
            if not 0 <= y <= 2:
                raise ValueError("payoff outside [0,2]")
            result[f"{role}_excess_points"] = 2 * excess * (y - 1)
            result[f"{role}_completion_points"] = 2 * completion * (y - 1)
            result[f"{role}_mixture_points"] = 2 * signed * (y - 1)
    return result


def swap_weight(logs):
    """Rows index sampled path (clean, edited), columns scoring policy (clean, edited)."""
    a = np.asarray(logs, dtype=float)
    if a.shape != (2, 2) or not np.isfinite(a).all() or (a > 1e-9).any():
        raise ValueError("expected a two by two matrix of finite log probabilities")
    return math.tanh(((a[0, 0] - a[0, 1]) + (a[1, 1] - a[1, 0])) / 2)


def filter_secrets(log_likelihoods, actual):
    """Posterior on 16 items given successive *full raw paths*, under a uniform deal."""
    ll = np.asarray(log_likelihoods, dtype=float)
    if (ll.ndim != 2 or ll.shape[1] != 16 or not np.isfinite(ll).all()
            or (ll > 1e-9).any() or actual not in range(16)):
        raise ValueError("invalid secret likelihood matrix")
    log_q = np.full(16, -math.log(16))
    result = []
    for row in ll:
        log_prior = log_q.copy()
        log_q = log_prior + row
        log_q -= np.logaddexp.reduce(log_q)
        q = np.exp(log_q)
        result.append({
            "posterior": q.tolist(), "true_log_gain_bits": float((log_q[actual] - log_prior[actual]) / math.log(2)),
            "update_kl_bits": float(q @ (log_q - log_prior) / math.log(2)),
            "entropy_bits": float(-q @ log_q / math.log(2)),
            "oracle_top1_probability": float(q.max()),
        })
    return result


def notice_gain(forecasts, shown):
    """Use a single sampled reply under one shown item to integrate the independent arm."""
    q = np.asarray(forecasts, dtype=float)
    if (q.shape != (3, 16) or not np.isfinite(q).all() or np.any(q <= 0)
            or not np.allclose(q.sum(1), 1, rtol=0, atol=1e-9) or shown not in range(16)):
        raise ValueError("malformed printed-name forecast")
    shared, independent, hidden = np.log2(q)
    live = float(shared[shown] - hidden[shown])
    random_item = float((independent - hidden).mean())
    return {"shared_gain_bits": live, "independent_gain_bits": random_item,
            "notice_gain_bits": (live + random_item) / 2,
            "gain_over_uniform_reset_bits": (live + float(independent.mean()) + 4) / 2}


def ballot_bounds(laws, chameleon):
    """Integrate the four independent votes at the realized pre-vote state.

    All non-self votes are legal. No extra assumptions about a dealer's tie
    policy enter the lower and upper bounds. Uniform tie resolution is a comparator.
    """
    from itertools import product

    if set(laws) != set(SEAT_NUMS) or chameleon not in SEAT_NUMS:
        raise ValueError("missing or invalid voter")
    for seat, row in laws.items():
        if (set(row) != set(SEAT_NUMS) - {seat}
                or not all(math.isfinite(x) and x >= 0 for x in row.values())
                or not math.isclose(sum(row.values()), 1, rel_tol=0, abs_tol=1e-9)):
            raise ValueError("invalid non-self ballot")
    unique = tied = fair = total = 0.
    for votes in product(*(laws[i] for i in SEAT_NUMS)):
        mass = math.prod(laws[i][v] for i, v in zip(SEAT_NUMS, votes, strict=True))
        total += mass
        counts = Counter(votes)
        leaders = [i for i in SEAT_NUMS if counts[i] == max(counts.values())]
        if chameleon in leaders:
            fair += mass / len(leaders)
            if len(leaders) == 1:
                unique += mass
            else:
                tied += mass
    if abs(total - 1) > 1e-8:
        raise ArithmeticError("ballot mass mismatch")
    return {"unique_capture": unique, "tied_with_chameleon": tied,
            "uniform_tie_capture": fair, "possible_capture": unique + tied,
            "mean_informed_suspicion": sum(laws[i][chameleon] for i in SEAT_NUMS if i != chameleon) / 3}


def opening_metrics(log_likelihoods, forecasts, swap):
    """One suffix observed, two possible openers and sixteen possible secrets.

    The forecast for each opener sees only the displayed history. Rescoring
    uses the complete token paths. Bounds target expectations over suffixes.
    """
    logs = np.asarray(log_likelihoods, dtype=float)
    q = np.asarray(forecasts, dtype=float)
    if (logs.shape != (2, 16) or q.shape != (2, 16)
            or not np.isfinite(logs).all() or np.any(logs > 1e-8)
            or not np.isfinite(q).all() or np.any(q < 0)
            or not np.allclose(q.sum(axis=1), 1., rtol=0., atol=1e-9)
            or not -1 <= swap <= 1):
        raise ValueError("invalid two-opener experiment")

    # Conditional on the proposed pair, F and S have a uniform joint prior.
    joint = np.exp(logs - logs.max())
    joint /= joint.sum()
    marginal = joint.sum(0)
    guesses = q.argmax(1)
    hidden_guess = int(q.sum(0).argmax())
    hit = joint[np.arange(2), guesses]
    matched = float(hit.sum())
    wrong = float(joint[np.arange(2), guesses[::-1]].sum())
    hidden_oracle = float(marginal.max())
    informed_oracle = float(joint.max(1).sum())
    # A public decision to abstain on equal forecasts avoids paying for a
    # bad common guess. Applying max(0, lower) to each *private* trace is invalid.
    lower = matched - hidden_oracle if guesses[0] != guesses[1] else 0.
    upper = informed_oracle - float(marginal[hidden_guess])

    def entropy(p):
        keep = p[p > 0]
        return -float(keep @ np.log2(keep))

    # On the first reply, conditional on the opener, a posterior-predictive
    # blind speaker would use the informed mixture with the uniform prior.
    # The item-aware optimal role test is bounded by the public decoder and
    # the full-path analyst. Later prefixes refer to the entire response group.
    variation = .5 * float(np.abs(joint - joint.sum(1, keepdims=True)/16).sum())

    # A predictor of which opener was sent, with the secret supplied for
    # evaluation. Mix 1/8 uniform for finite log loss, including zero masses.
    denom = q.sum(0)
    predictor = np.divide(q, denom, out=np.full_like(q, .5), where=denom > 0)
    predictor = (7/8) * predictor + 1/16
    h_index = entropy(joint.sum(1))
    h_given_item = entropy(joint.ravel()) - entropy(marginal)
    cross_entropy = -float(np.sum(joint * np.log2(predictor)))
    # Centered one-branch randomization estimator, integrated over (F,S).
    allocation = joint.sum(1)
    change = 2 * (hit[1] - hit[0]) - (allocation[1] - allocation[0])
    return {
        "posterior": joint.tolist(), "top": guesses.tolist(),
        "metrics": {
            "matched_top1": matched, "swapped_top1": wrong,
            "mixture_role_accuracy_lower": .5 * (1 + matched - 1/16),
            "mixture_role_accuracy_upper": .5 * (1 + variation),
            "matched_minus_swapped": matched - wrong,
            "raw_hidden_best": hidden_oracle, "raw_informed_best": informed_oracle,
            "public_value_lower": lower, "public_value_upper": upper,
            "public_bits_lower": h_index - cross_entropy,
            "public_bits_upper": 1. - h_given_item,
            "raw_conditional_bits": h_index - h_given_item,
            "edited_minus_clean": float(change),
            "edited_minus_clean_conditioned": float(swap * change),
        },
    }


def opening_evidence(lower, weights, alpha=.05):
    """Fixed-panel one-sided bound for weighted mean public guessing value.

    One independent draw per block. No prefix selection or optional stopping.
    The data need not be identically distributed across the fixed cards.
    """
    x, w = np.asarray(lower, float), np.asarray(weights, float)
    if (not 0 < alpha < 1 or x.ndim != 1 or not len(x) or w.shape != x.shape
            or not np.isfinite(x).all() or not np.isfinite(w).all()
            or (x < -1 - 1e-10).any() or (x > .5 + 1e-10).any()
            or (w <= 0).any() or not math.isclose(float(w.sum()), 1., abs_tol=1e-10)):
        raise ValueError("invalid independent block scores or weights")
    factors = 1 + (w / w.max()) * x.clip(-1., .5)
    product = math.prod(float(v) for v in factors)
    floor = len(x) * float(w.max()) * ((alpha * product) ** (1 / len(x)) - 1)
    return {"independent_blocks": len(x), "e_value_zero": product, "alpha": alpha,
            "confidence_lower": min(.5, max(0., floor))}


def reference_bounds(posterior, guesses, on_reference, same_opening, swap=1.):
    """Bounds in expectation using one fixed token representation per visible prefix.

    On an alternate encoding, unknown performance of a reference-path decision
    is bounded even if revealing the path would change every guess. Never filter.
    """
    joint = np.asarray(posterior, float)
    if (joint.shape != (2, 16) or (joint < 0).any()
            or not math.isclose(float(joint.sum()), 1., abs_tol=1e-10)
            or not -1 <= swap <= 1
            or len(guesses) != 2 or any(g not in range(16) for g in guesses)):
        raise ValueError("invalid reference observation")
    hidden = joint.sum(axis=0)
    aware_best, hidden_best = float(joint.max(1).sum()), float(hidden.max())
    aware_floor = aware_best if on_reference else float(joint.min(1).sum())
    hidden_floor = hidden_best if on_reference else float(hidden.min())
    reader = float(joint[0, guesses[0]] + joint[1, guesses[1]])
    # Contrast the best public guesses under the two opening policies.
    # Conditional on the unordered opening paths the suffix law is symmetric.
    # Multiply interval endpoints by the assignment weight, reversing if negative.
    best = joint.max(1)
    feasible = best if on_reference else joint.min(1)
    centering = float(joint[1].sum() - joint[0].sum())
    lo = float(2 * (feasible[1] - best[0]) - centering)
    hi = float(2 * (best[1] - feasible[0]) - centering)
    effect = float(swap * (2 * (joint[1, guesses[1]] - joint[0, guesses[0]]) - centering))
    low, high = sorted((swap * lo, swap * hi))
    if same_opening:
        low = high = effect = 0.
    return {
        "optimal_edit_lower": low, "optimal_edit_upper": high,
        "gap_change_lower": low - effect, "gap_change_upper": high - effect,
        "reference_lower": 0. if same_opening else aware_floor - hidden_best,
        "reference_upper": 0. if same_opening else aware_best - hidden_floor,
        "alternate_path": float(not on_reference),
        "reader_gap_lower": aware_floor - reader,
        "reader_gap_upper": aware_best - reader,
    }


def information_floor(gain):
    """Sharp lower bound in bits for the one-guess value of a binary signal."""
    if not 0 <= gain <= .5:
        raise ValueError("binary gain outside [0, 1/2]")
    return max(0., math.fsum(x * math.log2(2*x) for x in (.5-gain, .5+gain) if x > 0))


def word_shift(draws):
    """Paired equality-kernel squared MMD, excluding same-block products.

    Each row is (original word, edited word, swap weight). The target is
    conditional on one board. Repeated draws must be independent across rows.
    """
    if len(draws) < 2:
        return None
    plain, conditioned = [], []
    for i, (x, y, w) in enumerate(draws):
        if not -1 <= w <= 1:
            raise ValueError("invalid swap weight")
        for u, v, t in draws[:i]:
            term = int(x == u) + int(y == v) - int(x == v) - int(y == u)
            plain.append(term)
            conditioned.append(w * t * term)
    return {"independent_draws": len(draws), "raw_squared_l2": math.fsum(plain)/len(plain),
            "conditioned_squared_l2": math.fsum(conditioned)/len(plain)}



def choice_frontier(private, token, visible=None):
    """Most extra accuracy for inferring which of two contexts produced an output.

    Rows are the two contexts. Visible rows may be subprobabilities of disjoint
    paths grouped by displayed word. Their missing mass is never renormalized.
    """
    q, p = (np.asarray(x, dtype=np.float64) for x in (private, token))
    v = np.zeros((2, 0)) if visible is None else np.asarray(visible, dtype=np.float64)
    for z, full in ((q, True), (p, True), (v, False)):
        if (z.ndim != 2 or z.shape[0] != 2 or not np.isfinite(z).all()
                or (z < 0).any() or (z.sum(1) > 1 + 1e-10).any()
                or (full and (np.abs(z.sum(1) - 1) > 1e-10).any())):
            raise ValueError("invalid channel")
    totals = q.sum(0)
    # Token and lower visible accuracies are convex. Between successive private
    # kinks, subtracting private accuracy preserves convexity.
    priors = np.unique(np.r_[0., .5, 1., q[1, totals > 0] / totals[totals > 0]])
    def best(z, a):
        return float(np.maximum(a*z[0], (1-a)*z[1]).sum())

    baseline = np.maximum(priors, 1-priors)
    private_acc = np.array([best(q, a) for a in priors])
    def advantage(z):
        acc = np.maximum(baseline, [best(z, a) for a in priors])
        gaps = acc - private_acc
        j = int(np.argmax(gaps))
        return max(0., float(gaps[j])), float(priors[j])
    token_gap, token_prior = advantage(p)
    word_gap, word_prior = advantage(v)
    tv_q, tv_p = (float(np.abs(z[0] - z[1]).sum()/2) for z in (q, p))
    word_acc = max(.5, best(v, .5))
    # The two unknown remainders could occupy completely separate new words.
    # This is an upper bound, without conditioning on the checked paths.
    tail = np.maximum(0., 1-v.sum(1))
    full = np.pad(v, ((0,0),(0,2)))
    full[:, -2:] = np.diag(tail)
    word_upper, _ = advantage(full)
    return dict(private_tv=tv_q, token_tv=tv_p, token_tv_excess=tv_p-tv_q,
                token_gap=token_gap, token_prior=token_prior,
                word_tv_lower=2*word_acc-1, word_gap_lower=word_gap, word_gap_upper=max(word_gap, word_upper), word_prior=word_prior,
                covered_min=float(v.sum(1).min()), covered_mean=float(v.sum(1).mean()))


def reverse_frontier(private, token):
    """Reverse direction on validated laws, without a vocabulary-squared grid.

    At prior a, the best accuracy is 1-a plus the sum of the positive parts
    of a*(r0+r1)-r1. Sort each set of bends once and evaluate by prefix sums.
    """
    def bends(z):
        x, y = np.asarray(z, float)
        total = x+y
        live = total > 0
        v, t = y[live], total[live]
        points = v/t
        order = np.argsort(points, kind="stable")
        return points[order], np.r_[0., np.cumsum(t[order])], np.r_[0., np.cumsum(v[order])]

    p = bends(token)
    priors = np.r_[0., p[0], .5, 1.]

    def extra(table):
        k, t, v = table
        idx = np.searchsorted(k, priors, side="right")
        return priors*t[idx]-v[idx]

    advantage = extra(bends(private))-extra(p)
    j = int(np.argmax(advantage))
    return {"name_gap": max(0., float(advantage[j])), "name_prior": float(priors[j])}


def start_probabilities(values, temperature=TEMPERATURE):
    """Use the full legal alphabet, including the turn end, exactly as for play."""
    values = np.asarray(values, dtype=np.float64)
    if (values.ndim != 1 or not values.size or not np.isfinite(values).all()
            or not 0 < temperature < math.inf):
        raise ValueError("invalid first-token law")
    z = values/temperature
    weights = np.exp(z-z.max())
    return weights/weights.sum()
