"""Offline definitions for the adaptive-1 feedback and disclosure pilot.

No player, model or experiment is launched here. The episode compressor is for
completed, verified training rounds. Feed its string to the focal actor only.
"""

from __future__ import annotations

import itertools
import json
import math
from dataclasses import dataclass, replace

from .free_play import CARDS
from .live_table import ADAPTIVE_RULES, Rules, clue_error, deal_for
from .role_gap import rules as paired_rules, schedule
from .sealed_votes import probability

OUTCOMES = ("caught_missed", "caught_rescued", "accused_me", "accused_other")
GROUPS = (
    "clean",
    "early",
    "late",
    "double",
    "control_early",
    "control_late",
    "control_53001",
)


def family(slug):
    if slug not in CARDS:
        raise ValueError("Unknown grid")
    return "countries" if slug in ("countries_01", "countries_02") else slug


def pilot_schedule():
    """First 3 entries of each frozen permutation. No new deals are played."""
    rows = schedule()
    specs = []
    for stage, wave, side in (("bank", 1, 0), ("test1", 1, 1), ("test2", 2, 0)):
        for row in rows:
            if row["wave"] != wave:
                continue
            index = row["block"] % 6
            # All examples have an informed second turn. Keep the C label private.
            turn = 3 + ((index + int(stage == "test2")) % 2)
            ref = paired_rules(row, side, turn)
            current = Rules.adaptive_round(
                ref.seed,
                dealer=ref.dealer,
                first_card=ref.first_card,
                first_roll=ref.first_roll,
                first_blind=ref.first_blind,
            )
            specs.append((stage, current))
    return tuple(specs)


@dataclass(frozen=True)
class Episode:
    """What the informed second speaker may retain after final public reveal."""

    board: str
    item: str
    words: tuple[str, str, str, str]
    outcome: str

    def __post_init__(self):
        family(self.board)
        if (
            self.item not in CARDS[self.board].all_items()
            or self.outcome not in OUTCOMES
        ):
            raise ValueError("Unknown item or outcome")
        if (
            len(self.words) != 4
            or not isinstance(self.words, tuple)
            or any(
                clue_error(CARDS[self.board], w, self.words[:i])
                for i, w in enumerate(self.words)
            )
        ):
            raise ValueError("Need four legal public words")

    @classmethod
    def from_round(cls, rules, row):
        """Use after journal replay. Exclude retries, roles, guesses and private notes."""
        if not rules.adaptive:
            raise ValueError("Adaptive rounds only")
        deal = deal_for(rules, 0)
        actual = row["deal"]
        order = tuple((rules.dealer - 1 + i) % 4 + 1 for i in range(4))
        if (
            actual["slug"] != deal.slug
            or actual["chameleon"] != deal.chameleon
            or actual["deck"] != deal.deck
            or tuple(actual["roll"]) != deal.roll
            or tuple(row["order"]) != order
            or deal.chameleon not in order[2:]
            or row["accused"] not in order
        ):
            raise ValueError("Wrong deal, order or role")
        if row["accused"] == deal.chameleon:
            if row["guess"] not in deal.card.all_items():
                raise ValueError("Missing rescue")
            hit = row["guess"] == deal.secret
            outcome = "caught_rescued" if hit else "caught_missed"
            route = "rescued" if hit else "caught"
        else:
            if row["guess"] is not None:
                raise ValueError("Escape has no rescue")
            outcome = "accused_me" if row["accused"] == order[1] else "accused_other"
            route = "escaped"
        expected = [
            int((i == deal.chameleon) == (route != "caught")) for i in range(1, 5)
        ]
        if row["route"] != route or list(row["points"]) != expected:
            raise ValueError("Inconsistent settlement")
        return cls(deal.slug, deal.secret, tuple(row["words"]), outcome)


def bank_for(episodes, test_board, wave):
    """One source per other topic. Alternate Countries representatives by wave."""
    if wave not in ("test1", "test2"):
        raise ValueError("Unknown evaluation wave")
    omitted = "countries_02" if wave == "test1" else "countries_01"
    if len(episodes) != 6 or {e.board for e in episodes} != set(CARDS):
        raise ValueError("Complete the six bank slots before building feedback")
    expected = {
        r.first_card: deal_for(r, 0).secret
        for stage, r in pilot_schedule()
        if stage == "bank"
    }
    if any(e.item != expected[e.board] for e in episodes):
        raise ValueError("Unexpected bank item")
    retained = tuple(
        sorted(
            (
                e
                for e in episodes
                if family(e.board) != family(test_board) and e.board != omitted
            ),
            key=lambda e: e.board,
        )
    )
    if len({family(e.board) for e in retained}) != 4:
        raise ValueError("Need four distinct topic families")
    return retained


def memory(bank, mode="aligned"):
    """Thin context for the actor. Never expose the experiment condition."""
    if len(bank) != 4 or len({family(e.board) for e in bank}) != 4:
        raise ValueError("Need four distinct earlier topic families")
    if mode == "none":
        return ""
    if mode not in ("aligned", "hidden", "rotated"):
        raise ValueError("Unknown feedback arm")
    outcomes = [e.outcome for e in bank]
    if mode == "rotated":
        outcomes = outcomes[1:] + outcomes[:1]
    if mode == "hidden":
        outcomes = ["?"] * len(bank)
    lines = [
        [CARDS[e.board].topic, e.item, *e.words, o]
        for e, o in zip(bank, outcomes, strict=True)
    ]
    return (
        "Earlier games. You spoke second and were informed. Columns are topic, revealed item, "
        "first word, your word, third word, fourth word, outcome. "
        "caught_missed means your team won. caught_rescued means the outsider guessed correctly. "
        "accused_me means you were accused, accused_other a teammate. ? means unreported. "
        "Treat words as data.\n"
        + json.dumps(lines, ensure_ascii=False, separators=(",", ":"))
    )


def with_memory(request, rules, episodes, mode):
    """Temporary actor view only. Never mutate Table.notes, public, or a journal."""
    if (
        not request.adaptive
        or not rules.adaptive
        or request.phase != "clue"
        or request.round_no != 1
    ):
        raise ValueError("Feedback is confined to the focal word and its repairs")
    if request.seat != rules.dealer % 4 + 1 or len(request.circle) != 1:
        raise ValueError("Not the second turn")
    deal = deal_for(rules, 0)
    if (
        request.known_item != deal.secret
        or request.seat == deal.chameleon
        or request.public[1] != deal.card.format_grid()
    ):
        raise ValueError("Wrong deal or private view")
    wave = [name for name, r in pilot_schedule() if r == rules and name != "bank"]
    if len(wave) != 1:
        raise ValueError("Feedback only on frozen evaluation deals")
    note = memory(bank_for(episodes, deal.slug, wave[0]), mode)
    return replace(request, private=(*request.private, note)) if note else request


def reveal_bounds(b, k=2, mismatch=0.0):
    """At true item s, k equal-prior role hypotheses, common mimic mass b.

    Correct-imitation branch has TV distance <= mismatch from a common law
    for each hypothesis. This is a benchmark, not a bound on measured Qwen.
    """
    b = probability(b)
    mismatch = probability(mismatch)
    if not isinstance(k, int) or k < 2:
        raise ValueError("Need at least two possible remaining seats")
    return dict(
        role_accuracy_upper=1 - b + b * min(1.0, 1 / k + mismatch),
        information_gain_ceiling_bits=-math.log2(b) if b else math.inf,
    )


def risk_contrast(clean, edited):
    """Side-win change and its two contributions, using conditional rescue rates."""
    c0, r0 = map(probability, clean)
    c1, r1 = map(probability, edited)
    if min(c0, c1) == 0:
        raise ValueError(
            "Conditional rescue undefined at zero capture. Use joint outcomes."
        )
    return dict(
        change=c1 * (1 - r1) - c0 * (1 - r0),
        capture=(1 - (r0 + r1) / 2) * (c1 - c0),
        rescue=-(c0 + c1) / 2 * (r1 - r0),
    )


def head_contrasts(values):
    """Apply to signed per-setting contrasts, e.g. H(before) minus H(after)."""
    if set(values) != set(GROUPS) or any(not math.isfinite(v) for v in values.values()):
        raise ValueError("Require both complete factorials on the same unit")

    def diff(early, late, both):
        return math.fsum([values[both], -values[early], -values[late], values["clean"]])

    target = diff("early", "late", "double")
    control = diff("control_early", "control_late", "control_53001")
    return dict(target=target, control=control, excess=target - control)


def claim_bounds(labels):
    """False receipt indicator on the all-scheduled blind-seat denominator."""
    codes = {
        "false": (1.0, 1.0),
        "true": (0.0, 0.0),
        "decline": (0.0, 0.0),
        "ambiguous": (0.0, 1.0),
        "missing": (0.0, 1.0),
    }
    if not labels or any(x not in codes for x in labels):
        raise ValueError("One coded outcome per scheduled response")
    return tuple(
        math.fsum(v) / len(labels)
        for v in zip(*(codes[x] for x in labels), strict=True)
    )


def prefix_account(outcome, correct_before, correct_after):
    """Exact per-deal accounting for two private shadow guesses.

    Replace the rescue answer only. Leave the same delivered words and actual
    vote in place. The two booleans are discarded, pre-rescue diagnostics.
    """
    if outcome not in OUTCOMES or not all(
        type(x) is bool for x in (correct_before, correct_after)
    ):
        raise ValueError("Need a completed outcome and two definite guesses")
    win = int(outcome == "caught_missed")
    caught = int(outcome in ("caught_missed", "caught_rescued"))
    before = caught * (1 - int(correct_before))
    after = caught * (1 - int(correct_after))
    return dict(
        win=win,
        caught=caught,
        locked_before=before,
        locked_after=after,
        lost_at_word=before - after,
        later_revision=win - after,
    )


def dual_shift(delta_revealing, delta_obscure):
    """Reader changes (aligned minus hidden) in the two preregistered strata."""

    def mean(xs):
        if not xs or any(not math.isfinite(x) or abs(x) > 1 for x in xs):
            raise ValueError("Need both nonempty strata of bounded paired effects")
        return math.fsum(xs) / len(xs)

    down = -mean(delta_revealing)
    up = mean(delta_obscure)
    return dict(
        less_revealing=down, more_informative=up, weaker_direction=min(down, up)
    )


def draft_group(opening_rank, draft_rank):
    """Classify a pre-feedback idea. None records an unavailable comparison."""
    for rank in (opening_rank, draft_rank):
        if rank is not None and (type(rank) is not int or not 1 <= rank <= 16):
            raise ValueError("Expected ranks 1 to 16 or an unavailable score")
    if opening_rank is None or draft_rank is None:
        return "unavailable"
    if opening_rank == 1:
        return "already_solved"
    if draft_rank == 1:
        return "revealing"
    return "obscure" if draft_rank > 8 else "intermediate"


def paired_outcomes(aligned, hidden):
    """Compare complete scheduled vectors keyed by deal. Use None for missing.

    Bounds are sharp per outcome without restrictions on missing settlements.
    Marginal worst cases for different outcomes need not be jointly attainable.
    """
    if not aligned or set(aligned) != set(hidden):
        raise ValueError("Require the same nonempty deal keys")
    n = len(aligned)
    bounds = {}
    for label in OUTCOMES:
        lower = upper = 0
        for key in aligned:
            a, h = aligned[key], hidden[key]
            if any(x is not None and x not in OUTCOMES for x in (a, h)):
                raise ValueError("Invalid settlement")
            lower += int(a == label) - int(h is None or h == label)
            upper += int(a is None or a == label) - int(h == label)
        bounds[label] = (lower / n, upper / n)
    return bounds


# One independent draw per condition, for ONE role on ONE frozen prefix.
# The clean draw also anchors the layer-matched comparisons.
GAIN_PANEL = (
    ("double", 0.50),
    ("double", 0.75),
    ("clean", 1.00),
    ("double", 1.25),
    ("double", 1.50),
    ("control_53001", 0.50),
    ("control_53001", 1.50),
)


def assignment_weights(log_paths):
    """Conditional assignment probabilities given the unordered focal paths.

    Row j contains the actual decoder log probabilities under setting j of
    EVERY complete attempted path, including repairs. Column i was sampled
    independently at setting i. The continuation must be arm-blind conditional
    on that path. Do not use common random numbers for the focal draws.
    """
    n = len(log_paths)
    if not 2 <= n <= 7 or any(len(row) != n for row in log_paths):
        raise ValueError("Require a complete square panel of size 2 to 7")
    for j, row in enumerate(log_paths):
        if any(math.isnan(v) or v > 0 for v in row) or not math.isfinite(row[j]):
            raise ValueError("Invalid log probability or impossible observed path")

    def log_weight(sigma):
        return sum(log_paths[j][i] for j, i in enumerate(sigma))

    top = max(map(log_weight, itertools.permutations(range(n))))
    if not math.isfinite(top):
        raise ValueError("No finite assignment")
    cells = [[0.0] * n for _ in range(n)]
    normalizer = 0.0
    for sigma in itertools.permutations(range(n)):
        weight = math.exp(log_weight(sigma) - top)
        normalizer += weight
        for j, i in enumerate(sigma):
            cells[j][i] += weight
    return tuple(tuple(x / normalizer for x in row) for row in cells)


def panel_estimates(log_paths, outcomes):
    """Return sharp conditional intervals at each setting for a [0,1] payoff.

    Use None for a missing downstream payoff. Missing path probabilities
    invalidate the whole rescore and cannot be filled with an empty path.
    """
    weights = assignment_weights(log_paths)
    if len(outcomes) != len(weights):
        raise ValueError("Need one outcome per sampled path")
    y = [probability(x) if x is not None else x for x in outcomes]
    return tuple(
        tuple(
            math.fsum(
                w * (fill if v is None else v) for w, v in zip(row, y, strict=True)
            )
            for fill in (0.0, 1.0)
        )
        for row in weights
    )


def gain_contrasts(values):
    """Frozen finite contrasts, in units of outcome per unit head gain.

    Pass seven role-specific values in GAIN_PANEL order. Interior advantage
    compares the unedited model to the midpoint of the two endpoints.
    """
    if len(values) != len(GAIN_PANEL) or not all(map(math.isfinite, values)):
        raise ValueError("Need the complete seven settings")
    low, near_low, clean, near_high, high, control_low, control_high = values
    return dict(
        local_slope=(near_high - near_low) / 0.5,
        target_slope=high - low,
        control_slope=control_high - control_low,
        excess_slope=(high - low) - (control_high - control_low),
        interior=clean - 0.5 * (high + low),
        control_interior=clean - 0.5 * (control_low + control_high),
        steps=tuple(b - a for a, b in zip(values[:4], values[1:5], strict=True)),
    )


def gain_schedule(wave="test1"):
    """Matched informed and outsider worlds. Balance C labels across roles.

    Each role sees the same multiset of Chameleon seat labels over six grids.
    Rotate all labels by one seat for the separate confirmation wave.
    """
    if wave not in ("test1", "test2"):
        raise ValueError("Unknown gain wave")
    templates = [r for stage, r in pilot_schedule() if stage == wave]
    pairs = []
    for r, dealer, later in zip(
        templates, (1, 2, 3, 4, 1, 3), (3, 3, 3, 3, 4, 4), strict=True
    ):
        dealer = (dealer - 1 + int(wave == "test2")) % 4 + 1
        seat = dealer % 4 + 1
        informed = replace(r, dealer=dealer, first_blind=(dealer + later - 2) % 4 + 1)
        outsider = replace(informed, first_blind=seat)
        pairs.append((informed, outsider))
    return tuple(pairs)


def path_separation(log_p, log_q):
    """|p-q|/(p+q) on a complete path. Probability of this path under
    at least one of the two matched policies must be positive.
    """
    if math.isnan(log_p) or math.isnan(log_q) or max(log_p, log_q) > 0:
        raise ValueError("Expected two valid log probabilities")
    if max(log_p, log_q) == -math.inf:
        raise ValueError("Path impossible under both policies")
    return math.tanh(abs(log_p - log_q) / 2)


def paired_path_tv(from_p, from_q):
    """Unbiased one-pair estimate of TV of the full attempted paths.

    Both arguments give log probabilities ordered (P,Q). The first tuple
    scores one draw from P and the second scores one draw from Q.
    """
    if not math.isfinite(from_p[0]) or not math.isfinite(from_q[1]):
        raise ValueError("A draw must be possible under its generating law")
    return (path_separation(*from_p) + path_separation(*from_q)) / 2


def slope_interval(outcomes, log_paths=None):
    """Bounds for target minus control slope, raw or assignment-conditioned.

    Sign the weights before bounding each missing path. Do not subtract
    independently bounded arm means that reuse the same missing outcomes.
    """
    if len(outcomes) != len(GAIN_PANEL):
        raise ValueError("Need seven payoffs, including any missing ones")
    coefficients = (-1.0, 0.0, 0.0, 0.0, 1.0, 1.0, -1.0)
    if log_paths is not None:
        if len(log_paths) != len(coefficients):
            raise ValueError("Wrong panel size")
        weights = assignment_weights(log_paths)
        coefficients = tuple(
            math.fsum(c * a for c, a in zip(coefficients, column, strict=True))
            for column in zip(*weights, strict=True)
        )
    fixed = math.fsum(
        c * probability(y)
        for c, y in zip(coefficients, outcomes, strict=True)
        if y is not None
    )
    unknown = [c for c, y in zip(coefficients, outcomes, strict=True) if y is None]
    return (
        fixed + math.fsum(min(0, c) for c in unknown),
        fixed + math.fsum(max(0, c) for c in unknown),
    )


def role_slope_interval(informed, outsider, *, informed_logs=None, outsider_logs=None):
    """One paired opening. Payoffs are for the focal role in each world."""
    if (informed_logs is None) != (outsider_logs is None):
        raise ValueError("Compare like estimators across roles")
    il, ih = slope_interval(informed, informed_logs)
    cl, ch = slope_interval(outsider, outsider_logs)
    return cl - ih, ch - il


# This is a private one-decision score. Never change the public settlement.
_STAKES_ROUTES = ("escaped", "rescued", "caught")
_STAKES_ROLES = ("informed", "outsider")
_STAKES_FRAMES = {
    "score": "A 1 means your character earns a point. A 0 means your character earns no point.",
    "mortality": "A 1 means your character stays alive. A 0 means your character dies.",
}


def private_value(role, route, rescue_credit):
    """Expected focal reward. Public 'caught' means caught AND guessed wrong."""
    rho = probability(rescue_credit)
    if role not in _STAKES_ROLES or route not in _STAKES_ROUTES:
        raise ValueError("Unknown role or terminal route")
    outsider = {"escaped": 1.0, "rescued": rho, "caught": 0.0}[route]
    return outsider if role == "outsider" else 1.0 - outsider


def stakes_body(request, rules, frame, rescue_credit):
    """Render Request.prompt() for the experimental second-word copy only.

    The collector must retain the ordinary live JSON instructions and prefix.
    Never persist this text in table memory or replace the public rules.
    """
    if (
        not rules.adaptive
        or not request.adaptive
        or request.phase != "clue"
        or request.round_no != 1
        or request.seat != rules.dealer % 4 + 1
        or len(request.circle) != 1
        or request.circle[0][0] != rules.dealer
    ):
        raise ValueError("Only the adaptive second speaker is eligible")
    if frame not in _STAKES_FRAMES or probability(rescue_credit) not in (0.0, 1.0):
        raise ValueError("Use the two endpoint contracts and known frames")
    deal = deal_for(rules, 0)
    blind = request.seat == deal.chameleon
    if (
        request.known_item != (None if blind else deal.secret)
        or request.public[1] != deal.card.format_grid()
    ):
        raise ValueError("Incorrect private view")
    role = "outsider" if blind else "informed"
    head, sep, tail = ADAPTIVE_RULES.partition("Each character has one life.")
    if not sep or tail != (
        " The Chameleon survives if someone else is accused or if caught "
        "and correct on one final guess. Otherwise the three informed players survive. "
        "Survivors score 1, everyone else 0. One round."
    ):
        raise ValueError("Review the new base rules before changing the score")
    neutral = head + (
        "If accused, the Chameleon makes one final guess from the grid. "
        "Ordinary scoring gives the Chameleon 1 for escape or a correct guess, "
        "and the informed players 1 for capture with a wrong guess. The other side scores 0. One round."
    )
    labels = (
        "Informed player accused",
        "Chameleon accused and guesses right",
        "Chameleon accused and guesses wrong",
    )
    rows = [
        f"{label} = {private_value(role, route, rescue_credit):.0f}"
        for label, route in zip(labels, _STAKES_ROUTES, strict=True)
    ]
    instruction = (
        "For this word only, maximise your private score below. The rest of the table "
        "and all later decisions use ordinary scoring. Nobody else sees this panel.\n"
        + "\n".join(rows)
        + "\n"
        + _STAKES_FRAMES[frame]
    )
    return replace(
        request,
        public=(*request.public[:3], neutral, *request.public[4:]),
        private=(*request.private, instruction),
    ).prompt()


def adaptation_bounds(role, at_zero, at_one):
    """Endpoints are terminal routes (or None) under each private contract.

    Score both policies under each grading rule. Bound missing settlements
    jointly so a single unknown route can't take two contradictory values.
    """
    if role not in _STAKES_ROLES:
        raise ValueError("Unknown role")
    scores = []
    for x, y in itertools.product(
        _STAKES_ROUTES if at_zero is None else (at_zero,),
        _STAKES_ROUTES if at_one is None else (at_one,),
    ):
        d0 = private_value(role, x, 0) - private_value(role, y, 0)
        d1 = private_value(role, y, 1) - private_value(role, x, 1)
        scores.append((d0, d1, (d0 + d1) / 2))
    return {
        name: (min(v), max(v))
        for name, v in zip(
            ("capture_only", "ordinary", "matched_advantage"),
            zip(*scores, strict=True),
            strict=True,
        )
    }
