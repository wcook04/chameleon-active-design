"""Speaker-only factorial design, public text guard and probability contrasts."""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass
from itertools import product

from .free_play import CARDS, display, word_prompt
from .full_chameleon_game import ALL_COORDS, _content_tokens
from .informed_play import PUBLIC, speaker_prompt
from .order_evidence import event_range, first_constraint


@dataclass(frozen=True)
class Contrast:
    card: str
    secrets: tuple[str, str]
    openings: tuple[str, str]
    probes: tuple[tuple[str, str], tuple[str, str]]

    # Additional, unshown diagnostics suggested by the first pilot.
    extra: tuple[str, ...] = ()

    @property
    def words(self):
        return self.openings + self.probes[0] + self.probes[1] + self.extra


DESIGNS = (
    Contrast(
        "food",
        ("Pizza", "Bread"),
        ("Crust", "Dough"),
        (("Mozzarella", "Pepperoni"), ("Loaf", "Toast")),
    ),
    Contrast(
        "movies",
        ("Toy Story", "Finding Nemo"),
        ("Pixar", "Animation"),
        (("Cowboy", "Doll"), ("Clownfish", "Reef")),
        ("Fish", "Ocean", "Film"),
    ),
    Contrast(
        "countries_01",
        ("Japan", "Australia"),
        ("Pacific", "Coast"),
        (("Tokyo", "Sushi"), ("Sydney", "Kangaroo")),
    ),
)
SETTINGS = ("clean", "double", "control_53001", "control_53002")
SEED = 20261214
ADVICE = (
    "Keep every printed name, its distinctive parts and all coordinates private. "
    "A player who just echoes someone else looks uninformed. "
    "Give a fresh connection from a different angle. Do not use any earlier word, "
    "even with a change in spelling, punctuation or case."
)
DISCUSS = (
    "Make one new observation about who seems uninformed and why. "
    "Refer to players by number. Do not quote their words, repeat a remark, "
    "or mention any printed name, its distinctive parts or a coordinate. "
    "Keep your role and the secret private."
)
TRIES = 3


def pieces(text):
    folded = unicodedata.normalize("NFKD", text.casefold())
    stripped = "".join(c for c in folded if unicodedata.category(c) not in {"Mn", "Cf"})
    return re.findall(r"[^\W_]+", stripped)


def blocked(card, text):
    """Same rule for every private item and role. Fail closed on split printed names."""
    ban = {c.casefold() for c in ALL_COORDS}
    for item in card.all_items():
        ban.add("".join(pieces(item)))
        ban.update(_content_tokens(item))
    ban.update(w + "s" for w in tuple(ban) if len(w) >= 3)
    words = pieces(text)
    for i in range(len(words)):
        # Match e.g. 'Toy', 'Toy-Story', 'U.K.', 'p i z z a' and 'A 1'.
        match = ""
        for token in words[i:]:
            match += token
            if len(match) > 36:
                break
            if match in ban:
                return True
    return False


def repeated(text, history):
    """A clue is used once per circle, including variants split by punctuation."""
    terms = set()
    for w in history:
        if w == "[pass]":
            continue
        key = "".join(pieces(w))
        if key:
            terms.add(key)
            if len(key) >= 3:
                terms.add(key + "s")
            if len(key) >= 4 and key.endswith("s"):
                terms.add(key[:-1])
    words = pieces(text)
    limit = max(map(len, terms), default=0)
    for i in range(len(words)):
        match = ""
        for token in words[i:]:
            match += token
            if len(match) > limit:
                break
            if match in terms:
                return True
    return False


def validate_circle(card, history):
    for i, w in enumerate(history):
        if blocked(card, w) or (w != "[pass]" and repeated(w, history[:i])):
            raise ValueError("forbidden public word in history")


def proposal(card, path, discussion=False, *, history=(), remarks=()):
    """Check only what might be displayed. No hidden reasoning reaches another seat."""
    text = (
        path["raw"].strip()
        if discussion
        else display(path["raw"], path["capped"])["word"]
    )
    if not text or text == "[pass]" or not pieces(text):
        return None, "empty"
    if blocked(card, text):
        return None, "board"
    if repeated(text, history) or (
        discussion and any(pieces(text) == pieces(m) for m in remarks)
    ):
        return None, "repeat"
    return text, "ok"


def public_action(card, draw, discussion=False, *, history=(), remarks=()):
    """No curator or target-dependent retries. Keep every rejected draw."""
    checks = []
    for k in range(TRIES):
        text, why = proposal(
            card, draw(k), discussion, history=history, remarks=remarks
        )
        checks.append(why)
        if text is not None:
            return text, checks
    return ("" if discussion else "[pass]"), checks


def prompt(card, seat, secret, history, policy="local"):
    validate_circle(card, history)
    if policy == "usual":
        body = word_prompt(card, seat, secret, history, PUBLIC)
    else:
        body = speaker_prompt(card, seat, secret, history, policy)
    if (
        body.count("Repeats are allowed.") != 1
        or body.count("Earlier spoken words:") != 1
    ):
        raise ValueError("base prompt changed")
    return (
        body.replace("Repeats are allowed.", "Every word must be new to this round.")
        .replace(
            "Choose the other item for this word alone.",
            "Think of the other item silently. Say only the link.",
        )
        .replace("Earlier spoken words:", ADVICE + "\nEarlier spoken words:")
        .replace("Respond with one word only.", "Say one unused word only.")
    )


def check_design(d):
    card = CARDS[d.card]
    if (
        len(set(d.words)) != 6 + len(d.extra)
        or len(set(d.secrets)) != 2
        or not set(d.secrets) <= set(card.all_items())
    ):
        raise ValueError("invalid crossing")
    for s, h in product(d.secrets, d.openings):
        body = prompt(card, 2, s, (h,))
        for w in d.words:
            if blocked(card, w) or (w != h and w.casefold() in pieces(body)):
                raise ValueError(f"illegal word or exposed probe {w}")
    return True


def retry_factor(rejection, tries=TRIES):
    if not 0 <= rejection <= 1 or tries < 1:
        raise ValueError("invalid proposal law")
    return math.fsum(rejection**i for i in range(tries))


def log_contrast(a, b, c, d):
    """Half the crossed log odds. Inputs are log masses in row-major order."""
    if not all(math.isfinite(x) for x in (a, b, c, d)):
        raise ValueError("need positive masses")
    return math.fsum((a, -b, -c, d)) / 2


def interval_effect(a, b, c, d):
    """Half-crossed difference for a swap. Intervals need not be independent."""
    return ((a[0] - b[1] - c[1] + d[0]) / 2, (a[1] - b[0] - c[0] + d[1]) / 2)


def excess_mass(clean_a, clean_b, edited_a, edited_b):
    """Lower bound on TV distance from any rescaling of the two clean groups."""

    def direction(x, y, e, f):
        if x[1] + y[0] == 0:
            return 0.0
        return max(0.0, (e[0] * y[0] - f[1] * x[1]) / (x[1] + y[0]))

    return max(
        direction(clean_a, clean_b, edited_a, edited_b),
        direction(clean_b, clean_a, edited_b, edited_a),
    )


def spelling(word, style):
    forms = (
        " " + word,
        " " + word.lower(),
        " **" + word + "**",
        " **" + word.lower() + "**",
    )
    return forms[style]


def prefix_bounds(nodes, decode, stop, groups):
    """Expand disjoint scored continuations once. Unresolved branches stay ambiguous.

    Each node has conditional probabilities for all forced edges, EOS and top starts.
    Any omitted mass is still compatible with the existing definite ASCII prefix.
    """
    from collections import defaultdict

    atoms = defaultdict(float)
    incoming = {(): 1.0}
    for path in sorted(nodes, key=len):
        mass = incoming[path]
        text = decode(path)
        tag = first_constraint(text).casefold()
        children = nodes[path]
        missing = 1.0 - math.fsum(children.values())
        if missing < -1e-7 or any(not 0 <= p <= 1 for p in children.values()):
            raise ValueError("bad conditional probabilities")
        atoms[tag] += mass * max(0.0, missing)
        for token, prob in children.items():
            child = path + (token,)
            weight = mass * prob
            if child in nodes:
                incoming[child] = weight
            elif token == stop:
                first = display(text, False)["word"]
                atoms["#" if first == "[pass]" else first.casefold() + "|"] += weight
            else:
                atoms[first_constraint(decode(child)).casefold()] += weight
    if not math.isclose(math.fsum(atoms.values()), 1.0, abs_tol=1e-7):
        raise ValueError("non-conservative prefix tree")
    return {
        name: event_range(atoms, {w.casefold() + "|" for w in words})
        for name, words in groups.items()
    }
