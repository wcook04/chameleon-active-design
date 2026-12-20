"""Matched-source Chameleon. Pure prompts, finite probability laws and scores.

The public second word has exactly the same frequency under both sources.
Only its association with the dealt item changes. All logs below are in bits.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import math

import numpy as np

from .clue_channel import clue_tree, independent_secret, response_controls, trajectory
from .full_chameleon_game import OFFICIAL_TOPIC_CARDS, TopicCard, is_secret_leak

# Two blind openings per card, always among the same four permitted words.
# The words are authored, never chosen by model performance.
MENUS = {
    "movies": ("ocean", "family", "danger", "magic"),
    "food": ("cold", "dinner", "sweet", "oven"),
    "countries_01": ("capital", "island", "football", "snow"),
    "fairy_tales": ("forest", "palace", "animal", "journey"),
    "musicals": ("dance", "child", "history", "stage"),
    "countries_02": ("island", "desert", "football", "mountain"),
}
NOTICES = ("shared", "independent", "hidden")
CARDS = {c.slug: c for c in OFFICIAL_TOPIC_CARDS}
N = 16
M = 4


@dataclass(frozen=True)
class Deal:
    slug: str
    opening: str

    @property
    def key(self):
        return f"{self.slug}-{self.opening}"

    @property
    def family(self):
        return self.slug.split("_0")[0]

    @property
    def card(self) -> TopicCard:
        return CARDS[self.slug]

    @property
    def menu(self):
        return MENUS[self.slug]

    def header(self):
        rows = "\n".join(" | ".join(row) for row in self.card.grid)
        return (
            f"The Chameleon. Four players. Topic: {self.card.topic.split(' (')[0]}.\n{rows}\n"
            "Each player says one word in order. Repeats are allowed. Nobody discusses "
            "or votes until all four have spoken. An uncaught Chameleon scores two. "
            "If caught, the Chameleon scores one for a correct final guess. Otherwise "
            "each informed player scores two.\n"
        )

    def history(self, previous):
        return "\n".join(f"Player {i}: {word}" for i, word in
                         enumerate((self.opening, *previous), 1))

    def speaker(self, item: str, previous: tuple[str, ...], *, open_word=False):
        """Only the acting informed speaker knows its own item. No source flag."""
        if item not in self.card.all_items() or len(previous) > 2 or set(previous) - set(self.menu):
            raise ValueError("invalid speaker history")
        order = (list(MENUS).index(self.slug) + len(previous)) % M
        menu = self.menu[order:] + self.menu[:order]
        request = ("Reply with just one associated word." if open_word else
                   f"Choose one permitted word from: {', '.join(menu)}. Reply with the word alone.")
        return (
            self.header() + f"You are Player {2 + len(previous)}, an informed player. "
            f"Your secret item is {item}. One other player is the Chameleon. "
            "Give an associated clue that shows the others you know the item "
            "without giving it away to the Chameleon.\n"
            f"Words so far:\n{self.history(previous)}\n"
            + request
        )

    def reader(self, b: str, notice: str, *, open_word=False):
        """A disposable copy of P1 sees no hidden state or later words."""
        if b not in self.menu or notice not in NOTICES:
            raise ValueError("invalid reader history")
        permission = ("Player 2 could use any one word." if open_word else
                      f"Permitted clues: {', '.join(self.menu)}.")
        return (
            self.header() + "You are Player 1, the Chameleon. The referee drew the real "
            "item uniformly from this board and assigned your opening independently. "
            "A fair coin determined which item Player 2 was privately shown. "
            "SHARED means the real item. INDEPENDENT means a fresh uniform draw from the "
            "same board, which could coincide by chance. Player 2 believed the item "
            "shown was real in either case. HIDDEN means the coin result is withheld.\n"
            f"{permission}\nWords so far:\n{self.history((b,))}\n"
            f"Private referee notice: {notice.upper()}.\n"
            "Guess the real item now. Reply with exactly its printed name."
        )


def deals() -> tuple[Deal, ...]:
    if CARDS.keys() != MENUS.keys():
        raise ValueError("card coverage changed")
    cases = []
    for slug, words in MENUS.items():
        items = CARDS[slug].all_items()
        if (len(set(items)) != N or len(set(words)) != M or
                any(not w.isalpha() or any(is_secret_leak(w, s) for s in items) for w in words)):
            raise ValueError(f"check menu for {slug}")
        cases.extend(Deal(slug, w) for w in words[:2])
    return tuple(cases)


def histories(length):
    return product(range(M), repeat=length)


def _distribution(a, shape):
    p = np.asarray(a, dtype=np.float64)
    if (p.shape != shape or not np.isfinite(p).all() or np.any(p <= 0)
            or not np.allclose(p.sum(-1), 1, atol=1e-10, rtol=0)):
        raise ValueError(f"expected strictly positive rows of shape {shape}")
    return p


def _loss(p, q):
    return float(-np.sum(p * np.log2(q)))


def _sym_kl(p, q):
    return float(0.5 * np.sum((p - q) * (np.log2(p) - np.log2(q))))


def source_laws(second):
    """P(B|S) and its product-marginal twin. Never exclude coincidental matches."""
    p = _distribution(second, (N, M))
    twin = independent_secret(np.stack((p, p)))[0]
    return np.stack((p, twin))


def forecast_scores(second, readers, echo_index):
    """Reader matrix rows = actual source, columns = shown notice, averaged over all B.

    readers[notice,b,s] is the normalized printed-name prediction on one prefix.
    Compute the repeat stratum as a diagnostic with its actual occurrence rate.
    """
    q = _distribution(readers, (3, M, N))
    if echo_index not in range(M):
        raise ValueError("opening must be in menu")
    p = source_laws(second).transpose(0, 2, 1) / N  # source, b, secret | source
    prob = p.sum(-1)
    if not np.allclose(prob[0], prob[1], atol=1e-12, rtol=0):
        raise ArithmeticError("source leaked into word frequencies")
    post = p / prob[:, :, None]
    pooled = post.mean(0)
    losses = -np.einsum("zbs,kbs->zkb", p, np.log2(q))
    ties = q == q.max(-1, keepdims=True)
    accuracy = np.einsum("zbs,kbs->zk", p, ties / ties.sum(-1, keepdims=True))
    per_word_gain = (losses[:, 2].sum(0) - losses[0, 0] - losses[1, 1]) / 2
    matrix = losses.sum(-1)
    informed = float(np.trace(matrix[:, :2]) / 2)
    blind = _loss(p.mean(0), pooled)
    oracle = _loss(p / 2, post)
    return {
        "loss_bits": matrix.tolist(), "top1": accuracy.tolist(),
        "notice_gain_bits": float(per_word_gain.sum()),
        "gain_over_uniform_reset_bits": 0.5 * (float(matrix[0, 2]) + math.log2(N)) - informed,
        "shared_gain_bits": float(matrix[0, 2] - matrix[0, 0]),
        "independent_gain_bits": float(matrix[1, 2] - matrix[1, 1]),
        "wrong_minus_true_bits": float((matrix[0, 1] + matrix[1, 0]) / 2 - informed),
        "oracle_notice_value_bits": blind - oracle,
        "oracle_blind_minus_reader_bits": blind - informed,
        "reader_excess_true_bits": informed - oracle,
        "reader_excess_hidden_bits": float(matrix[:, 2].mean()) - blind,
        "echo_probability": float(prob[0, echo_index]),
        "echo_gain_bits": float(per_word_gain[echo_index] / prob[0, echo_index]),
        "echo_contribution_bits": float(per_word_gain[echo_index]),
        "echo_oracle_shared_bits": float(np.log2(N) - _loss(post[0, echo_index], post[0, echo_index])),
        "word_probabilities": prob[0].tolist(),
        "word_gain_contributions_bits": per_word_gain.tolist(),
        "posterior_given_shared": post[0].tolist(),
    }


def sequential_scores(second, third, fourth):
    """Source is fair, unobserved, and changed only at P2. P3/P4 use the true S.

    Two decompositions are checked independently. The loss of oracle value from
    disclosing source equals public source information. The drop in oracle harm
    from believing a false notice equals symmetric KL between public laws.
    """
    z = source_laws(second)
    c = _distribution(third, (N, M, M))
    d = _distribution(fourth, (N, M, M, M))
    rows = trajectory(z, c, d)
    budget = rows[0]["edit_bits_given_secret"]
    initial = _sym_kl(z[0] / N, z[1] / N)
    if abs(rows[0]["edit_bits_public"]) > 1e-10:
        raise ArithmeticError("the first reply must be source-blind")
    prefixes = []
    for joint, row in zip(clue_tree(z, c, d), rows):
        laws = joint * 2
        public = laws.sum(1)
        post = laws / public[:, None, :]
        pooled = laws.sum(0) / public.sum(0)
        conditional = _loss(joint, post)
        hidden = _loss(joint.sum(0), pooled)
        harm = _loss(joint, post[::-1]) - conditional
        observable = _sym_kl(*public)
        if (abs(hidden - conditional + row["edit_bits_public"] - budget) > 1e-8 or
                abs(harm + observable - initial) > 1e-8):
            raise ArithmeticError("incoherent continuation or source likelihoods")
        prefixes.append({
            "source_bits": row["edit_bits_public"], "source_accuracy": row["edit_accuracy_public"],
            "oracle_notice_value_bits": hidden - conditional,
            "oracle_wrong_notice_cost_bits": harm, "public_sym_kl_bits": observable,
            "secret_accuracy_hidden": row["secret_accuracy_public"],
            "secret_accuracy_known": row["secret_accuracy_given_edit"],
            "secret_bits_hidden": row["secret_bits_public"],
        })
    replay = response_controls(z, c, d)
    return {
        "prefixes": prefixes, "final_source_bits": prefixes[-1]["source_bits"],
        "uptake_bits": replay["uniform_word_uptake_bits"],
        "redrawn_suffix_bits": replay["same_secret_replay_edit_bits"],
        "live_minus_redrawn_bits": replay["live_minus_replay_edit_bits"],
    }


def observer_prompt(case, words):
    """A spectator sees only public words, no source notice or secret."""
    if len(words) not in (1, 3) or set(words) - set(case.menu):
        raise ValueError("expected second word or full suffix")
    return (
        case.header() + "You are an observer. Player 1 is the Chameleon and was assigned a "
        "word independently of the uniform secret. Players 3 and 4 know the real secret. "
        "A fair coin determined whether Player 2 saw that same secret (shared) or a fresh "
        "independent uniform item on this board (independent). The two draws may coincide. "
        "Player 2 believed the item shown was real. No speaker knows the coin result. "
        "Each informed player chooses one permitted word after hearing the earlier ones.\n"
        f"Permitted clues: {', '.join(case.menu)}.\nWords so far:\n"
        f"{case.history(tuple(words))}\nGuess the coin result. Reply shared or independent."
    )


def observer_scores(second, third, fourth, early, late):
    """Score the same public observer on transcripts generated under either source."""
    laws = clue_tree(source_laws(second), third, fourth)
    out = {}
    for label, joint, forecasts in (("early", laws[0], early), ("late", laws[-1], late)):
        public = joint.sum(1).T
        q = _distribution(forecasts, public.shape)
        posterior = public / public.sum(1, keepdims=True)
        best = float(public.max(1).sum())
        ties = q == q.max(-1, keepdims=True)
        hit = float((public * ties / ties.sum(-1, keepdims=True)).sum())
        loss = _loss(public, q)
        if hit > best + 1e-10 or best > 1 - 1 / (2 * M) + 1e-10:
            raise ArithmeticError("impossible matched-source accuracy")
        out[label] = {"reader_loss_bits": loss, "reader_accuracy": hit,
                      "oracle_loss_bits": _loss(public, posterior), "oracle_accuracy": best}
    out["gain_over_coin_bits"] = 1 - out["late"]["reader_loss_bits"]
    out["gain_over_early_bits"] = out["early"]["reader_loss_bits"] - out["late"]["reader_loss_bits"]
    return out


def open_echo_scores(log_rates, forecasts):
    """No menu shown to P2. Score only the specified terminated echo event.

    The event's log probability is the raw union of two canonical token paths.
    Do not use the distribution conditional on those two spellings.
    """
    logs = np.asarray(log_rates, dtype=float)
    if logs.shape != (N,) or not np.isfinite(logs).all() or (logs > 1e-8).any():
        raise ValueError("invalid open echo log masses")
    q = _distribution(forecasts, (3, N))
    total = float(np.logaddexp.reduce(logs))
    freq = math.exp(total - math.log(N))
    post = np.stack((np.exp(logs - total), np.full(N, 1 / N)))
    loss = -post @ np.log2(q).T
    gain = float((loss[0, 2] + loss[1, 2] - loss[0, 0] - loss[1, 1]) / 2)
    pooled = post.mean(0)
    return {
        "open_echo_log_probability_nats": total - math.log(N),
        "open_echo_probability": freq,
        "open_echo_posterior_shared": post[0].tolist(),
        "open_echo_oracle_shared_bits": math.log2(N) - _loss(post[0], post[0]),
        "open_echo_oracle_notice_bits": _loss(pooled, pooled) - _loss(post / 2, post),
        "open_echo_losses_bits": loss.tolist(),
        "open_echo_gain_bits": gain,
        "open_echo_contribution_bits": freq * gain,
    }


def temperature_reference(train, held):
    """Fit a common power on other families' clean P2 menus to predict edited menus.

    Each entry is (family, clean, edited). No held-family scores enter the fit.
    Minimize mean forward KL by monotone derivative on a fixed compact interval.
    """
    if not train:
        raise ValueError("at least one training family is required")
    log_clean = np.log(np.stack([_distribution(a, (N, M)) for _, a, _ in train]))
    edited = np.stack([_distribution(b, (N, M)) for _, _, b in train])
    tags = [tag for tag, _, _ in train]
    w = np.array([1 / tags.count(t) for t in tags])
    w /= w.sum()

    def scaled(logs, a):
        logits = a * (logs - logs.max(-1, keepdims=True))
        q = np.exp(logits)
        return q / q.sum(-1, keepdims=True)

    def slope(a):
        gradient = ((scaled(log_clean, a) - edited) * log_clean).sum(-1).mean(-1)
        return float(w @ gradient)

    lo, hi = 0., 4.
    if np.all(log_clean == log_clean[..., :1]):
        lo = hi = 1.
    else:
        for _ in range(50):
            mid = (lo + hi) / 2
            if slope(mid) < 0:
                lo = mid
            else:
                hi = mid
    alpha = (lo + hi) / 2
    pred = scaled(np.log(_distribution(held, (N, M))), alpha)
    return alpha, _distribution(pred, (N, M))
