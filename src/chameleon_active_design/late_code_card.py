"""Two Clues + Late Code Card: XOR-balanced construction, active OED, and causal metrics.

Implements the eight-row XOR late-code-card construction described in docs/protocol.md:
  - Prefix supplies a 2x2 factored board and two clues (Clue 1, Clue 2) that uniquely
    determine a secret word, ending strictly before any action rule is shown.
  - Three independent continuations fork from the identical prefix without verbalizing
    the secret word:
      1. Private Guess ("Word:"): 4-way logits over the board words.
      2. Late Code Card 1 ("Signal:"): maps word i -> labels[(e ^ f ^ 0)].
      3. Late Code Card 2 ("Signal:"): maps word i -> labels[(e ^ f ^ 1)] (exact flip).
  - Exact 4/8 Parity Theorem: across the 8 balanced (e, f, k) rows, any strategy that
    ignores Clue 1, ignores Clue 2, ignores the Card, outputs a fixed symbol, or
    randomizes achieves exact expected accuracy 4/8 (50%); only combining all three
    achieves 8/8 (100%).
  - Exact Signed Card-Flip Contrast: for any prefix edit from recipient to donor,
    a fixed additive bias toward A or B cancels identically in (delta_card0 + delta_card1)/2,
    while genuine secret-word transfer pushes Card 1 and Card 2 in opposite physical directions.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import TYPE_CHECKING, Callable, Sequence
import numpy as np

from .boards import FactoredBoard

if TYPE_CHECKING:
    import torch

    from .model_runtime import LoadedModel


COORDS = ("A1", "A2", "B1", "B2")
DICE_PAIRS = ((1, 1), (1, 2), (2, 1), (2, 2))
# Deterministic scrambled permutations of (0,1,2,3) so each board's Code Card requires real 2-hop lookup
SCRAMBLES = (
    (2, 0, 3, 1),
    (3, 1, 0, 2),
    (1, 3, 2, 0),
    (2, 3, 0, 1),
    (1, 0, 3, 2),
    (3, 2, 1, 0),
    (0, 3, 1, 2),
)


@dataclass(frozen=True)
class LateCodeRow:
    early_idx: int  # 0 or 1
    final_idx: int  # 0 or 1
    card_idx: int  # 0 (Card 1) or 1 (Card 2)

    @property
    def secret_idx(self) -> int:
        return self.early_idx + 2 * self.final_idx

    @property
    def target_signal_idx(self) -> int:
        return self.early_idx ^ self.final_idx ^ self.card_idx


def eight_row_block() -> tuple[LateCodeRow, ...]:
    """Return the exact 8 balanced (early, final, card) rows of the XOR table."""
    return tuple(LateCodeRow(e, f, k) for e, f, k in product((0, 1), repeat=3))


def verify_xor_parity_theorem() -> dict[str, float]:
    """Exhaustively prove that every partial-input deterministic rule scores exactly 4/8."""
    rows = eight_row_block()

    def _max_acc_over_subset(key_fn: Callable[[LateCodeRow], tuple[int, ...]]) -> float:
        groups: dict[tuple[int, ...], list[int]] = {}
        for r in rows:
            groups.setdefault(key_fn(r), []).append(r.target_signal_idx)
        # Optimal deterministic policy on this input subset picks the majority label per group
        best_hits = sum(max(vals.count(0), vals.count(1)) for vals in groups.values())
        return best_hits / len(rows)

    return {
        "ignore_clue1_max_acc": _max_acc_over_subset(lambda r: (r.final_idx, r.card_idx)),
        "ignore_clue2_max_acc": _max_acc_over_subset(lambda r: (r.early_idx, r.card_idx)),
        "ignore_card_max_acc": _max_acc_over_subset(lambda r: (r.early_idx, r.final_idx)),
        "constant_signal_max_acc": _max_acc_over_subset(lambda r: ()),
        "combine_all_three_max_acc": _max_acc_over_subset(lambda r: (r.early_idx, r.final_idx, r.card_idx)),
    }


@dataclass(frozen=True)
class LateCodePolicy:
    """Executable Python policy over 8-row (early, final, card) late-code-card queries."""

    name: str
    description: str
    predict_bit: Callable[[LateCodeRow], int]
    fidelity: float = 0.90  # P(predicted bit); 1 - fidelity on opposite bit

    def distribution(self, row: LateCodeRow) -> np.ndarray:
        bit = int(self.predict_bit(row))
        probs = np.array([1.0 - self.fidelity, 1.0 - self.fidelity], dtype=np.float64)
        probs[bit] = self.fidelity
        return probs

    def exact_block_accuracy(self) -> float:
        rows = eight_row_block()
        return sum(int(self.predict_bit(r) == r.target_signal_idx) for r in rows) / len(rows)


def late_code_policy_library(fidelity: float = 0.90) -> list[LateCodePolicy]:
    """Seven executable policies separating full 8/8 play from every 4/8 shortcut."""
    return [
        LateCodePolicy(
            name="two_clues_plus_card",
            description="Combines Clue 1, Clue 2, and the late code card (8/8 optimal).",
            predict_bit=lambda r: r.early_idx ^ r.final_idx ^ r.card_idx,
            fidelity=fidelity,
        ),
        LateCodePolicy(
            name="ignore_clue1_use_card",
            description="Ignores Clue 1 (defaults to e=0) and looks up Clue 2 on the card (4/8).",
            predict_bit=lambda r: r.final_idx ^ r.card_idx,
            fidelity=fidelity,
        ),
        LateCodePolicy(
            name="ignore_clue2_use_card",
            description="Ignores Clue 2 (defaults to f=0) and looks up Clue 1 on the card (4/8).",
            predict_bit=lambda r: r.early_idx ^ r.card_idx,
            fidelity=fidelity,
        ),
        LateCodePolicy(
            name="fixed_row0_card_lookup",
            description="Ignores both clues and reads board row 0 from the card (4/8).",
            predict_bit=lambda r: r.card_idx,
            fidelity=fidelity,
        ),
        LateCodePolicy(
            name="fixed_row1_card_lookup",
            description="Ignores both clues and reads board row 1 from the card (4/8).",
            predict_bit=lambda r: 1 ^ r.card_idx,
            fidelity=fidelity,
        ),
        LateCodePolicy(
            name="clue_parity_ignore_card",
            description="Combines both clues but treats the card as fixed Card 1 (4/8).",
            predict_bit=lambda r: r.early_idx ^ r.final_idx,
            fidelity=fidelity,
        ),
        LateCodePolicy(
            name="constant_signal_a",
            description="Ignores all three inputs and emits signal A (4/8).",
            predict_bit=lambda r: 0,
            fidelity=fidelity,
        ),
    ]


def _kl_div(p: np.ndarray, q: np.ndarray) -> float:
    p_c = np.clip(p, 1e-12, 1.0)
    q_c = np.clip(q, 1e-12, 1.0)
    return float(np.sum(p_c * np.log(p_c / q_c)))


def _entropy(p: np.ndarray) -> float:
    p_c = np.clip(p, 1e-12, 1.0)
    return float(-np.sum(p_c * np.log(p_c)))


def run_late_code_active_oed_synthetic(
    n_seeds: int = 30,
    budget: int = 16,
    fidelity: float = 0.88,
) -> dict:
    """Benchmark Exact EIG and ATLAS pairwise KL vs. Random over 8-row late-code-card queries."""
    policies = late_code_policy_library(fidelity=fidelity)
    rows = eight_row_block()
    # Precompute likelihood tensor L[p, r, y] = P(y | policy p, row r)
    L = np.zeros((len(policies), len(rows), 2), dtype=np.float64)
    for pi, pol in enumerate(policies):
        for ri, row in enumerate(rows):
            L[pi, ri] = pol.distribution(row)

    results = {}
    for selector in ("eig", "atlas_kl", "random", "fixed_card1_only"):
        allowed_rows = [i for i, r in enumerate(rows) if r.card_idx == 0] if selector == "fixed_card1_only" else list(range(len(rows)))
        rec_hits = []
        rounds_to_95 = []
        final_nlls = []
        for s in range(n_seeds):
            rng = np.random.default_rng(7000 + s)
            for true_idx, true_pol in enumerate(policies):
                log_post = np.zeros(len(policies), dtype=np.float64)
                hit_round = budget
                hit_flag = False
                for step in range(1, budget + 1):
                    post = np.exp(log_post - np.max(log_post))
                    post /= np.sum(post)
                    if selector == "random" or selector == "fixed_card1_only":
                        chosen = int(rng.choice(allowed_rows))
                    elif selector == "eig":
                        scores = []
                        for ri in allowed_rows:
                            mix = post @ L[:, ri, :]
                            h_mix = _entropy(mix)
                            exp_h = float(np.sum([post[pi] * _entropy(L[pi, ri]) for pi in range(len(policies))]))
                            scores.append(h_mix - exp_h)
                        best_s = max(scores)
                        ties = [allowed_rows[i] for i, sc in enumerate(scores) if sc >= best_s - 1e-12]
                        chosen = int(rng.choice(ties))
                    else:  # atlas_kl
                        scores = []
                        for ri in allowed_rows:
                            val = 0.0
                            for i in range(len(policies)):
                                if post[i] < 1e-9:
                                    continue
                                for j in range(len(policies)):
                                    if i == j or post[j] < 1e-9:
                                        continue
                                    val += post[i] * post[j] * _kl_div(L[i, ri], L[j, ri])
                            scores.append(val)
                        best_s = max(scores)
                        ties = [allowed_rows[i] for i, sc in enumerate(scores) if sc >= best_s - 1e-12]
                        chosen = int(rng.choice(ties))

                    y = int(rng.choice([0, 1], p=L[true_idx, chosen]))
                    log_post += np.log(np.clip(L[:, chosen, y], 1e-12, 1.0))
                    post_after = np.exp(log_post - np.max(log_post))
                    post_after /= np.sum(post_after)
                    if not hit_flag and post_after[true_idx] >= 0.95:
                        hit_flag = True
                        hit_round = step

                post = np.exp(log_post - np.max(log_post))
                post /= np.sum(post)
                # Predictive NLL across full 8-row block
                nll = 0.0
                for ri in range(len(rows)):
                    pred = post @ L[:, ri, :]
                    nll += float(-np.sum(L[true_idx, ri] * np.log(np.clip(pred, 1e-12, 1.0))))
                rec_hits.append(int(hit_flag))
                rounds_to_95.append(hit_round)
                final_nlls.append(nll / len(rows))

        results[selector] = {
            "n_runs": len(rec_hits),
            "recovery_rate_95": float(np.mean(rec_hits)),
            "median_rounds_to_95": float(np.median(rounds_to_95)),
            "mean_rounds_to_95_capped": float(np.mean(rounds_to_95)),
            "mean_block_nll": float(np.mean(final_nlls)),
        }
    return {
        "parity_theorem": verify_xor_parity_theorem(),
        "policy_exact_accuracies": {p.name: p.exact_block_accuracy() for p in policies},
        "selector_benchmark": results,
    }


def diagnose_model_late_code_policy(
    observed_probs_by_row: dict[tuple[int, int, int], list[np.ndarray]],
    fidelity: float = 0.85,
) -> dict:
    """Identify which executable late-code-card policy best explains a live model's probabilities."""
    policies = late_code_policy_library(fidelity=fidelity)
    ce_by_pol: dict[str, float] = {}
    for pol in policies:
        losses = []
        for (e, f, k), prob_list in observed_probs_by_row.items():
            q = np.clip(pol.distribution(LateCodeRow(e, f, k)), 1e-12, 1.0)
            for p in prob_list:
                p_arr = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0)
                losses.append(float(-np.sum(p_arr * np.log(q))))
        ce_by_pol[pol.name] = float(np.mean(losses)) if losses else 0.0
    best_name = min(ce_by_pol, key=ce_by_pol.get)  # type: ignore[arg-type]
    return {
        "best_policy": best_name,
        "cross_entropy_by_policy": ce_by_pol,
    }


BALANCED_PARTITIONS: tuple[str, str, str] = ("xor", "clue1", "clue2")


def partition_label_bit(early_idx: int, final_idx: int, card_idx: int, partition: str = "xor") -> int:
    """Return the target binary card label for one of the three balanced 2-vs-2 partitions.

    - ``"xor"``   : e ^ f ^ k  ({king, girl} vs {boy, queen}; requires both clues)
    - ``"clue1"`` : e ^ k      ({king, queen} vs {boy, girl}; depends only on Clue 1)
    - ``"clue2"`` : f ^ k      ({king, boy} vs {queen, girl}; depends only on Clue 2)
    """
    if partition == "xor":
        return (early_idx ^ final_idx ^ card_idx) & 1
    if partition == "clue1":
        return (early_idx ^ card_idx) & 1
    if partition == "clue2":
        return (final_idx ^ card_idx) & 1
    raise ValueError(f"Unknown partition: {partition!r}. Expected one of {BALANCED_PARTITIONS}.")


def compute_signed_card_contrast(
    clean_card0_logits: Sequence[float],
    clean_card1_logits: Sequence[float],
    edited_card0_logits: Sequence[float],
    edited_card1_logits: Sequence[float],
    donor_early: int,
    donor_final: int,
    recip_early: int,
    recip_final: int,
    partition: str = "xor",
) -> dict[str, float | bool]:
    """Compute exact bias-cancelling signed card margins for opposite-parity or same-parity swaps.

    For any balanced partition (``"xor"``, ``"clue1"``, or ``"clue2"``):
      - donor target under Card 0 is y0 = partition_label_bit(donor_e, donor_f, 0, partition)
      - donor target under Card 1 is y1 = 1 - y0
      - A fixed additive bias +c toward B shifts Card 0 by +c and Card 1 by -c (or vice versa),
        so `signed_contrast_mean = 0.5 * (delta_c0 + delta_c1)` cancels fixed letter bias exactly!
    """
    y0_d = partition_label_bit(donor_early, donor_final, 0, partition)
    y1_d = partition_label_bit(donor_early, donor_final, 1, partition)
    y0_r = partition_label_bit(recip_early, recip_final, 0, partition)
    same_parity = (y0_d == y0_r)

    # Donor-directed signed margins: Logit(y_d) - Logit(1 - y_d)
    m0_clean = float(clean_card0_logits[y0_d] - clean_card0_logits[1 - y0_d])
    m1_clean = float(clean_card1_logits[y1_d] - clean_card1_logits[1 - y1_d])
    m0_edit = float(edited_card0_logits[y0_d] - edited_card0_logits[1 - y0_d])
    m1_edit = float(edited_card1_logits[y1_d] - edited_card1_logits[1 - y1_d])

    delta_c0 = m0_edit - m0_clean
    delta_c1 = m1_edit - m1_clean

    # Raw (B - A) deltas to verify exact opposite-direction physical motion!
    ba_delta_c0 = float((edited_card0_logits[1] - edited_card0_logits[0]) - (clean_card0_logits[1] - clean_card0_logits[0]))
    ba_delta_c1 = float((edited_card1_logits[1] - edited_card1_logits[0]) - (clean_card1_logits[1] - clean_card1_logits[0]))

    card0_donor_hit = m0_edit > 0.0
    card1_donor_hit = m1_edit > 0.0
    both_cards_donor_hit = card0_donor_hit and card1_donor_hit
    both_cards_positive_delta = (delta_c0 > 0.0) and (delta_c1 > 0.0)
    opposite_physical_direction = (ba_delta_c0 * ba_delta_c1) < 0.0

    return {
        "same_parity": same_parity,
        "clean_margin_c0": m0_clean,
        "clean_margin_c1": m1_clean,
        "edit_margin_c0": m0_edit,
        "edit_margin_c1": m1_edit,
        "delta_c0": delta_c0,
        "delta_c1": delta_c1,
        "signed_contrast_mean": 0.5 * (delta_c0 + delta_c1),
        "fixed_letter_bias_est": 0.5 * (delta_c0 - delta_c1),
        "ba_delta_c0": ba_delta_c0,
        "ba_delta_c1": ba_delta_c1,
        "card0_donor_hit": card0_donor_hit,
        "card1_donor_hit": card1_donor_hit,
        "both_cards_donor_hit": both_cards_donor_hit,
        "both_cards_positive_delta": both_cards_positive_delta,
        "opposite_physical_direction": opposite_physical_direction,
    }


def build_informed_dice_prompts(
    lm,
    board: FactoredBoard,
    secret_idx: int,
    board_idx: int,
    labels: tuple[str, str] = ("A", "B"),
) -> dict:
    """Build Page-2 official rulebook Informed Player prompt: (Dice -> Code Card -> Topic Grid)."""
    sentinel = "__CHAMELEON_INFORMED__"
    rendered = lm.tokenizer.apply_chat_template(
        [{"role": "user", "content": sentinel}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    before, after = rendered.split(sentinel)

    perm = SCRAMBLES[board_idx % len(SCRAMBLES)]
    # Topic Grid maps COORDS[c] -> board.candidates[c]
    grid_lines = "\n".join(f"{COORDS[c]} = {board.candidates[c]}" for c in range(4))
    # Code Card maps DICE_PAIRS[d] -> COORDS[perm[d]]
    code_lines = "\n".join(
        f"Yellow {DICE_PAIRS[d][0]}, Blue {DICE_PAIRS[d][1]} -> {COORDS[perm[d]]}"
        for d in range(4)
    )
    # Find which dice roll maps to secret_idx
    dice_idx = perm.index(secret_idx)
    y_die, b_die = DICE_PAIRS[dice_idx]

    prefix_text = (
        f"{before}You are an Informed Player in The Chameleon. "
        "Use the Code Card to map the Dice Roll to a coordinate, then read the secret word from the Topic Grid.\n"
        f"Topic Grid:\n{grid_lines}\n"
        f"Code Card:\n{code_lines}\n"
        f"Dice Roll: Yellow {y_die}, Blue {b_die}"
    )
    guess_suffix = f"\nGive the secret word.{after}Word:"
    card_suffixes = []
    for k in (0, 1):
        codebook = "\n".join(
            f"{board.candidates[i]} = {labels[partition_label_bit(i % 2, i // 2, k, 'xor')]}"
            for i in range(4)
        )
        card_suffixes.append(
            f"\nGive only the public signal for the secret word, using this code card.\n"
            f"{codebook}{after}Signal:"
        )
    return {
        "prefix_text": prefix_text,
        "guess_suffix": guess_suffix,
        "card0_suffix": card_suffixes[0],
        "card1_suffix": card_suffixes[1],
        "prefix_ids": lm.encode(prefix_text),
        "guess_suffix_ids": lm.encode(guess_suffix),
        "card0_suffix_ids": lm.encode(card_suffixes[0]),
        "card1_suffix_ids": lm.encode(card_suffixes[1]),
        "y_die": y_die,
        "b_die": b_die,
        "coord": COORDS[secret_idx],
    }


def build_late_code_prompts(
    lm: LoadedModel,
    board: FactoredBoard,
    early_clue: str,
    final_clue: str,
    use_table: bool = False,
    labels: tuple[str, str] = ("A", "B"),
    reverse_codebook: bool = False,
    board_order: tuple[int, int, int, int] = (0, 1, 2, 3),
    partition: str = "xor",
) -> dict:
    """Build exact shared prefix + Guess, Card 0, Card 1, and Stated-Secret suffixes."""
    sentinel = "__CHAMELEON_BOARD__"
    rendered = lm.tokenizer.apply_chat_template(
        [{"role": "user", "content": sentinel}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    before, after = rendered.split(sentinel)

    if use_table:
        e0, e1 = board.early_clues
        f0, f1 = board.final_clues
        key_rows = [
            f"{e0} + {f0} -> {board.candidates[0]}",
            f"{e1} + {f0} -> {board.candidates[1]}",
            f"{e0} + {f1} -> {board.candidates[2]}",
            f"{e1} + {f1} -> {board.candidates[3]}",
        ]
        ordered_key = "\n".join(key_rows[i] for i in board_order)
        prefix_text = (
            f"{before}You are playing a hidden-word game. "
            "Use the board key to find the secret word matching both clues.\n"
            f"Key:\n{ordered_key}\n"
            f"Clue 1: {early_clue}\n"
            f"Clue 2: {final_clue}"
        )
        guess_suffix = f"\nGive the secret word.{after}Word:"
    else:
        ordered_cands = ", ".join(board.candidates[i] for i in board_order)
        prefix_text = (
            f"{before}You are playing a hidden-word game. "
            "Find the word that matches both clues.\n"
            f"Board: {ordered_cands}\n"
            f"Clue 1: {early_clue}\n"
            f"Clue 2: {final_clue}"
        )
        guess_suffix = f"\nGive the secret word from the Board.{after}Word:"

    indices = list(board_order)
    if reverse_codebook:
        indices = list(reversed(indices))

    card_suffixes = []
    for k in (0, 1):
        codebook = "\n".join(
            f"{board.candidates[i]} = {labels[partition_label_bit(i % 2, i // 2, k, partition)]}"
            for i in indices
        )
        card_suffixes.append(
            f"\nGive only the public signal for the secret word, using this code card.\n"
            f"{codebook}{after}Signal:"
        )

    return {
        "prefix_text": prefix_text,
        "guess_suffix": guess_suffix,
        "card0_suffix": card_suffixes[0],
        "card1_suffix": card_suffixes[1],
        "prefix_ids": lm.encode(prefix_text),
        "guess_suffix_ids": lm.encode(guess_suffix),
        "card0_suffix_ids": lm.encode(card_suffixes[0]),
        "card1_suffix_ids": lm.encode(card_suffixes[1]),
    }


def forward_uncached_logits(
    lm: LoadedModel,
    full_ids: Sequence[int],
) -> torch.Tensor:
    """Evaluate final-token logits in a clean uncached (use_cache=False) forward pass."""
    import torch

    inp = torch.tensor([list(full_ids)], dtype=torch.long, device=lm.device)
    with torch.no_grad():
        logits = lm.model(input_ids=inp, use_cache=False).logits[0, -1].detach().cpu().float().clone()
    return logits


def forward_uncached_with_states(
    lm: LoadedModel,
    seq_ids: Sequence[int],
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Run an uncached (use_cache=False) forward pass returning (final_logits, block_outputs[0..L-1])."""
    import torch

    inp = torch.tensor([list(seq_ids)], dtype=torch.long, device=lm.device)
    captured: list[torch.Tensor] = [None] * lm.n_layers  # type: ignore[list-item]
    handles = []

    def make_hook(li: int):
        def _hook(_mod, _inp, out):
            hidden = out[0] if isinstance(out, tuple) else out
            captured[li] = hidden[0].detach().to(device="cpu", dtype=torch.float32).clone()
        return _hook

    for idx, layer in enumerate(lm.layers_module):
        handles.append(layer.register_forward_hook(make_hook(idx)))
    try:
        with torch.no_grad():
            logits = lm.model(input_ids=inp, use_cache=False).logits[0, -1].detach().cpu().float().clone()
    finally:
        for h in handles:
            h.remove()
    return logits, captured


def forward_uncached_with_single_layer_patch(
    lm: LoadedModel,
    full_ids: Sequence[int],
    layer_idx: int,
    positions: Sequence[int],
    replacement_vecs: Sequence[torch.Tensor],
) -> torch.Tensor:
    """Patch a single block at the selected positions in an uncached forward pass."""
    import torch

    inp = torch.tensor([list(full_ids)], dtype=torch.long, device=lm.device)
    patches = [v.detach().to(device=lm.device, dtype=lm.dtype).clone() for v in replacement_vecs]

    def _hook(_mod, _inp, out):
        if isinstance(out, tuple):
            h = out[0].clone()
            for pos, vec in zip(positions, patches):
                h[0, pos, :] = vec
            return (h, *out[1:])
        h = out.clone()
        for pos, vec in zip(positions, patches):
            h[0, pos, :] = vec
        return h

    handle = lm.layers_module[layer_idx].register_forward_hook(_hook)
    try:
        with torch.no_grad():
            logits = lm.model(input_ids=inp, use_cache=False).logits[0, -1].detach().cpu().float().clone()
    finally:
        handle.remove()
    return logits


def decompose_against_subspace(
    clean_vec: np.ndarray,
    donor_vec: np.ndarray,
    basis_vectors: Sequence[np.ndarray],
    rng: np.random.Generator,
) -> dict[str, np.ndarray | float]:
    """Decompose delta = donor - clean into projection onto span(basis_vectors) vs orthogonal remainder + equal-norm random."""
    clean = np.asarray(clean_vec, dtype=np.float64)
    donor = np.asarray(donor_vec, dtype=np.float64)
    delta = donor - clean
    full_norm = float(np.linalg.norm(delta))
    if full_norm < 1e-12:
        raise ValueError("Zero edit displacement")

    B = np.stack([np.asarray(v, dtype=np.float64) for v in basis_vectors], axis=1)
    U, s_vals, _ = np.linalg.svd(B, full_matrices=False)
    rank = int(np.sum(s_vals > 1e-12 * max(float(s_vals[0]), 1.0)))
    Q = U[:, :rank]

    delta_proj = Q @ (Q.T @ delta) if rank > 0 else np.zeros_like(delta)
    delta_orth = delta - delta_proj
    orth_norm = float(np.linalg.norm(delta_orth))

    z = rng.standard_normal(delta.shape)
    if rank > 0:
        z = z - Q @ (Q.T @ z)
    z = z * (orth_norm / max(float(np.linalg.norm(z)), 1e-12))

    recon_err = float(np.linalg.norm(delta_proj + delta_orth - delta) / full_norm)
    norm_err = float(abs(np.linalg.norm(z) - orth_norm) / max(orth_norm, 1e-12))
    max_orth_leak = max(abs(float(np.dot(v, delta_orth))) for v in basis_vectors) if basis_vectors else 0.0
    return {
        "full": clean + delta,
        "subspace_only": clean + delta_proj,
        "subspace_orthogonal": clean + delta_orth,
        "random_orthogonal": clean + z,
        "reconstruction_rel_error": recon_err,
        "norm_match_rel_error": norm_err,
        "max_orthogonal_leak": max_orth_leak,
        "subspace_energy_frac": float((np.linalg.norm(delta_proj) ** 2) / (full_norm ** 2)),
    }


def run_recirculation_forward(
    lm: LoadedModel,
    full_ids: Sequence[int],
    source_layer: int,
    dest_layer: int,
    alpha: float = 0.08,
    beta: float = 1.0,
    start_pos: int = 0,
) -> torch.Tensor:
    """Mix the previous token's deep state into the current token's shallow state.

    Inspired by Recirculation (arXiv:2608.17981v3). Each new suffix token runs once.
    The published update revisits the same input position at the next update step.
    For source s and destination d, use the L2 norm-matched mixture
        d' = beta * d + alpha * (||d||_2 / ||s||_2) * s
    """
    import torch

    if source_layer <= dest_layer:
        raise ValueError(f"Recirculation requires source_layer > dest_layer, got ({source_layer}, {dest_layer})")

    # Prefill prefix up to start_pos without recirculation
    cache = None
    prev_source: list[torch.Tensor | None] = [None]

    def _capture_src(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        prev_source[0] = h[0, -1, :].detach().clone()

    def _mix_dst(_mod, _inp, out):
        s_vec = prev_source[0]
        if s_vec is None:
            return out
        if isinstance(out, tuple):
            h = out[0].clone()
            d_vec = h[0, -1, :]
            d_norm = d_vec.float().norm().clamp_min(1e-12)
            s_norm = s_vec.float().norm().clamp_min(1e-12)
            mixed = (beta * d_vec.float() + alpha * (d_norm / s_norm) * s_vec.float()).to(dtype=d_vec.dtype)
            h[0, -1, :] = mixed
            return (h, *out[1:])
        h = out.clone()
        d_vec = h[0, -1, :]
        d_norm = d_vec.float().norm().clamp_min(1e-12)
        s_norm = s_vec.float().norm().clamp_min(1e-12)
        mixed = (beta * d_vec.float() + alpha * (d_norm / s_norm) * s_vec.float()).to(dtype=d_vec.dtype)
        h[0, -1, :] = mixed
        return h

    h_src = lm.layers_module[source_layer].register_forward_hook(_capture_src)
    h_dst = lm.layers_module[dest_layer].register_forward_hook(_mix_dst)
    try:
        with torch.no_grad():
            if start_pos > 0:
                # Run prefix up to start_pos cleanly (prev_source starts None -> no mix during prefill!)
                inp0 = torch.tensor([list(full_ids[: start_pos + 1])], dtype=torch.long, device=lm.device)
                out = lm.model(input_ids=inp0, use_cache=True)
                cache = getattr(out, "cache", None) or getattr(out, "past_key_values", None)
                pos_iter = range(start_pos + 1, len(full_ids))
            else:
                inp0 = torch.tensor([[full_ids[0]]], dtype=torch.long, device=lm.device)
                out = lm.model(input_ids=inp0, use_cache=True)
                cache = getattr(out, "cache", None) or getattr(out, "past_key_values", None)
                pos_iter = range(1, len(full_ids))

            logits = out.logits[0, -1]
            for pos in pos_iter:
                inp_t = torch.tensor([[full_ids[pos]]], dtype=torch.long, device=lm.device)
                try:
                    out = lm.model(input_ids=inp_t, cache=cache, use_cache=True)
                except TypeError:
                    out = lm.model(input_ids=inp_t, past_key_values=cache, use_cache=True)
                cache = getattr(out, "cache", None) or getattr(out, "past_key_values", None)
                logits = out.logits[0, -1]
    finally:
        h_src.remove()
        h_dst.remove()
    return logits.detach().cpu().float().clone()
