"""Local Qwen3-4B inference for the Last Word relay.

Importing this module needs only the CPU dependencies. Constructing a backend
loads the supplied on-disk snapshot with the repository's model runtime.
Each score uses a non-thinking user turn and a caller-supplied reply prefix.
The candidate event is exactly one space, the natural option string, and the
native assistant turn end. Results preserve the order of the supplied choices.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
import math
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING, NotRequired, TypedDict

import numpy as np

if TYPE_CHECKING:
    from torch import Tensor

# The experiment scripts support both module imports and direct script execution.
if __package__:
    from .v3_common import SENTINEL_TOL, render_user_turn
else:
    from v3_common import SENTINEL_TOL, render_user_turn


_TURN_END = "<|im_end|>"
_MASS_TOL = 1e-8
_SENTINEL_USER = "Read the three names: apple, pear, and plum. Reply with one name."
_SENTINEL_PREFIX = "Answer:"


class RelayScore(TypedDict):
    probabilities: list[float]
    log_mass: float
    token_ids: list[list[int]]
    log_weights: list[float]


class RestorationReceipt(TypedDict):
    verified: bool
    bitwise_columns: NotRequired[bool]
    sentinel_max_abs: NotRequired[float]
    sentinel_tolerance: NotRequired[float]


@dataclass
class _Node:
    children: dict[int, _Node] = field(default_factory=dict)
    choice_index: int | None = None


def _finite_logits(values: np.ndarray) -> np.ndarray:
    logits = np.asarray(values, dtype=np.float64)
    if logits.ndim != 1 or logits.size == 0 or not np.isfinite(logits).all():
        raise ValueError("Expected a nonempty vector of finite next-token logits")
    return logits


def _score_paths(
    context: tuple[int, ...],
    paths: list[tuple[int, ...]],
    next_logits: Callable[[tuple[int, ...]], np.ndarray],
) -> RelayScore:
    root = _Node()
    for index, path in enumerate(paths):
        node = root
        for token in path:
            node = node.children.setdefault(token, _Node())
        if node.choice_index is not None:
            raise ValueError("Candidate strings have identical terminated token IDs")
        node.choice_index = index

    log_weights = [math.nan] * len(paths)
    pending = [(root, context, 0.0)]
    while pending:
        node, ids, accumulated = pending.pop()
        if node.choice_index is not None:
            if node.children:
                raise ValueError("Terminated candidate paths must be prefix-free")
            log_weights[node.choice_index] = accumulated
            continue

        logits = _finite_logits(next_logits(ids))
        # Shift before subtracting the normalizer to retain precision even for
        # large shared logit offsets. Only the outgoing edges need values.
        with np.errstate(over="ignore", under="ignore"):
            shifted = logits - logits.max()
            normalizer = math.log(float(np.exp(shifted).sum()))
        for token, child in node.children.items():
            if not 0 <= token < logits.size:
                raise ValueError(f"Candidate token {token} lies outside the model vocabulary")
            log_weight = accumulated + float(shifted[token]) - normalizer
            if not math.isfinite(log_weight) or log_weight > _MASS_TOL:
                raise ValueError("Candidate token path produced an invalid log probability")
            pending.append((child, ids + (token,), log_weight))

    weights = np.asarray(log_weights, dtype=np.float64)
    maximum = float(weights.max())
    with np.errstate(over="ignore", under="ignore"):
        relative = np.exp(weights - maximum)
    relative_mass = float(relative.sum())
    log_mass = maximum + math.log(relative_mass)
    probabilities = relative / relative_mass
    if not math.isfinite(log_mass) or log_mass > _MASS_TOL:
        raise ValueError(f"Invalid total candidate log mass: {log_mass}")
    if (not np.isfinite(probabilities).all()
            or np.any(probabilities <= 0.0)
            or np.any(probabilities > 1.0)
            or not math.isclose(math.fsum(probabilities), 1.0, rel_tol=0.0, abs_tol=_MASS_TOL)):
        raise ValueError("Normalized candidate probabilities must be positive and sum to one")
    return {
        "probabilities": probabilities.tolist(),
        "log_mass": log_mass,
        "token_ids": [list(path) for path in paths],
        "log_weights": log_weights,
    }


class RelayBackend:
    """Score direct replies and temporarily scale attention output-projection columns.

    Use `score(user, prefix, choices)` with a fixed literal prefix such as
    `"Item:"`. `token_ids` contains only the scored continuation, including the
    turn end. `log_weights` and `log_mass` are unconditional on the candidate
    set. `probabilities` is the distribution conditional on this set.

    `speak(user, max_tokens)` returns bounded greedy discussion text.
    `intervention(heads, gain)` holds exclusive use of the runtime until exit.
    Its receipt becomes verified after bitwise restoration of the edited
    columns and a clean numerical sentinel check. Empty heads are a clean
    context with no edit or sentinel forward pass.
    """

    def __init__(self, snapshot: Path, device: str):
        snapshot = snapshot.resolve()
        if not snapshot.is_dir():
            raise ValueError(f"Expected a local snapshot directory: {snapshot}")
        import torch
        from transformers import GenerationConfig
        from chameleon_active_design.model_runtime import load_local_model

        self._torch = torch
        self._generation_config = GenerationConfig
        self._lm = load_local_model(
            snapshot, short_name="qwen3_4b", device=device, local_files_only=True,
        )
        self._config = self._lm.model.config
        if self._config.model_type != "qwen3":
            raise ValueError("The relay backend requires a Qwen3 causal language model")

        tokenizer = self._lm.tokenizer
        self._turn_end_id = tokenizer.convert_tokens_to_ids(_TURN_END)
        self._special_ids = frozenset(tokenizer.all_special_ids)
        if (type(self._turn_end_id) is not int
                or not 0 <= self._turn_end_id < self._config.vocab_size
                or self._turn_end_id not in self._special_ids
                or self._lm.encode(_TURN_END) != [self._turn_end_id]
                or tokenizer.convert_ids_to_tokens(self._turn_end_id) != _TURN_END):
            raise ValueError("The Qwen3 tokenizer must have one native assistant turn-end token")

        self._lock = RLock()
        self._active = False
        self._healthy = True
        self._sentinel_baseline: np.ndarray | None = None

    def _require_healthy(self) -> None:
        if not self._healthy:
            raise RuntimeError("Reload the backend after a failed intervention restoration")

    def _encode(self, text: str) -> tuple[int, ...]:
        ids = tuple(self._lm.encode(text))
        if not ids or any(type(token) is not int or not 0 <= token < self._config.vocab_size for token in ids):
            raise ValueError("Expected a nonempty encoding within the model vocabulary")
        return ids

    def _next_logits(self, ids: tuple[int, ...]) -> np.ndarray:
        torch = self._torch
        inp = torch.tensor([ids], dtype=torch.long, device=self._lm.device)
        with torch.no_grad():
            logits = self._lm.model(input_ids=inp, use_cache=False, logits_to_keep=1).logits
            if tuple(logits.shape) != (1, 1, self._config.vocab_size):
                raise RuntimeError("Expected a single final-position logit vector from Qwen3")
            return logits[0, 0].detach().cpu().double().numpy()

    def score(self, user: str, prefix: str, choices: tuple[str, ...]) -> RelayScore:
        if not choices or any(not choice or choice != choice.strip() for choice in choices):
            raise ValueError("Choices must be nonempty natural strings without surrounding whitespace")
        if len(set(choices)) != len(choices):
            raise ValueError("Choices must be distinct")
        with self._lock:
            self._require_healthy()
            context_text = render_user_turn(self._lm.tokenizer, user) + prefix
            context = self._encode(context_text)
            paths = []
            for choice in choices:
                open_text = context_text + " " + choice
                open_ids = self._encode(open_text)
                if open_ids[:len(context)] != context or len(open_ids) == len(context):
                    raise ValueError(f"Candidate changes the canonical token boundary: {choice!r}")
                if self._special_ids.intersection(open_ids[len(context):]):
                    raise ValueError(f"Candidate contains a reserved token: {choice!r}")
                ended = self._encode(open_text + _TURN_END)
                if ended != open_ids + (self._turn_end_id,):
                    raise ValueError(f"Candidate changes the native turn-end boundary: {choice!r}")
                paths.append(ended[len(context):])
            return _score_paths(context, paths, self._next_logits)

    def speak(self, user: str, max_tokens: int) -> str:
        if type(max_tokens) is not int or max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer")
        with self._lock:
            self._require_healthy()
            tokenizer = self._lm.tokenizer
            ids = self._encode(render_user_turn(tokenizer, user))
            torch = self._torch
            inp = torch.tensor([ids], dtype=torch.long, device=self._lm.device)
            settings = self._generation_config(
                max_new_tokens=max_tokens,
                do_sample=False,
                num_beams=1,
                eos_token_id=self._turn_end_id,
                pad_token_id=self._turn_end_id,
                use_cache=True,
            )
            with torch.no_grad():
                generated = self._lm.model.generate(
                    input_ids=inp, attention_mask=torch.ones_like(inp),
                    generation_config=settings, logits_to_keep=1,
                )
            reply = generated[0, len(ids):].detach().cpu().tolist()
            if len(reply) > max_tokens:
                raise RuntimeError("Greedy discussion exceeded the response token cap")
            return tokenizer.decode(
                reply, skip_special_tokens=True, clean_up_tokenization_spaces=False,
            ).strip()

    def _head_columns(self, heads: tuple[tuple[int, int], ...]) -> list[Tensor]:
        n_heads = self._config.num_attention_heads
        head_dim = self._config.head_dim
        if len(set(heads)) != len(heads):
            raise ValueError("Attention head coordinates must be distinct")
        columns = []
        for layer, head in heads:
            if (type(layer) is not int or type(head) is not int
                    or not 0 <= layer < self._lm.n_layers or not 0 <= head < n_heads):
                raise ValueError(f"Invalid attention head coordinate: {(layer, head)}")
            weight = self._lm.layers_module[layer].self_attn.o_proj.weight
            if tuple(weight.shape) != (self._lm.hidden_size, n_heads * head_dim):
                raise RuntimeError(f"Unexpected attention output projection shape in layer {layer}")
            start = head * head_dim
            columns.append(weight[:, start:start + head_dim])
        return columns

    def _sentinel_ids(self) -> tuple[int, ...]:
        text = render_user_turn(self._lm.tokenizer, _SENTINEL_USER) + _SENTINEL_PREFIX
        return self._encode(text)

    def _restore_and_verify(
        self, edited: list[tuple[Tensor, Tensor]], sentinel_ids: tuple[int, ...],
    ) -> float:
        torch = self._torch
        errors = []
        with torch.no_grad():
            for columns, original in edited:
                try:
                    columns.copy_(original)
                    current_bytes = columns.detach().cpu().contiguous().view(torch.uint8)
                    saved_bytes = original.contiguous().view(torch.uint8)
                    if not torch.equal(current_bytes, saved_bytes):
                        raise RuntimeError("Restored attention output columns differ at the byte level")
                except Exception as exc:
                    errors.append(exc)
        if errors:
            raise RuntimeError(f"Failed to restore {len(errors)} attention output slice(s)") from errors[0]
        current = _finite_logits(self._next_logits(sentinel_ids))
        baseline = self._sentinel_baseline
        if baseline is None or current.shape != baseline.shape:
            raise RuntimeError("Restoration sentinel logit dimensions changed")
        difference = float(np.max(np.abs(current - baseline)))
        if not math.isfinite(difference) or difference > SENTINEL_TOL:
            raise RuntimeError(f"Restoration sentinel failed: max logit difference {difference:.6g}")

        return difference

    @contextmanager
    def intervention(self, heads: tuple[tuple[int, int], ...], gain: float) -> Iterator[RestorationReceipt]:
        """Scale zero-indexed (layer, head) slices and verify restoration on exit."""
        if not math.isfinite(gain) or gain < 0.0:
            raise ValueError("Attention head gain must be finite and nonnegative")
        with self._lock:
            self._require_healthy()
            if self._active:
                raise RuntimeError("Intervention contexts cannot be nested")
            self._active = True
            receipt: RestorationReceipt = {"verified": False}
            try:
                if not heads:
                    try:
                        yield receipt
                    finally:
                        receipt["verified"] = True
                    return

                columns = self._head_columns(heads)
                sentinel_ids = self._sentinel_ids()
                if self._sentinel_baseline is None:
                    self._sentinel_baseline = _finite_logits(self._next_logits(sentinel_ids)).copy()
                saved = [(view, view.detach().cpu().clone()) for view in columns]
                try:
                    with self._torch.no_grad():
                        for view, _ in saved:
                            view.mul_(gain)
                            if not bool(view.isfinite().all()):
                                raise ValueError("Attention head gain produced nonfinite weights")
                    yield receipt
                finally:
                    receipt["verified"] = False
                    try:
                        diff = self._restore_and_verify(saved, sentinel_ids)
                        receipt.update(bitwise_columns=True, sentinel_max_abs=diff,
                                       sentinel_tolerance=SENTINEL_TOL)
                    except BaseException:
                        self._healthy = False
                        raise
                    receipt["verified"] = True
            finally:
                self._active = False
