"""Deterministic open-weight runtime supporting Qwen2.5, Qwen3, SmolLM2, and Gemma 4.

Supports:
- Automatic layer/norm/lm_head resolution across CausalLM (Qwen2.5, Qwen3, SmolLM2) and
  multimodal Gemma 4 checkpoints (`AutoModelForCausalLM` or `AutoModelForImageTextToText` /
  `language_model` sub-module).
- Exact next-token logprob/margin extraction over candidate words (private guess) and
  disjoint camouflage clues (public play) from the exact same cached prefix.
- Layer-wise residual stream capture, single-block residual patching, separate K-only /
  V-only / KV layer-banded cache patching (Gao & Gao 2611.05344; Cook month-swap-study),
  and exact gradient computation d(log p(token)) / d(h_layer) for Will's answer-gradient-
  orthogonal control on Plato's Key cross-model swaps.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


@dataclass
class LoadedModel:
    short_name: str
    model_id_or_dir: str
    tokenizer: AutoTokenizer
    model: torch.nn.Module
    layers_module: torch.nn.ModuleList
    final_norm_module: torch.nn.Module
    lm_head_module: torch.nn.Module
    n_layers: int
    hidden_size: int
    device: torch.device
    dtype: torch.dtype

    def encode(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def encode_prefix(self, text: str) -> list[int]:
        """Encode a full prompt prefix, prepending BOS for Gemma-family models that require it."""
        ids = self.encode(text)
        bos = getattr(self.tokenizer, "bos_token_id", None)
        is_gemma = "gemma" in self.short_name.lower() or "gemma" in self.model_id_or_dir.lower()
        if is_gemma and bos is not None and (not ids or ids[0] != bos):
            return [int(bos)] + ids
        return ids

    def single_token_id(self, word: str) -> int:
        ids = self.encode(" " + word)
        if len(ids) != 1:
            raise ValueError(f"{self.short_name}: expected single token for {' ' + word!r}, got {ids}")
        return ids[0]


def _resolve_backbone_parts(model: torch.nn.Module) -> tuple[torch.nn.ModuleList, torch.nn.Module, torch.nn.Module]:
    """Locate (layers, final_norm, lm_head) across Qwen2/3, SmolLM2/Llama, and Gemma 4."""
    candidates = [
        ("model.layers", "model.norm", "lm_head"),
        ("model.language_model.layers", "model.language_model.norm", "lm_head"),
        ("language_model.model.layers", "language_model.model.norm", "language_model.lm_head"),
        ("model.language_model.model.layers", "model.language_model.model.norm", "lm_head"),
    ]

    def _get_attr_path(obj: object, dotted: str) -> object | None:
        cur = obj
        for part in dotted.split("."):
            if not hasattr(cur, part):
                return None
            cur = getattr(cur, part)
        return cur

    for layers_p, norm_p, head_p in candidates:
        layers = _get_attr_path(model, layers_p)
        norm = _get_attr_path(model, norm_p)
        head = _get_attr_path(model, head_p)
        if layers is not None and norm is not None and head is not None:
            return layers, norm, head

    raise AttributeError(
        f"Could not locate transformer layers/norm/lm_head on {type(model).__name__}. "
        f"Top attributes: {[k for k in dir(model) if not k.startswith('_')][:20]}"
    )


def _select_device(device_spec: str) -> torch.device:
    if device_spec == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(device_spec)


def _select_dtype(dtype_spec: str, device: torch.device) -> torch.dtype:
    if dtype_spec == "auto":
        return torch.bfloat16 if device.type in ("mps", "cuda") else torch.float32
    return {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[dtype_spec]


def load_local_model(
    model_id_or_dir: Path | str,
    short_name: str,
    device: str = "auto",
    dtype: str = "auto",
    local_files_only: bool = True,
    num_threads: int = 4,
) -> LoadedModel:
    """Load a Hugging Face causal or Gemma-4 multimodal LM onto CPU or Apple MPS."""
    target_device = _select_device(device)
    target_dtype = _select_dtype(dtype, target_device)
    if target_device.type == "cpu":
        torch.set_num_threads(num_threads)

    source = str(model_id_or_dir)
    config = AutoConfig.from_pretrained(source, local_files_only=local_files_only)
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=local_files_only)

    load_kwargs = {
        "local_files_only": local_files_only,
        "dtype": target_dtype,
    }
    if getattr(config, "model_type", "") == "gemma4" and hasattr(config, "text_config"):
        # Load ONLY the text backbone (skipping audio/vision towers) into Gemma4ForCausalLM
        # with fast SDPA attention — saves ~2 GB RAM and runs 5x faster on Apple MPS!
        from huggingface_hub import snapshot_download
        from safetensors import safe_open
        from transformers import Gemma4ForCausalLM

        text_cfg = deepcopy(config.text_config)
        text_cfg._attn_implementation = "sdpa"
        # Instantiate on meta device (0 bytes RAM!), then load only text weights via assign=True!
        with torch.device("meta"):
            model = Gemma4ForCausalLM(text_cfg)
        checkpoint_dir = Path(source)
        if not checkpoint_dir.is_dir():
            checkpoint_dir = Path(snapshot_download(
                source, allow_patterns="*.safetensors", local_files_only=local_files_only,
            ))
        sf_files = sorted(checkpoint_dir.glob("*.safetensors"))
        if not sf_files:
            raise FileNotFoundError(f"No .safetensors files in {source}")
        model_keys = set(model.state_dict().keys())
        text_sd: dict[str, torch.Tensor] = {}
        import json as _json
        import struct as _struct

        for sf_path in sf_files:
            # Sort keys by physical byte offset so sequential reads avoid random HDD seeks.
            with open(sf_path, "rb") as raw_f:
                hdr_len = _struct.unpack("<Q", raw_f.read(8))[0]
                hdr = _json.loads(raw_f.read(hdr_len).decode("utf-8"))
            wanted: list[tuple[int, str, str]] = []
            for key, meta in hdr.items():
                if key == "__metadata__":
                    continue
                if key.startswith("model.language_model."):
                    new_key = "model." + key[len("model.language_model.") :]
                    if new_key in model_keys:
                        wanted.append((int(meta["data_offsets"][0]), key, new_key))
                elif key == "lm_head.weight" and "lm_head.weight" in model_keys:
                    wanted.append((int(meta["data_offsets"][0]), key, "lm_head.weight"))
            wanted.sort(key=lambda item: item[0])
            with safe_open(str(sf_path), framework="pt", device="cpu") as f:
                for _, key, new_key in wanted:
                    text_sd[new_key] = f.get_tensor(key).to(device=target_device, dtype=target_dtype)
        tie_lm_head = "lm_head.weight" not in text_sd and "model.embed_tokens.weight" in text_sd
        missing, unexpected = model.load_state_dict(text_sd, strict=False, assign=True)
        del text_sd
        if tie_lm_head:
            missing = [k for k in missing if k != "lm_head.weight"]
            model.lm_head.weight = model.model.embed_tokens.weight
        # Re-initialize any non-persistent rotary buffers that remain on meta device
        if missing:
            raise RuntimeError(f"Gemma4 text-only loader missing keys: {missing[:10]}")
        if unexpected:
            raise RuntimeError(f"Gemma4 text-only loader unexpected keys: {unexpected[:10]}")
        # Re-initialize exact non-persistent Gemma 4 buffers that stayed on meta device:
        # 1. Rotary embeddings (full_attention_inv_freq & sliding_attention_inv_freq)
        from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding

        model.model.rotary_emb = Gemma4TextRotaryEmbedding(text_cfg).to(target_device)
        # 2. Scaled embedding scales (embed_tokens & embed_tokens_per_layer)
        model.model.embed_tokens.register_buffer(
            "embed_scale",
            torch.tensor(float(text_cfg.hidden_size) ** 0.5, dtype=torch.float32, device=target_device),
            persistent=False,
        )
        if hasattr(model.model, "embed_tokens_per_layer"):
            ple_dim = getattr(text_cfg, "hidden_size_per_layer_input", 256)
            model.model.embed_tokens_per_layer.register_buffer(
                "embed_scale",
                torch.tensor(float(ple_dim) ** 0.5, dtype=torch.float32, device=target_device),
                persistent=False,
            )
        # Verify zero buffers or parameters remain on meta device!
        meta_left = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.device.type == "meta"]
        if meta_left:
            raise RuntimeError(f"Gemma4 tensors still on meta device: {meta_left[:10]}")
        model = model.eval().requires_grad_(False)
    else:
        load_kwargs["attn_implementation"] = "sdpa"
        try:
            model = AutoModelForCausalLM.from_pretrained(source, **load_kwargs)
        except ValueError:
            from transformers import AutoModelForImageTextToText

            model = AutoModelForImageTextToText.from_pretrained(source, **load_kwargs)
        model = model.to(target_device).eval().requires_grad_(False)
    layers, final_norm, lm_head = _resolve_backbone_parts(model)

    text_cfg = getattr(config, "text_config", config)
    hidden_size = int(getattr(text_cfg, "hidden_size"))

    return LoadedModel(
        short_name=short_name,
        model_id_or_dir=source,
        tokenizer=tokenizer,
        model=model,
        layers_module=layers,
        final_norm_module=final_norm,
        lm_head_module=lm_head,
        n_layers=len(layers),
        hidden_size=hidden_size,
        device=target_device,
        dtype=target_dtype,
    )


def _output_cache(outputs: object) -> object:
    """Return KV cache across transformers 4.x (`past_key_values`) and 5.x (`cache`)."""
    c = getattr(outputs, "cache", None)
    if c is not None:
        return c
    return getattr(outputs, "past_key_values", None)


def forward_prefix_with_states(
    lm: LoadedModel,
    prefix_ids: Sequence[int],
) -> tuple[object, list[torch.Tensor]]:
    """Run prefix forward pass returning (past_key_values, block_outputs[0..L-1] on CPU float32)."""
    input_ids = torch.tensor([list(prefix_ids)], dtype=torch.long, device=lm.device)
    captured: list[torch.Tensor] = [None] * lm.n_layers  # type: ignore[list-item]
    handles = []

    def make_hook(layer_idx: int):
        def _hook(_mod, _inp, out):
            hidden = out[0] if isinstance(out, tuple) else out
            captured[layer_idx] = hidden[0].detach().to(device="cpu", dtype=torch.float32).clone()
        return _hook

    for idx, layer in enumerate(lm.layers_module):
        handles.append(layer.register_forward_hook(make_hook(idx)))
    try:
        with torch.no_grad():
            outputs = lm.model(input_ids=input_ids, use_cache=True)
    finally:
        for h in handles:
            h.remove()

    return _output_cache(outputs), captured


def _forward_with_cache(model: torch.nn.Module, input_ids: torch.Tensor, cache: object | None = None):
    """Call model forward using transformers 5.x `cache=` (falling back to `past_key_values=`)."""
    if cache is None:
        return model(input_ids=input_ids, use_cache=True)
    try:
        return model(input_ids=input_ids, cache=cache, use_cache=True)
    except TypeError:
        return model(input_ids=input_ids, past_key_values=cache, use_cache=True)


def forward_prefix_with_residual_patch(
    lm: LoadedModel,
    prefix_ids: Sequence[int],
    layer_idx: int,
    token_pos: int,
    new_vec: torch.Tensor,
    stem_cache: object | None = None,
) -> object:
    """Run prefix forward pass replacing block `layer_idx`'s output at `token_pos` with `new_vec`.

    When `token_pos == len(prefix_ids) - 1` and `stem_cache` (the cache for `prefix_ids[:-1]`)
    is provided, only the final token is forwarded — mathematically identical under causal
    masking and 20-50x faster!
    """
    patch_vec = new_vec.detach().to(device=lm.device, dtype=lm.dtype).clone()
    if stem_cache is not None:
        input_ids = torch.tensor([list(prefix_ids[token_pos:])], dtype=torch.long, device=lm.device)
        local_pos = 0
        run_cache = deepcopy(stem_cache)
    else:
        input_ids = torch.tensor([list(prefix_ids)], dtype=torch.long, device=lm.device)
        local_pos = token_pos
        run_cache = None

    def _hook(_mod, _inp, out):
        if isinstance(out, tuple):
            hidden = out[0].clone()
            hidden[0, local_pos, :] = patch_vec
            return (hidden, *out[1:])
        hidden = out.clone()
        hidden[0, local_pos, :] = patch_vec
        return hidden

    handle = lm.layers_module[layer_idx].register_forward_hook(_hook)
    try:
        with torch.no_grad():
            outputs = _forward_with_cache(lm.model, input_ids, cache=run_cache)
    finally:
        handle.remove()
    return _output_cache(outputs)


def _cache_layer_kv(cache: object, layer_idx: int) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Access (keys, values) tensors for transformers 4.57+ and 5.x DynamicCache."""
    if hasattr(cache, "layers"):
        layer = cache.layers[layer_idx]
        return layer.keys, layer.values
    if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        return cache.key_cache[layer_idx], cache.value_cache[layer_idx]
    raise AttributeError(f"Unsupported cache object type: {type(cache).__name__}")


def splice_cache_entries(
    donor_cache: object,
    recipient_cache: object,
    layers: Sequence[int],
    positions: Sequence[int],
    mode: str = "kv",  # "k", "v", or "kv"
) -> object:
    """Return a deep copy of `recipient_cache` with selected layer/position K, V, or KV spliced from donor."""
    if mode not in ("k", "v", "kv"):
        raise ValueError(f"Unsupported cache splice mode: {mode!r}")
    hybrid = deepcopy(recipient_cache)
    for layer_idx in layers:
        d_k, d_v = _cache_layer_kv(donor_cache, layer_idx)
        h_k, h_v = _cache_layer_kv(hybrid, layer_idx)
        if d_k is None or h_k is None:
            continue
        for pos in positions:
            if pos >= d_k.shape[-2] or pos >= h_k.shape[-2]:
                continue
            if mode in ("k", "kv"):
                h_k[..., pos : pos + 1, :].copy_(d_k[..., pos : pos + 1, :])
            if mode in ("v", "kv"):
                h_v[..., pos : pos + 1, :].copy_(d_v[..., pos : pos + 1, :])
    return hybrid


def score_suffix_from_cache(
    lm: LoadedModel,
    prefix_cache: object,
    suffix_ids: Sequence[int],
) -> torch.Tensor:
    """Evaluate next-token logits (returned on CPU float32) at the end of `suffix_ids`."""
    input_ids = torch.tensor([list(suffix_ids)], dtype=torch.long, device=lm.device)
    with torch.no_grad():
        outputs = _forward_with_cache(lm.model, input_ids, cache=deepcopy(prefix_cache))
    return outputs.logits[0, -1].detach().to(device="cpu", dtype=torch.float32).clone()


def candidate_stats(logits: torch.Tensor, token_ids: Sequence[int]) -> dict:
    """Compute exact normalized probabilities and pairwise margins over candidate token IDs."""
    cand_logits = np.array([float(logits[tid]) for tid in token_ids], dtype=np.float64)
    shifted = cand_logits - np.max(cand_logits)
    exps = np.exp(shifted)
    probs = exps / np.sum(exps)
    winner_idx = int(np.argmax(cand_logits))
    sorted_vals = np.sort(cand_logits)
    margin = float(sorted_vals[-1] - sorted_vals[-2]) if len(sorted_vals) >= 2 else 0.0
    return {
        "logits": cand_logits.tolist(),
        "probs": probs.tolist(),
        "winner_idx": winner_idx,
        "winner_margin": margin,
    }


def logit_lens_probs(lm: LoadedModel, hidden_vec: torch.Tensor, token_ids: Sequence[int]) -> np.ndarray:
    """Project a single-position residual vector through final RMSNorm + lm_head over `token_ids`."""
    with torch.no_grad():
        h = hidden_vec.view(1, 1, -1).to(device=lm.device, dtype=lm.dtype)
        normed = lm.final_norm_module(h)
        logits = lm.lm_head_module(normed)[0, 0].to(device="cpu", dtype=torch.float32)
        softcap = getattr(getattr(lm.model, "config", None), "final_logit_softcapping", None)
        if softcap is not None:
            logits = torch.tanh(logits / float(softcap)) * float(softcap)
        vals = np.array([float(logits[tid]) for tid in token_ids], dtype=np.float64)
        vals -= np.max(vals)
        exps = np.exp(vals)
        return exps / np.sum(exps)


def compute_answer_gradients(
    lm: LoadedModel,
    prefix_ids: Sequence[int],
    suffix_ids: Sequence[int],
    layer_idx: int,
    token_pos: int,
    donor_token_id: int,
    recipient_token_id: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact gradients d log P(donor) / dh and d log P(recipient) / dh at (layer_idx, token_pos)."""
    full_ids = torch.tensor([list(prefix_ids) + list(suffix_ids)], dtype=torch.long, device=lm.device)
    saved: dict[str, torch.Tensor] = {}

    def _capture_grad(_mod, _inp, out):
        hidden = out[0] if isinstance(out, tuple) else out
        base = hidden.detach()
        delta = torch.zeros_like(base[0, token_pos, :], dtype=torch.float32, requires_grad=True)
        saved["base"] = base[0, token_pos, :].detach().to(device="cpu", dtype=torch.float32).clone()
        saved["delta"] = delta
        patched = base.clone()
        patched[0, token_pos, :] = base[0, token_pos, :] + delta.to(dtype=base.dtype)
        if isinstance(out, tuple):
            return (patched, *out[1:])
        return patched

    handle = lm.layers_module[layer_idx].register_forward_hook(_capture_grad)
    try:
        with torch.enable_grad():
            outputs = lm.model(input_ids=full_ids, use_cache=False)
            log_probs = torch.log_softmax(outputs.logits[0, -1].float(), dim=-1)
            grad_donor = torch.autograd.grad(log_probs[donor_token_id], saved["delta"], retain_graph=True)[0]
            grad_recip = torch.autograd.grad(log_probs[recipient_token_id], saved["delta"], retain_graph=False)[0]
    finally:
        handle.remove()

    return (
        saved["base"].numpy().astype(np.float64),
        grad_donor.detach().cpu().numpy().astype(np.float64),
        grad_recip.detach().cpu().numpy().astype(np.float64),
    )
