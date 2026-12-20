"""Two-group head gain and late-head replacement on one unpadded MLX prefill.

See docs/last-word/head-interactions.md for the estimand and limitations.
Executing this file runs CPU checks on tiny random modules only.
"""

from contextlib import contextmanager
import mlx.core as mx
import mlx.nn as nn


class _Map(nn.Module):
    def __init__(self, projection, change):
        super().__init__()
        self.projection = projection
        self.change = change
        self.seen = False

    def __call__(self, x):
        if self.seen:
            raise RuntimeError("Expected a single unchunked prefill")
        self.seen = True
        return self.projection(self.change(x))


@contextmanager
def intervention(
    model, early, late, *, length, first, second, donor=None, scope="all", width=128
):
    """Install before o_proj on unscaled weights. Capture late heads before local gain.
    For a donor use the same later gain in both passes. Never nest in engine.scaled.
    """
    if not early or not late or max(i for i, _ in early) >= min(i for i, _ in late):
        raise ValueError("All earlier heads must strictly precede all later heads")
    a, b = set(early), set(late)
    if len(a) != len(early) or len(b) != len(late) or length < 1 or width < 1:
        raise ValueError("Invalid groups or dimensions")
    if scope not in ("all", "last") or first not in (0, 1) or second not in (0, 1):
        raise ValueError("Unknown gain or scope")
    if donor is not None and set(donor) != b:
        raise ValueError("Wrong donor heads")
    history = {}
    saved = []

    def operator(layer, chosen):
        def update(x):
            if x.ndim != 3 or x.shape[1] != length or x.shape[-1] % width:
                raise ValueError(
                    "Expected a complete (batch, sequence, heads * width) array"
                )
            n = x.shape[-1] // width
            if min(chosen) < 0 or max(chosen) >= n:
                raise ValueError("Unknown query head")
            is_late = (layer, min(chosen)) in b
            z = x.reshape(*x.shape[:2], n, width)
            if is_late:
                for h in chosen:
                    history[layer, h] = (
                        z[:, :, h, :] if scope == "all" else z[:, -1:, h, :]
                    )
                if donor is not None:

                    def patch(h):
                        v = z[:, :, h, :]
                        if h not in chosen:
                            return v
                        t = donor[layer, h]
                        if t.shape != history[layer, h].shape or t.dtype != x.dtype:
                            raise ValueError("Mismatched donor")
                        return (
                            t
                            if scope == "all"
                            else mx.concatenate([v[:, :-1], t], axis=1)
                        )

                    z = mx.stack([patch(h) for h in range(n)], axis=2)
            active = second if is_late else first
            if active:
                mask = mx.array([h in chosen for h in range(n)])[None, None, :, None]
                z = mx.where(mask, 2 * z, z)
            return z.reshape(x.shape)

        return update

    try:
        for layer in sorted({i for i, _ in a | b}):
            if not 0 <= layer < len(model.layers):
                raise ValueError("Invalid layer")
            attn = model.layers[layer].self_attn
            prev = attn.o_proj
            if isinstance(prev, _Map):
                raise RuntimeError("Nested interventions")
            wrap = _Map(prev, operator(layer, {h for i, h in a | b if i == layer}))
            saved.append((attn, prev, wrap))
            attn.o_proj = wrap
        yield history
        if not all(w.seen for _, _, w in saved):
            raise RuntimeError("A patch site was missed")
        mx.eval(*history.values())
    finally:
        for attn, prev, _ in reversed(saved):
            attn.o_proj = prev


def direction(model, forward, early, late, *, length, width=128, scope="all"):
    """forward() must return one MLX array and start with a fresh cache each time.
    Returns raw arrays. Compute the same scalar outcome in each condition before differencing.
    """
    out = {}

    def run(i, j, donor=None):
        with intervention(
            model,
            early,
            late,
            length=length,
            width=width,
            first=i,
            second=j,
            donor=donor,
            scope=scope,
        ) as save:
            v = forward()
            mx.eval(v)
            return v, save

    baseline = forward()
    mx.eval(baseline)
    for j in (0, 1):
        x, base = run(0, j)
        y, changed = run(1, j)
        for i, v, own, other in ((0, x, base, changed), (1, y, changed, base)):
            if not mx.array_equal(v, run(i, j, own)[0]).item():
                raise ArithmeticError("Self swap failed")
            out[f"{i}{j}"] = v
            out[f"{i}{j}_from_{1 - i}{j}"] = run(i, j, other)[0]
    if (
        not mx.array_equal(out["00"], baseline).item()
        or not mx.array_equal(forward(), baseline).item()
    ):
        raise ArithmeticError("Baseline or restoration failed")
    return out


def split(out):
    """Apply to scalar outcomes or aligned arrays. Both directions sum to the same I."""
    raw = out["11"] - out["01"] - out["10"] + out["00"]
    fixed0 = out["11_from_01"] - out["01"] - out["10_from_00"] + out["00"]
    fixed1 = out["11"] - out["01_from_11"] - out["10"] + out["00_from_10"]
    return dict(
        interaction=raw,
        held_at_base=fixed0,
        removed_at_base=raw - fixed0,
        held_at_changed=fixed1,
        removed_at_changed=raw - fixed1,
    )


def check():
    from types import SimpleNamespace
    from mlx_lm.models.qwen3 import Attention, ModelArgs

    mx.set_default_device(mx.cpu)
    mx.random.seed(14122026)
    cfg = ModelArgs(
        model_type="qwen3",
        hidden_size=32,
        num_hidden_layers=3,
        intermediate_size=64,
        num_attention_heads=4,
        rms_norm_eps=1e-6,
        vocab_size=32,
        num_key_value_heads=2,
        max_position_embeddings=128,
        head_dim=8,
        tie_word_embeddings=True,
        rope_theta=10000.0,
    )
    layers = [SimpleNamespace(self_attn=Attention(cfg)) for _ in range(3)]
    model = SimpleNamespace(layers=layers)
    a, b = [(0, 1), (0, 2)], [(1, 0), (2, 1)]
    x = mx.random.normal((2, 7, 32))

    def forward():
        z = x
        for layer in layers:
            z = z + layer.self_attn(z, mask="causal")
        return z[:, -1, :]

    orig = [layer.self_attn.o_proj for layer in layers]
    for scope in ("all", "last"):
        data = direction(model, forward, a, b, length=7, width=8, scope=scope)
        diff = split(data)
        assert mx.max(mx.abs(diff["interaction"])).item() > 1e-6
        assert mx.max(mx.abs(diff["removed_at_base"])).item() > 1e-6
        for key in ("base", "changed"):
            assert mx.allclose(
                diff["held_at_" + key] + diff["removed_at_" + key],
                diff["interaction"],
                atol=1e-6,
            ).item()
        # Independent column-scaling reference on unmodified modules.
        for i in (0, 1):
            for j in (0, 1):
                old = [m.weight for m in orig]
                try:
                    for k, m in enumerate(orig):
                        m.weight = old[k] * mx.array(
                            [
                                1 + i * ((k, h // 8) in a) + j * ((k, h // 8) in b)
                                for h in range(32)
                            ],
                            dtype=old[k].dtype,
                        )
                    assert mx.allclose(forward(), data[f"{i}{j}"], atol=1e-5).item()
                finally:
                    for m, w in zip(orig, old, strict=True):
                        m.weight = w
    try:
        with intervention(model, a, b, first=1, second=1, length=7, width=8):
            forward()
            forward()
    except RuntimeError as err:
        assert "unchunked" in str(err)
    else:
        raise AssertionError("Second prefill accepted")
    assert all(
        layer.self_attn.o_proj is p for layer, p in zip(layers, orig, strict=True)
    )
    print(
        "Three random MLX-LM Qwen3 attention layers passed both clamps, scaling, self-swap and restoration checks on CPU."
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    check()
