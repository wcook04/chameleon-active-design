"""Apple Silicon inference from the verified three-card runner. Use inside a study snapshot."""

from __future__ import annotations

import json
import math
import os
import shutil
import time
from contextlib import contextmanager
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import ConcatenateKVCache
from mlx_lm.models.qwen3 import Model, ModelArgs
from transformers import AutoTokenizer

from scripts.last_word.open_table import (
    arms,
    generate_path,
    packed_start,
    render_user_turn,
)
from scripts.last_word.relay import check_score
from scripts.last_word.relay_backend import _score_paths

ROOT = Path(__file__).resolve().parents[2].parent
start = time.monotonic()


def log(*args):
    print(
        f"{time.monotonic() - start:7.1f}s {mx.get_active_memory() / 2**30:.2f} GiB",
        *args,
        flush=True,
    )


def guard():
    if (
        shutil.disk_usage("/").free < 1.65 * 2**30
        or shutil.disk_usage(ROOT).free < 2**30
    ):
        raise RuntimeError("disk reserve")
    if time.monotonic() - start > 3600:
        raise RuntimeError("pilot time cap")


def npval(z):
    return np.array(z.astype(mx.float32)).astype(np.float64)


def atomic(f, obj):
    f = Path(f)
    tmp = f.with_suffix(".writing")
    with tmp.open("w") as out:
        json.dump(obj, out, allow_nan=False, separators=(",", ":"))
        out.flush()
        os.fsync(out.fileno())
    os.replace(tmp, f)


class Engine:
    def __init__(self):
        if not __debug__:
            raise RuntimeError(
                "run without Python optimisation to retain numerical checks"
            )
        guard()
        root = Path(os.environ["QWEN4"])
        cfg = json.loads((root / "config.json").read_text())
        assert (
            cfg["tie_word_embeddings"]
            and cfg["num_hidden_layers"] == 36
            and cfg["head_dim"] == 128
        )
        self.tok = AutoTokenizer.from_pretrained(root, local_files_only=True)
        self.stop = self.tok.convert_tokens_to_ids("<|im_end|>")
        assert self.stop == 151645
        self.ids = np.array(
            sorted(
                (set(self.tok.get_vocab().values()) - set(self.tok.all_special_ids))
                | {self.stop}
            )
        )
        self.mode = "clean"
        self.n = 0
        mx.set_cache_limit(160 * 1024**2)
        mx.set_memory_limit(11 * 1024**3)
        self.model = Model(ModelArgs.from_dict(cfg))
        self.model.eval()
        weights = {}
        for f in sorted(root.glob("model-*.safetensors")):
            log("loading", f.name)
            w = mx.load(str(f))
            assert all(x.dtype == mx.bfloat16 for x in w.values())
            mx.eval(w)
            weights.update(w)
            guard()
        assert len(weights) == 398
        self.model.load_weights(list(weights.items()), strict=True)
        mx.eval(self.model.parameters())
        self.edits = 0
        log("loaded", len(weights), "BF16 tensors", len(self.ids), "allowed tokens")

    def enc(self, s):
        return tuple(self.tok.encode(s, add_special_tokens=False))

    def context(self, user, prefix):
        return render_user_turn(self.tok, user) + prefix

    def predict(self, x, kv, *, last=True):
        hidden = self.model.model(mx.array(x), cache=kv)
        if last:
            hidden = hidden[:, -1:, :]
        z = self.model.model.embed_tokens.as_linear(hidden)
        self.n += 1
        return npval(z)

    def prompt(self, ctx):
        # Each observation starts from a fresh state. Cache only inside one response.
        guard()
        kv = [ConcatenateKVCache() for _ in range(36)]
        z = self.predict([list(ctx)], kv)[0, 0]
        return kv, z

    def score(self, user, prefix, choices):
        text = self.context(user, prefix)
        ctx = self.enc(text)
        paths = []
        for c in choices:
            full = self.enc(text + " " + c)
            assert full[: len(ctx)] == ctx
            paths.append(full[len(ctx) :] + (self.stop,))
        kv, z = self.prompt(ctx)
        n = len(paths)
        # Right-pad only after each actual suffix. Causal attention masks future tokens.
        w = max(len(p) - 1 for p in paths)
        suffix = [list(p[:-1]) + [0] * (w + 1 - len(p)) for p in paths]
        for block in kv:
            block.state = tuple(
                mx.broadcast_to(a, (n, *a.shape[1:])) for a in block.state
            )
        zs = self.predict(suffix, kv, last=False)
        look = {(): z}
        for i, p in enumerate(paths):
            for j in range(1, len(p)):
                look.setdefault(p[:j], zs[i, j - 1])
        result = _score_paths(ctx, paths, lambda seq: look[seq[len(ctx) :]])
        check_score(result, choices)
        return result

    def path(self, user, prefix, cap, rng, forced, deadline):
        text = self.context(user, prefix)
        kv, z = self.prompt(self.enc(text))

        def logits(tokens):
            if time.monotonic() > deadline:
                raise TimeoutError
            return z if not tokens else self.predict([[tokens[-1]]], kv)[0, 0]

        def decode(tokens):
            return self.tok.decode(
                tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False
            )

        result = generate_path(
            logits, decode, self.ids, self.stop, rng, cap, forced=forced
        )
        if prefix == "Word:" and forced is None:
            result["start"] = packed_start(self.ids, self.stop, z[self.ids])
        return result

    @contextmanager
    def scaled(self, name):
        assert self.mode == "clean"
        edits = arms()[name]
        if not edits:
            yield
            return
        before = {}
        try:
            self.mode = name
            for layer in sorted(set(l for l, h in edits)):
                proj = self.model.layers[layer].self_attn.o_proj
                old = proj.weight
                assert old.shape == (2560, 4096)
                scale = np.ones(4096, dtype=np.float32)
                for l, h in edits:
                    if l == layer:
                        scale[128 * h : 128 * (h + 1)] = 2.0
                before[layer] = old
                proj.weight = old * mx.array(scale, dtype=old.dtype)
                mx.eval(proj.weight)
                assert mx.array_equal(
                    proj.weight.astype(mx.float32),
                    old.astype(mx.float32) * mx.array(scale),
                ).item()
            self.edits += 1
            yield
        finally:
            for l, original in before.items():
                layer = self.model.layers[l].self_attn.o_proj
                layer.weight = original
                assert mx.array_equal(layer.weight, original).item()
            self.mode = "clean"

    def validate(self):
        d = json.loads((ROOT / "study/results/data/cell_pilot.json").read_bytes())
        v = d["manifest"]["views"][0]
        ctx = self.enc(v["guess"])
        rec = {}
        base = None
        for name in ("clean", "double", "control_53001", "control_53002", "clean"):
            arm = {"control_53001": "control0", "control_53002": "control1"}.get(name, name)
            with self.scaled(name):
                _, z = self.prompt(ctx)
                if arm == "clean" and rec:
                    assert np.array_equal(z, base)
                    rec["exact_restore"] = True
                    break
                if not rec:
                    base = z
                manual = _score_paths(
                    ctx,
                    [(self.enc(v["guess"] + " Pizza")[-1], self.stop)],
                    lambda s, z=z: z if s == ctx else self.prompt(s)[1],
                )
                reference = math.exp(
                    sum(
                        d["scores"]["result"][v["label"] + "-" + arm]["private"][
                            " Pizza"
                        ]
                    )
                )
                assert self.enc(v["guess"] + " Pizza") == ctx + tuple(
                    manual["token_ids"][0][:-1]
                )
                measured = math.exp(manual["log_mass"])
                rec[arm] = {"reference": reference, "measured": measured}
                assert abs(measured - reference) < 0.05
            log("reference", name, rec[arm])
        from chameleon_active_design.free_play import CARDS
        from chameleon_active_design.informed_play import reader_prompt

        card = CARDS["food"]
        u = reader_prompt(card, v["words"])
        assert self.context(u, "Item:") == v["guess"]
        batch = self.score(u, "Item:", card.all_items())
        rec["batch_pizza"] = math.exp(batch["log_weights"][0])
        assert abs(rec["batch_pizza"] - rec["clean"]["measured"]) < 0.01
        log("checks", rec)
        return rec
