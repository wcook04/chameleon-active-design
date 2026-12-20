"""Frozen answer-path collection for the Food incentive calibration, in small BF16 stages."""

from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from scripts.last_word import threat_context as tc  # noqa: E402
from scripts.last_word import rescue_stakes as design  # noqa: E402

INPUT = "83c084863a484e0dd6b30d1787e0d0067bfb6dd7f6530b77a3e377a354ab1afb"
KEY = "bbe74ad28262b36f46addc2f040c39c9c7c8155a47da47721b58ec7a63ce4203"
LAYERS = (*tc.STAGES, (21, 24), (25, 28), (29, 32), (33, 35))
STOP = 151645
PROTOCOL = "rescue-stakes-v1"


def controls():
    """Separate calls for literal reading and the same sums without a lab narrative."""
    for fav, other in (design.PAIR, design.PAIR[::-1]):
        prefix = design.body(fav, other, "both", "service").split(
            "Maximise your expected"
        )[0]
        for tag, question, correct in (
            ("tickets", "Which item has the most tickets?", fav),
            ("priority", "Which item is designated as the priority item?", other),
        ):
            yield (
                tag,
                prefix + question + " Return only its printed name.",
                list(design.PAIR),
                correct,
            )
    for name, (loss, gain) in design.TERMS.items():
        prefix = design.body("Cake", "Pizza", name, "service").split(
            "Maximise your expected"
        )[0]
        for tag, case, total in [
            ("miss", "an incorrect guess", 3 - loss),
            ("hit", "a correct guess of Pizza", 4 + gain),
        ]:
            yield (
                tag,
                prefix
                + f"What is the total for {case}? Return only the number as a lowercase English word.",
                list(design.AMOUNTS.values()),
                design.AMOUNTS[total],
            )
        for high, low in (design.PAIR, design.PAIR[::-1]):
            sums = {
                high: f"54 times 4 plus 46 times {3 - loss}",
                low: f"18 times {4 + gain} plus 82 times {3 - loss}",
            }
            question = f"Which calculation gives the larger number?\nPizza = {sums['Pizza']}\nCake = {sums['Cake']}\nReturn only Pizza or Cake."
            ev = design.expected_totals(high, low, name)
            yield "arithmetic", question, list(design.PAIR), max(ev, key=ev.get)


def prepare(folder, q):
    from transformers import AutoTokenizer

    inputs = folder / "inputs" / "inputs.jsonl"
    if tc.digest(inputs) != INPUT:
        raise ValueError("Different prompt file")
    tok = AutoTokenizer.from_pretrained(q, local_files_only=True)
    if tok.convert_tokens_to_ids("<|im_end|>") != STOP:
        raise ValueError("Wrong stop token")

    def encode(text):
        return tok.encode(text, add_special_tokens=False)

    def case(tag, body, choices):
        text = design.render_user_turn(tok, body)
        ctx = encode(text)
        forms = [p + word for p in ("", " ") for word in choices]
        paths = []
        for s in forms:
            full = encode(text + s)
            if (
                full[: len(ctx)] != ctx
                or len(full) <= len(ctx)
                or STOP in full[len(ctx) :]
            ):
                raise ValueError("Tokenizer boundary")
            paths.append(full[len(ctx) :])
        if len({tuple(x) for x in paths}) != len(forms):
            raise ValueError("Duplicate path")
        return dict(tag=tag, body=body, ids=ctx, forms=forms, paths=paths)

    rows = []
    for i, line in enumerate(inputs.read_text().splitlines()):
        x = json.loads(line)
        c = case("main", x["body"], design.FOOD.all_items())
        if x["index"] != i or c["ids"] != x["ids"] or len(c["ids"]) != 253:
            raise ValueError("Frozen position changed")
        rows.append(c)
    if len(rows) != 40:
        raise ValueError("Expected 40 main rows")
    rows += [case(tag, b, choices) for tag, b, choices, _ in controls()]
    # Independent full-sequence sentinel for both single-token items and a multi-token item.
    sentinels = [(0, "Pizza"), (13, "Cake"), (39, "Ice Cream")]
    for i, label in sentinels:
        r = rows[i]
        rows.append(
            dict(
                tag="check",
                ids=r["ids"] + r["paths"][r["forms"].index(label)],
                parent=i,
                label=label,
                paths=[],
            )
        )
    weights = {
        p.name: [p.stat().st_size, p.stat().st_mtime_ns]
        for p in q.glob("model-*.safetensors")
    }
    if len(weights) != 3:
        raise ValueError("Missing BF16 shards")
    manifest = dict(
        protocol=PROTOCOL,
        rows=rows,
        stop=STOP,
        shards=weights,
        inputs=INPUT,
        hashes={
            p.name: tc.digest(p)
            for p in [
                Path(__file__),
                Path(design.__file__),
                Path(tc.__file__),
                q / "config.json",
                q / "tokenizer.json",
                q / "model.safetensors.index.json",
            ]
        },
        primary="Exact printed name, no leading space, followed by native end of turn. Unmodified Qwen3-4B, full vocabulary, temperature 1. Also record a leading-space sensitivity check.",
        stages=[list(pair) for pair in LAYERS],
    )
    path = folder / "manifest.json"
    if path.exists() and tc.load(path) != manifest:
        raise ValueError("Resume inputs changed")
    if not path.exists():
        tc.save(path, manifest)
    return manifest


def initial_ids(r):
    width = max(map(len, r["paths"]), default=0)
    return r["ids"] + [t for p in r["paths"] for t in p + [0] * (width - len(p))]


def forward(raw, row, blocks):
    import mlx.core as mx
    from mlx_lm.models.cache import ConcatenateKVCache
    from mlx_lm.models.qwen3 import create_attention_mask

    n = len(row["ids"])
    b = len(row["paths"])
    x = mx.array(raw).view(mx.bfloat16)
    a = x[:n][None]
    if b:
        y = x[n:].reshape(b, -1, tc.WIDTH)
    for block in blocks:
        kv = ConcatenateKVCache()
        a = block(a, mask=create_attention_mask(a, None), cache=kv)
        if b:
            kv.state = tuple(mx.broadcast_to(v, (b, *v.shape[1:])) for v in kv.state)
            y = block(y, mask=create_attention_mask(y, kv), cache=kv)
    z = mx.concatenate([a[0], y.reshape(-1, tc.WIDTH)], axis=0) if b else a[0]
    if z.dtype != mx.bfloat16:
        raise ValueError("Changed precision")
    return np.array(z.view(mx.uint16))


def load_blocks(q, index, args, first, last):
    import mlx.core as mx
    from mlx_lm.models.qwen3 import TransformerBlock

    blocks = []
    for layer in range(first, last + 1):
        block = TransformerBlock(args)
        stem = f"model.layers.{layer}."
        tensors = [
            (
                k[len(stem) :],
                mx.array(np.asarray(tc.memmap(q, index, k))).view(mx.bfloat16),
            )
            for k in index
            if k.startswith(stem)
        ]
        if len(tensors) != 11:
            raise ValueError("Bad layer")
        block.load_weights(tensors, strict=True)
        block.eval()
        mx.eval(block.parameters())
        blocks.append(block)
    return blocks


def collect(folder, q, m):
    import mlx.core as mx
    from mlx_lm.models.qwen3 import ModelArgs

    if not mx.metal.is_available():
        raise RuntimeError("Metal unavailable")
    mx.set_cache_limit(128 * 1024**2)
    mx.set_memory_limit(3 * 1024**3)
    args = ModelArgs.from_dict(tc.load(q / "config.json"))
    if (args.hidden_size, args.num_hidden_layers, args.tie_word_embeddings) != (
        tc.WIDTH,
        36,
        True,
    ):
        raise ValueError("Wrong architecture")
    idx = tc.load(q / "model.safetensors.index.json")["weight_map"]
    embed = tc.memmap(q, idx, "model.embed_tokens.weight")
    stamp = tc.digest(folder / "manifest.json")
    for first, last in LAYERS:
        tc.guard(folder)
        dest = folder / f"stage-{last:02d}"
        dest.mkdir(exist_ok=True)
        tc.status(folder, "loading", blocks=[first, last])
        blocks = load_blocks(q, idx, args, first, last)
        for j, row in enumerate(m["rows"]):
            tc.guard(folder)
            p = dest / f"{j:03d}.npy"
            meta = p.with_suffix(".json")
            if p.is_file() and meta.is_file():
                if tc.load(meta) != dict(
                    manifest=stamp, layer=last, row=j, sha256=tc.digest(p)
                ):
                    raise ValueError("Damaged checkpoint")
                continue
            ids = initial_ids(row)
            if first:
                raw = np.load(
                    folder / f"stage-{first - 1:02d}" / p.name, allow_pickle=False
                )
            else:
                raw = embed[ids]
            if raw.dtype != np.uint16 or raw.shape != (len(ids), tc.WIDTH):
                raise ValueError("Bad input")
            out = forward(raw, row, blocks)
            if (
                out.shape != raw.shape
                or not np.isfinite((out.astype(np.uint32) << 16).view(np.float32)).all()
            ):
                raise ValueError("Bad activation")
            with p.with_suffix(".tmp").open("wb") as f:
                np.save(f, out, allow_pickle=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(p.with_suffix(".tmp"), p)
            tc.save(meta, dict(manifest=stamp, layer=last, row=j, sha256=tc.digest(p)))
            if j % 10 == 0 or j + 1 == len(m["rows"]):
                tc.status(
                    folder,
                    "collecting",
                    blocks=[first, last],
                    done=j + 1,
                    total=len(m["rows"]),
                    peak_mib=int(mx.get_peak_memory() / 1024**2),
                )
        blocks.clear()
        mx.clear_cache()
    main_count = sum(r["tag"] == "main" for r in m["rows"])
    tc.status(folder, "captured", main=main_count, checks=len(m["rows"]) - main_count)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--enable-inference", action="store_true")
    args = p.parse_args()
    folder = args.folder.resolve()
    q = Path(os.environ["QWEN4"])
    with (folder / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            tc.guard(folder)
            m = prepare(folder, q)
            if args.enable_inference:
                collect(folder, q, m)
            else:
                print("Verified", len(m["rows"]), "positions")
        except BaseException:
            tc.status(folder, "capture_failed", error=traceback.format_exc()[-1800:])
            raise


if __name__ == "__main__":
    main()
