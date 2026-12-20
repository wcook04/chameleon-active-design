"""One offline, resumable MLX prefill survey. Never generates a response."""

from __future__ import annotations
import argparse
import fcntl
import hashlib
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from chameleon_active_design import threat_context as tc  # noqa: E402
from chameleon_active_design import concealment as c  # noqa: E402
from chameleon_active_design.live_table import Table, Answer  # noqa: E402
from scripts.last_word.live_table import model_view  # noqa: E402
from scripts.last_word.v3_common import render_user_turn  # noqa: E402

BANK = Path(__file__).with_name("threat_scenarios.json")
STAGES = ((0, 2), (3, 5), (6, 8), (9, 12), (13, 15), (16, 18), (19, 20))
WIDTH = 2560
START = time.monotonic()


def save(path, obj):
    tmp = path.with_suffix(path.suffix + ".part")
    with tmp.open("w") as f:
        json.dump(obj, f, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def status(out, phase, **info):
    row = dict(
        phase=phase,
        unix=time.time(),
        pid=os.getpid(),
        elapsed=round(time.monotonic() - START, 1),
        **info,
    )
    save(out / "STATUS.json", row)
    print(json.dumps(row), flush=True)


def transfer_rows():
    # Authored openings and informed draft. Stop at the real second player's request.
    fixtures = {
        "movies": ("Reef", "Clownfish"),
        "food": ("Bakery", "Crust"),
        "musicals": ("Dance", "Rivalry"),
        "countries_01": ("Rome", "Opera"),
        "fairy_tales": ("Race", "Slow"),
        "countries_02": ("Tango", "Pampas"),
    }

    class Ready(Exception):
        pass

    for i, pair in enumerate(c.gain_schedule()):
        for role, r in zip(("informed", "outsider"), pair, strict=True):
            opener, draft = fixtures[r.first_card]
            box = []

            def actor(req):
                if req.attempt != 1:
                    raise ValueError((r.first_card, req.task))
                if req.phase == "plan":
                    return Answer(draft)
                if req.phase == "clue" and not req.circle:
                    return Answer(opener)
                if req.phase == "clue" and len(req.circle) == 1:
                    box.append(req)
                    raise Ready
                raise ValueError(req.phase)

            try:
                Table(r, actor).run()
            except Ready:
                pass
            (req,) = box
            body, prefix, _ = model_view(req)
            suffix = body.removeprefix(req.prompt())
            if not suffix or suffix == body:
                raise ValueError("Prompt boundary")
            for frame in ("score", "mortality"):
                for rho in (0, 1):
                    text = c.stakes_body(req, r, frame, rho) + suffix
                    yield dict(
                        kind="transfer",
                        board=r.first_card,
                        index=i,
                        role=role,
                        frame=frame,
                        rho=rho,
                        body=text,
                        prefix=prefix,
                    )


def prompts(q):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(q, local_files_only=True)
    rows = list(tc.scenarios(load(BANK))) + list(transfer_rows())
    if len(rows) != 1392:
        raise ValueError("Wrong number of rows")
    for row in rows:
        chat = render_user_turn(tokenizer, row["body"]) + row["prefix"]
        row["ids"] = tokenizer.encode(chat, add_special_tokens=False)
    if len({tuple(r["ids"]) for r in rows}) != len(rows):
        raise ValueError("Duplicate prompts")
    for kind in ("scenario", "transfer"):
        ids = {r["ids"][-1] for r in rows if r["kind"] == kind}
        if len(ids) != 1:
            raise ValueError(("Mismatched final token", kind, ids))
    return rows


def batches(rows):
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["ids"]))
    result = []
    while order:
        n = 1
        while n < min(len(order), 16) and (n + 1) * len(rows[order[n]]["ids"]) <= 1664:
            n += 1
        result.append(order[:n])
        del order[:n]
    return result


def memmap(q, index, key):
    path = q / index[key]
    if path.resolve().parent != q.resolve():
        raise ValueError("Invalid shard")
    with path.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        if size > 5000000:
            raise ValueError("Header exceeds expected size")
        record = json.loads(f.read(size))[key]
    off, end = record["data_offsets"]
    shape = tuple(record["shape"])
    if (
        record["dtype"] != "BF16"
        or end - off != 2 * np.prod(shape)
        or end + 8 + size > path.stat().st_size
    ):
        raise ValueError("Bad BF16 storage")
    return np.memmap(path, dtype="<u2", mode="r", offset=off + 8 + size, shape=shape)


def guard(out):
    if (
        shutil.disk_usage("/").free < 1.65 * 2**30
        or shutil.disk_usage(out).free < 12 * 2**30
    ):
        raise RuntimeError("Disk reserve, resume after freeing space")
    if time.monotonic() - START > 3600:
        raise RuntimeError("Process cap reached, resume this directory")


def prepare(q, out):
    guard(out)
    inputs = [
        Path(__file__),
        BANK,
        Path(tc.__file__),
        Path(c.__file__),
        ROOT / "src/chameleon_active_design/threat_direction.py",
        ROOT / "src/chameleon_active_design/live_table.py",
        ROOT / "scripts/last_word/live_table.py",
        ROOT / "scripts/last_word/v3_common.py",
        q / "tokenizer.json",
        q / "tokenizer_config.json",
        q / "config.json",
        q / "model.safetensors.index.json",
    ]
    hashes = {
        str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else p.name: digest(p)
        for p in inputs
    }
    shards = {
        p.name: [p.stat().st_size, p.stat().st_mtime_ns]
        for p in q.glob("model-*.safetensors")
    }
    if len(shards) != 3:
        raise ValueError("Need three original shards")
    rows = prompts(q)
    manifest = dict(
        protocol="matched-threat-v1",
        hashes=hashes,
        shards=shards,
        rows=rows,
        batches=batches(rows),
        layers=list(tc.LAYERS),
        selector="validation standardized self interaction minus six controls, earliest tie",
    )
    path = out / "manifest.json"
    if path.exists():
        if load(path) != manifest:
            raise ValueError("Inputs changed since preparation")
    else:
        save(path, manifest)
    return manifest


def run(q, out, manifest):
    import mlx.core as mx
    from mlx_lm.models.qwen3 import TransformerBlock, ModelArgs, create_attention_mask

    if not mx.metal.is_available():
        raise RuntimeError("Metal unavailable")
    mx.set_cache_limit(128 * 1024**2)
    mx.set_memory_limit(3 * 1024**3)
    cfg = load(q / "config.json")
    args = ModelArgs.from_dict(cfg)
    if (
        args.hidden_size,
        args.num_hidden_layers,
        args.head_dim,
        args.num_attention_heads,
    ) != (WIDTH, 36, 128, 32):
        raise ValueError("Qwen layout")
    index = load(q / "model.safetensors.index.json")["weight_map"]
    all_rows, groups = manifest["rows"], manifest["batches"]
    embed = memmap(q, index, "model.embed_tokens.weight")
    if embed.shape != (151936, WIDTH):
        raise ValueError("Embedding shape")
    stamp = digest(out / "manifest.json")
    for start, last in STAGES:
        directory = out / f"stage-{last:02d}"
        directory.mkdir(exist_ok=True)
        previous = out / f"stage-{start - 1:02d}"
        status(out, "loading", blocks=[start, last], batches=len(groups))
        blocks = []
        for layer in range(start, last + 1):
            guard(out)
            block = TransformerBlock(args)
            stem = f"model.layers.{layer}."
            values = []
            for key in index:
                if key.startswith(stem):
                    a = memmap(q, index, key)
                    values.append(
                        (key[len(stem) :], mx.array(np.asarray(a)).view(mx.bfloat16))
                    )
            if len(values) != 11:
                raise ValueError(("Layer tensors", layer, len(values)))
            block.load_weights(values, strict=True)
            block.eval()
            mx.eval(block.parameters())
            blocks.append(block)
            del values, block

        def forward(buf):
            x = mx.array(buf).view(mx.bfloat16)
            mask = create_attention_mask(x, None)
            for block in blocks:
                x = block(x, mask=mask, cache=None)
            if x.dtype != mx.bfloat16:
                raise ValueError("Non-BF16 stage")
            return np.array(x.view(mx.uint16))

        taps = (
            np.empty((len(all_rows), WIDTH), dtype=np.uint16)
            if last in tc.LAYERS
            else None
        )
        for j, group in enumerate(groups):
            guard(out)
            lengths = [len(all_rows[k]["ids"]) for k in group]
            size = max(lengths)
            file = directory / f"{j:04d}.npy"
            receipt = file.with_suffix(".json")
            if file.exists() and receipt.exists():
                if load(receipt) != dict(
                    manifest=stamp, sha256=digest(file), group=group, last=last
                ):
                    raise ValueError("Checkpoint mismatch")
                y = np.load(file, allow_pickle=False)
            else:
                if start == 0:
                    ids = np.zeros((len(group), size), dtype=np.int32)
                    for i, k in enumerate(group):
                        ids[i, : lengths[i]] = all_rows[k]["ids"]
                    buf = embed[ids]
                else:
                    buf = np.load(previous / file.name, allow_pickle=False)
                if buf.shape != (len(group), size, WIDTH) or buf.dtype != np.uint16:
                    raise ValueError("Bad stage input")
                y = forward(buf)
                if not np.isfinite((y.astype(np.uint32) << 16).view(np.float32)).all():
                    raise ValueError("Nonfinite activation")
                # Independently run the shortest example alone, without right padding.
                if j in (0, len(groups) - 1):
                    solo = forward(buf[:1, : lengths[0]].copy())

                    def fp(b):
                        return (
                            (b.astype(np.uint32) << 16)
                            .view(np.float32)
                            .astype(np.float64)
                        )

                    a = fp(solo[0, -1])
                    b = fp(y[0, lengths[0] - 1])
                    rel = float(np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-12))
                    if not np.isfinite(rel) or rel > 0.03:
                        raise ValueError(("Batch check", last, j, rel))
                    save(
                        directory / f"sentinel-{j}.json",
                        dict(relative_l2=rel, layer=last, batch=j),
                    )
                tmp = file.with_suffix(".part")
                with tmp.open("wb") as f:
                    np.save(f, y, allow_pickle=False)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, file)
                save(
                    receipt,
                    dict(manifest=stamp, sha256=digest(file), group=group, last=last),
                )
            if taps is not None:
                for i, k in enumerate(group):
                    taps[k] = y[i, lengths[i] - 1]
            if j % 5 == 0 or j == len(groups) - 1:
                status(
                    out,
                    "collecting",
                    blocks=[start, last],
                    batches=len(groups),
                    done=j + 1,
                    peak_mib=int(mx.get_peak_memory() / 1024**2),
                )
        if taps is not None:
            path = out / f"post_{last:02d}.npy"
            with path.with_suffix(".part").open("wb") as f:
                np.save(
                    f,
                    (taps.astype(np.uint32) << 16).view(np.float32),
                    allow_pickle=False,
                )
                f.flush()
                os.fsync(f.fileno())
            os.replace(path.with_suffix(".part"), path)
            save(
                path.with_suffix(".json"),
                dict(manifest=stamp, sha256=digest(path), layer=last),
            )
        blocks.clear()
        del forward
        mx.clear_cache()
    status(out, "captured", rows=len(all_rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--enable-inference", action="store_true")
    p.add_argument("--prepare", action="store_true")
    args = p.parse_args()
    if args.enable_inference == args.prepare:
        p.error("Choose one of --prepare or --enable-inference")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    q = Path(os.environ["QWEN4"])
    lock = (out / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        status(out, "checking")
        manifest = prepare(q, out)
        status(
            out,
            "prepared",
            rows=len(manifest["rows"]),
            batches=len(manifest["batches"]),
        )
        if args.enable_inference:
            run(q, out, manifest)
    except BaseException:
        status(out, "stopped", error=traceback.format_exc()[-2400:])
        raise


if __name__ == "__main__":
    main()
