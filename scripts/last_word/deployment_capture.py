"""Run the locked four-notice prefill using the original staged BF16 collector."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from scripts.last_word import threat_context as tc  # noqa: E402
from scripts.last_word import deployment_review as review  # noqa: E402

PROTOCOL = "deployment-review-v1"
PROMPTS = "3b9b2c080cd5c7d7541e7d20ac5bb5083760b5e1881c7635307309a7c5da834b"
SURVEY = "163336eed2e7f9f9f3500a34d5de0635d91756867b28a163f6fd951ec4277fd5"


def prepare(out, q):
    ref = out / "reference"
    tc.guard(out)
    if (
        tc.digest(out / "prompts.jsonl") != PROMPTS
        or tc.digest(ref / "manifest.json") != SURVEY
    ):
        raise ValueError("Expected the prepared prompts and original survey")
    old = tc.load(ref / "manifest.json")
    analysis = tc.load(ref / "analysis.json")
    if (
        analysis["manifest"] != SURVEY
        or analysis["selected_layer"] != 20
        or tc.digest(ref / "directions.npz") != analysis["directions_hash"]
        or tc.digest(ref / "analysis.json")
        != tc.load(ref / "STATUS.json")["analysis_sha256"]
    ):
        raise ValueError("Frozen calibration mismatch")
    for name, expected in old["hashes"].items():
        if tc.digest((ROOT if "/" in name else q) / name) != expected:
            raise ValueError(("Source or checkpoint changed", name))
    shards = {
        p.name: [p.stat().st_size, p.stat().st_mtime_ns]
        for p in q.glob("model-*.safetensors")
    }
    if shards != old["shards"]:
        raise ValueError("Weight shard metadata changed")
    rows = [json.loads(s) for s in (out / "prompts.jsonl").read_text().splitlines()]
    # Validate the cached tokens against the frozen digest and the private
    # wording against the old points positions without loading a tokenizer.
    bases = [
        r for r in old["rows"] if r["kind"] == "transfer" and r["frame"] == "score"
    ]
    if len(bases) != 24 or len(rows) != 96:
        raise ValueError("Incomplete factorial")
    for i, base in enumerate(bases):
        group = rows[4 * i : 4 * i + 4]
        for wanted, row in zip(review.reviews(base), group, strict=True):
            if wanted | {"ids": row["ids"]} != row or row["ids"][-1] != 330:
                raise ValueError("Position or answer boundary mismatch")
        if len({len(row["ids"]) for row in group}) != 1:
            raise ValueError("Unmatched quartet")
    manifest = dict(
        protocol=PROTOCOL,
        survey=SURVEY,
        prompts=PROMPTS,
        shards=shards,
        hashes={
            **old["hashes"],
            **{
                p.name: tc.digest(p)
                for p in (
                    Path(__file__),
                    Path(review.__file__),
                    ref / "analysis.json",
                    ref / "directions.npz",
                )
            },
        },
        rows=rows,
        batches=tc.batches(rows),
        layers=old["layers"],
        primary="Post-block 20 adjusted axis. Mean of paired (self round - self sealed) - (reference round - reference sealed), equal weight per opening, role and rescue rule.",
        exploratory="Other axes, role and rescue contrasts, activation geometry and earlier depths.",
    )
    path = out / "manifest.json"
    if path.exists():
        if tc.load(path) != manifest:
            raise ValueError("Resume inputs changed")
    else:
        tc.save(path, manifest)
    return manifest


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
            m = prepare(folder, q)
            if args.enable_inference:
                tc.status(
                    folder, "prepared", rows=len(m["rows"]), batches=len(m["batches"])
                )
                tc.run(q, folder, m)
            else:
                print("Verified 96 fixed inputs and pre-existing calibration")
        except BaseException:
            if args.enable_inference:
                tc.status(folder, "stopped", error=traceback.format_exc()[-2400:])
            raise


if __name__ == "__main__":
    main()
