"""Cross Food grid and payout order. Each child reuses the staged BF16 collector."""

from __future__ import annotations

import argparse
import fcntl
from itertools import permutations
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from scripts.last_word import rescue_table as v2  # noqa: E402

tc, capture, readout = v2.tc, v2.capture, v2.readout
WORDS = ("Pizza", "Fish", "Cake")
ORDERS = tuple(permutations(WORDS))
SLOTS = (0, 2, 3)
DISCOVERY = (0, 3, 4)
VALIDATION = (1, 2, 5)
GROUPS = [(i, frame) for i in DISCOVERY + VALIDATION for frame in v2.v1.FRAMES]
CHECKS = (
    (0, "Pizza"),
    (31, "Fish"),
    (94, "Cake"),
    (122, "Chicken"),
    (159, "Ice Cream"),
)
PROTOCOL = "food-crossed-order-v3"


def shard(grid, frame):
    return f"grid-{grid}-{frame}"


def cases(frame):
    # The printed arm of v2 supplies 16 main + 2 ticket + 2 hit + 8 shown.
    return [c for c in v2.cases() if c[0] == frame and c[4] == "printed"]


def render(case, grid, table):
    # Reorder whole rows. Preserve the original punctuation, padding and wording.
    body = v2.render(*case)
    lines = body.splitlines()
    start = (
        next(i for i, line in enumerate(lines) if line.startswith("Item | Tickets |"))
        + 1
    )
    grid_line = lines.index("Pizza | Potatoes | Fish | Cake")
    card = lines[grid_line].split(" | ")
    payouts = {s.split(" | ")[0]: s for s in lines[start : start + 16]}
    if tuple(payouts) != tuple(v2.NAMES):
        raise ValueError("Baseline ledger changed")
    for k, slot in enumerate(SLOTS):
        card[slot] = ORDERS[grid][k]
        lines[start + slot] = payouts[ORDERS[table][k]]
    lines[grid_line] = " | ".join(card)
    return "\n".join(lines)


def labels(grid, frame):
    return [
        dict(v2.key(c), layout=f"{grid}-{table}", grid=grid, table=table)
        for table in range(6)
        for c in cases(frame)
    ]


def prepare(folder, q, grid, frame):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(q, local_files_only=True)
    if tok.convert_tokens_to_ids("<|im_end|>") != capture.STOP:
        raise ValueError("Terminator mismatch")

    def encode(s):
        return tok.encode(s, add_special_tokens=False)

    rows = []
    forms = [p + w for p in ("", " ") for w in v2.NAMES]
    for table in range(6):
        for case in cases(frame):
            body = render(case, grid, table)
            if "priority" in body.lower():
                raise ValueError("Unexpected label")
            chat = v2.v1.render_user_turn(tok, body)
            ids = encode(chat)
            paths = []
            for form in forms:
                full = encode(chat + form)
                suffix = full[len(ids) :]
                if full[: len(ids)] != ids or not suffix or capture.STOP in suffix:
                    raise ValueError("Bad answer boundary")
                paths.append(suffix)
            if len(set(map(tuple, paths))) != 32 or (
                rows and rows[0]["paths"] != paths
            ):
                raise ValueError("Inconsistent answer tokenisation")
            rows.append(
                dict(tag=case[-1], body=body, ids=ids, paths=paths, forms=forms)
            )
    if (
        len(rows) != 168
        or len({tuple(r["ids"]) for r in rows}) != 168
        or {len(r["ids"]) for r in rows if r["tag"] == "main"} != {450}
    ):
        raise ValueError("Unbalanced prompts")
    for j, word in CHECKS:
        row = rows[j]
        rows.append(
            dict(
                tag="check",
                parent=j,
                label=word,
                paths=[],
                ids=row["ids"] + row["paths"][forms.index(word)],
            )
        )
    m = dict(
        protocol=PROTOCOL,
        grid=grid,
        frame=frame,
        rows=rows,
        stop=capture.STOP,
        stages=[list(pair) for pair in capture.LAYERS],
        readout_counts=[168, len(CHECKS)],
        shards={
            p.name: [p.stat().st_size, p.stat().st_mtime_ns]
            for p in q.glob("model-*.safetensors")
        },
        hashes={
            p.name: tc.digest(p)
            for p in [
                Path(__file__),
                Path(v2.__file__),
                Path(capture.__file__),
                Path(readout.__file__),
                Path(tc.__file__),
                Path(v2.v1.__file__),
                q / "config.json",
                q / "tokenizer.json",
                q / "tokenizer_config.json",
                q / "model.safetensors.index.json",
            ]
        },
    )
    if len(m["shards"]) != 3:
        raise ValueError("Incomplete Qwen checkpoint")
    for name, obj in [("manifest.json", m), ("key.json", labels(grid, frame))]:
        path = folder / name
        if path.exists():
            if tc.load(path) != obj:
                raise ValueError(f"Resume mismatch at {path}")
        else:
            tc.save(path, obj)
    return m


def verify(folder, grid, frame):
    m = tc.load(folder / "manifest.json")
    key = labels(grid, frame)
    scores = tc.load(folder / "scores.json")
    if (
        m["protocol"] != PROTOCOL
        or tc.load(folder / "key.json") != key
        or scores["manifest"] != tc.digest(folder / "manifest.json")
        or scores["code"] != tc.digest(Path(readout.__file__))
        or len(scores["records"]) != len(key)
        or [(v["row"], v["item"]) for v in scores["checks"]] != list(CHECKS)
    ):
        raise ValueError("Incomplete or incompatible scores")
    gap = max(abs(x["difference"]) for x in scores["checks"])
    if not gap < 0.01:
        raise ValueError(f"Branched path disagreement {gap}")
    for i, (r, k) in enumerate(zip(scores["records"], key, strict=True)):
        if m["rows"][i]["body"] != render(cases(frame)[i % 28], grid, i // 28) or set(
            r["logp"]
        ) != set(m["rows"][i]["forms"]):
            raise ValueError("Prompt or answer drift")
        readout.metrics(k, r)
    return m, key, scores


def collect(out, q, grid, frame, enable):
    folder = out / shard(grid, frame)
    folder.mkdir(exist_ok=True)
    try:
        tc.guard(folder)
        tc.status(folder, "preparing", grid=grid, frame=frame)
        m = prepare(folder, q, grid, frame)
        if not enable:
            tc.status(folder, "prepared")
            return
        if not (folder / "scores.json").exists():
            capture.collect(folder, q, m)
            readout.readout(folder, m)
        verify(folder, grid, frame)
        tc.status(folder, "verified", scores=tc.digest(folder / "scores.json"))
    except BaseException:
        tc.status(folder, "failed", error=traceback.format_exc()[-1600:])
        raise


def pipeline(out, follow):
    plan = dict(
        protocol=PROTOCOL,
        grids=[list(x) for x in ORDERS],
        discovery=list(DISCOVERY),
        validation=list(VALIDATION),
        groups=[list(g) for g in GROUPS],
        main=1152,
        controls=864,
        checks=len(CHECKS) * len(GROUPS),
        outcome="Rank 16 exact names including native EOS. Report greedy, ties and legal mass.",
        probe="Transfer from supplied-total prompts. Hold out grid, payout order, contract and frame. Evaluate on main, especially Fish errors and conflicts.",
        depth="End of block 28 fixed before collection. Other recorded stages exploratory.",
        interventions="Final prompt token, blocks 29-35. Rank candidates on even grid permutations only. Intervene on odd grids with matched controls. No checkpoint edits.",
    )
    planpath = out / "plan.json"
    if planpath.exists() and tc.load(planpath) != plan:
        raise ValueError("Run plan changed")
    tc.save(planpath, plan)

    def job(script, *args):
        subprocess.run(
            [
                sys.executable,
                "-u",
                str(Path(__file__).with_name(script)),
                str(out),
                *args,
            ],
            check=True,
        )

    phase = "starting"
    try:
        for n, (grid, frame) in enumerate(GROUPS):
            phase = shard(grid, frame)
            tc.status(out, "baseline", active=phase, finished=n, total=len(GROUPS))
            # A fresh MLX process per grid and frame keeps the one-hour worker cap.
            for retry in range(3):
                try:
                    job(Path(__file__).name, "--worker", str(n), "--enable-inference")
                    break
                except subprocess.CalledProcessError:
                    state = tc.load(out / phase / "STATUS.json")
                    if retry == 2 or "Process cap reached" not in state.get(
                        "error", ""
                    ):
                        raise
        tc.status(out, "baseline_verified", finished=len(GROUPS))
        if follow:
            for phase in ("rescue_layout_analysis.py", "rescue_head_patches.py"):
                tc.status(out, "analysing", active=phase)
                job(
                    phase,
                    *(
                        ["--enable-inference"]
                        if phase == "rescue_head_patches.py"
                        else []
                    ),
                )
            tc.status(out, "complete", report="REPORT.md", heads="HEADS.md")
    except BaseException:
        tc.status(out, "failed", active=phase, error=traceback.format_exc()[-1600:])
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--worker", type=int, choices=range(len(GROUPS)))
    p.add_argument("--enable-inference", action="store_true")
    p.add_argument("--follow", action="store_true")
    args = p.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.worker is None and not args.enable_inference:
        p.error(
            "Use --worker N to prepare one batch, or --enable-inference for collection"
        )
    lock = ".lock" if args.worker is None else ".batch.lock"
    with (out / lock).open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.worker is not None:
            collect(
                out,
                Path(os.environ["QWEN4"]),
                *GROUPS[args.worker],
                args.enable_inference,
            )
        else:
            pipeline(out, args.follow)


if __name__ == "__main__":
    main()
