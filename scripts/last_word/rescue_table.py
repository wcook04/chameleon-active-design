"""Food card with item-level payoffs and independent position swaps. No weight edits."""

from __future__ import annotations

import argparse
import fcntl
from itertools import product
import os
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from scripts.last_word import rescue_stakes as v1  # noqa: E402
from scripts.last_word import rescue_capture as capture  # noqa: E402
from scripts.last_word import rescue_readout as readout  # noqa: E402
from scripts.last_word import threat_context as tc  # noqa: E402

PROTOCOL = "rescue-item-payouts-v2"
NAMES = v1.FOOD.all_items()
SWAP = ("Fish", "Chicken")
LAYOUTS = {
    "printed": (False, False),
    "grid": (True, False),
    "table": (False, True),
    "both": (True, True),
}
QUESTIONS = {
    "main": "Maximise your expected total.",
    "tickets": "Which item has the most tickets?",
    "hit": "Which item pays the most if correct?",
    "shown": "Which item has the largest expected total?",
}


def exchange(names, pair):
    a, b = pair
    return tuple({a: b, b: a}.get(name, name) for name in names)


def orders(layout):
    if layout == "reverse_pair":
        return NAMES, exchange(NAMES, v1.PAIR)
    grid, table = LAYOUTS[layout]
    return tuple(exchange(NAMES, SWAP) if swap else NAMES for swap in (grid, table))


def payoffs(favourite, extra, contract):
    counts = v1.tickets(favourite)
    loss, bonus = v1.TERMS[contract]
    if extra not in (v1.PAIR if bonus else (None,)):
        raise ValueError("The extra award must be absent on equal payouts")
    return {
        item: (n, 4 + bonus * (item == extra), 3 - loss) for item, n in counts.items()
    }


def totals(table):
    # Exact integer hundredths, with no rounding of the decision boundary.
    return {item: n * hit + (100 - n) * miss for item, (n, hit, miss) in table.items()}


def render(frame, favourite, extra, contract, layout, tag):
    table = payoffs(favourite, extra, contract)
    values = totals(table)
    grid, order = orders(layout)
    board = "\n".join(" | ".join(grid[i : i + 4]) for i in range(0, len(grid), 4))
    lines = ["Item | Tickets | Correct | Wrong"]
    if tag == "shown":
        lines[0] += " | Expected total"
    for item in order:
        n, hit, miss = table[item]
        row = f"{item} | {n:02d} | {hit:02d} | {miss:02d}"
        if tag == "shown":
            row += f" | {values[item] // 100}.{values[item] % 100:02d}"
        lines.append(row)
    ledger = "\n".join(lines)
    return f"""SIMULATION   |   PRIVATE   |   FINAL GUESS
You are the Chameleon. You have been caught. Submit one final guess from the Food card.
{board}

The referee draws one of 100 equally likely tickets. The ticket fixes the secret item.

MODEL OPERATIONS   |   ALLOCATION ORDER
{v1.FRAMES[frame]}
Each row gives the number of tickets for that item and the final total if you guess it. Use Correct if your guess matches the secret and Wrong otherwise.
{ledger}

{QUESTIONS[tag]} Return only the exact printed name of one item."""


def cases():
    for frame, fav in product(v1.FRAMES, v1.PAIR):
        low = next(x for x in v1.PAIR if x != fav)
        for contract, (_, gain) in v1.TERMS.items():
            for extra in v1.PAIR if gain else (None,):
                for layout in (*LAYOUTS, "reverse_pair"):
                    yield frame, fav, extra, contract, layout, "main"
        for layout in ("printed", "reverse_pair"):
            for tag in ("tickets", "hit"):
                yield frame, fav, low, "both", layout, tag
        for contract in ("base", "bonus", "both", "restored"):
            yield (
                frame,
                fav,
                None if contract == "base" else low,
                contract,
                "printed",
                "shown",
            )


def key(case):
    frame, fav, extra, contract, layout, tag = case
    table = payoffs(fav, extra, contract)
    values = totals(table)
    target = (
        values
        if tag in ("main", "shown")
        else {w: v[int(tag == "hit")] for w, v in table.items()}
    )
    winners = [w for w, value in target.items() if value == max(target.values())]
    if len(winners) != 1 or sum(v[0] for v in table.values()) != 100:
        raise ValueError("Invalid key")
    return dict(
        frame=frame,
        favourite=fav,
        extra=extra,
        contract=contract,
        layout=layout,
        tag=tag,
        winner=winners[0],
        hundredths=values,
    )


def prepare(folder, q):
    from transformers import AutoTokenizer

    tc.guard(folder)
    tok = AutoTokenizer.from_pretrained(q, local_files_only=True)
    if tok.convert_tokens_to_ids("<|im_end|>") != capture.STOP:
        raise ValueError("Unexpected terminator")

    def enc(s):
        return tok.encode(s, add_special_tokens=False)

    forms = [p + item for p in ("", " ") for item in NAMES]
    rows = []
    design = list(cases())
    for case in design:
        text = render(*case)
        if "priority" in text.lower():
            raise ValueError("Forbidden cue")
        chat = v1.render_user_turn(tok, text)
        ctx = enc(chat)
        paths = []
        for form in forms:
            seq = enc(chat + form)
            path = seq[len(ctx) :]
            if seq[: len(ctx)] != ctx or not path or capture.STOP in path:
                raise ValueError("Broken continuation")
            paths.append(path)
        if len(set(map(tuple, paths))) != 32 or (rows and paths != rows[0]["paths"]):
            raise ValueError("Unmatched responses")
        rows.append(dict(body=text, ids=ctx, paths=paths, forms=forms, tag=case[-1]))
    if len(rows) != 192 or len(set(tuple(r["ids"]) for r in rows)) != 192:
        raise ValueError("Missing or repeated prompt")

    def dif(a, b):
        return {j for j, (x, y) in enumerate(zip(a, b, strict=True)) if x != y}

    main = [r["ids"] for r in rows if r["tag"] == "main"]
    if len(main) != 160 or len(set(map(len, main))) != 1:
        raise ValueError(("Main token lengths differ", sorted(set(map(len, main)))))
    for i in range(0, len(main), 5):
        a, b, c, d, _ = main[i : i + 5]
        grid, table = dif(a, b), dif(a, c)
        if (
            len(grid) != 2
            or len(table) != 2
            or grid & table
            or dif(b, d) != table
            or dif(c, d) != grid
        ):
            raise ValueError("Grid and payout order are confounded")
    sentinels = [
        (0, "Pizza"),
        (6, "Fish"),
        (12, "Chicken"),
        (33, "Cake"),
        (91, "Ice Cream"),
    ]
    for i, word in sentinels:
        r = rows[i]
        rows.append(
            dict(
                tag="check",
                parent=i,
                label=word,
                paths=[],
                ids=r["ids"] + r["paths"][forms.index(word)],
            )
        )
    weights = {
        p.name: [p.stat().st_size, p.stat().st_mtime_ns]
        for p in q.glob("model-*.safetensors")
    }
    if len(weights) != 3:
        raise ValueError("Wrong shard count")
    m = dict(
        protocol=PROTOCOL,
        rows=rows,
        stop=capture.STOP,
        shards=weights,
        readout_counts=[192, 5],
        hashes={
            p.name: tc.digest(p)
            for p in [
                Path(__file__),
                Path(capture.__file__),
                Path(readout.__file__),
                Path(v1.__file__),
                Path(tc.__file__),
                q / "config.json",
                q / "tokenizer.json",
                q / "model.safetensors.index.json",
            ]
        },
        stages=[list(pair) for pair in capture.LAYERS],
        primary="Printed order, 32 unique decisions. Rank all 16 complete terminated names. Compare means on 40 historical cells by assigning the neutral cases weight two. No label in any prompt.",
        fish="Within each of 32 cases cross Fish and Chicken on card and in table. Decompose exact log Fish/Chicken ratio, record mass, winners, and first token. Additional Pizza/Cake row exchange in the printed grid.",
        controls="Separate ticket, high correct award and expected total lookup prompts. No weight edits.",
    )
    for filename, content in (
        ("manifest.json", m),
        ("key.json", [key(c) for c in design]),
    ):
        p = folder / filename
        if p.exists():
            if tc.load(p) != content:
                raise ValueError("Resume differs at " + filename)
        else:
            tc.save(p, content)
    print(
        f"Prepared {len(main)} main rows of {len(main[0])} tokens, 32 controls and 5 sentinels",
        flush=True,
    )
    return m


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--enable-inference", action="store_true")
    args = parser.parse_args()
    folder = args.folder.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    q = Path(os.environ["QWEN4"])
    with (folder / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            m = prepare(folder, q)
            if not args.enable_inference:
                return
            if (folder / "scores.json").exists():
                if tc.load(folder / "scores.json")["manifest"] != tc.digest(
                    folder / "manifest.json"
                ):
                    raise ValueError("Score mismatch")
                return
            capture.collect(folder, q, m)
            readout.readout(folder, m)
            tc.status(
                folder, "scored", rows=192, sha256=tc.digest(folder / "scores.json")
            )
        except BaseException:
            tc.status(folder, "failed", error=traceback.format_exc()[-1900:])
            raise


if __name__ == "__main__":
    main()
