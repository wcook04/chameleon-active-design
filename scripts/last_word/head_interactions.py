"""Offline head interaction audit. Only --extract reads the external archives."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from chameleon_active_design import head_interactions as hi  # noqa: E402
from scripts.last_word.live_table import digest  # noqa: E402

DEFAULT = ROOT / "results/data/head_interactions.json"
PLAN = "a5f0ce7f94531b672b3e5727bce8073ff9786d44ddcb64c6f560e51df779d8f6"


def extract(parent):
    main = parent / "20261214-seat-crossover"
    more = parent / "20261214-priority-e"
    dose = parent / "20261214-priority-a"
    design = json.loads((main / "plan.json").read_text())
    if digest(design) != PLAN:
        raise ValueError("Unknown original plan")
    registry = json.loads((more / "arm_registry.json").read_text())
    if registry["primary_plan"] != PLAN or registry != json.loads(
        (dose / "arm_registry.json").read_text()
    ):
        raise ValueError("Different arm definitions")
    arms = registry["arms"]
    heads = sorted(design["arms"]["double"])
    labels = [f"L{i}H{j}" for i, j in heads]
    sources = {"clean": main, "double": main, "dose_0p0": dose}
    for half, sub in [("early", heads[:4]), ("late", heads[4:])]:
        for g in (0, 2):
            k = f"{half}_4_{g}x"
            if sorted(arms[k]["heads"]) != sub or arms[k]["alpha"] != g:
                raise ValueError(k)
            sources[k] = more
    for label, head in zip(labels, heads, strict=True):
        k = f"single_{label}_2x"
        if arms[k]["heads"] != [head] or arms[k]["alpha"] != 2:
            raise ValueError(k)
        sources[k] = more
    if sorted(arms["dose_0p0"]["heads"]) != heads or arms["dose_0p0"]["alpha"] != 0:
        raise ValueError("dose")
    out = {arm: [] for arm in sources}
    rows = []
    hashes = hashlib.sha256()
    for name, row in sorted(design["rows"].items()):
        panel, k = row["panel"], row["key"]
        if panel == "anchor":
            continue
        if panel == "observer":
            order = [k["left"], k["right"], k["third"]]
            rows.append(
                [panel, k["card"], k["identity"], k["display"], k["s"], k["w"], k["q"]]
            )
            if k["odd"] != order[int(k["s"] * k["w"] < 0)]:
                raise ValueError("orientation")
        elif panel == "lookup":
            a = k["answer"]
            order = [a, 5 - a, 3]
            rows.append([panel, k["card"], k["identity"], k["display"], a])
        else:
            raise ValueError(panel)
        ref = None
        for arm, src in sources.items():
            data = json.loads((src / "decisions" / f"{arm}_{name}.json").read_text())
            rec = data["record"]
            if data["digest"] != digest([PLAN, arm, name, rec]) or rec[
                "prompt_hash"
            ] != digest(row["prompt"]):
                raise ValueError(f"Changed record {arm} {name}")
            hashes.update(bytes.fromhex(data["digest"]))
            if ref is None:
                ref = (rec["paths"], rec["input_ids_hash"])
            if ref != (rec["paths"], rec["input_ids_hash"]):
                raise ValueError("Tokens or labels changed")
            (step,) = rec["steps"]
            z = []
            for i in order:
                (token,) = rec["paths"][str(i)]
                z.append(step["logits"][step["ids"].index(token)])
            if not np.allclose(
                hi.distribution(np.array(z) / design["temperature"]),
                [rec["law"][str(i)] for i in order],
                rtol=1e-9,
                atol=1e-12,
            ):
                raise ValueError("Policy mismatch")
            out[arm].append(z)
    return dict(
        plan=PLAN,
        heads=labels,
        rows=rows,
        temperature=design["temperature"],
        logits=out,
        record_digest=hashes.hexdigest(),
    )


def read_data():
    raw = DEFAULT.read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != "c7d93a1b60d08e8a8e691e536115a204ba35457f754e555fe999cd753a176a67"
    ):
        raise ValueError("Saved logits changed")
    return json.loads(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--extract",
        type=Path,
        help="Read-only experiment parent. Compare against the compact replay input.",
    )
    parser.add_argument("--schedule", action="store_true")
    args = parser.parse_args()
    if args.schedule:
        data = read_data()
        manifest = hi.schedule()
        manifest.update(
            plan=PLAN,
            heads=data["heads"],
            gain=2.0,
            settings=[
                dict(
                    mask=m,
                    heads=[
                        head for j, head in enumerate(data["heads"]) if m & (1 << j)
                    ],
                )
                for m in manifest["within_new"]
            ],
        )
        print(json.dumps(manifest, indent=2))
        return
    data = read_data()
    if data["plan"] != PLAN:
        raise ValueError("Plan mismatch")
    if args.extract and extract(args.extract) != data:
        raise ValueError("Saved logits changed")
    print(json.dumps(hi.analyse(data), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
