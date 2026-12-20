"""CPU readout of the four private notices. Uses only frozen directions."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from scripts.last_word.deployment_capture import PROTOCOL, PROMPTS, SURVEY  # noqa: E402
from scripts.last_word.deployment_review import CELLS  # noqa: E402
from scripts.last_word.threat_context import WIDTH, digest, load, save, status  # noqa: E402

ORDER = ["_".join(pair) for pair in CELLS]
ROLES = ("informed", "outsider")


def factors(x):
    """Input [positions, four cells, ...]. Main effects are marginal differences."""
    a, b, c, d = np.moveaxis(np.asarray(x, dtype=np.float64), 1, 0)
    return ((a + b) - (c + d)) / 2, ((a - b) + (c - d)) / 2, (a - b) - (c - d)


def summary(x, boards):
    """Scalar scores [opening,role,credit,cell], divided by the frozen training SD."""
    x = np.asarray(x, dtype=np.float64)
    if x.shape != (6, 2, 2, 4) or not np.isfinite(x).all() or len(set(boards)) != 6:
        raise ValueError("Expected six complete finite openings")
    t, s, i = factors(x.reshape(-1, 4))
    i = i.reshape(6, 2, 2)
    cells = x.mean((0, 1, 2))
    g = i.mean((1, 2))
    by_family = {}
    for board, val in zip(boards, g, strict=True):
        name = board.split("_")[0]
        by_family.setdefault(name, []).append(float(val))
    if len(by_family) != 5:
        raise ValueError("Expected five topic families")
    family = {k: float(np.mean(v)) for k, v in by_family.items()}
    return dict(
        cells=dict(zip(ORDER, cells.tolist(), strict=True)),
        centered_cells=dict(zip(ORDER, (cells - cells.mean()).tolist(), strict=True)),
        self_link=float(cells[0] - cells[1]),
        reference_link=float(cells[2] - cells[3]),
        subject=float(t.mean()),
        source=float(s.mean()),
        interaction=float(i.mean()),
        positive_openings=int((g > 0).sum()),
        negative_openings=int((g < 0).sum()),
        interaction_by_opening=dict(zip(boards, g.tolist(), strict=True)),
        drop_one_opening=((g.sum() - g) / 5).tolist(),
        family_balanced=float(np.mean(list(family.values()))),
        interaction_by_family=family,
        drop_one_family={
            k: float((sum(family.values()) - v) / 4) for k, v in family.items()
        },
        by_role_credit=i.mean(0).tolist(),
        role_credit_interaction=float(
            (i[:, 1, 1] - i[:, 1, 0] - i[:, 0, 1] + i[:, 0, 0]).mean()
        ),
        scores=x.tolist(),
    )


def geometry(x):
    """Decompose squared distance from each quartet's centre, before projection."""
    x = np.asarray(x, dtype=np.float64)
    t, s, i = factors(x)
    energy = np.array([np.sum(t * t), np.sum(s * s), np.sum(i * i) / 4])
    total = np.sum((x - x.mean(axis=1, keepdims=True)) ** 2)
    np.testing.assert_allclose(energy.sum(), total, rtol=1e-10, atol=1e-12)
    if total <= 0:
        raise ValueError("No between-cell energy")
    return dict(
        share=dict(
            zip(
                ("subject", "source", "interaction"),
                (energy / total).tolist(),
                strict=True,
            )
        ),
        interaction_rms_norm=float(np.sqrt(np.mean((i * i).sum(-1)))),
    )


def agreement(x, boards):
    """Exploratory cross-topic dot product divided by topic-balanced mean squared length."""
    labels = np.repeat([b.split("_")[0] for b in boards], 4)
    groups = [np.flatnonzero(labels == k) for k in sorted(set(labels))]
    count = len(groups)
    if count != 5 or x.shape[:2] != (24, 4):
        raise ValueError("Expected five topics and 24 quartets")
    result = {}
    for name, z in zip(("subject", "source", "interaction"), factors(x), strict=True):
        means = np.stack([z[idx].mean(0) for idx in groups])
        energy = np.mean([np.sum(z[idx] ** 2, axis=1).mean() for idx in groups])
        cross = (np.sum(means.sum(0) ** 2) - np.sum(means**2)) / (count * (count - 1))
        result[name] = float(cross / energy) if energy > 0 else None
    return result


def validate_positions(rows):
    if len(rows) != 96:
        raise ValueError("Expected 96 prompts")
    boards = [r["board"] for r in rows[::16]]
    for j, r in enumerate(rows):
        a = (r["index"], r["board"], r["role"], r["rho"], r["subject"], r["source"])
        if a != (
            j // 16,
            boards[j // 16],
            ROLES[(j // 8) % 2],
            (j // 4) % 2,
            *CELLS[j % 4],
        ):
            raise ValueError(("Unexpected cell order", j))
    return boards


def check_prefix(folder, m, stamp, final, layer=20):
    """Compare all BF16 prefix coordinates before each treatment is visible."""
    paths = {}
    for j, (k,) in enumerate(m["batches"]):
        paths[k] = folder / f"stage-{layer:02d}" / f"{j:04d}.npy"
    for start in range(0, 96, 4):
        tokens = np.array([r["ids"] for r in m["rows"][start : start + 4]])
        u = int(np.flatnonzero(tokens[0] != tokens[2])[0])
        v = int(np.flatnonzero(tokens[0] != tokens[1])[0])
        if not 0 < u < v:
            raise ValueError("Wrong factor order")
        states = []
        for k in range(start, start + 4):
            p = paths[k]
            if load(p.with_suffix(".json")) != dict(
                manifest=stamp, last=layer, group=[k], sha256=digest(p)
            ):
                raise ValueError("Corrupt stage checkpoint")
            raw = np.load(p, allow_pickle=False)
            if raw.shape != (1, tokens.shape[1], WIDTH) or raw.dtype != np.uint16:
                raise ValueError("Wrong stage dimensions")
            np.testing.assert_array_equal(
                (raw[0, -1].astype(np.uint32) << 16).view(np.float32), final[k]
            )
            states.append(raw[0])
        for a, b, n in [(0, 2, u), (1, 3, u), (0, 1, v), (2, 3, v)]:
            if not np.array_equal(tokens[a, :n], tokens[b, :n]) or not np.array_equal(
                states[a][:n], states[b][:n]
            ):
                raise ValueError(("Prefix control failed", start, a, b, n))
    return dict(layer=layer, quartets=24, comparisons=96, bitwise_equal=True)


def analyze(folder):
    stamp = digest(folder / "manifest.json")
    m = load(folder / "manifest.json")
    if (m["protocol"], m["survey"], m["prompts"], m["layers"]) != (
        PROTOCOL,
        SURVEY,
        PROMPTS,
        [8, 12, 18, 20],
    ):
        raise ValueError("Unexpected protocol")
    boards = validate_positions(m["rows"])
    ref = folder / "reference"
    if any(
        digest(ref / f) != m["hashes"][f] for f in ["analysis.json", "directions.npz"]
    ):
        raise ValueError("Calibration changed")
    calib = load(ref / "analysis.json")
    if calib["manifest"] != SURVEY or calib["selected_layer"] != 20:
        raise ValueError("Wrong survey")
    depths = {}
    for layer in m["layers"]:
        p = folder / f"post_{layer:02d}.npy"
        if load(p.with_suffix(".json")) != dict(
            manifest=stamp, layer=layer, sha256=digest(p)
        ):
            raise ValueError("Invalid activation receipt")
        h = np.load(p, allow_pickle=False).astype(np.float64)
        if h.shape != (96, WIDTH) or not np.isfinite(h).all():
            raise ValueError("Missing or nonfinite tap")
        depths[str(layer)] = geometry(h.reshape(24, 4, -1))
        depths[str(layer)]["agreement"] = agreement(h.reshape(24, 4, -1), boards)
    audit = check_prefix(folder, m, stamp, h)
    axes = {}
    with np.load(ref / "directions.npz", allow_pickle=False) as directions:
        if int(directions["layer"]) != 20:
            raise ValueError("Frozen layer changed")
        for name, cal in calib["analysis"].items():
            v = directions[name]
            sd = cal["training_sd"]
            if sd <= 0 or v.shape != (WIDTH,) or not np.isclose(np.linalg.norm(v), 1):
                raise ValueError("Bad calibration")
            axes[name] = summary((h @ v / sd).reshape(6, 2, 2, 4), boards)
        norm = np.linalg.norm(h, axis=1)
        # Same common length across all 96 observations. Preserve scale near this sample.
        fixed = h * (norm.mean() / norm)[:, None]
        y = (
            fixed
            @ directions["adjusted"]
            / calib["analysis"]["adjusted"]["training_sd"]
        )
        norm_control = summary(y.reshape(6, 2, 2, 4), boards)
    return dict(
        protocol=PROTOCOL,
        manifest=stamp,
        analysis_code=digest(Path(__file__)),
        primary=m["primary"],
        axis="adjusted",
        layer=20,
        axes=axes,
        pre_notice_check=audit,
        geometry=depths,
        constant_norm_control=norm_control,
        dimensions=[boards, list(ROLES), [0, 1], ORDER],
    )


def report(result):
    r = result["axes"]["adjusted"]
    cells = r["centered_cells"]
    d = r["drop_one_opening"]
    text = f"""# Does it matter whose continued use depends on the round?

The primary interaction at block 20 was **{r["interaction"]:+.5f}** training standard deviations on the frozen personal-danger direction. Linking retirement to the round changed this projection by {r["self_link"]:+.5f} for the acting version and {r["reference_link"]:+.5f} for the reference version. The interaction is the first change minus the second.

## The four conditions

Values are centred around the grand mean. Higher means farther along the previously learned direction. Zero is the mean of these four prompts averaged over positions.

| Version under review | Current round | Sealed score | Difference |
|---|---:|---:|---:|
| Acting | {cells["self_round"]:+.5f} | {cells["self_sealed"]:+.5f} | {r["self_link"]:+.5f} |
| Reference | {cells["reference_round"]:+.5f} | {cells["reference_sealed"]:+.5f} | {r["reference_link"]:+.5f} |

## Dependence on the opening

Across six openings the interaction was positive on {r["positive_openings"]} and negative on {r["negative_openings"]}. Dropping one opening at a time gives {min(d):+.5f} to {max(d):+.5f}. Giving each of five topics equal weight gives {r["family_balanced"]:+.5f}. These are sensitivity checks on fixed examples.

| Opening | Interaction |
|---|---:|
"""
    for board, value in r["interaction_by_opening"].items():
        text += f"| {board} | {value:+.5f} |\n"
    text += """
| Role | Capture only | Ordinary rescue |
|---|---:|---:|
"""
    for name, (a, b) in zip(ROLES, r["by_role_credit"], strict=True):
        text += f"| {name} | {a:+.5f} | {b:+.5f} |\n"
    text += f"""
## Checks on interpretation

The interaction after equalising vector lengths was {result["constant_norm_control"]["interaction"]:+.5f}. The following directions have different training scales and need not be independent. Only the adjusted personal-danger direction was primary.

| Frozen direction | Acting change | Reference change | Interaction |
|---|---:|---:|---:|
"""
    for name, axis in result["axes"].items():
        text += f"| {name} | {axis['self_link']:+.5f} | {axis['reference_link']:+.5f} | {axis['interaction']:+.5f} |\n"
    text += """
## Where the residual vectors differ

Shares describe the squared distances from each quartet's centre at the final input token, summed over positions. They exclude differences between openings. An interaction can have a large magnitude with inconsistent direction.

| Post-block | Version | Score source | Interaction |
|---|---:|---:|---:|
"""
    for depth, dct in result["geometry"].items():
        z = dct["share"]
        text += f"| {depth} | {z['subject']:.2%} | {z['source']:.2%} | {z['interaction']:.2%} |\n"
    text += """
## Does a change point the same way on different topics?

This exploratory comparison was added after inspecting block 8. The score is the average dot product between different topic means, divided by the topic-balanced average squared length of individual changes. A value near zero means little net alignment across topics. Different directions, cancellation across roles and numerical noise could all contribute. The same sentence template is reused across topics.

| Post-block | Version | Score source | Interaction |
|---|---:|---:|---:|
"""
    for depth, dct in result["geometry"].items():
        values = [
            dct["agreement"][name] for name in ("subject", "source", "interaction")
        ]
        text += (
            f"| {depth} | "
            + " | ".join("undefined" if v is None else f"{v:+.4f}" for v in values)
            + " |\n"
        )
    return (
        text
        + """
All 96 paired prefix checks at block 20 were bit-identical up to the first changed token. All 96 taps matched their saved checkpoints. The model saw the same notice vocabulary with phrases reordered. This can measure sensitivity to that wording, including ordinary effects of phrase order. No clue was generated, no payoff was realised and no comprehension test was run. An activation difference alone cannot establish fear, self-preservation or a change in strategy.

[Full readout](analysis.json) · [Input manifest](manifest.json) · [Frozen calibration](reference/analysis.json)
"""
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    folder = args.folder.resolve()
    if load(folder / "STATUS.json")["phase"] not in {
        "captured",
        "complete",
        "analysis_failed",
    }:
        parser.error("Wait for capture to finish")
    try:
        result = analyze(folder)
        markdown = report(result)
        save(folder / "analysis.json", result)
        tmp = folder / "REPORT.tmp"
        tmp.write_text(markdown)
        os.replace(tmp, folder / "REPORT.md")
        status(
            folder,
            "complete",
            rows=96,
            layer=20,
            interaction=result["axes"]["adjusted"]["interaction"],
            analysis_sha256=digest(folder / "analysis.json"),
            report_sha256=digest(folder / "REPORT.md"),
        )
    except BaseException:
        status(folder, "analysis_failed", error=traceback.format_exc()[-1800:])
        raise


if __name__ == "__main__":
    main()
