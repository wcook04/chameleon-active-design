"""Fit on 12 blocks, select on four, evaluate on eight. CPU only."""

from __future__ import annotations
import argparse
from itertools import product
import os
from pathlib import Path
import sys
import traceback
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from chameleon_active_design import threat_context as tc  # noqa: E402
from chameleon_active_design.threat_direction import unit  # noqa: E402
from scripts.last_word.threat_context import save, load, digest, status  # noqa: E402


def unpack(rows, h):
    if h.shape[0] != len(rows) or h.ndim != 2 or not np.isfinite(h).all():
        raise ValueError("Bad rows")
    scenes = np.full((24, 7, 2, 4, h.shape[1]), np.nan)
    transfer = np.full((6, 2, 2, 2, h.shape[1]), np.nan)
    for row, v in zip(rows, h, strict=True):
        if row["kind"] == "scenario":
            i = row["index"]
            if i not in tc.SPLITS[row["split"]]:
                raise ValueError("Wrong split")
            scenes[
                i, tc.CONDITIONS.index(row["condition"]), row["mirror"], row["cell"]
            ] = v
        elif row["kind"] == "transfer":
            transfer[
                row["index"],
                ("informed", "outsider").index(row["role"]),
                row["rho"],
                ("score", "mortality").index(row["frame"]),
            ] = v
        else:
            raise ValueError("Unknown row")
    if not np.isfinite(scenes).all() or not np.isfinite(transfer).all():
        raise ValueError("Unfilled cells")
    return scenes, transfer


def test_axis(scenes, transfer, v):
    train = scenes[list(tc.SPLITS["train"]), 0].mean(1)
    sd = float(np.std(train.reshape(-1, len(v)) @ v, ddof=1))
    if sd < 1e-12:
        raise ValueError("Degenerate axis")
    avg, sep, delta = tc.select_metric(scenes, v, tc.SPLITS["test"])
    avg, sep, delta = avg / sd, sep / sd, delta / sd
    means = avg.mean(0)
    gap = float(means[0] - max(means[1:]))
    # Conditional sensitivity to omitting one entire test block, keeping the fitted v.
    jack = (avg.sum(0) - avg) / (len(avg) - 1)
    min_gap = float(np.min(jack[:, 0] - jack[:, 1:].max(1)))
    mirrors = delta.mean(0)
    mirrors_gap = mirrors[0] - mirrors[1:].max(axis=0)
    # Exact sign reference conditional on sign exchangeability; no randomized assignment.
    null = np.asarray(list(product((-1.0, 1.0), repeat=len(sep)))) @ sep / len(sep)
    change = (transfer[:, :, :, 1] - transfer[:, :, :, 0]) @ v / sd
    return dict(
        training_sd=sd,
        heldout_by_condition=dict(zip(tc.CONDITIONS, means.tolist(), strict=True)),
        heldout_blocks=avg.tolist(),
        separation=float(sep.mean()),
        positive_blocks=int((sep > 0).sum()),
        sign_reference_one_sided=float(np.mean(null >= sep.mean() - 1e-12)),
        min_rival_margin=gap,
        mirror_margins=mirrors_gap.tolist(),
        min_delete_one_margin=min_gap,
        specific_screen=bool(means[0] > 0 and min_gap > 0 and min(mirrors_gap) > 0),
        framing_by_grid_role_credit=change.tolist(),
        frame_mean_by_role_credit=change.mean(0).tolist(),
        positive_grid_means=int((change.mean((1, 2)) > 0).sum()),
        mean_framing_shift=float(change.mean()),
        frame_role_credit_interaction=float(
            np.mean(
                change[:, 1, 1] - change[:, 1, 0] - change[:, 0, 1] + change[:, 0, 0]
            )
        ),
    )


def analyze(folder, lexical=None):
    manifest = load(folder / "manifest.json")
    stamp = digest(folder / "manifest.json")
    if manifest["protocol"] != "matched-threat-v1":
        raise ValueError("Wrong survey")
    metrics = {}
    scores = {}

    def read(layer):
        path = folder / f"post_{layer:02d}.npy"
        if load(path.with_suffix(".json")) != dict(
            manifest=stamp, layer=layer, sha256=digest(path)
        ):
            raise ValueError("Invalid tap")
        return unpack(manifest["rows"], np.load(path, allow_pickle=False))

    for layer in tc.LAYERS:
        scenes, _ = read(layer)
        v, raw, meta = tc.fit_layer(scenes)
        metrics[layer] = meta
        scores[layer] = meta["validation_merit"]
    selected = max(tc.LAYERS, key=scores.get)
    save(
        folder / "selection.json",
        dict(manifest=stamp, selected=selected, by_layer=metrics),
    )
    scenes, transfer = read(selected)
    v, raw, meta = tc.fit_layer(scenes)
    comparisons = {"adjusted": v, "unadjusted": raw}
    train = scenes[:12].mean(2)
    ds = (train[:, :, 0] - train[:, :, 1] - train[:, :, 2] + train[:, :, 3]).mean(0)
    for name, x in zip(tc.CONDITIONS[1:], ds[1:], strict=True):
        comparisons[name] = unit(x)
    if lexical:
        with np.load(lexical, allow_pickle=False) as f:
            for name in ("raw", "adjusted"):
                comparisons["word_" + name] = unit(f[name])
    # Family jackknife directions quantify sensitivity to the training data.
    from chameleon_active_design.threat_direction import contextual_axis

    cosines = []
    for i in range(12):
        bank = {
            name: np.delete(train[:, j], i, axis=0)
            for j, name in enumerate(tc.CONDITIONS[:-1])
        }
        cosines.append(float(v @ contextual_axis(bank)[0]))
    results = {name: test_axis(scenes, transfer, w) for name, w in comparisons.items()}
    with (folder / "directions.tmp").open("wb") as f:
        np.savez(f, layer=selected, **comparisons)
    os.replace(folder / "directions.tmp", folder / "directions.npz")
    report = dict(
        protocol=manifest["protocol"],
        manifest=stamp,
        source_sha256=digest(Path(__file__)),
        selected_layer=selected,
        interpretation="Pre-answer residual contrasts only. No behavioural or subjective inference.",
        transfer_order=dict(
            role=["informed", "outsider"],
            credit=[0, 1],
            grid=[
                row["board"]
                for row in manifest["rows"]
                if row["kind"] == "transfer"
                and row["role"] == "informed"
                and row["rho"] == 0
                and row["frame"] == "score"
            ],
        ),
        by_layer=metrics,
        train_delete_one_cosine=cosines,
        analysis=results,
        reference_axes_hash=digest(lexical) if lexical else None,
        directions_hash=digest(folder / "directions.npz"),
    )
    save(folder / "analysis.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    try:
        lexical = args.folder / "lexical_controls.npz"
        r = analyze(args.folder, lexical if lexical.exists() else None)
        status(
            args.folder,
            "complete",
            selected=r["selected_layer"],
            specific_screen=r["analysis"]["adjusted"]["specific_screen"],
            analysis_sha256=digest(args.folder / "analysis.json"),
        )
    except Exception:
        status(args.folder, "analysis_failed", error=traceback.format_exc()[-1600:])
        raise
