"""CPU-only sensitivity analysis and exact synthetic clue experiments. No inference."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from chameleon_active_design.clue_channel import (
    clue_tree, example, independent_secret, reader_losses, response_controls, trajectory,
)
from scripts.last_word.day_results import BASE, BOOST, DEFAULT, analyze, macro


def sensitivity(cases, family=None, omit=None, order=None):
    """Score a *fixed* set of forecasts under a hypothetical label distribution."""
    out = {}
    keys = None
    for arm in (BASE, BOOST):
        rows = [r for r in cases[arm] if r["family"] != omit
                and family in (None, r["family"]) and order in (None, r["order"])]
        identities = [(r["pair"], r["order"], r["side"], r["target"], r["rival"]) for r in rows]
        if not rows or (keys is not None and identities != keys):
            raise ValueError("empty or unpaired histories")
        keys = identities
        values = []
        for row in rows:
            margin = row["rival_margin"]
            within = float(np.logaddexp(0, -margin))
            values.append(dict(row, other_hit=row["top"] == row["rival"],
                               pair_cost=row["nll"] - within, pair_mass=1 - row["off_pair"],
                               within_at_half=within + margin / 2))
        out[arm] = {
            "intended_nats": macro(rows, "nll"), "margin_nats": macro(rows, "rival_margin"),
            "pair_cost_nats": macro(values, "pair_cost"), "pair_mass": macro(values, "pair_mass"),
            "within_pair_nats_at_half": macro(values, "within_at_half"),
            "hit_if_intended": macro(values, "hit"), "hit_if_rival": macro(values, "other_hit"),
            "pooled_intended_count": sum(r["hit"] for r in values),
            "pooled_rival_count": sum(r["other_hit"] for r in values),
        }
    base, boost = out[BASE], out[BOOST]
    loss = boost["intended_nats"] - base["intended_nats"]
    margin = boost["margin_nats"] - base["margin_nats"]
    crossing = None if math.isclose(margin, 0, abs_tol=1e-12) else 1 + loss / margin
    out["crossover"] = crossing if crossing is not None and 0 <= crossing <= 1 else None
    out["delta_nats_at_reliability"] = {
        str(t): loss + (1 - t) * margin for t in (0, 0.5, 0.75, 1)
    }
    out["n"] = len(rows)
    return out


def archive_report():
    report, cases = analyze(DEFAULT)
    if report != json.loads((DEFAULT / "summary.json").read_text()):
        raise ValueError("day-run audit differs from the frozen summary")
    families = sorted({r["family"] for r in cases[BASE]})
    return {
        "source_digest": report["raw_sha256"], "all": sensitivity(cases),
        "by_family": {f: sensitivity(cases, family=f) for f in families},
        "omit": {f: sensitivity(cases, omit=f) for f in families},
        "order": {o: sensitivity(cases, order=o) for o in ("early", "late")},
    }


def evaluate(second, third, fourth, readers=None):
    """Evaluate one opening. The observer knows the opening and both policies."""
    rows = trajectory(second, third, fourth)
    control = trajectory(independent_secret(second), third, fourth)
    out = {"after_seats_2_3_4": rows, "independent_secret_control": control,
           "response_controls": response_controls(second, third, fourth),
           "later_gain_ceiling_bits": rows[0]["secret_loss_from_hidden_edit_bits"],
           "later_edit_bits": rows[-1]["edit_bits_public"] - rows[0]["edit_bits_public"]}
    if readers is not None:
        losses = reader_losses(clue_tree(second, third, fourth)[-1], readers)
        out["reader_loss_bits"] = losses.tolist()
        out["match_contrast_bits"] = float(losses[0, 1] + losses[1, 0] - losses.trace())
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, help="NPZ containing second, third, fourth and optional readers")
    args = parser.parse_args()
    if args.table:
        with np.load(args.table, allow_pickle=False) as data:
            result = {"provided_table": evaluate(data["second"], data["third"], data["fourth"],
                                                data.get("readers"))}
    else:
        result = {"archived_forecasts_hypothetical_reliability": archive_report(),
                  "synthetic_invented_policies_by_copy_rate": {
                      str(rate): evaluate(*example(rate)) for rate in (1, 0.5, 0)}}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
