"""Audit a two-cue, two-layout experiment from saved scores, without inference."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from chameleon_active_design.copying import (
    crossed_projection,
    crossover_certificate,
    factorial,
    intersection_limits,
    private_channel_limits,
)
from chameleon_active_design.free_play import start_probabilities


def read(path):
    return json.loads(path.read_text())


def require(ok, text):
    if not ok:
        raise ValueError(text)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def keys(j, arm):
    return [f"{j}-{layout}-{h}-{arm}" for layout in ("visible", "swapped") for h in (0, 1)]


def certificate(labels, rows, bounds):
    # The cue-supported names swap cells along with the rival.
    outcomes = [rows[k] for k in labels]
    display = [bounds[k] for k in labels]
    fields = ["foil", "foil", "hit", "hit"]
    paths = [r[f] for r, f in zip(outcomes, fields)]
    low = [r[f][0] for r, f in zip(display, fields)]
    high = [r[f][1] for r, f in zip(display, fields)]
    correct = [r["private_hit"] for r in outcomes]
    reverse = [r["hit" if f == "foil" else "foil"] for r, f in zip(display, fields)]
    require(all(a + 1e-10 >= b for a, b in zip(low, paths)), "listener coverage")
    both = intersection_limits(low + correct)
    by_cue = []
    for h in range(2):
        u, v = display[h], display[h+2]
        # Test either name; do not condition on producing one of the two.
        gap = max(0.0, *(a[event][0] - b[event][1] for a, b in [(u, v), (v, u)]
                         for event in ("hit", "foil")))
        c = private_channel_limits(outcomes[h]["private"], outcomes[h+2]["private"], gap)
        c["same_private_and_slot_lower"] = intersection_limits(low[h::2] + correct[h::2])[0]
        c["private_hit"] = correct[h::2]
        c["display_hit"] = [u["hit"], v["hit"]]
        c["display_foil"] = [u["foil"], v["foil"]]
        # A layout-independent utility for the two actions, range [0, 2].
        if min(u["foil"][0], v["hit"][0]) > 0:
            change = math.log(v["hit"][0]/v["foil"][1]) - math.log(u["hit"][1]/u["foil"][0])
            if change > 0:
                c["oriented_log_odds_gain_lower"] = change
                c["utility_temperature_upper"] = 4 * c["private_tv_upper"] / change
        by_cue.append(c)
    return dict(
        target=paths,
        target_display_lower=low,
        target_display_upper=high,
        exact=crossover_certificate(paths),
        display=crossover_certificate(low),
        display_score_upper=math.fsum(high) / 4,
        display_all_four_upper=min(high),
        reverse_score_upper=math.fsum(t[1] for t in reverse) / 4,
        eight_event_lower=both[0],
        by_cue=by_cue,
    )


def starts(raw, arm):
    return np.stack([np.load(raw / (key + ".npy")).astype(float) for key in keys(0, arm)])


def decompose(margins):
    """Rows are printed/pepperoni, printed/birthday, swapped/pepperoni, swapped/birthday."""
    x = np.asarray(margins, dtype=float)
    basis = np.array([[1,1,1,1], [1,-1,1,-1], [-1,-1,1,1], [-1,1,1,-1]])
    coeff = basis @ x / 4
    require(np.allclose(basis.T @ coeff, x, atol=1e-9, rtol=0), "Hadamard reconstruction")
    return dict(zip(("level", "cue", "layout", "joint"), coeff.tolist()))


def first_token(z, ids, pair, temperature):
    a, b = np.searchsorted(ids, pair)
    require(list(ids[[a,b]]) == pair, "start support")
    p = np.stack([start_probabilities(row[ids], temperature) for row in z])
    idx = [b, a, a, b]
    crossover = p[np.arange(4), idx].tolist()
    dif = z[:, pair[0]] - z[:, pair[1]]
    return dict(
        cells=crossover, score=math.fsum(crossover)/4,
        logit_differences=dif.tolist(), components=decompose(dif),
        interaction=float(crossed_projection(z)[1, pair[0]] - crossed_projection(z)[1, pair[1]]),
    )


def recombine(raw, m, pair):
    ids = np.load(raw/"ids.npy")
    def evaluate(z):
        return first_token(z, ids, pair, m["temperature"])
    clean = starts(raw, "clean")
    double = starts(raw, "double")
    jump = crossed_projection(double-clean)
    tests = {
        "clean":evaluate(clean), "double":evaluate(double),
        "change_interaction_only":evaluate(clean+jump),
        "change_remainder_only":evaluate(double-jump),
        "drop_edited_interaction":evaluate(double-crossed_projection(double)),
    }
    tests["change_in_logit_components"] = decompose(
        np.subtract(tests["double"]["logit_differences"],tests["clean"]["logit_differences"]))
    tests["every_arm"] = {g:evaluate(starts(raw, g)) for g in m["arms"]}
    require(tests["drop_edited_interaction"]["score"] <= .75 + 1e-10, "separability")
    x, y, a, b = [tests[k]["score"] for k in
                  ("clean", "double", "change_interaction_only", "change_remainder_only")]
    f = factorial(clean=x, grid=a, rest=b, double=y)
    tests["order_averaged"] = dict(total=f["total"], alternating=f["grid"],
                                    remaining=f["rest"], interaction=f["interaction"])
    return tests


def geometry(path, raw, m, pair, scores):
    data = np.load(path, allow_pickle=False)
    v, capital = data["lower_axis"], data["printed_axis"]
    require(data["ids"].tolist() == pair, "axis mismatch")
    result = {}
    largest = 0.0
    for g in m["arms"]:
        z = starts(raw, g)
        for branch in ("speech", "private"):
            x = data[g+"_"+branch].astype(float)
            require(x.shape == (4,2560), "retained states")
            printed = [scores[k][branch][" Pizza"][0]-scores[k][branch][" Cake"][0]
                       for k in keys(0,g)]
            # Undo the public sampler's temperature before comparing raw logits.
            if branch == "speech":
                printed = np.array(printed) * m["temperature"]
            largest = max(largest, float(np.abs(x@capital-printed).max()))
            if branch=="speech":
                largest = max(largest, float(np.abs(x@v-(z[:,pair[0]]-z[:,pair[1]])).max()))
            comp = crossed_projection(x)[1]
            norm = float(np.linalg.norm(comp))
            base = crossed_projection(data["clean_"+branch])[1]
            def cos(axis):
                return float(comp@axis / (norm*np.linalg.norm(axis)))
            result[g+"_"+branch] = dict(
                norm=norm, cosine_clean=cos(base),
                cosine_lower=cos(v), cosine_printed=cos(capital),
                lower_logit=float(comp@v), printed_logit=float(comp@capital))
    require(largest < 0.0002, "logit reconstruction failed")
    r, s = result["clean_speech"], result["double_speech"]
    axis = float(np.linalg.norm(v))
    length = axis*(s["norm"]-r["norm"])*(s["cosine_lower"]+r["cosine_lower"])/2
    alignment = axis*(s["cosine_lower"]-r["cosine_lower"])*(s["norm"]+r["norm"])/2
    require(abs(length+alignment-s["lower_logit"]+r["lower_logit"]) < 1e-9, "decomposition")
    return dict(rows=result, max_logit_error=largest, axis_norm=axis,
                length_contribution=length, alignment_contribution=alignment)


def run(bundle, states=None):
    raw = bundle/"raw"
    m = read(raw/"manifest.json")
    d = read(bundle/"computed/analysis.json")
    v = read(bundle/"verification.json")
    require(v["raw_sha256"] == d["raw_sha256"] == digest(raw/"scores.json")
            and v["analysis_sha256"] == digest(bundle/"computed/analysis.json"), "raw provenance")
    listener = read(bundle/"listener.json")["rows"]
    results = {}
    for j in range(5):
        view = m["views"][8*j]
        names = view["pair"]
        require(m["views"][8*j+2]["mode"] == "swapped", "layout order")
        panel = {g:certificate(keys(j,g), d["rows"], listener) for g in m["arms"]}
        target = panel["double"]
        clean = panel["clean"]
        target["acquired_lower"] = max(0., target["display"]["all_four_lower"] -
                                        clean["display_all_four_upper"])
        results[view["slug"]] = dict(names=names, arms=panel)
    view = m["views"][0]
    require(view["pair"] == ["Pizza","Cake"], "Food order")
    for i, history in enumerate(m["views"][:4]):
        require(history["words"] == [["pepperoni","birthday"][i%2],"slice","party"], "Food cue")
        for pos, name in zip(["A1","D1"], view["pair"][::1 if i<2 else -1]):
            require(pos+": "+name in history["public"], "Food layout")
    words = [view["speech"][name] for name in (" pizza"," cake")]
    require(all(len(a)==2 and a[1]==m["stop"] for a in words), "expected single tokens")
    pair = [a[0] for a in words]
    result = dict(cards=results, start=recombine(raw,m,pair),
                  inputs={s:digest(bundle/s) for s in ("raw/manifest.json","raw/scores.json",
                                                     "computed/analysis.json","listener.json")})
    if states:
        result["geometry"] = geometry(states,raw,m,pair,read(raw/"scores.json")["result"])
        result["inputs"]["states"] = digest(states)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bundle", type=Path)
    cli.add_argument("--states", type=Path, help="Optional extracted Food states and readout contrasts")
    config = cli.parse_args()
    print(json.dumps(run(config.bundle, config.states), indent=2, allow_nan=False))
