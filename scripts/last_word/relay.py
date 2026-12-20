"""The second word. Plan, simulate, collect explicitly, or audit without a model."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from chameleon_active_design.relay import (
    M, N, NOTICES, Deal, deals, forecast_scores, histories, observer_prompt,
    observer_scores, open_echo_scores, sequential_scores, temperature_reference,
)
from scripts.last_word.v3_common import (
    SENTINEL_TOL, apply_runtime_guards, check_disk_and_trace_cap, load_archived_head_config,
    sha256_file, sha256_json, software_versions, write_atomic_json,
)

PHASES = ("prefix", "echo", "circle", "observer", "controls", "endings")
SOURCES = (
    "src/chameleon_active_design/relay.py", "src/chameleon_active_design/relay_table.py",
    "src/chameleon_active_design/clue_channel.py",
    "src/chameleon_active_design/full_chameleon_game.py",
    "src/chameleon_active_design/model_runtime.py", "scripts/last_word/relay.py",
    "scripts/last_word/relay_backend.py", "scripts/last_word/v3_common.py",
    "results/data/head_circuit_parameters_qwen3_4b.json", "results/last_word/screen.json",
    "docs/last-word/second-word.md",
)


@dataclass(frozen=True)
class Block:
    case: Deal
    phase: str
    kind: str
    arm: str = "clean"
    part: int = 0

    @property
    def name(self):
        return f"{self.phase}/{self.case.key}/{self.kind}-{self.arm}-{self.part:02d}"

    def queries(self):
        """Reconstructible order. C,D depend on the actual history but never the arm."""
        case = self.case
        if self.kind == "second":
            for s in case.card.all_items():
                yield case.speaker(s, ()), "Word:", case.menu
        elif self.kind == "open":
            for s in case.card.all_items():
                yield (case.speaker(s, (), open_word=True), "Word:",
                       (case.opening, case.opening.title()))
        elif self.kind == "open_reader":
            for note in NOTICES:
                yield case.reader(case.opening, note, open_word=True), "Item:", case.card.all_items()
        elif self.kind == "reader":
            for note in NOTICES:
                for b in case.menu:
                    yield case.reader(b, note), "Item:", case.card.all_items()
        elif self.kind in ("third", "fourth"):
            depth = 1 if self.kind == "third" else 2
            prefix = tuple(case.menu[i] for i in list(histories(depth))[self.part])
            for s in case.card.all_items():
                yield case.speaker(s, prefix), "Word:", case.menu
        elif self.kind == "observer":
            for ids in histories(1 if self.part == 0 else 3):
                if len(ids) == 3 and ids[0] != self.part - 1:
                    continue
                yield (observer_prompt(case, tuple(case.menu[j] for j in ids)),
                       "Source:", ("shared", "independent"))
        else:
            raise ValueError(self.kind)


def arms():
    config = load_archived_head_config()
    return {
        "clean": (), "double": tuple(config["top_xor_heads"]),
        **{f"control_{c['seed']}": tuple(map(tuple, c["heads"])) for c in config["boost_controls_19"]},
    }


def cases_for(scope):
    cases = deals()
    # Cover each board once before the second lead on that board.
    return cases[:1] if scope == "smoke" else cases[::2] + cases[1::2]


def schedule(cases, groups):
    for case in cases:
        yield Block(case, "prefix", "second")
        yield Block(case, "prefix", "reader")
        yield Block(case, "prefix", "second", "double")
    for case in cases:
        yield Block(case, "echo", "open")
        yield Block(case, "echo", "open_reader")
        yield Block(case, "echo", "open", "double")
    for case in cases:
        for kind, count in (("third", M), ("fourth", M * M)):
            for i in range(count):
                yield Block(case, "circle", kind, part=i)
    for case in cases:
        for part in range(M + 1):
            yield Block(case, "observer", "observer", part=part)
    for arm in list(groups)[2:]:
        for case in cases:
            yield Block(case, "controls", "second", arm)
            yield Block(case, "controls", "open", arm)
    for case in cases:
        yield Block(case, "endings", "ending")


def plan(scope):
    groups, cases = arms(), cases_for(scope)
    blocks = list(schedule(cases, groups))
    counts = Counter()
    for block in blocks:
        if block.kind != "ending":
            counts[block.phase] += len(list(block.queries()))
    return {
        "schema": 1, "scope": scope, "cases": [
            {"key": c.key, "family": c.family, "opening": c.opening, "menu": c.menu,
             "items": c.card.all_items()} for c in cases
        ],
        "edits_at_player_2_only": groups, "edited_gain": 2,
        "score_requests_by_phase": dict(counts),
        "optional_paired_endings": len(cases) * 2, "blocks": len(blocks),
        "notice_order": NOTICES, "units": "bits", "tie_rule": "fractional for scores",
        "source_hashes": {name: sha256_file(ROOT / name) for name in SOURCES},
    }


def snapshot_hashes(directory):
    """Only on explicit collection. Hash actual local shards, not a path or a revision label."""
    index = directory / "model.safetensors.index.json"
    config = json.loads((directory / "config.json").read_text())
    if (config.get("model_type"), config.get("num_hidden_layers"), config.get("num_attention_heads"),
            config.get("hidden_size"), config.get("head_dim")) != ("qwen3", 36, 32, 2560, 128):
        raise ValueError("expected the registered Qwen3-4B architecture")
    shards = set(json.loads(index.read_text())["weight_map"].values())
    if not shards or shards != {p.name for p in directory.glob("*.safetensors")}:
        raise ValueError("snapshot shards do not match index")
    names = shards | {"config.json", "tokenizer.json", "tokenizer_config.json", index.name}
    names.update(p.name for p in directory.iterdir()
                 if p.is_file() and p.suffix in (".json", ".txt", ".jinja"))
    return {name: sha256_file(directory / name) for name in sorted(names)}


def check_score(score, choices):
    logs = np.asarray(score["log_weights"], float)
    q = np.asarray(score["probabilities"], float)
    paths = score["token_ids"]
    n = len(choices)
    if (logs.shape != (n,) or q.shape != (n,) or not np.isfinite(logs).all()
            or not np.isfinite(q).all() or (q <= 0).any() or len(paths) != n
            or any(not p or any(type(t) is not int or t < 0 for t in p) for p in paths)
            or len({p[-1] for p in paths}) != 1 or any(p[-1] in p[:-1] for p in paths)
            or len(set(map(tuple, paths))) != n):
        raise ValueError("invalid terminated candidate score")
    total = float(np.logaddexp.reduce(logs))
    if (total > 1e-8 or not math.isclose(score["log_mass"], total, abs_tol=1e-10, rel_tol=0)
            or not np.allclose(np.exp(logs - total), q, rtol=1e-9, atol=0)):
        raise ValueError("incoherent menu mass or normalization")


def validate(block, payload, run_id):
    if (payload["id"] != run_id or payload["block"] != block.name
            or payload["restoration"].get("verified") is not True):
        raise ValueError(f"unverified block {block.name}")
    if block.arm != "clean":
        check = payload["restoration"]
        if (check.get("bitwise_columns") is not True
                or not 0 <= check.get("sentinel_max_abs", math.inf) <= SENTINEL_TOL):
            raise ValueError("invalid restoration receipt")
    if block.kind == "ending":
        pair = payload["endings"]
        if (len(pair) != 2 or pair[0]["item"] != pair[1]["item"]
                or pair[0]["seed"] != pair[1]["seed"]):
            raise ValueError("incomplete paired endings")
        for row, arm in zip(pair, ("clean", "double"), strict=True):
            result = row["outcome"]
            captured = result["accused"] == 1
            guess = result["rescue_guess"]
            if (row["arm"] != arm or row["item"] not in block.case.card.all_items()
                    or result["clues"][0] != block.case.opening
                    or len(result["clues"]) != 4 or set(result["clues"]) - set(block.case.menu)
                    or result["caught"] != captured
                    or (captured and guess not in block.case.card.all_items())
                    or (not captured and guess is not None)
                    or result["rescued"] != ((guess == row["item"]) if captured else None)
                    or result["chameleon_points"] != (int(guess == row["item"]) if captured else 2)):
                raise ValueError("inconsistent game outcome")
        return
    for query, recorded in zip(block.queries(), payload["scores"], strict=True):
        if recorded["query"] != sha256_json(query):
            raise ValueError("query mismatch")
        check_score(recorded, query[-1])


def read_block(directory, block, run_id):
    path = directory / (block.name + ".json")
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    digest = data.pop("sha256")
    if sha256_json(data) != digest:
        raise ValueError(f"checksum mismatch in {block.name}")
    validate(block, data, run_id)
    return data


class Synthetic:
    """Deterministic software fixture. No checkpoint, tokenizer, training or fitted scores."""
    edited = False

    @contextmanager
    def intervention(self, heads, gain):
        self.edited = bool(heads)
        try:
            yield {"verified": True, "fixture": True, "bitwise_columns": True, "sentinel_max_abs": 0.}
        finally:
            self.edited = False

    def score(self, user, prefix, choices):
        rng = np.random.default_rng(int(sha256_json((user, prefix, self.edited))[:16], 16))
        q = rng.dirichlet(np.ones(len(choices)))
        log_mass = -float(1 + rng.random())
        return {"probabilities": q.tolist(), "log_mass": log_mass,
                "log_weights": (np.log(q) + log_mass).tolist(),
                "token_ids": [[i, 999] for i in range(len(choices))]}

    def speak(self, user, max_tokens):
        return "What made you choose that word?"


class BudgetReached(Exception):
    pass


def enforce(deadline):
    if time.monotonic() >= deadline:
        raise BudgetReached


def table_endings(case, case_data, backend, deadline):
    """Two endings from one clean and one doubled shared-source transcript."""
    from chameleon_active_design.relay_table import play_ending

    seed = int(sha256_json(["endings-v1", case.key])[:16], 16)
    rows = []
    for arm in ("clean", "double"):
        # Common random numbers across arms, distinct draws for the four stages.
        draw = random.Random(seed)
        s = draw.randrange(N)
        b = draw.choices(range(M), weights=case_data[arm][s])[0]
        c = draw.choices(range(M), weights=case_data["third"][s, b])[0]
        d = draw.choices(range(M), weights=case_data["fourth"][s, b, c])[0]
        clues = (case.opening, *(case.menu[x] for x in (b, c, d)))
        def choose(user, choices):
            enforce(deadline)
            preds = backend.score(user, "Choice:", choices)
            check_score(preds, choices)
            return choices[int(np.argmax(preds["probabilities"]))]

        def speak(user, cap):
            enforce(deadline)
            return backend.speak(user, cap)

        outcome = play_ending(case.card, case.card.all_items()[s], clues,
                              random.Random(seed + 1), speak, choose)
        rows.append({"arm": arm, "item": case.card.all_items()[s], "seed": seed,
                     "outcome": outcome})
    return rows


def collect_block(directory, block, run_id, heads, backend, deadline, case_data=None):
    start = time.monotonic()
    data = {"id": run_id, "block": block.name, "scores": []}
    with backend.intervention(heads, 2. if heads else 1.) as restoration:
        if block.kind == "ending":
            data["endings"] = table_endings(block.case, case_data, backend, deadline)
        else:
            for query in block.queries():
                enforce(deadline)
                result = backend.score(*query)
                check_score(result, query[-1])
                data["scores"].append({"query": sha256_json(query), **result})
    data.update(restoration=restoration, seconds=time.monotonic() - start)
    validate(block, data, run_id)
    write_atomic_json(directory / (block.name + ".json"), {**data, "sha256": sha256_json(data)})
    return data


def unpack(block, data, state):
    if block.kind == "ending":
        state["endings"] = data["endings"]
        return
    p = np.array([r["probabilities"] for r in data["scores"]])
    if block.kind == "reader":
        state["reader"] = p.reshape(3, M, N)
    elif block.kind == "open":
        state["open_" + block.arm] = [r["log_mass"] for r in data["scores"]]
    elif block.kind == "open_reader":
        state["open_reader"] = p
    elif block.kind == "second":
        state[block.arm] = p
    elif block.kind == "observer":
        if block.part == 0:
            state["early"] = p
        else:
            state.setdefault("late", np.empty((M ** 3, 2)))[
                (block.part - 1) * M ** 2:block.part * M ** 2] = p
    else:
        depth = 1 if block.kind == "third" else 2
        out = state.setdefault(block.kind, np.empty((N, *([M] * (depth + 1)))))
        out.reshape(N, -1, M)[:, block.part] = p


def aggregate(cases, values):
    by_family = {}
    for case, value in zip(cases, values, strict=True):
        by_family.setdefault(case.family, []).append(float(value))
    means = {k: float(np.mean(v)) for k, v in by_family.items()}
    return {"equal_family": float(np.mean(list(means.values()))), "families": means,
            "leave_one_family_out": {
                k: float(np.mean([v for j, v in means.items() if j != k]))
                for k in means if len(means) > 1}}


def report(cases, states, completed, groups):
    """No family score or comparison rank for a partial panel."""
    rows = {}
    ready = list(groups) if "controls" in completed else ["clean", "double"]
    for case in cases:
        p = states[case.key]
        rows[case.key] = entry = {}
        for arm in ready:
            entry[arm] = result = forecast_scores(p[arm], p["reader"], case.menu.index(case.opening))
            if "echo" in completed:
                result.update(open_echo_scores(p["open_" + arm], p["open_reader"]))
            if "circle" in completed:
                result.update(sequential_scores(p[arm], p["third"], p["fourth"]))
                if not math.isclose(result["prefixes"][0]["oracle_notice_value_bits"],
                                    result["oracle_notice_value_bits"], abs_tol=1e-9):
                    raise ArithmeticError("notice benchmarks disagree")
            if "observer" in completed:
                result["observer"] = observer_scores(
                    p[arm], p["third"], p["fourth"], p["early"], p["late"])
                result["observer_gain_bits"] = result["observer"]["gain_over_coin_bits"]
        if "endings" in completed:
            entry["endings"] = p["endings"]
        if len(cases) > 1:
            training = [(c.family, states[c.key]["clean"], states[c.key]["double"])
                        for c in cases if c.family != case.family]
            alpha, scaled = temperature_reference(training, p["clean"])
            placebo = forecast_scores(scaled, p["reader"], case.menu.index(case.opening))
            placebo["inverse_temperature"] = alpha
            q = p["double"]
            placebo["held_out_kl_bits"] = float(np.mean(np.sum(q * (np.log2(q) - np.log2(scaled)), -1)))
            if "circle" in completed:
                placebo.update(sequential_scores(scaled, p["third"], p["fourth"]))
            entry["temperature"] = placebo
    metrics = ["notice_gain_bits", "shared_gain_bits", "independent_gain_bits",
               "wrong_minus_true_bits", "oracle_notice_value_bits",
               "oracle_blind_minus_reader_bits", "echo_probability",
               "echo_contribution_bits", "echo_gain_bits"]
    metrics.append("gain_over_uniform_reset_bits")
    if "echo" in completed:
        metrics += ["open_echo_gain_bits", "open_echo_probability", "open_echo_contribution_bits",
                    "open_echo_oracle_shared_bits", "open_echo_oracle_notice_bits"]
    if "circle" in completed:
        metrics += ["final_source_bits", "live_minus_redrawn_bits", "uptake_bits"]
    if "observer" in completed:
        metrics += ["observer_gain_bits"]
    stats = {}
    for metric in metrics:
        def panel(arm):
            return np.array([rows[c.key][arm][metric] for c in cases])
        baseline = panel("clean")
        diffs = {arm: aggregate(cases, panel(arm) - baseline) for arm in ready[1:]}
        stats[metric] = {"clean": aggregate(cases, baseline), "change_from_clean": diffs}
        if "temperature" in rows[cases[0].key] and metric in rows[cases[0].key]["temperature"]:
            stats[metric]["double_minus_temperature"] = aggregate(
                cases, panel("double") - panel("temperature"))
        if "controls" in completed:
            target = abs(diffs["double"]["equal_family"])
            magnitudes = [abs(diffs[a]["equal_family"]) for a in ready[2:]]
            stats[metric]["absolute_rank_interval"] = [
                1 + sum(m > target for m in magnitudes), 1 + sum(m >= target for m in magnitudes)]
    outcomes = {}
    if "endings" in completed:
        for idx, arm in enumerate(("clean", "double")):
            tab = [rows[c.key]["endings"][idx]["outcome"] for c in cases]
            outcomes[arm] = {
                "deals": len(tab), "caught": sum(o["caught"] for o in tab),
                "rescued": sum(o["rescued"] is True for o in tab),
                "escaped_including_rescue": sum(o["chameleon_points"] > 0 for o in tab),
                "points": sum(o["chameleon_points"] for o in tab),
                "discussion_disclosed": sum(bool(o["exact_discussion_disclosures"]) for o in tab),
            }
    return {"scores": stats, "by_opening": rows, "table_counts": outcomes}


def audit(directory):
    meta = json.loads((directory / "manifest.json").read_text())
    spec, run_id = meta["specification"], meta["id"]
    if sha256_json(spec) != run_id:
        raise ValueError("manifest checksum mismatch")
    scope = spec["plan"]["scope"]
    if sha256_json(spec["plan"]) != sha256_json(plan(scope)):
        raise ValueError("study source changed since collection")
    groups, cases = arms(), cases_for(scope)
    states = {case.key: {} for case in cases}
    missing = []
    expected, done = Counter(), Counter()
    mass, seconds = {}, Counter()
    for block in schedule(cases, groups):
        phase = block.phase
        expected[phase] += 1
        data = read_block(directory, block, run_id)
        if data is None:
            missing.append(block.name)
            continue
        unpack(block, data, states[block.case.key])
        seconds[phase] += data["seconds"]
        for r in data["scores"]:
            mass.setdefault(block.kind, []).append(r["log_mass"])
        done[phase] += 1
    complete = [k for k in PHASES if expected[k] == done[k]]
    if complete != list(PHASES[:len(complete)]):
        raise ValueError("completed phase after missing dependency")
    result = {
        "kind": spec["kind"], "scope": scope, "id": run_id, "completed": complete,
        "blocks_verified": dict(done), "expected": dict(expected), "seconds": dict(seconds),
        "next_missing": missing[0] if missing else None,
        "raw_menu_log_mass_nats_min_median_max": {
            k: [min(v), float(np.median(v)), max(v)] for k, v in mass.items()},
    }
    if "prefix" in complete:
        result.update(report(cases, states, complete, groups))
    return result


def bind(directory, spec):
    path = directory / "manifest.json"
    run_id = sha256_json(spec)
    if path.exists():
        previous = json.loads(path.read_text())
        if previous["id"] != run_id or sha256_json(previous["specification"]) != run_id:
            raise ValueError("cannot mix fixtures, checkpoints, devices, scopes or source revisions")
    else:
        if any(p.name != ".lock" for p in directory.iterdir()):
            raise ValueError("new run directory must be empty")
        write_atomic_json(path, {"id": run_id, "started": datetime.now(timezone.utc).isoformat(),
                                 "specification": spec})
    return run_id


def execute(directory, spec, through, make_backend, deadline):
    groups = arms()
    cases = cases_for(spec["plan"]["scope"])
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_id = bind(directory, spec)
        state = {c.key: {} for c in cases}
        backend = None
        limit = PHASES.index(through)
        current = None
        try:
            for block in schedule(cases, groups):
                if PHASES.index(block.phase) > limit:
                    break
                if current != block.phase and current is not None:
                    write_atomic_json(directory / "summary.json", audit(directory))
                current = block.phase
                data = read_block(directory, block, run_id)
                if data is None:
                    enforce(deadline)
                    if spec["kind"] == "model":
                        check_disk_and_trace_cap(directory, min_free_mb=1024)
                    if backend is None:
                        backend = make_backend()
                    data = collect_block(directory, block, run_id, groups[block.arm],
                                         backend, deadline, state[block.case.key])
                    if spec["kind"] == "model":
                        print(f"Verified {block.name} ({data['seconds']:.1f}s)", flush=True)
                unpack(block, data, state[block.case.key])
        except BudgetReached:
            print("Time reserve reached. Any unfinished block will be repeated.", file=sys.stderr)
        summary = audit(directory)
        write_atomic_json(directory / "summary.json", summary)
        return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="action", required=True)
    for name in ("plan", "simulate", "collect", "audit"):
        cmd = cmds.add_parser(name)
        if name != "plan":
            cmd.add_argument("--out", type=Path, required=True)
        if name != "audit":
            cmd.add_argument("--scope", choices=("smoke", "panel"), default="panel")
        if name in ("collect", "simulate"):
            cmd.add_argument("--through", choices=PHASES, default="prefix")
        if name == "collect":
            cmd.add_argument("--snapshot", required=True, type=Path)
            cmd.add_argument("--hours", required=True, type=float)
            cmd.add_argument("--device", choices=("mps", "cpu", "cuda"), default="mps")
            cmd.add_argument("--enable-inference", action="store_true", required=True)
    args = parser.parse_args()
    if args.action == "plan":
        print(json.dumps(plan(args.scope), indent=2))
        return
    if args.action == "audit":
        result = audit(args.out)
    else:
        spec = {"kind": "synthetic", "plan": plan(args.scope)}
        backend = Synthetic
        deadline = math.inf
        if args.action == "collect":
            if not math.isfinite(args.hours) or not 0 < args.hours <= 24:
                parser.error("choose a positive budget up to 24 hours")
            seconds = args.hours * 3600
            deadline = time.monotonic() + seconds - min(600, seconds / 10)
            os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
            apply_runtime_guards()
            from scripts.last_word.relay_backend import RelayBackend
            spec.update(kind="model", device=args.device, software=software_versions(),
                        snapshot=snapshot_hashes(args.snapshot))
            backend = lambda: RelayBackend(args.snapshot, args.device)
        result = execute(args.out, spec, args.through, backend, deadline)
    print(json.dumps({k: v for k, v in result.items() if k not in ("by_opening", "scores")}, indent=2))
    if "scores" in result:
        for key in ("notice_gain_bits", "final_source_bits", "observer_gain_bits"):
            if key in result["scores"]:
                scores = result["scores"][key]
                print(key, "clean", scores["clean"]["equal_family"],
                      "change", scores["change_from_clean"]["double"]["equal_family"])
    if args.action in ("simulate", "collect") and args.through not in result["completed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
