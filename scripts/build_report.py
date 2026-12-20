"""Build the report and technical supplement from the archived evidence."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
RESULTS = ROOT / "results"
DOCUMENTS = ("report", "annex")
FIGURES = {
    "uncached-depth-partitions": "fig7_uncached_depth_and_partitions.svg",
    "cross-role-mindswap": "fig8_cross_role_mindswap.svg",
    "head-circuit-wo": "fig9_head_circuit_wo_parameters.svg",
    "board-choices": "fig10_board_choices.svg",
    "echo-replay": "fig11_echo_replay.svg",
    "relabelling": "fig12_relabelling.svg",
    "runner-up": "fig14_runner_up.svg",
    "gain": "fig15_gain.svg",
    "pair-response": "fig13_pair_response.svg",
}


def table_row(*cells: object) -> str:
    return " & ".join(map(str, cells)) + r" \\"


def last_word_evidence(snapshot: Path) -> dict[str, str]:
    """Keep paper tables in sync with the CPU audit of the separate follow-up."""
    data = json.loads((snapshot / "summary.json").read_text(encoding="utf-8"))
    screen, board, games = data["screen"], data["board"], data["games"]
    transfer, selectors = data["transfer"], data["as_run"]
    clean, boost = screen["clean"], screen["boost"]
    balanced = data["balanced"]["0.5"]
    mass, exponent = f'{clean["median_word_mass"]:.1e}'.split("e")
    output = {
        "LWCleanP": f'{clean["P"]:.3f}',
        "LWBoostP": f'{boost["P"]:.3f}',
        "LWCleanSame": f'{clean["same_item"]}/12',
        "LWBoostSame": f'{boost["same_item"]}/12',
        "LWOverlap": f'{clean["overlapping_top_sets"]}/12',
        "LWCleanTargets": f'{clean["intended"]}/24',
        "LWCleanTV": f'{clean["item_tv"]:.3f}',
        "LWCueTV": f'{clean["cue_tv"]:.3f}',
        "LWCueGains": str(boost["positive_map_changes"]),
        "LWCleanLoss": f'{clean["loss"]["target_loss"]:.3f}',
        "LWBoostLossNats": f'{boost["loss"]["target_loss"]:.3f}',
        "LWCleanBoth": str(clean["strict_switches"]),
        "LWBoostBoth": str(boost["strict_switches"]),
        "LWWordMass": rf"{mass}\times 10^{{{int(exponent)}}}",
        "LWCleanCell": str(board["clean"]["argmax_counts"]["C4"]),
        "LWXorCell": str(board["xor"]["argmax_counts"]["C4"]),
        "LWBoostGain": str(board["boost"]["gained"]),
        "LWReversals": str(board["boost"]["strict_reversals"]),
        "LWBoostLoss": str(board["boost"]["lost"]),
        "LWLabelAccuracy": f'{balanced["label"]["accuracy"]:.1%}',
        "LWUniform": f'{data["uniform_nll"]:.3f}',
        "LWLetterLoss": f'{balanced["label"]["nll"]:.3f}',
        "LWLetterWeak": f'{data["balanced"]["0.1"]["label"]["nll"]:.3f}',
        "LWLetterStrong": f'{data["balanced"]["1.0"]["label"]["nll"]:.3f}',
        "LWPublicLoss": f'{selectors["public"]["overall_nll"]["adaptive_eig"]["4"]:.3f}',
        "LWPublicRandom": f'{selectors["public"]["overall_nll"]["uniform_random"]["4"]:.3f}',
        "LWPublicFixed": f'{selectors["public"]["overall_nll"]["best_fixed_35"]["4"]:.3f}',
        "LWBoardPicks": str(selectors["joint"]["channel_picks_first4"]["board_guess"]),
        "LWNativeP": f'{transfer["P"]["native"]:+.3f}',
        "LWGenuineP": f'{transfer["P"]["genuine"]:+.4f}',
        "LWShuffledP": f'{transfer["P"]["shuffled"]:+.4f}',
        "LWNativeS": f'{transfer["S"]["native"]:+.3f}',
        "LWEchoDelta": f'{games["echo"]["delta"] * 100:+.1f}',
        "LWCommitDelta": f'{games["committed"]["delta"] * 100:+.1f}',
        "LWBoardlessDelta": f'{games["boardless"]["delta"] * 100:+.1f}',
        "LWCatches": f'{games["full"]["caught"]}/48',
        "LWNamesCatches": f'{games["names_only"]["caught"]}/48',
        "LWFullOnly": str(games["full_only"]),
        "LWNamesOnly": str(games["names_exclusive"]),
        "LWDisclosures": str(games["disclosures"]),
        "LWDisclosureRounds": str(games["rounds_with_disclosure"]),
        "LWSeatRisk": ", ".join(f"{v:.1%}" for v in games["seat_prob"]),
        "LWProgress": ", ".join(f"{v:.1%}" for v in games["p_secret"]),
        "LWCorrect": ", ".join(str(v) for v in games["correct"]),
    }
    screen_rows, choice_rows = [], []
    for key, label in (
        ("clean", "Clean"), ("xor", "XOR-specific KO"), ("naming", "Naming-specific KO"),
        ("random", "Random KO"), ("boost", r"Top-XOR $2\times$"),
    ):
        r = board[key]
        choice_rows.append(table_row(label, r["matches"], r["gained"], r["lost"], r["changed"],
                                     f'{r["p1"]:.3f}', f'{r["z12"]:+.3f}', r["strict_reversals"]))
        if key == "random":
            continue
        arm = screen[key]
        screen_rows.append(table_row(
            label, f'{arm["S_E"]:+.3f}', arm.get("rank_S_E", "---"), f'{arm["P"]:+.3f}',
            arm.get("rank_P", "---"), f'{arm["intended"]}/24', f'{arm["same_item"]}/12',
            f'{arm["item_tv"]:.3f}',
        ))
    output["LWScreenRows"] = "\n".join(screen_rows)
    output["LWChoiceRows"] = "\n".join(choice_rows)
    loss_rows = []
    for key, label in (("clean", "Clean"), ("boost", r"Top-XOR $2\times$"),
                       ("xor", "XOR-specific KO"), ("naming", "Naming-specific KO")):
        arm = screen[key]
        loss_rows.append(table_row(label, f'{arm["P"]:+.3f}', f'{arm["loss"]["abs_offset"]:.3f}',
                                   f'{arm["strict_switches"]}/12',
                                   *(f'{arm["loss"][k]:.3f}' for k in
                                     ("pair_mass_cost", "centered_loss", "offset_cost", "target_loss"))))
    output["LWLossRows"] = "\n".join(loss_rows)
    grid_names = ("Movies", "Food", "Countries 01", "Fairy Tales", "Musicals", "Countries 02")
    pair_rows = []
    for grid, baseline, doubled in zip(grid_names, clean["pairs"], boost["pairs"], strict=True):
        pair_rows.append(table_row(grid, f'{baseline["cue_tv"]:.3f}', f'{baseline["remap_tv"]:.3f}',
                                   f'{baseline["P"]:+.3f}', f'{doubled["P"]:+.3f}',
                                   *(f'{sum(m["target_loss"] for m in r["maps"]) / 2:.3f}'
                                     for r in (baseline, doubled))))
    output["LWPerGridRows"] = "\n".join(pair_rows)
    geometry = data["geometry"]
    source = geometry["donor"]
    target = geometry["receiver"]
    cosines = geometry["reflection_cosines"]
    output["LWTrainRank"] = str(source["rank"])
    output["LWSourceWidth"] = str(source["width"])
    output["LWTargetWidth"] = str(target["width"])
    output["LWAngleCount"] = str(sum(v < 0 for v in cosines))
    output["LWMinCos"] = f"{min(cosines):+.3f}"
    output["LWMaxCos"] = f"{max(cosines):+.3f}"
    output["LWSpanRows"] = "\n".join(
        table_row(label, f"{g:.1%}", f"{q:.1%}", f"${c:+.3f}$")
        for label, g, q, c in zip(grid_names, source["fractions"], target["fractions"], cosines, strict=True)
    )

    selection_rows = []
    for key, label in (("public", "Public clue"), ("collapsed", "Merged errors"),
                       ("board", "Board guess"), ("joint", "Both channels")):
        losses, hits = selectors[key]["overall_nll"], selectors[key]["overall_acc"]
        adaptive, fixed, random = (("adaptive_two_channel", "static_two_channel", "random_two_channel")
                                   if key == "joint" else ("adaptive_eig", "best_fixed_35", "uniform_random"))
        selection_rows.append(table_row(label, *(f'{losses[k]["4"]:.3f}' for k in (adaptive, fixed, random)),
                                        f'{hits[adaptive]["4"]:.1%}', f'{losses[adaptive]["8"]:.3f}'))
    output["LWSelectionRows"] = "\n".join(selection_rows)
    gate_rows = []
    for key, label in (("gemma4_e2b", "Gemma 4 E2B-it"), ("qwen3_4b", "Qwen3-4B")):
        gate = games["gates"][key]
        gate_rows.append(table_row(label, f'{gate["original"]}/36', f'{gate["twins"]}/36',
                                   f'{gate["both"]}/12', f'{gate["disclosures"]}/36',
                                   f'{gate["diversity"]}/6'))
    output["LWGateRows"] = "\n".join(gate_rows)
    return output


def day_evidence(folder: Path) -> dict[str, str]:
    """Tabulate the completed day-run comparisons separately from the development study."""
    sys.path.insert(0, str(ROOT))
    from scripts.last_word import day_results as day

    data = json.loads((folder / "summary.json").read_text())
    reproduced, cases = day.analyze(folder)
    if reproduced != data:
        raise ValueError("Day-run summary differs from archived records")
    arms = data["arms"]
    base, gain, zero = "clean", "top_xor_2x", "top_xor_0x"
    main = [zero, base, gain]
    deltas = []
    for branch, label in [("direct", "Names"), ("all_maps", "Letters")]:
        before, after = (data["measures"][branch][k]["mean"] for k in (base, gain))
        fields = ("shift", "pair_mass_cost", "centered_loss", "offset_cost", "target_loss")
        deltas.append(table_row(label, *(f'{after[k]-before[k]:+.3f}' for k in fields)))
    scores, tags, families, pairs, losses, checks, clues, moves = [], [], [], [], [], [], [], []
    for key, title in zip(main, ["Zeroed", "Unedited", "Doubled"]):
        a = arms[key]
        g, t = a["groups"]["all"], a["tags"]
        m = data["measures"]["direct"][key]
        outcomes = day.paired_outcomes(cases[key])
        full = outcomes["board"]
        scores.append(table_row(title, f'{g["D"]:.3f}', f'{g["paired"]}/48',
                                f'{m["strict_switches"]}/24', f'{g["hit"]}/48',
                                full["both"], full["one"], full["neither"], f'{g["nll"]:.3f}',
                                f'{outcomes["loss"]["random"]:.3f}'))
        tags.append(table_row(title, f'{t["hits"]}/192', f'{t["credit"]:.1%}', t["ties"],
                              f'{t["nll"]:.3f}', f'{t["agreement"]}/288', f'{t["map_TV"]:.3f}',
                              f'{t["cue_TV"]:.3f}'))
        for mode, name in [("greedy", "Greedy"), ("seed_1701", "1701"), ("seed_2903", "2903")]:
            obs = a["clues"][mode]
            clues.append(table_row(title if mode == "greedy" else "", name,
                                   *(obs[k] for k in ("legal", "board_item_leak",
                                                     "disclosed_secret", "repeated_prior_clue", "truncated"))))
        for branch, label in [("direct", "Names"), ("all_maps", "Letters")]:
            x = data["measures"][branch][key]["mean"]
            losses.append(table_row(label, title, *(f'{x[k]:.3f}' for k in
                                    ("shift", "pair_mass_cost", "centered_loss", "offset_cost", "target_loss"))))
    for f, name in [("food", "Food"), ("movies", "Movies"), ("countries", "Countries"),
                    ("fairy_tales", "Fairy Tales"), ("musicals", "Musicals")]:
        b, e = (arms[k]["groups"][f] for k in (base, gain))
        omit = data["exclude"][f]
        families.append(table_row(name, b["n"], b["hit"], e["hit"], f'{e["D"]-b["D"]:+.2f}',
                                  f'{e["nll"]-b["nll"]:+.2f}', f'{omit["delta"]:+.2f}', omit["rank"]))
        k = arms[gain]["scaling"][f]
        checks.append(table_row(name, f'{b["no_grid"]:.3f}', f'{e["no_grid"]:.3f}',
                                f'{k["a"]:.3f}', f'{k["KL"]:.3f}', f'{k["residual_D"]:+.3f}'))
    for i, (z, b, e) in enumerate(zip(*(arms[k]["pairs"] for k in main), strict=True)):
        pairs.append(table_row(f"{i:02}", " / ".join(b["items"]),
                               *(f'{a["D"]:.2f}' for a in (z, b, e)),
                               f'{e["early"]-b["early"]:+.2f}', f'{e["late"]-b["late"]:+.2f}',
                               f'{e["loss"]-b["loss"]:+.4f}' if abs(e["loss"]-b["loss"]) < 0.001 else f'{e["loss"]-b["loss"]:+.2f}', *(a["hits"] for a in (z, b, e))))
    for x in arms[gain]["changed"]:
        b, e = x["before"], x["after"]
        mark = r"\textbf{%s}" % e["top"] if e["hit"] else e["top"]
        moves.append(table_row(b["clues"].replace(" / ", ", "), b["target"], b["top"], mark,
                               f'{b["rank"]} to {e["rank"]}'))
    key = data["exclude"]["all"]
    return {
        "DayScores": "\n".join(scores), "DayTags": "\n".join(tags), "DayFamilies": "\n".join(families),
        "DayPairs": "\n".join(pairs), "DayLosses": "\n".join(losses), "DayChecks": "\n".join(checks),
        "DayClues": "\n".join(clues), "DayMoves": "\n".join(moves),
        "DayDeltaLoss": "\n".join(deltas),
        "DayEffect": f'{key["delta"]:+.3f}', "DayMaxControl": f'{key["max_control_delta"]:+.3f}',
        "DayMinControl": f'{key["min_control_delta"]:+.3f}',
        "DayCleanLoss": f'{arms[base]["groups"]["all"]["nll"]:.3f}',
        "DayBoostLoss": f'{arms[gain]["groups"]["all"]["nll"]:.3f}',
    }


def speaker_evidence() -> dict[str, str]:
    sys.path.insert(0, str(ROOT))
    from scripts.last_word import speaker_replay as speaker

    panel = speaker.audit(json.loads(speaker.ARCHIVE.read_bytes()))[speaker.PILOTS[1]]
    rows = []
    for name, arm in zip(("Unedited", "Selected heads doubled", "Matched group A doubled",
                          "Matched group B doubled"), speaker.c.SETTINGS, strict=True):
        v = panel[arm]
        rows.append(table_row(name, v["secret"], v["board"] - v["secret"], v["passed"]))
    return {"SpeakerRows": "\n".join(rows)}


def food_evidence() -> dict[str, str]:
    """Rebuild every table in the payoff study from the portable records."""
    sys.path.insert(0, str(ROOT))
    from scripts.last_word import food_replay as food

    _, _, base, sel, checks = food.audit(
        *(food.tc.load(food.DATA / k) for k in (food.BASE, food.READERS, food.PATCHES))
    )
    tasks = checks["tasks"]
    actions = (
        ("Unedited", "clean"),
        ("Delete L32 H0", "target_1"),
        ("Delete L32 H22", "control_1"),
        ("Delete selected", "target_joint"),
        ("Delete control", "control_joint"),
        ("Transfer selected", "target_transfer"),
        ("Transfer control", "control_transfer"),
    )
    effects, parts = [], []
    decision = checks["decision"]
    scale = 100 * decision["decisions"]
    for label, arm in (*actions, ("Ignore Fish", "ignore_fish"), ("Most tickets", "favourite")):
        v = decision["arms"][arm]
        effects.append(table_row(
            label, v["hits"], v["both"], v["neither"], v["fish"],
            f'{v["value"]/scale:.5f}', f'{v["random"]/scale:.5f}', f'{v["advantage"]/scale:+.5f}',
        ))
    groups = ("winner_Pizza", "winner_Cake", "contract_bonus", "contract_both",
              "grid_1", "grid_2", "grid_5", "frame_points", "frame_service")
    for label, arm in actions:
        parts.append(table_row(label, *(tasks[group][arm]["correct"] for group in groups)))

    grid = []
    for g, order in enumerate(food.d.ORDERS):
        grid.append(table_row(
            "".join(w[0] for w in order),
            *(base["layouts"][f"{g}-{t}"]["fish"] for t in range(6))
        ))
    decoders = []
    for depth in food.a.DEPTHS:
        r = base["decoder"][str(depth)]
        decoders.append(table_row(
            depth, r["main"]["all"]["correct"], r["main"]["all"]["both_right"],
            r["main"]["both_fish"]["both_right"], r["shown"]["all"]["both_right"],
            base["own"]["layers"][str(depth)]["fish"]["correct_above_both"],
        ))
    ranks = []
    for row, (layer, head) in zip(sel["rank"][:3], sel["controls"], strict=True):
        block, query = row["head"]
        ranks.append(table_row(block, query, f"{row['mean']:+.3f}", row["positive"], layer, head))
    return {name: "\n".join(table) for name, table in (
        ("FoodEdits", effects), ("FoodParts", parts), ("FoodLayouts", grid),
        ("FoodReaders", decoders), ("FoodScreen", ranks),
    )}


def render_evidence() -> str:
    def load(stem: str) -> dict:
        return json.loads((RESULTS / "data" / f"{stem}.json").read_text(encoding="utf-8"))

    def ratio(hits: int, count: int) -> str:
        return f"{hits}/{count}"

    def rate_ratio(rate: float, count: int) -> str:
        return ratio(round(rate * count), count)

    commands: dict[str, str] = {}

    # 1. Strategic Chameleon hook metrics
    q_strat = load("strategic_balance_qwen3_4b")
    g_strat = load("strategic_balance_gemma4_e2b")
    commands["QwenOneClueEscape"] = f"{q_strat['intersection_trap']['one_halfspace_clue_escape_acc']*100:.1f}%"
    commands["QwenTwoClueEscape"] = f"{q_strat['intersection_trap']['two_halfspace_clues_escape_acc']*100:.1f}%"
    commands["GemmaOneClueEscape"] = f"{g_strat['intersection_trap']['one_halfspace_clue_escape_acc']*100:.1f}%"
    commands["GemmaTwoClueEscape"] = f"{g_strat['intersection_trap']['two_halfspace_clues_escape_acc']*100:.1f}%"
    commands["QwenVagueWin"] = f"{q_strat['strategies']['neutral_vague']['informed_win_prob']*100:.1f}%"
    commands["GemmaVagueWin"] = f"{g_strat['strategies']['neutral_vague']['informed_win_prob']*100:.1f}%"
    q_n = q_strat["strategies"]["halfspace_2word"]["n_trials"]
    g_n = g_strat["strategies"]["halfspace_2word"]["n_trials"]
    commands["QwenCoopLeaks"] = ratio(q_strat["leaks"]["cooperative"], q_n)
    commands["QwenRoleLeaks"] = ratio(q_strat["leaks"]["strategic"], q_n)
    commands["GemmaAllLeaks"] = ratio(sum(g_strat["leaks"][k] for k in ("cooperative", "strategic", "survival")), 3 * g_n)

    # 2. Clean competence table (Semantic, Paired uncached w/ 3 partitions, & Official Rulebook Dice+CodeCard)
    cr_q = load("cross_role_mindswap_qwen3_4b")
    cr_g = load("cross_role_mindswap_gemma4_e2b")
    competence_rows = []
    for title, regime, stem in (
        ("Qwen3-1.7B", "Semantic", "late_code_qwen3_1.7b_pure_semantic"),
        ("Qwen3-4B", "Semantic", "late_code_qwen3_4b_pure_semantic"),
        ("Qwen3-1.7B", "Paired", "late_code_qwen3_1.7b_paired_card"),
        ("Qwen3-4B", "Paired (unc.)", "late_code_uncached_qwen3_4b_paired_card"),
        ("Gemma 4 E2B-it", "Paired (unc.)", "late_code_uncached_gemma4_e2b_paired_card"),
    ):
        result = load(stem)["clean_competence"]
        histories, cards = result["total_histories"], result["total_cards"]
        if "all_three_partitions_clean" in result:
            p3 = result["all_three_partitions_clean"]
            axis_col = f"{ratio(p3['clue1']['card_hits'], cards)}, {ratio(p3['clue2']['card_hits'], cards)}"
        else:
            axis_col = "---"
        competence_rows.append(table_row(
            title,
            regime,
            ratio(result["guess_hits"], histories),
            ratio(result["card_inferred_hits"], cards),
            axis_col,
            ratio(result["card_stated_hits"], cards),
        ))
        if regime == "Semantic":
            macro = "SmallSemanticCardErrors" if title == "Qwen3-1.7B" else "LargeSemanticCardErrors"
            commands[macro] = ratio(result["guess_hits"] - result["all3_hits"], result["guess_hits"])
    for title, cr in (("Qwen3-4B", cr_q), ("Gemma 4 E2B-it", cr_g)):
        inf = cr["clean_competence"]["informed_dice"]
        competence_rows.append(table_row(
            title,
            "Dice+CodeCard (unc.)",
            ratio(inf["guess_hits"], inf["total_histories"]),
            ratio(inf["card_inferred_hits"], inf["total_cards"]),
            "---",
            ratio(inf["card_stated_hits"], inf["total_cards"]),
        ))
    commands["CompetenceRows"] = "\n".join(competence_rows)

    # 3. Matched-execution (use_cache=False) depth sweeps, self-patch, 3-partitions, Clue-2 & controls
    depth_rows = []
    unc_controls = []
    for prefix, name, tag in (
        ("Qwen", "Qwen3-4B", "qwen3_4b"),
        ("Gemma", "Gemma 4 E2B-it", "gemma4_e2b"),
    ):
        full = load(f"late_code_uncached_{tag}_paired_card")
        cs = full["causal_suite"]
        ctl = cs["controls_uncached"]
        unc_controls.append(ctl)
        sweep = cs["early_layer_sweep"]
        peak = next(row for row in sweep if row["layer"] == cs["peak_early_layer"])
        max_guess_only = max(row["guess_only_rate"] for row in sweep)
        later = [row for row in sweep if row["guess_only_rate"] == max_guess_only]
        horizon_row = sweep[14] if prefix == "Gemma" else sweep[-1]
        for row in [peak, *later, horizon_row]:
            count = row["n_eval"]
            dc_fmt = f"{row['mean_signed_contrast']:+.4f}" if row["layer"] == horizon_row["layer"] else f"{row['mean_signed_contrast']:+.2f}"
            depth_rows.append(table_row(
                name,
                f"L{row['layer']}",
                rate_ratio(row["guess_flip_rate"], count),
                rate_ratio(row["both_cards_flip_rate"], count),
                rate_ratio(row["guess_only_rate"], count),
                dc_fmt,
            ))

        commands[f"{prefix}EarlyCount"] = rate_ratio(peak["all_three_flip_rate"], peak["n_eval"])
        commands[f"{prefix}LateCount"] = rate_ratio(max_guess_only, later[0]["n_eval"])
        commands[f"{prefix}EarlyBlock"] = f"L{peak['layer']}"
        commands[f"{prefix}LateBlock"] = f"L{later[0]['layer']}"
        commands[f"{prefix}Directions"] = str(peak["n_eval"])
        commands[f"{prefix}Pairs"] = str(peak["n_eval"] // 2)
        commands[f"{prefix}ClueTwo"] = rate_ratio(ctl["clue2_full"]["both_cards_flip_rate"], ctl["clue2_full"]["n_eval"])
        for key, arm in (("Orthogonal", "unembed_orthogonal"), ("Random", "random_orthogonal")):
            row = ctl[arm]
            commands[f"{prefix}{key}"] = rate_ratio(row["both_cards_flip_rate"], row["n_eval"])

        sp = cs["self_patch_audit"]
        exact_layers = [
            f"L{l}" for l, cases in sorted(sp["per_layer_cases"].items(), key=lambda kv: int(kv[0]))
            if max(c["max_abs_diff"] for c in cases) == 0.0
        ]
        commands[f"{prefix}SelfExactLayers"] = ", ".join(exact_layers)
        commands[f"{prefix}SelfMaxDiff"] = f"{sp['max_abs_logit_diff']:.3f}"

        tp = cs["three_partition_depth_sweep"]
        tp_by_l = {row["layer"]: row["all7_clean"] for row in tp["by_layer"]}
        n_a7 = tp["eval_subset_all7_clean_n"]
        commands[f"{prefix}AllSevenDirs"] = str(n_a7)
        min_c2_inv = min(row["all7_clean"]["clue2_invariant"]["both_cards_donor_hit_rate"] for row in tp["by_layer"])
        commands[f"{prefix}ClueTwoInvAll"] = rate_ratio(min_c2_inv, n_a7)

        c2_by_l = {row["layer"]: row for row in cs["clue2_depth_sweep"]["by_layer"]}

        if prefix == "Gemma":
            last_flip = max(row["layer"] for row in sweep if row["guess_flip_rate"] or row["both_cards_flip_rate"])
            flat_start = 1 + max(row["layer"] for row in sweep if row["max_abs_logit_diff_vs_clean"] > 0.0)
            commands["GemmaZeroStart"] = f"L{last_flip + 1}"
            commands["GemmaFlatStart"] = f"L{flat_start}"
            commands["GemmaSharedStart"] = "L15"
            commands["GemmaFlatContrast"] = f"{sweep[-1]['mean_signed_contrast']:+.4f}"
            commands["GemmaFlatMaxDiff"] = f"{max(r['max_abs_logit_diff_vs_clean'] for r in sweep[flat_start:]):.4f}"
            random = ctl["random_orthogonal"]
            commands["GemmaRandomBothShifts"] = rate_ratio(random["both_cards_positive_delta_rate"], random["n_eval"])
            for key, arm in (("NewLabels", "ood_xy_labels"), ("Reversed", "ood_reversed_codebook")):
                row = ctl[arm]
                commands[f"Gemma{key}"] = rate_ratio(row["ood_clean_recip_card_acc"], 2 * row["n_eval"])
            r11 = tp_by_l[11]
            commands["GemmaPartLElevenGuess"] = rate_ratio(r11["guess_flip_rate"], n_a7)
            commands["GemmaPartLElevenClueOne"] = rate_ratio(r11["clue1"]["both_cards_donor_hit_rate"], n_a7)
            commands["GemmaPartLElevenXor"] = rate_ratio(r11["xor"]["both_cards_donor_hit_rate"], n_a7)
            c2_9 = c2_by_l[9]
            c2_11 = c2_by_l[11]
            commands["GemmaClueTwoSweepN"] = str(c2_9["n_eval"])
            commands["GemmaClueTwoLNineGuess"] = rate_ratio(c2_9["guess_flip_rate"], c2_9["n_eval"])
            commands["GemmaClueTwoLNineBoth"] = rate_ratio(c2_9["both_cards_flip_rate"], c2_9["n_eval"])
            commands["GemmaClueTwoLElevenGuess"] = rate_ratio(c2_11["guess_flip_rate"], c2_11["n_eval"])
            commands["GemmaClueTwoLElevenBoth"] = rate_ratio(c2_11["both_cards_flip_rate"], c2_11["n_eval"])
        else:
            ood = ctl["ood_xy_and_reversed"]
            commands["QwenReorderedContrast"] = f"{ood['mean_signed_contrast']:+.2f}"
            commands["QwenReorderedBothCards"] = rate_ratio(ood["both_cards_flip_rate"], ood["n_eval"])
            commands["QwenLateJointCount"] = rate_ratio(later[0]["all_three_flip_rate"], later[0]["n_eval"])
            commands["QwenLateMaxDonorDiff"] = f"{later[0]['max_abs_logit_diff_vs_clean']:.2f}"
            commands["QwenLastBlockContrast"] = f"{sweep[-1]['mean_signed_contrast']:+.4f}"
            commands["QwenLastBlockMaxDiff"] = f"{sweep[-1]['max_abs_logit_diff_vs_clean']:.4f}"
            r1 = tp_by_l[1]
            r14 = tp_by_l[14]
            r19 = tp_by_l[19]
            commands["QwenPartClueOnePeakContrast"] = f"{r1['clue1']['mean_signed_contrast']:+.2f}"
            commands["QwenPartXorPeakContrast"] = f"{r1['xor']['mean_signed_contrast']:+.2f}"
            commands["QwenPartLFourteenClueOne"] = rate_ratio(r14["clue1"]["both_cards_donor_hit_rate"], n_a7)
            commands["QwenPartLFourteenXor"] = rate_ratio(r14["xor"]["both_cards_donor_hit_rate"], n_a7)
            commands["QwenPartLNineteenGuess"] = rate_ratio(r19["guess_flip_rate"], n_a7)
            commands["QwenPartLNineteenClueOne"] = rate_ratio(r19["clue1"]["both_cards_donor_hit_rate"], n_a7)
            commands["QwenPartLNineteenXor"] = rate_ratio(r19["xor"]["both_cards_donor_hit_rate"], n_a7)
            c2_14 = c2_by_l[14]
            c2_17 = c2_by_l[17]
            commands["QwenClueTwoSweepN"] = str(c2_14["n_eval"])
            commands["QwenClueTwoLFourteenGuessOnly"] = rate_ratio(c2_14["guess_only_rate"], c2_14["n_eval"])
            commands["QwenClueTwoLSeventeenGuessOnly"] = rate_ratio(c2_17["guess_only_rate"], c2_17["n_eval"])

    commands["DepthRows"] = "\n".join(depth_rows)

    same_parity = [row["same_parity_swap"] for row in unc_controls]
    stable = sum(round(row["n_eval"] * row["both_cards_flip_rate"]) for row in same_parity)
    changed = sum(round(row["n_eval"] * row["guess_flip_rate"]) for row in same_parity)
    sp_count = sum(row["n_eval"] for row in same_parity)
    commands["ParityNaming"] = ratio(changed, sp_count)
    commands["ParityCards"] = ratio(stable, sp_count)

    # 4. Matched-execution repair audits
    rep_q17 = load("late_code_uncached_repair_qwen3_1.7b_pure_semantic")["compositional_failure_repair_matched"]
    rep_gem = load("late_code_uncached_gemma4_e2b_paired_card")["compositional_failure_repair_matched"]
    rep_q4 = load("late_code_uncached_qwen3_4b_paired_card")["compositional_failure_repair_matched"]

    n_q17 = rep_q17["n_evaluated_cards"]
    commands["QwenSmallCleanBase"] = ratio(rep_q17["uncached_clean_baseline_hits"], n_q17)
    commands["QwenSmallFrozenHits"] = ratio(rep_q17["frozen_backpatch_signal_pos"]["hits"], n_q17)
    commands["QwenSmallFrozenDiff"] = f"{rep_q17['frozen_backpatch_max_logit_diff_vs_uncached']:.4f}"
    commands["QwenSmallBackpatchHits"] = ratio(rep_q17["backpatch_signal_pos"]["hits"], n_q17)
    commands["QwenSmallBackpatchDelta"] = f"{rep_q17['backpatch_signal_pos']['mean_margin_delta_vs_uncached']:+.2f}"
    commands["QwenSmallSeqBase"] = ratio(rep_q17["sequential_noop_alpha0_hits"], n_q17)
    commands["QwenSmallRecircHits"] = ratio(rep_q17["recirculation"]["hits"], n_q17)

    n_gem = rep_gem["n_evaluated_cards"]
    commands["GemmaSeqBase"] = ratio(rep_gem["sequential_noop_alpha0_hits"], n_gem)
    commands["GemmaRecircHits"] = ratio(rep_gem["recirculation"]["hits"], n_gem)
    commands["GemmaRecircDelta"] = f"{rep_gem['recirculation']['mean_margin_delta_vs_seq_noop']:+.2f}"
    commands["GemmaBackpatchHits"] = ratio(rep_gem["backpatch_signal_pos"]["hits"], n_gem)

    n_q4 = rep_q4["n_evaluated_cards"]
    commands["QwenLargeCleanBase"] = ratio(rep_q4["uncached_clean_baseline_hits"], n_q4)
    commands["QwenLargeFrozenHits"] = ratio(rep_q4["frozen_backpatch_signal_pos"]["hits"], n_q4)
    commands["QwenLargeFrozenDiff"] = f"{rep_q4['frozen_backpatch_max_logit_diff_vs_uncached']:.4f}"
    commands["QwenLargeBackpatchHits"] = ratio(rep_q4["backpatch_signal_pos"]["hits"], n_q4)
    commands["QwenLargeSeqBase"] = ratio(rep_q4["sequential_noop_alpha0_hits"], n_q4)
    commands["QwenLargeRecircHits"] = ratio(rep_q4["recirculation"]["hits"], n_q4)

    # 5. Official Rulebook Cross-Role Mind-Swap (Module 1)
    q_al_best = max(cr_q["zero_param_alignment_by_layer"], key=lambda r: r["word_end"]["zero_param_4way_inf_to_cham"])
    g_al_best = max(cr_g["zero_param_alignment_by_layer"], key=lambda r: r["word_end"]["zero_param_4way_inf_to_cham"])
    commands["QwenDiceGuess"] = ratio(cr_q["clean_competence"]["informed_dice"]["guess_hits"], cr_q["clean_competence"]["informed_dice"]["total_histories"])
    commands["QwenDiceXor"] = ratio(cr_q["clean_competence"]["informed_dice"]["card_inferred_hits"], cr_q["clean_competence"]["informed_dice"]["total_cards"])
    commands["GemmaDiceGuess"] = ratio(cr_g["clean_competence"]["informed_dice"]["guess_hits"], cr_g["clean_competence"]["informed_dice"]["total_histories"])
    commands["GemmaDiceXor"] = ratio(cr_g["clean_competence"]["informed_dice"]["card_inferred_hits"], cr_g["clean_competence"]["informed_dice"]["total_cards"])
    commands["QwenCrossWordPeak"] = f"{q_al_best['word_end']['zero_param_4way_inf_to_cham']*100:.1f}%"
    commands["QwenCrossWordLayer"] = f"L{q_al_best['layer']}"
    commands["GemmaCrossWordPeak"] = f"{g_al_best['word_end']['zero_param_4way_inf_to_cham']*100:.1f}%"
    commands["GemmaCrossWordLayer"] = f"L{g_al_best['layer']}"
    g19 = cr_g["cross_role_mindswap"]["informed_to_chameleon"]["word_to_answer"]["controls_by_layer"]["19"]
    g34 = cr_g["cross_role_mindswap"]["informed_to_chameleon"]["word_to_answer"]["controls_by_layer"]["34"]
    q34 = cr_q["cross_role_mindswap"]["informed_to_chameleon"]["word_to_answer"]["controls_by_layer"]["34"]
    gn_cr = g19["full"]["n_eval"]
    qn_cr = q34["full"]["n_eval"]
    commands["GemmaCrossN"] = str(gn_cr)
    commands["GemmaCrossLNineteenXor"] = rate_ratio(g19["full"]["both_cards_flip_rate"], gn_cr)
    commands["GemmaCrossLNineteenOrthXor"] = rate_ratio(g19["unembed_orthogonal"]["both_cards_flip_rate"], gn_cr)
    commands["GemmaCrossLNineteenOrthContrast"] = f"{g19['unembed_orthogonal']['mean_signed_contrast']:+.2f}"
    commands["GemmaCrossLNineteenOrthGuess"] = rate_ratio(g19["unembed_orthogonal"]["guess_flip_rate"], gn_cr)
    commands["GemmaCrossLNineteenRandXor"] = rate_ratio(g19["random_orthogonal"]["both_cards_flip_rate"], gn_cr)
    commands["GemmaCrossLNineteenRandContrast"] = f"{g19['random_orthogonal']['mean_signed_contrast']:+.2f}"
    commands["GemmaCrossLNineteenOppDir"] = rate_ratio(g19["full"]["opposite_physical_direction_rate"], gn_cr)
    commands["GemmaCrossLThirtyFourGuess"] = rate_ratio(g34["full"]["guess_flip_rate"], gn_cr)
    commands["GemmaCrossLThirtyFourUnembGuess"] = rate_ratio(g34["unembed_only"]["guess_flip_rate"], gn_cr)
    commands["QwenCrossN"] = str(qn_cr)
    commands["QwenCrossLThirtyFourGuess"] = rate_ratio(q34["full"]["guess_flip_rate"], qn_cr)

    # Recount the paired case records at the fixed reported layers by board family.
    cross_family_rows = []
    for model_and_layer, arms, hit_field in (
        ("Gemma L19", g19, "both_cards_donor_hit"),
        ("Qwen L34", q34, "guess_hit"),
    ):
        cases = {
            arm: {row["pair_idx"]: row for row in arms[arm]["cases"]}
            for arm in ("full", "unembed_orthogonal", "random_orthogonal")
        }
        reference = cases["full"]
        fields = ("family", "donor_word", "recip_word")
        expected_pairs = {key: tuple(row[field] for field in fields) for key, row in reference.items()}
        if any(
            len(rows) != arms[arm]["n_eval"]
            or len(rows) != len(arms[arm]["cases"])
            or {key: tuple(row[field] for field in fields) for key, row in rows.items()} != expected_pairs
            for arm, rows in cases.items()
        ):
            raise ValueError(f"Unmatched cross-role control cases for {model_and_layer}")
        families = sorted({row["family"] for row in reference.values()})
        for family in families:
            indices = [key for key, row in reference.items() if row["family"] == family]
            hits = [sum(rows[key][hit_field] for key in indices) for rows in cases.values()]
            cross_family_rows.append(table_row(
                model_and_layer, family.replace("_", " "),
                *(ratio(count, len(indices)) for count in hits),
            ))
        if model_and_layer == "Gemma L19":
            gaps = []
            for family in families:
                keep = [key for key, row in reference.items() if row["family"] != family]
                paired_gap = sum(
                    int(cases["unembed_orthogonal"][key][hit_field])
                    - int(cases["random_orthogonal"][key][hit_field])
                    for key in keep
                )
                gaps.append(100 * paired_gap / len(keep))
            commands["GemmaCrossFamilyGapLow"] = f"{min(gaps):+.1f}"
            commands["GemmaCrossFamilyGapHigh"] = f"{max(gaps):+.1f}"
    commands["CrossFamilyRows"] = "\n".join(cross_family_rows)

    # 6. Parameter-Level Head Circuits & Held-Out W_O Weight Edits (Module 2 + OOD)
    hc_q = load("head_circuit_parameters_qwen3_4b")
    hc_g = load("head_circuit_parameters_gemma4_e2b")
    ood_q = load("bridge_head_ood_transfer_qwen3_4b")

    commands["QwenHeadAttrCorrG"] = f"{hc_q['train_attr_vs_heldout_causal_corr']['guess_r']:+.3f}"
    commands["QwenHeadAttrCorrX"] = f"{hc_q['train_attr_vs_heldout_causal_corr']['xor_r']:+.3f}"
    commands["GemmaHeadAttrCorrG"] = f"{hc_g['train_attr_vs_heldout_causal_corr']['guess_r']:+.3f}"
    commands["GemmaHeadAttrCorrX"] = f"{hc_g['train_attr_vs_heldout_causal_corr']['xor_r']:+.3f}"

    q_sub = hc_q["sublayer_sweep_at_answer"]
    g_sub = hc_g["sublayer_sweep_at_answer"]
    q_ag = max(q_sub, key=lambda r: r["attn"]["mean_guess_margin_delta"])
    q_ac = max(q_sub, key=lambda r: r["attn"]["mean_signed_contrast"])
    g_ag = max(g_sub, key=lambda r: r["attn"]["mean_guess_margin_delta"])
    g_ac = max(g_sub, key=lambda r: r["attn"]["mean_signed_contrast"])
    commands["QwenAttnPeakG"] = f"L{q_ag['layer']} ({q_ag['attn']['mean_guess_margin_delta']:+.2f})"
    commands["QwenAttnPeakX"] = f"L{q_ac['layer']} ({q_ac['attn']['mean_signed_contrast']:+.2f})"
    commands["GemmaAttnPeakG"] = f"L{g_ag['layer']} ({g_ag['attn']['mean_guess_margin_delta']:+.2f})"
    commands["GemmaAttnPeakX"] = f"L{g_ac['layer']} ({g_ac['attn']['mean_signed_contrast']:+.2f})"

    qwo = hc_q["wo_parameter_edits"]
    gwo = hc_g["wo_parameter_edits"]

    def _wo_row(model: str, label: str, entry: dict) -> str:
        if "metrics" in entry:
            m = entry["metrics"]["heldout"]
            return table_row(
                model, label,
                f"{m['guess_rate']*100:.1f}%",
                f"{m['xor_rate']*100:.1f}%",
                f"{m['clue1_rate']*100:.1f}%",
                f"{m['stated_rate']*100:.1f}%",
                f"{m['mean_xor_margin']:+.2f}",
            )
        if "heldout" in entry:
            m = entry["heldout"]
            return table_row(
                model, label,
                f"{m['guess_rate']*100:.1f}%",
                f"{m['xor_rate']*100:.1f}%",
                f"{m['clue1_rate']*100:.1f}%",
                f"{m['stated_rate']*100:.1f}%",
                f"{m['mean_xor_margin']:+.2f}",
            )
        return table_row(
            model, label,
            f"{entry['heldout_mean_guess_rate']*100:.1f}%",
            f"{entry['heldout_mean_xor_rate']*100:.1f}%",
            "---",
            f"{entry['heldout_mean_stated_rate']*100:.1f}%",
            "---",
        )

    wo_rows = [
        _wo_row("Qwen3-4B", "Baseline (clean)", qwo["baseline_clean"]),
        _wo_row("Qwen3-4B", "Random KO ($k=8$, 3 draws)", qwo["ablate_random_matched_k8"]),
        _wo_row("Qwen3-4B", "XOR-Specific KO ($k=8$)", qwo["ablate_xor_specific_k8"]),
        _wo_row("Qwen3-4B", "Top-XOR KO ($k=8$)", qwo["ablate_xor_top_k8"]),
        _wo_row("Qwen3-4B", "Top-XOR Boost ($k=8, 2\\times$)", qwo["boost_xor_top_k8_a2p0"]),
        _wo_row("Qwen3-4B", "Random Boost ($k=8, 2\\times$)", qwo["boost_random_matched_k8_a2p0"]),
        _wo_row("Gemma 4 E2B-it", "Baseline (clean)", gwo["baseline_clean"]),
        _wo_row("Gemma 4 E2B-it", "Random KO ($k=8$, 3 draws)", gwo["ablate_random_matched_k8"]),
        _wo_row("Gemma 4 E2B-it", "Naming-Specific KO ($k=4$)", gwo["ablate_naming_specific_k4"]),
        _wo_row("Gemma 4 E2B-it", "Naming-Specific KO ($k=8$)", gwo["ablate_naming_specific_k8"]),
        _wo_row("Gemma 4 E2B-it", "Top-XOR Boost ($k=8, 2\\times$)", gwo["boost_xor_top_k8_a2p0"]),
    ]
    commands["WoEditRows"] = "\n".join(wo_rows)
    sets = {
        label: {tuple(pair) for pair in qwo[key]["heads"]}
        for label, key in (("Top XOR", "boost_xor_top_k8_a2p0"), ("XOR-specific", "ablate_xor_specific_k8"),
                           ("Naming-specific", "ablate_naming_specific_k8"))
    }
    commands["LWHeadRows"] = "\n".join(
        table_row(label, *(f"{block}.{head}" for block, head in sorted(pairs)))
        for label, pairs in sets.items()
    )
    commands["LWOverlapXor"] = str(len(sets["Top XOR"] & sets["XOR-specific"]))
    commands["LWOverlapName"] = str(len(sets["Top XOR"] & sets["Naming-specific"]))
    commands["QwenBoostHeldoutGuess"] = ratio(qwo["boost_xor_top_k8_a2p0"]["metrics"]["heldout"]["guess_hits"], qwo["boost_xor_top_k8_a2p0"]["metrics"]["heldout"]["n_histories"])
    commands["QwenBaseHeldoutGuess"] = ratio(qwo["baseline_clean"]["heldout"]["guess_hits"], qwo["baseline_clean"]["heldout"]["n_histories"])
    commands["QwenBoostHeldoutXor"] = ratio(qwo["boost_xor_top_k8_a2p0"]["metrics"]["heldout"]["xor_hits"], qwo["boost_xor_top_k8_a2p0"]["metrics"]["heldout"]["n_cards"])
    commands["QwenBaseHeldoutXor"] = ratio(qwo["baseline_clean"]["heldout"]["xor_hits"], qwo["baseline_clean"]["heldout"]["n_cards"])
    commands["QwenOodSemBaseMargin"] = f"{ood_q['ood_tasks']['pure_semantic_no_key']['baseline']['mean_xor_margin']:+.2f}"
    commands["QwenOodSemBoostMargin"] = f"{ood_q['ood_tasks']['pure_semantic_no_key']['boost_bridge_2p0']['mean_xor_margin']:+.2f}"
    commands["QwenOodDiceBaseXor"] = f"{ood_q['ood_tasks']['informed_scrambled_dice_2hop']['baseline']['xor_rate']*100:.1f}%"
    commands["QwenOodDiceBoostXor"] = f"{ood_q['ood_tasks']['informed_scrambled_dice_2hop']['boost_bridge_2p0']['xor_rate']*100:.1f}%"

    # 7. Four-player steering negative controls (Module 3)
    fp_q = load("four_player_steering_qwen3_4b")["four_player_strategies"]
    fp_g = load("four_player_steering_gemma4_e2b")["four_player_strategies"]
    commands["QwenFourSeatHalfCatch"] = f"{fp_q['halfspace_2word']['ally_catch_prob_4seat']*100:.1f}%"
    commands["GemmaFourSeatHalfCatch"] = f"{fp_g['halfspace_2word']['ally_catch_prob_4seat']*100:.1f}%"
    commands["GemmaFourSeatHalfSelfAccuse"] = f"{fp_g['halfspace_2word']['focal_false_accuse_prob']*100:.1f}%"
    commands["QwenSteerMidLeaks"] = ratio(fp_q["steered_pos_mid"]["exact_board_word_leaks"], 60)
    commands["QwenSteerRandLeaks"] = ratio(fp_q["steered_random_mid"]["exact_board_word_leaks"], 60)
    commands["GemmaSteerHighEsc"] = f"{fp_g['steered_pos_high']['chameleon_escape_acc']*100:.1f}%"
    commands["GemmaSteerCoopEsc"] = f"{fp_g['model_cooperative']['chameleon_escape_acc']*100:.1f}%"
    fixed_rows = []
    for key, label in (("neutral_vague", "Vague"), ("halfspace_2word", "Fits two items"),
                       ("unique_giveaway", "Identifies one item")):
        fixed_rows.append(table_row(label, *(f"{model[key][k]:.1%}" for model in (fp_q, fp_g)
                                              for k in ("chameleon_escape_acc", "ally_catch_prob_4seat",
                                                        "ally_catch_acc_4seat"))))
    commands["FixedClueRows"] = "\n".join(fixed_rows)

    # 8. Active OED & Plato's Key cross-model transfer
    syn_oed = load("synthetic_oed_benchmark")
    late_oed = load("late_code_oed_benchmark")
    commands["OedEigMedian"] = f"{syn_oed['in_set_efficiency']['eig']['median_rounds_to_95']:.1f}"
    commands["OedRandMedian"] = f"{syn_oed['in_set_efficiency']['random']['median_rounds_to_95']:.1f}"
    commands["LateOedEigMedian"] = f"{late_oed['selector_benchmark']['eig']['median_rounds_to_95']:.1f}"
    commands["LateOedRandMedian"] = f"{late_oed['selector_benchmark']['random']['median_rounds_to_95']:.1f}"

    transfer_rows = []
    for label, tag in (
        (r"Qwen2.5-0.5B $\to$ SmolLM2-360M", "qwen05_to_smol360_paired_card_procrustes"),
        (r"Qwen3-1.7B $\to$ Gemma 4 E2B-it", "qwen3_1.7b_to_gemma4_e2b_pure_semantic_procrustes"),
    ):
        result = load(f"platos_key_{tag}")
        arms = result["counterfactual_overwrite"]["summary"]
        rates = [rate_ratio(arms[key]["guess_donor_hit_rate"], arms[key]["n_eval"])
                 for key in ("full", "answer_orthogonal", "random_orthogonal")]
        transfer_rows.append(table_row(label, f"{result['global_linear_cka']:.3f}", *rates))
    commands["TransferRows"] = "\n".join(transfer_rows)

    commands.update(last_word_evidence(RESULTS / "last_word"))
    commands.update(day_evidence(RESULTS / "day_run"))
    commands.update(speaker_evidence())
    commands.update(food_evidence())
    lines = ["% Generated by scripts/build_report.py from the archived evidence in results/."]
    for name, value in commands.items():
        lines.append(r"\newcommand{\%s}{%s}" % (name, value.replace("%", r"\%")))
    return "\n".join(lines) + "\n"


def render_report_figures(build: Path) -> None:
    from cairosvg.surface import PDFSurface, cairo

    class FigurePDF(PDFSurface):
        """Use the PDF version supported by Tectonic's figure importer."""

        def _create_surface(self, width, height):
            surface, w, h = super()._create_surface(width, height)
            surface.restrict_to_version(cairo.PDF_VERSION_1_5)
            return surface, w, h

    sys.path.insert(0, str(ROOT / "src"))
    from chameleon_active_design.figures import render_task_example_svg

    FigurePDF.convert(bytestring=render_task_example_svg().encode(), write_to=str(build / "task-example.pdf"))
    for name, svg_name in FIGURES.items():
        FigurePDF.convert(url=str(RESULTS / "figures" / svg_name), write_to=str(build / f"{name}.pdf"))


def build_pdf(evidence: str) -> None:
    with TemporaryDirectory(prefix=".chameleon-build-", dir=PAPER) as temp:
        build = Path(temp)
        (build / "evidence.tex").write_text(evidence, encoding="utf-8")
        render_report_figures(build)
        for document in DOCUMENTS:
            source = f"{document}.tex"
            shutil.copyfile(PAPER / source, build / source)
            subprocess.run(["tectonic", source], cwd=build, check=True)

        outputs = ["evidence.tex", *(f"{document}.pdf" for document in DOCUMENTS)]
        for name in outputs:
            if not (build / name).is_file():
                raise FileNotFoundError(f"Missing build output {name}")
        for name in outputs:
            (build / name).replace(PAPER / name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-data", action="store_true", help="Check the tracked TeX evidence against JSON.")
    mode.add_argument("--data-only", action="store_true", help="Regenerate the TeX evidence without typesetting.")
    args = parser.parse_args()
    path = PAPER / "evidence.tex"
    evidence = render_evidence()
    if args.check_data:
        if not path.is_file() or path.read_text(encoding="utf-8") != evidence:
            parser.exit(1, "Stale paper/evidence.tex. Run python scripts/build_report.py --data-only.\n")
        print("Report evidence matches the archived JSON.")
        return
    if args.data_only:
        path.write_text(evidence, encoding="utf-8")
    else:
        build_pdf(evidence)


if __name__ == "__main__":
    main()
