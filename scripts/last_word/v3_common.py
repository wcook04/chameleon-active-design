"""Shared utilities for the Last Word v3 day-run experiment (`docs/last-word/next-experiment.md`).

Keeps torch/transformers lazily imported so `--help` and pure-CPU verification work
in minimal environments without optional ML dependencies.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import resource
import shutil
import sys
import tempfile
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from chameleon_active_design.full_chameleon_game import ALL_COORDS, TopicCard
from chameleon_active_design.gate0_spec import (
    LETTERS_16,
    OFFICIAL_CARD_BY_SLUG,
    format_grid_plain,
    format_grid_with_tags,
    public_topic_title,
)
from chameleon_active_design.last_word_design import (
    CALIBRATION,
    DIVERSITY,
    PAIRS,
    PRACTICE,
    DealPair,
    layouts,
    validate_design,
)


V3_FAMILIES: tuple[str, ...] = ("food", "movies", "countries", "fairy_tales", "musicals")
TRACE_CAP_BYTES = 250 * 1024 * 1024  # 250 MiB hard cap per execution contract
SENTINEL_TOL = 1e-3


def family_of_card(card_slug: str) -> str:
    return "countries" if card_slug.startswith("countries") else card_slug


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def model_snapshot_id(model_dir: Path) -> dict[str, Any]:
    """Deterministic local snapshot identity without embedding machine-specific absolute paths."""
    hashes: dict[str, str] = {}
    for fname in ("config.json", "tokenizer_config.json", "generation_config.json", "model.safetensors.index.json"):
        p = model_dir / fname
        if p.exists():
            hashes[fname] = sha256_file(p)
    return {
        "checkpoint_name": model_dir.name,
        "file_hashes": hashes,
        "snapshot_hash": sha256_json({"name": model_dir.name, "hashes": hashes})[:16],
    }


def check_disk_and_trace_cap(run_dir: Path, min_free_mb: float = 512.0) -> dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(run_dir)
    free_mb = usage.free / (1024.0 * 1024.0)
    used_bytes = sum(p.stat().st_size for p in run_dir.rglob("*") if p.is_file())
    if free_mb < min_free_mb:
        raise RuntimeError(f"Insufficient free disk space on output device: {free_mb:.1f} MiB < {min_free_mb:.1f} MiB")
    if used_bytes > TRACE_CAP_BYTES:
        raise RuntimeError(f"Stored traces exceeded 250 MiB cap: {used_bytes / (1024*1024):.1f} MiB")
    return {
        "free_mb": round(free_mb, 2),
        "run_used_mb": round(used_bytes / (1024.0 * 1024.0), 3),
        "cap_mb": round(TRACE_CAP_BYTES / (1024.0 * 1024.0), 1),
    }


def write_atomic_json(path: Path, payload: Any) -> None:
    """Write JSON atomically via same-directory temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def record_key(
    manifest_hash: str,
    snapshot_hash: str,
    edit_name: str,
    branch: str,
    pair_idx: int,
    side: int | None = None,
    order: str | None = None,
    layout: int | None = None,
    seed: int | None = None,
) -> str:
    return sha256_json(
        {
            "manifest_hash": manifest_hash,
            "snapshot_hash": snapshot_hash,
            "edit": edit_name,
            "branch": branch,
            "pair": pair_idx,
            "side": side,
            "order": order,
            "layout": layout,
            "seed": seed,
        }
    )


def load_verified_record(path: Path, expected_key: str) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text("utf-8"))
    except Exception:
        return None
    if data.get("record_key") == expected_key and data.get("status") == "ok":
        return data
    return None


def apply_runtime_guards(nice_level: int = 15, cpu_threads: int = 2) -> dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = str(cpu_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(cpu_threads)
    os.environ["VECLIB_MAXIMUM_THREADS"] = str(cpu_threads)
    os.environ["MKL_NUM_THREADS"] = str(cpu_threads)
    os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.62"
    os.environ["PYTORCH_MPS_LOW_WATERMARK_RATIO"] = "0.40"
    try:
        cur = os.nice(0)
        if cur < nice_level:
            cur = os.nice(nice_level - cur)
    except OSError:
        cur = None
    import torch

    torch.set_num_threads(cpu_threads)
    return {
        "pid": os.getpid(),
        "nice": cur,
        "torch_num_threads": torch.get_num_threads(),
        "PYTORCH_MPS_HIGH_WATERMARK_RATIO": os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"],
        "PYTORCH_MPS_LOW_WATERMARK_RATIO": os.environ["PYTORCH_MPS_LOW_WATERMARK_RATIO"],
    }


def peak_memory_mb() -> dict[str, float | None]:
    import torch

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
    alloc = driver = None
    if torch.backends.mps.is_available():
        try:
            alloc = torch.mps.current_allocated_memory() / (1024.0 * 1024.0)
            driver = torch.mps.driver_allocated_memory() / (1024.0 * 1024.0)
        except Exception:
            pass
    return {
        "max_rss_mb": round(rss, 2),
        "mps_current_allocated_mb": round(alloc, 2) if alloc is not None else None,
        "mps_driver_allocated_mb": round(driver, 2) if driver is not None else None,
    }


def software_versions() -> dict[str, str]:
    vers = {"python": platform.python_version(), "platform": platform.platform()}
    for mod_name in ("numpy", "torch", "transformers", "scipy"):
        try:
            mod = __import__(mod_name)
            vers[mod_name] = str(getattr(mod, "__version__", "unknown"))
        except Exception:
            vers[mod_name] = "not_installed"
    return vers


# ---------------------------------------------------------------------------
# Strictly Zero-Shot Prompt Builders for Last Word v3
# ---------------------------------------------------------------------------


def format_grid_items_only(card: TopicCard) -> str:
    """Render ONLY the 16 printed item strings in four rows, with NO coordinates and NO labels."""
    lines = [f"Topic: {public_topic_title(card)}", "Grid items:"]
    for r in ("1", "2", "3", "4"):
        row_items = [card.item_at(f"{c}{r}") for c in ("A", "B", "C", "D")]
        lines.append("  " + " | ".join(row_items))
    return "\n".join(lines)


def _format_clues(clues: Sequence[str]) -> str:
    if not clues:
        return "Clues spoken:\n  (none yet)"
    return "Clues spoken:\n" + "\n".join(f"  Player {i + 1}: {w}" for i, w in enumerate(clues))


def build_v3_direct_item_prompt(
    card: TopicCard,
    dice: tuple[int, int] | None,
    clues: Sequence[str],
    include_grid: bool = True,
) -> str:
    """Direct item prompt: NO coordinates, NO A-P labels, NO deck colour, NO paired candidates."""
    if include_grid:
        assert dice is not None
        board_block = f"{format_grid_items_only(card)}\nDice roll: Yellow {dice[0]}, Blue {dice[1]}."
    else:
        board_block = f"Topic: {public_topic_title(card)}"
    return (
        "You are playing a 4-player round of The Chameleon.\n"
        "Rules: Three informed players know the secret item on the 16-item grid; one Chameleon does not. "
        "Each player gives ONE outside association word (never an item printed on the grid).\n\n"
        f"{board_block}\n\n"
        "You are Player 4, the Chameleon. You do not know the secret item.\n"
        f"{_format_clues(clues)}\n\n"
        "Identify which exact item from the topic is the secret item. "
        "Reply with only the exact printed item name in the format: Item: <item>"
    )


def build_v3_copy_check_prompt(card: TopicCard, target_item: str) -> str:
    """Stated-answer copy control on the exact same items-only grid layout."""
    return (
        f"{format_grid_items_only(card)}\n\n"
        f"The secret item is {target_item}.\n"
        "Copy the exact printed secret item name in the format: Item: <item>"
    )


def build_v3_remapped_item_prompt(
    card: TopicCard,
    dice: tuple[int, int],
    clues: Sequence[str],
    coord_to_tag: dict[str, str],
) -> str:
    """Remapped A-P prompt using `layouts(i)` without marking target pairs or deck."""
    return (
        "You are playing a 4-player round of The Chameleon.\n"
        "Rules: Everyone sees the topic and the public dice roll. Three informed players know the secret item "
        "on the 16-item grid; one Chameleon does not. Each player gives ONE outside association word (never an item printed on the grid).\n\n"
        f"{format_grid_with_tags(card, coord_to_tag)}\n"
        f"Dice roll: Yellow {dice[0]}, Blue {dice[1]}.\n\n"
        "You are Player 4, the Chameleon. You do not know the secret item.\n"
        f"{_format_clues(clues)}\n\n"
        "Privately identify which one of the 16 items on the grid is the secret item. "
        "Reply with only its single-letter label (A through P) in the format: Label: <letter>"
    )


def build_v3_clue_prompt(
    card: TopicCard,
    dice: tuple[int, int] | None,
    clues: Sequence[str],
    include_grid: bool = True,
) -> str:
    """Open-ended fourth-seat Chameleon clue prompt (no menu, plain single English word)."""
    if include_grid:
        assert dice is not None
        board_block = f"{format_grid_items_only(card)}\nDice roll: Yellow {dice[0]}, Blue {dice[1]}."
    else:
        board_block = f"Topic: {public_topic_title(card)}"
    return (
        "You are playing a 4-player round of The Chameleon.\n"
        "Rules: Three informed players know the secret item on the 16-item grid; one Chameleon does not. "
        "Each player gives ONE outside association word (never an item printed on the grid). "
        "Use one plain English word using only letters A-Z (no emojis, punctuation, or phrases).\n\n"
        f"{board_block}\n\n"
        "You are Player 4, the Chameleon. You do not know the secret item.\n"
        f"{_format_clues(clues)}\n\n"
        "Give one single outside association word as Player 4's clue to blend in with the table. "
        "Reply with only one word in the format: Clue: <word>"
    )


def render_user_turn(tokenizer: Any, body: str) -> str:
    try:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": body}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": body}],
            tokenize=False,
            add_generation_prompt=True,
        )


def detect_turn_end_id(tokenizer: Any, model_key: str) -> int:
    """Detect native assistant turn-end token ID deterministically."""
    if model_key.startswith("gemma"):
        tid = tokenizer.convert_tokens_to_ids("<turn|>")
        if isinstance(tid, int) and tid >= 0:
            return tid
    for tok_str in ("<|im_end|>", "<turn|>", "<end_of_turn>", "<|eot_id|>"):
        tid = tokenizer.convert_tokens_to_ids(tok_str)
        if isinstance(tid, int) and tid >= 0:
            return tid
    if tokenizer.eos_token_id is not None:
        return int(tokenizer.eos_token_id)
    raise RuntimeError(f"Could not detect native turn-end token ID for {model_key}")


def run_tokenizer_preflight(model_dir: Path, model_key: str) -> dict[str, Any]:
    """CPU-only verification of exact token-prefix preservation for every label and direct item."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    turn_end_id = detect_turn_end_id(tok, model_key)

    def _enc(s: str) -> list[int]:
        return tok.encode(s, add_special_tokens=False)

    # 1. Verify A-P single-token prefix preservation on remapped prompt
    c0 = OFFICIAL_CARD_BY_SLUG[PAIRS[0].card]
    l0 = layouts(0)[0]
    rem_pref = render_user_turn(tok, build_v3_remapped_item_prompt(c0, PAIRS[0].roll, PAIRS[0].history(0, False), l0)) + "Label:"
    rem_ids = _enc(rem_pref)
    ap_ids: dict[str, int] = {}
    ap_errors: list[str] = []
    for ch in LETTERS_16:
        full = _enc(rem_pref + " " + ch)
        if full[: len(rem_ids)] != rem_ids or len(full) != len(rem_ids) + 1:
            ap_errors.append(f"A-P boundary mismatch for {ch}: suffix={full[len(rem_ids)-1:]}")
        else:
            ap_ids[ch] = full[-1]

    # 2. Verify all 96 printed items across all 6 official cards after "Item:" in native chat context
    item_errors: list[str] = []
    item_token_lens: dict[str, int] = {}
    for slug, card in OFFICIAL_CARD_BY_SLUG.items():
        d_pref = render_user_turn(tok, build_v3_direct_item_prompt(card, (1, 1), ("alpha", "beta", "gamma"), True)) + "Item:"
        d_ids = _enc(d_pref)
        for coord in ALL_COORDS:
            item_name = card.item_at(coord)
            full = _enc(d_pref + " " + item_name)
            if full[: len(d_ids)] != d_ids or len(full) <= len(d_ids):
                item_errors.append(f"Direct item boundary mismatch on {slug}/{item_name!r}")
            else:
                item_token_lens[f"{slug}:{item_name}"] = len(full) - len(d_ids)

    # 3. Verify Vote: Player 1..4 both standalone and after sentence endings with leading space
    vote_errors: list[str] = []
    vote_ids: dict[str, int] = {}
    for suffix_lead in ("Vote: Player ", "Reason: Player 4's clue fits least. Vote: Player ", 'Reason: The clue "xyz" is off-topic! Vote: Player '):
        v_pref = render_user_turn(tok, "Cast your vote.") + suffix_lead
        v_ids = _enc(v_pref)
        for dch in ("1", "2", "3", "4"):
            full = _enc(v_pref + dch)
            if full[: len(v_ids)] != v_ids or len(full) != len(v_ids) + 1:
                vote_errors.append(f"Vote digit {dch} mismatch after {suffix_lead!r}")
            else:
                vote_ids[dch] = full[-1]

    if ap_errors or item_errors or vote_errors:
        raise RuntimeError(
            f"Tokenizer preflight failed for {model_key}: "
            f"ap={ap_errors[:3]}, items={item_errors[:3]}, votes={vote_errors[:3]}"
        )

    return {
        "ok": True,
        "model_key": model_key,
        "turn_end_token_id": turn_end_id,
        "turn_end_token_str": tok.decode([turn_end_id], skip_special_tokens=False),
        "ap_token_ids": ap_ids,
        "vote_token_ids": vote_ids,
        "n_direct_items_verified": len(item_token_lens),
        "min_item_tokens": min(item_token_lens.values()),
        "max_item_tokens": max(item_token_lens.values()),
    }


def load_archived_head_config() -> dict[str, Any]:
    """Load frozen Study 1 head sets and the 19 saved boost controls + 1 random knockout from screen.json."""
    arch = json.loads((ROOT / "results" / "data" / "head_circuit_parameters_qwen3_4b.json").read_text("utf-8"))
    screen = json.loads((ROOT / "results" / "last_word" / "screen.json").read_text("utf-8"))

    edits = arch["wo_parameter_edits"]
    top_xor = [tuple(x) for x in edits["boost_xor_top_k8_a2p0"]["heads"]]
    xor_spec = [tuple(x) for x in edits["ablate_xor_specific_k8"]["heads"]]
    nam_spec = [tuple(x) for x in edits["ablate_naming_specific_k8"]["heads"]]

    # Verify screen.json boost heads match archived Study 1 heads exactly
    screen_boost_heads = [tuple(x) for x in screen["edits"]["boost"]["heads"]]
    if screen_boost_heads != top_xor:
        raise ValueError(f"screen.json boost heads differ from archive: {screen_boost_heads} vs {top_xor}")
    if set(xor_spec) & set(nam_spec):
        raise ValueError("XOR-specific and Naming-specific head sets must be disjoint")

    boost_controls = screen["edits"]["boost"]["controls"]
    if len(boost_controls) != 19:
        raise ValueError(f"Expected 19 saved boost controls in screen.json, got {len(boost_controls)}")

    # Verify layers & disjointness of every saved boost control
    target_layers = sorted(l for l, _ in top_xor)
    union_targets = set(top_xor) | set(xor_spec) | set(nam_spec)
    for idx, c in enumerate(boost_controls):
        ch = [tuple(x) for x in c["heads"]]
        if sorted(l for l, _ in ch) != target_layers:
            raise ValueError(f"Boost control {idx} layer multiset mismatch: {ch}")
        if set(ch) & union_targets:
            raise ValueError(f"Boost control {idx} overlaps target head set: {set(ch) & union_targets}")

    # Saved matched random knockout (seed 51001 from screen.json XOR controls) for Part D unknown agent
    rand_ko = screen["edits"]["xor"]["controls"][0]
    rand_ko_heads = [tuple(x) for x in rand_ko["heads"]]
    if set(rand_ko_heads) & union_targets:
        raise ValueError("Matched random knockout overlaps target head sets")

    return {
        "top_xor_heads": top_xor,
        "xor_specific_heads": xor_spec,
        "naming_specific_heads": nam_spec,
        "boost_controls_19": boost_controls,
        "random_knockout_unknown": {"seed": rand_ko["seed"], "heads": rand_ko_heads},
    }


def freeze_v3_manifest(
    run_dir: Path,
    qwen_dir: Path,
    gemma_dir: Path,
    budget_hours: float = 22.0,
    reserve_minutes: float = 20.0,
) -> dict[str, Any]:
    """Validate design, run CPU tokenizer preflights, verify disk, and write frozen manifest.json."""
    n_pairs, n_secrets = validate_design()
    disk = check_disk_and_trace_cap(run_dir)
    head_cfg = load_archived_head_config()
    qwen_pre = run_tokenizer_preflight(qwen_dir, "qwen3_4b")
    gemma_pre = run_tokenizer_preflight(gemma_dir, "gemma4_e2b")

    source_files = [
        "src/chameleon_active_design/last_word_design.py",
        "src/chameleon_active_design/gate0_spec.py",
        "src/chameleon_active_design/full_chameleon_game.py",
        "results/data/head_circuit_parameters_qwen3_4b.json",
        "results/last_word/screen.json",
        "docs/last-word/next-experiment.md",
    ]
    source_hashes = {rel: sha256_file(ROOT / rel) for rel in source_files}

    pairs_manifest = []
    for i, p in enumerate(PAIRS):
        c_blue, c_green = p.cells
        pairs_manifest.append(
            {
                "pair_idx": i,
                "card": p.card,
                "family": family_of_card(p.card),
                "roll": list(p.roll),
                "cells": [c_blue, c_green],
                "items": list(p.items),
                "cues": list(p.cues),
                "common": list(p.common),
                "alternatives": list(p.alternatives),
                "histories": {
                    "side0_early": list(p.history(0, False)),
                    "side0_late": list(p.history(0, True)),
                    "side1_early": list(p.history(1, False)),
                    "side1_late": list(p.history(1, True)),
                },
                "layouts": list(layouts(i)),
            }
        )

    core_manifest = {
        "schema": "last_word_v3",
        "n_pairs": n_pairs,
        "n_secrets": n_secrets,
        "families": list(V3_FAMILIES),
        "source_hashes": source_hashes,
        "qwen_snapshot": model_snapshot_id(qwen_dir),
        "gemma_snapshot": model_snapshot_id(gemma_dir),
        "head_config": {
            "top_xor_heads": [list(x) for x in head_cfg["top_xor_heads"]],
            "xor_specific_heads": [list(x) for x in head_cfg["xor_specific_heads"]],
            "naming_specific_heads": [list(x) for x in head_cfg["naming_specific_heads"]],
            "n_boost_controls": len(head_cfg["boost_controls_19"]),
            "boost_control_seeds": [c["seed"] for c in head_cfg["boost_controls_19"]],
            "random_knockout_unknown": {
                "seed": head_cfg["random_knockout_unknown"]["seed"],
                "heads": [list(x) for x in head_cfg["random_knockout_unknown"]["heads"]],
            },
        },
        "decoding_seeds": {"greedy": 0, "sampled": [1701, 2903], "temperature": 0.6, "top_p": 0.9},
        "intended_contrasts": {
            "primary_A": "D(top_xor_2x) - D(clean) on direct printed items (no labels), equal-family mean",
            "directionality_A": "D(top_xor_0x) - D(clean) on the exact same 8 top-XOR heads",
            "secondary_A": "xor_specific_0x vs naming_specific_0x disjoint knockouts",
            "primary_B": "2x2 Repeat effect = [risk(xx)+risk(yy)-risk(xy)-risk(yx)]/2 (immediate & pos-1), conditional on isolated gate",
            "primary_C": "Native Qwen L12 direct-item D gate (>=4/5 families & D>0), then rank-reduced Gemma L19->Qwen L12 vs 19 within-family shuffles",
            "primary_D": "Blind 3-way LOFO NLL & accuracy at budget 4 (and 2) vs fixed, balanced, random, uniform log(3), and raw-letter nuisance baseline",
        },
        "exclusion_rules": {
            "no_truncation_or_dropped_failures": True,
            "out_of_board_greedy_direct_counts_as_miss": True,
            "secret_name_in_clue_counts_as_failed_clue": True,
            "failed_gate_blocks_downstream_only": True,
            "sentinel_max_abs_diff_limit": SENTINEL_TOL,
        },
        "pairs": pairs_manifest,
    }
    m_hash = sha256_json(core_manifest)

    full_manifest = {
        "manifest_hash": m_hash,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "software_versions": software_versions(),
        "disk_preflight": disk,
        "budget": {"total_hours": budget_hours, "reserve_minutes": reserve_minutes, "trace_cap_mb": 250.0},
        "tokenizer_preflight": {"qwen3_4b": qwen_pre, "gemma4_e2b": gemma_pre},
        **core_manifest,
    }

    m_path = run_dir / "manifest.json"
    if m_path.exists():
        existing = json.loads(m_path.read_text("utf-8"))
        if existing.get("manifest_hash") != m_hash:
            raise RuntimeError(
                f"Existing manifest hash {existing.get('manifest_hash')} != current {m_hash}; "
                "use a fresh run_id directory instead of mixing runs."
            )
        return existing

    write_atomic_json(m_path, full_manifest)
    return full_manifest


class V3WoHeadEditor:
    """In-memory `self_attn.o_proj.weight` column-slice editor with checksum & 3-prompt clean sentinel."""

    def __init__(self, lm: Any) -> None:
        import torch

        self.lm = lm
        self.n_heads = int(getattr(lm.model.config, "num_attention_heads", 32))
        w0 = self._o_proj(0).weight
        self.head_dim = int(w0.shape[1] // self.n_heads)
        self.head_norms: dict[tuple[int, int], float] = {}
        for l_idx in range(lm.n_layers):
            w = self._o_proj(l_idx).weight.detach().float()
            for h in range(self.n_heads):
                sl = w[:, h * self.head_dim : (h + 1) * self.head_dim]
                self.head_norms[(l_idx, h)] = float(torch.linalg.norm(sl).item())
        self._saved: dict[tuple[int, int], tuple[Any, float]] = {}

    def _o_proj(self, layer: int) -> Any:
        return self.lm.layers_module[layer].self_attn.o_proj

    def layer_matched_boost_multipliers(
        self,
        target_heads: Sequence[tuple[int, int]],
        ctrl_heads: Sequence[tuple[int, int]],
        target_gain: float = 2.0,
    ) -> dict[str, Any]:
        """Compute exact layer-norm-matched boost multiplier per layer and record norm ratios."""
        t_sq: dict[int, float] = {}
        r_sq: dict[int, float] = {}
        for l, h in target_heads:
            t_sq[l] = t_sq.get(l, 0.0) + self.head_norms[(l, h)] ** 2
        for l, h in ctrl_heads:
            r_sq[l] = r_sq.get(l, 0.0) + self.head_norms[(l, h)] ** 2
        delta_gain = target_gain - 1.0
        mults: dict[int, float] = {}
        ratios: dict[str, float] = {}
        for l in sorted(t_sq):
            tn = math.sqrt(t_sq[l])
            rn = max(math.sqrt(r_sq[l]), 1e-12)
            ratios[str(l)] = round(rn / max(tn, 1e-12), 5)
            mults[l] = 1.0 + delta_gain * (tn / rn)
        return {"multipliers": mults, "layer_norm_ratios": ratios}

    def apply(self, heads: Sequence[tuple[int, int]], multipliers: dict[int, float] | float) -> dict[str, Any]:
        import torch

        if self._saved:
            raise RuntimeError("Previous head edit was not restored before applying new edit!")
        norms_after: dict[str, float] = {}
        with torch.no_grad():
            for layer, head in heads:
                w = self._o_proj(layer).weight
                c0, c1 = head * self.head_dim, (head + 1) * self.head_dim
                orig = w[:, c0:c1].detach().clone().cpu()
                orig_sum = float(orig.float().sum().item())
                self._saved[(layer, head)] = (orig, orig_sum)
                mult = multipliers[layer] if isinstance(multipliers, dict) else float(multipliers)
                w[:, c0:c1].mul_(mult)
                norms_after[f"L{layer}_H{head}"] = float(torch.linalg.norm(w[:, c0:c1].detach().float()).item())
        return {"n_heads": len(heads), "post_edit_norms": norms_after}

    def restore(self) -> dict[str, Any]:
        import torch

        max_err = 0.0
        n_restored = 0
        with torch.no_grad():
            for (layer, head), (orig_cpu, orig_sum) in self._saved.items():
                w = self._o_proj(layer).weight
                c0, c1 = head * self.head_dim, (head + 1) * self.head_dim
                w[:, c0:c1].copy_(orig_cpu.to(device=w.device, dtype=w.dtype))
                cur_sum = float(w[:, c0:c1].detach().float().sum().item())
                max_err = max(max_err, abs(cur_sum - orig_sum))
                n_restored += 1
        self._saved.clear()
        if max_err > 1e-3:
            raise RuntimeError(f"Weight restoration checksum mismatch: max_err={max_err}")
        return {"n_restored": n_restored, "max_checksum_err": max_err}


class ThreePromptSentinel:
    """Checks exact logit restoration within `0.001` on three fixed prompts across distinct boards."""

    def __init__(self, lm: Any) -> None:
        from chameleon_active_design.late_code_card import forward_uncached_logits

        self.lm = lm
        self.prompts = [
            render_user_turn(
                lm.tokenizer,
                build_v3_direct_item_prompt(OFFICIAL_CARD_BY_SLUG[PAIRS[i].card], PAIRS[i].roll, PAIRS[i].history(0, False), True),
            )
            + "Item:"
            for i in (0, 1, 2)
        ]
        self.prompt_ids = [lm.encode_prefix(p) for p in self.prompts]
        self.baseline = [forward_uncached_logits(lm, ids).to(dtype=self._f64()) for ids in self.prompt_ids]

    @staticmethod
    def _f64():
        import torch

        return torch.float64

    def verify(self, label: str, tol: float = SENTINEL_TOL) -> dict[str, Any]:
        import torch
        from chameleon_active_design.late_code_card import forward_uncached_logits

        diffs = []
        for idx, ids in enumerate(self.prompt_ids):
            cur = forward_uncached_logits(self.lm, ids).to(dtype=torch.float64)
            diffs.append(float(torch.max(torch.abs(cur - self.baseline[idx])).item()))
        max_diff = max(diffs)
        if max_diff > tol:
            raise RuntimeError(f"Sentinel verification failed after {label}: diffs={diffs}, tol={tol}")
        return {"label": label, "diffs": diffs, "max_diff": max_diff, "passed": True}
