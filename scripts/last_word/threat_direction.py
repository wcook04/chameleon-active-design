"""Read only Qwen3-4B weight slices. No model construction or forward pass."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from chameleon_active_design import threat_direction as td  # noqa: E402
from chameleon_active_design.role_gap import TARGET, CONTROL, CONTROL2  # noqa: E402

REPORT = ROOT / "results" / "data" / "threat_readout.json"
GROUPS = {"target": TARGET, "control_53001": CONTROL, "control_53002": CONTROL2}


def audit(root):
    import torch
    from safetensors import safe_open
    from tokenizers import Tokenizer

    torch.set_num_threads(1)
    config = json.loads((root / "config.json").read_bytes())
    expected = {
        "model_type": "qwen3",
        "hidden_size": 2560,
        "num_hidden_layers": 36,
        "tie_word_embeddings": True,
        "num_attention_heads": 32,
        "head_dim": 128,
        "vocab_size": 151936,
    }
    if any(config.get(k) != v for k, v in expected.items()):
        raise ValueError("Expected the original tied Qwen3-4B layout")
    shards = json.loads((root / "model.safetensors.index.json").read_bytes())[
        "weight_map"
    ]
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    hashes = {}

    def read(name, shape, ids=None):
        path = root / shards[name]
        if path.resolve().parent != root.resolve():
            raise ValueError("Unexpected shard path")
        with safe_open(str(path), framework="pt", device="cpu") as f:
            s = f.get_slice(name)
            if tuple(s.get_shape()) != shape or s.get_dtype() != "BF16":
                raise ValueError("Weight layout differs from BF16 reference")
            t = (
                f.get_tensor(name)
                if ids is None
                else torch.stack([s[i, :] for i in ids])
            )
            hashes[name] = hashlib.sha256(t.view(torch.uint8).numpy()).hexdigest()
            return t.float().numpy()

    words = [
        w
        for group in (*td.BANKS.values(), *td.CHALLENGE, td.ALT_REFERENCE)
        for w in group
    ]
    token_ids = {}
    for w in words:
        ids = tokenizer.encode(" " + w, add_special_tokens=False).ids
        if len(ids) != 1 or tokenizer.decode(ids) != " " + w:
            raise ValueError("Not a whole one-token label: " + w)
        token_ids[w] = ids[0]
    if len(set(token_ids.values())) != len(words):
        raise ValueError("Duplicate anchor")
    rows = read("model.embed_tokens.weight", (151936, 2560), token_ids.values())
    embedding = dict(zip(words, rows, strict=True))
    gamma = read("model.norm.weight", (2560,)).astype(np.float64)
    axes, retained, rank = td.lexical_axes(embedding, gamma)
    cos = {k: {m: float(v @ u) for m, u in axes.items()} for k, v in axes.items()}
    checks = {
        w + "/" + t: {
            k: float(
                td.unit(gamma * (embedding[w].astype(np.float64) - embedding[t]))
                @ axes[k]
            )
            for k in ("raw", "adjusted")
        }
        for w, t in td.CHALLENGE
    }
    probes = {}
    for word in td.BANKS["fear"] + td.BANKS["calm"]:
        probes["without_" + word] = td.lexical_axes(embedding, gamma, drop=word)[0][
            "adjusted"
        ]
    alternate = td.lexical_axes(embedding, gamma, alternate=True)[0]
    probes["independent_reference"] = alternate["adjusted"]
    probe_axes = {**axes, **probes}
    align = {k: {} for k in probe_axes}
    for layer in sorted({i for group in GROUPS.values() for i, _ in group}):
        proj = read(f"model.layers.{layer}.self_attn.o_proj.weight", (2560, 4096))
        for key, axis in probe_axes.items():
            align[key][layer] = td.head_alignment(proj, axis, 128)
        del proj
    summary = {}
    for k, by_layer in align.items():
        summary[k] = {}
        for name, heads in GROUPS.items():
            values = np.asarray([by_layer[i][h] / by_layer[i].mean() for i, h in heads])
            summary[k][name] = dict(
                all_eight=values.mean(), without_layer35=values[:-1].mean()
            )
    groups = {}
    for name, heads in GROUPS.items():
        panel = {}
        for k in axes:
            by_layer = align[k]
            records = []
            for layer, head in heads:
                scores = by_layer[layer]
                records.append(
                    dict(
                        layer=layer,
                        head=head,
                        alignment=float(scores[head]),
                        relative_to_layer_mean=float(scores[head] / scores.mean()),
                        rank_from_highest=1 + int(np.sum(scores > scores[head])),
                    )
                )
            panel[k] = dict(
                mean_relative=float(
                    np.mean([r["relative_to_layer_mean"] for r in records])
                ),
                mean_rank=float(np.mean([r["rank_from_highest"] for r in records])),
                heads=records,
            )
        groups[name] = panel
    result = dict(
        schema="qwen3-4b/lexical-readout-v1",
        config=expected,
        sample="All heads in the layers of the archived groups. No activations.",
        words=td.BANKS,
        ids=token_ids,
        bf16_sha256=hashes,
        embedding_hash_order=words,
        control_rank=rank,
        retained_squared=retained,
        cosine=cos,
        lexical_challenge=checks,
        groups=groups,
        alternative_reference=td.ALT_REFERENCE,
        independent_reference_cosines={
            k: float(alternate[k] @ axes["raw"]) for k in td.CONTROLS
        },
        sensitivity=summary,
        all_adjusted_head_alignments={
            str(k): v.tolist() for k, v in align["adjusted"].items()
        },
    )
    return result, axes


def canonical(obj):
    return (
        json.dumps(
            obj, sort_keys=True, indent=2, allow_nan=False, default=lambda v: float(v)
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--write", action="store_true", help="Regenerate the scalar report.")
    p.add_argument(
        "--axes", type=Path, help="Optional new local .npz, kept outside Git."
    )
    args = p.parse_args()
    record, vectors = audit(args.checkpoint)
    # Round scalars to allow harmless differences in BLAS implementations.
    frozen = json.loads(canonical(record), parse_float=lambda x: round(float(x), 9))
    if args.write:
        REPORT.write_text(canonical(frozen))
    elif json.loads(REPORT.read_bytes()) != frozen:
        raise ValueError("Different weights, labels or numerical report")
    if args.axes is not None:
        if args.axes.suffix != ".npz" or args.axes.resolve().is_relative_to(ROOT):
            raise ValueError("Choose an external, new NPZ file")
        with args.axes.open("xb") as f:
            np.savez(f, **vectors)
    print("Lexical control axes only. No inference.")
    print("Retained squared fraction", frozen["retained_squared"])
    print("Raw cosines", frozen["cosine"]["raw"])
    print("Challenge", frozen["lexical_challenge"])
    for group, panel in frozen["groups"].items():
        print(group, {k: v["mean_relative"] for k, v in panel.items()})
