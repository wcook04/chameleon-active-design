"""Preview the proposed day run with the runner's own prompt builders, offline.

No model, tokenizer or run directory is touched. This is a design review artifact,
not a substitute for the runner's manifest with actual checkpoint hashes.
"""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from chameleon_active_design.gate0_spec import OFFICIAL_CARD_BY_SLUG
from chameleon_active_design.last_word_design import manifest
from scripts.last_word.v3_common import (
    build_v3_clue_prompt,
    build_v3_copy_check_prompt,
    build_v3_direct_item_prompt,
    build_v3_remapped_item_prompt,
    load_archived_head_config,
)


def preview():
    output = manifest()
    output["heads"] = load_archived_head_config()
    for pair in output["pairs"]:
        board, roll = OFFICIAL_CARD_BY_SLUG[pair["card"]], pair["roll"]
        for target in pair["targets"]:
            for order in ("early", "late"):
                cues = target[order]
                target[order] = {
                    "direct": build_v3_direct_item_prompt(board, roll, cues),
                    "tagged": [build_v3_remapped_item_prompt(board, roll, cues, mapping)
                               for mapping in pair["layouts"]],
                    "clue": build_v3_clue_prompt(board, roll, cues),
                    "without_grid": build_v3_direct_item_prompt(board, None, cues, False),
                    "without_clues": build_v3_direct_item_prompt(board, roll, ()),
                    "copy": build_v3_copy_check_prompt(board, target["item"]),
                }
    return output


if __name__ == "__main__":
    print(json.dumps(preview(), indent=2, sort_keys=True, allow_nan=False))
