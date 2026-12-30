"""Build Stage 2 DPO preference pairs (`prompt`, `chosen`, `rejected`) from human upvote metadata.

Supports:
1. Same-topic / same-prompt ranking from sidecar `metadata.jsonl` (high-upvote vs low-upvote human jokes)
2. Hard rejection mining from model candidate pools (chosen = verified human joke, rejected = phonetic/leak failure)
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rewards.rlvr_rewards import score_single_completion
from src.schema import SYSTEM_PROMPT


def _score_meta(row: Dict[str, Any]) -> float:
    up = row.get("upvotes")
    down = row.get("downvotes") or 0
    if up is not None:
        return float(up) - float(down)
    # Fallback to verifiable RLVR score if no upvote count
    return score_single_completion(row["assistant_output"], task_type=row.get("task_type"))["total"]


def build_pairs_from_metadata(
    metadata_path: Path,
    min_score_gap: float = 5.0,
    max_pairs_per_group: int = 3,
) -> List[Dict[str, Any]]:
    """Pair higher-ranked human outputs against lower-ranked ones within each topic/prompt."""
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    with metadata_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            key = str(row.get("user_prompt") or row.get("topic") or "").strip()
            if not key or not row.get("assistant_output"):
                continue
            row["_score"] = _score_meta(row)
            groups[key].append(row)

    pairs: List[Dict[str, Any]] = []
    for prompt_key, items in groups.items():
        if len(items) < 2:
            continue
        items.sort(key=lambda x: x["_score"], reverse=True)
        group_pairs = 0
        for i in range(len(items)):
            for j in range(len(items) - 1, i, -1):
                if group_pairs >= max_pairs_per_group:
                    break
                hi, lo = items[i], items[j]
                if hi["assistant_output"].strip() == lo["assistant_output"].strip():
                    continue
                if hi["_score"] - lo["_score"] < min_score_gap:
                    continue
                user_prompt = hi.get("user_prompt") or f"用「{prompt_key}」為主題生成一個諧音梗。"
                pairs.append({
                    "prompt": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    "chosen": [{"role": "assistant", "content": hi["assistant_output"].strip()}],
                    "rejected": [{"role": "assistant", "content": lo["assistant_output"].strip()}],
                    "meta": {
                        "chosen_score": hi["_score"],
                        "rejected_score": lo["_score"],
                        "scene": hi.get("scene", ""),
                    },
                })
                group_pairs += 1
    return pairs


def save_dpo_split(
    pairs: List[Dict[str, Any]],
    train_out: Path,
    val_out: Path,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Dict[str, int]:
    rng = random.Random(seed)
    shuffled = list(pairs)
    rng.shuffle(shuffled)
    val_n = max(1, round(len(shuffled) * val_ratio)) if len(shuffled) >= 2 else 0
    val_rows = shuffled[:val_n]
    train_rows = shuffled[val_n:]

    for path, rows in ((train_out, train_rows), (val_out, val_rows)):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {"total_pairs": len(pairs), "train": len(train_rows), "val": len(val_rows)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build DPO train/val JSONL from human metadata.")
    parser.add_argument("--metadata", type=Path, default=Path("data/metadata_schema.example.jsonl"))
    parser.add_argument("--train-out", type=Path, default=Path("data/dpo_train.jsonl"))
    parser.add_argument("--val-out", type=Path, default=Path("data/dpo_val.jsonl"))
    parser.add_argument("--min-gap", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    pairs = build_pairs_from_metadata(args.metadata, min_score_gap=args.min_gap)
    stats = save_dpo_split(pairs, args.train_out, args.val_out, seed=args.seed)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
