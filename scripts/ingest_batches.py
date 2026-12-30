"""Batch ingestion pipeline for multi-worker human pun data collection.

Merges existing `data/pun_dataset.jsonl` with one or more incoming `batch_*.jsonl` files,
runs full v2 cleaning + cross-batch deduplication + optional phonetic verification,
re-splits strictly stratified train/val, updates `data/lexicon_tw.json`, and exports
`data/grpo_prompts.jsonl` for Stage 3 RLVR.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.clean_dataset import clean_dataset
from src.phonetics.verifier import PhoneticVerifier
from src.rag.engine import export_lexicon


def export_grpo_prompts(train_path: Path, grpo_out: Path) -> int:
    """Export clean prompt + verifiable metadata JSONL for Stage 3 GRPO / RLVR."""
    count = 0
    grpo_out.parent.mkdir(parents=True, exist_ok=True)
    with train_path.open("r", encoding="utf-8") as fin, grpo_out.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            row = json.loads(line)
            msgs = row["messages"]
            sys_p, user_p, asst_p = msgs[0]["content"], msgs[1]["content"], msgs[2]["content"].strip()
            item: Dict[str, Any] = {
                "prompt": [
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": user_p},
                ],
            }
            if asst_p.startswith("{"):
                obj = json.loads(asst_p)
                item["task_type"] = "detect_pos" if obj.get("is_pun") else "detect_neg"
                item["gold_is_pun"] = bool(obj.get("is_pun"))
                item["gold_pun_phrase"] = str(obj.get("pun_phrase", ""))
            else:
                item["task_type"] = "generate"
                item["gold_is_pun"] = None
                item["gold_pun_phrase"] = ""
            fout.write(json.dumps(item, ensure_ascii=False) + "\n")
            count += 1
    return count


def _load_golden_users(golden_path: Path | None) -> set[str]:
    if not golden_path or not golden_path.exists():
        return set()
    import re
    out = set()
    with golden_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            u = row.get("user") or row.get("messages", [{}, {}])[1].get("content", "")
            if u:
                out.add(re.sub(r"\s+", "", u))
    return out


def ingest(
    base_dataset: Path,
    incoming_files: List[Path],
    output_dataset: Path,
    train_out: Path,
    val_out: Path,
    lexicon_out: Path,
    grpo_out: Path | None = None,
    golden_test: Path | None = None,
    max_neg_ratio: float | None = 1.0,
    drop_unverified_gen: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Merge, clean, balance detect_neg, exclude golden_test, split, and refresh lexicon."""
    verifier = PhoneticVerifier()
    merged_rows: List[str] = []
    files_read: List[str] = []
    dropped_unverified = 0
    golden_users = _load_golden_users(golden_test)

    for src in [base_dataset, *incoming_files]:
        if not src.exists():
            continue
        files_read.append(str(src))
        with src.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    row = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if drop_unverified_gen and src != base_dataset:
                    msgs = row.get("messages", [])
                    if len(msgs) == 3 and not msgs[2].get("content", "").strip().startswith("{"):
                        ev = verifier.verify_generation(msgs[2]["content"])
                        if not (ev["format_valid"] and ev["phonetic_valid"]):
                            dropped_unverified += 1
                            continue
                merged_rows.append(json.dumps(row, ensure_ascii=False))

    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as tmp:
        tmp_path = Path(tmp.name)
        tmp.write("\n".join(merged_rows) + "\n")

    try:
        summary = clean_dataset(
            tmp_path,
            output_dataset,
            train_out,
            val_out,
            seed=seed,
            max_neg_ratio=max_neg_ratio,
            exclude_users=golden_users,
        )
    finally:
        tmp_path.unlink(missing_ok=True)

    lex_count = export_lexicon(output_dataset, lexicon_out)
    grpo_count = export_grpo_prompts(train_out, grpo_out) if grpo_out else 0

    summary["files_read"] = files_read
    summary["golden_excluded_keys"] = len(golden_users)
    summary["dropped_unverified_gen_incoming"] = dropped_unverified
    summary["lexicon_terms"] = lex_count
    summary["grpo_prompts_exported"] = grpo_count
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest new human-collected JSONL batches into tw-pun-llm.")
    parser.add_argument("batches", nargs="*", type=Path, help="Incoming batch JSONL files to merge.")
    parser.add_argument("--base", type=Path, default=Path("data/pun_dataset.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/pun_dataset.jsonl"))
    parser.add_argument("--train", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--val", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--lexicon", type=Path, default=Path("data/lexicon_tw.json"))
    parser.add_argument("--grpo-out", type=Path, default=Path("data/grpo_prompts.jsonl"))
    parser.add_argument("--golden-test", type=Path, default=Path("data/golden_test.jsonl"))
    parser.add_argument("--max-neg-ratio", type=float, default=1.0, help="Cap detect_neg / detect_pos ratio (default 1.0).")
    parser.add_argument("--drop-unverified-gen", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    report = ingest(
        base_dataset=args.base,
        incoming_files=args.batches,
        output_dataset=args.output,
        train_out=args.train,
        val_out=args.val,
        lexicon_out=args.lexicon,
        grpo_out=args.grpo_out,
        golden_test=args.golden_test,
        max_neg_ratio=args.max_neg_ratio,
        drop_unverified_gen=args.drop_unverified_gen,
        seed=args.seed,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
