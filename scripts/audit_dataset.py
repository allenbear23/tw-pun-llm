"""Dataset quality audit script for Taiwan Traditional Chinese pun SFT data."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple


PREFIX_LEAK_RE = re.compile(r"^[^：:，,。！？\s]{2,14}[：:]")
EXPLICIT_LEAK_RE = re.compile(
    r"(原詞|把成語「|把「.*?」[講改唸讀念]成|改成「|雙關|諧音|台語梗|臺語梗|同音|近音)"
)
FOREIGN_KANA_HANGUL_RE = re.compile(r"[\u3040-\u30ff\uac00-\ud7af]")


def load_jsonl(path: Path) -> Tuple[List[Dict[str, Any]], int]:
    rows: List[Dict[str, Any]] = []
    bad = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                bad += 1
    return rows, bad


def classify_row(row: Dict[str, Any]) -> Tuple[str, Any]:
    msgs = row.get("messages", [])
    if len(msgs) != 3 or [m.get("role") for m in msgs] != ["system", "user", "assistant"]:
        return "invalid_schema", None
    asst = msgs[2].get("content", "").strip()
    if asst.startswith("{"):
        try:
            obj = json.loads(asst)
        except json.JSONDecodeError:
            return "bad_inner_json", asst
        if obj.get("is_pun") is True:
            return "detect_pos", obj
        if obj.get("is_pun") is False:
            return "detect_neg", obj
        return "json_other", obj
    return "generate", asst


def strip_detect_prefix(user_text: str) -> str:
    return re.sub(r"^偵測這句話有沒有諧音梗[：:]\s*", "", user_text.strip())


def audit(dataset_path: Path, train_path: Path | None, val_path: Path | None) -> None:
    ds, bad_outer = load_jsonl(dataset_path)
    counts = Counter()
    pos, neg, gen = [], [], []

    for i, row in enumerate(ds):
        kind, payload = classify_row(row)
        counts[kind] += 1
        u = row.get("messages", [{}, {}, {}])[1].get("content", "")
        if kind == "detect_pos":
            pos.append((i, u, payload))
        elif kind == "detect_neg":
            neg.append((i, u, payload))
        elif kind == "generate":
            gen.append((i, u, payload))

    total = len(ds)
    print(f"=== Dataset Audit: {dataset_path} ===")
    print(f"Total rows: {total} (bad outer JSON: {bad_outer})")
    for k in ("detect_pos", "detect_neg", "generate", "bad_inner_json", "invalid_schema"):
        if counts[k]:
            print(f"  {k:15s}: {counts[k]:5d} ({counts[k] / max(total, 1) * 100:5.1f}%)")

    # Duplicate user prompts
    norm_u = Counter(re.sub(r"\s+", "", r["messages"][1]["content"]) for r in ds if len(r.get("messages", [])) == 3)
    dup_u = sum(1 for v in norm_u.values() if v > 1)
    print(f"\nDuplicate user prompts: {dup_u}")

    # detect_pos checks
    pos_prefix = sum(1 for _, u, _ in pos if PREFIX_LEAK_RE.match(strip_detect_prefix(u)))
    neg_prefix = sum(1 for _, u, _ in neg if PREFIX_LEAK_RE.match(strip_detect_prefix(u)))
    pos_explicit = sum(1 for _, u, _ in pos if EXPLICIT_LEAK_RE.search(strip_detect_prefix(u)))
    pos_missing_pun = sum(
        1 for _, u, obj in pos if obj.get("pun_phrase") and obj["pun_phrase"] not in u
    )
    pos_self_identical = sum(
        1
        for _, _, obj in pos
        if obj.get("pun_phrase")
        and obj.get("original_phrase")
        and str(obj["pun_phrase"]).strip().lower() == str(obj["original_phrase"]).strip().lower()
    )
    pm_no_symbol = sum(
        1
        for _, _, obj in pos
        if not re.search(r"[ㄅ-ㄩa-zA-Z]", str(obj.get("phonetic_match", "")))
    )
    pm_zhuyin = sum(1 for _, _, obj in pos if re.search(r"[ㄅ-ㄩ]", str(obj.get("phonetic_match", ""))))
    pm_latin = sum(1 for _, _, obj in pos if re.search(r"[a-zA-Z]{2,}", str(obj.get("phonetic_match", ""))))

    print("\n[detect_pos diagnostics]")
    print(f"  Leading 'XXX：' prefix leak : {pos_prefix} (vs detect_neg: {neg_prefix})")
    print(f"  Explicit hint/rewrite leak  : {pos_explicit}")
    print(f"  pun_phrase not in user text : {pos_missing_pun}")
    print(f"  pun == original (self-id)   : {pos_self_identical}")
    print(f"  phonetic_match no symbols   : {pm_no_symbol} (zhuyin={pm_zhuyin}, latin={pm_latin})")

    # Foreign / pure-English checks
    pos_foreign = sum(
        1
        for _, u, obj in pos
        if FOREIGN_KANA_HANGUL_RE.search(u + json.dumps(obj, ensure_ascii=False))
        or (
            re.search(r"[A-Za-z]{3,}", str(obj.get("pun_phrase", "")))
            and re.search(r"[A-Za-z]{3,}", str(obj.get("original_phrase", "")))
        )
    )
    gen_foreign = sum(
        1
        for _, u, a in gen
        if re.search(r"[A-Za-z]{3,}\s*(?:≈|=|->|/)\s*[A-Za-z]{3,}", a)
        or FOREIGN_KANA_HANGUL_RE.search(u + a)
    )
    print("\n[Language scope diagnostics]")
    print(f"  detect_pos suspected pure-EN/JP/KR : {pos_foreign}")
    print(f"  generate suspected pure-EN/JP/KR   : {gen_foreign}")

    # generate topic duplicates
    topics = Counter()
    for _, u, _ in gen:
        m = re.search(r"「(.*?)」", u)
        if m:
            topics[m.group(1)] += 1
    dup_topics = [(t, c) for t, c in topics.items() if c > 1]
    print(f"\n[generate diagnostics]")
    print(f"  Duplicate topics: {len(dup_topics)} {dup_topics[:10]}")

    # Train/val split integrity
    if train_path and val_path and train_path.exists() and val_path.exists():
        tr, _ = load_jsonl(train_path)
        va, _ = load_jsonl(val_path)
        tr_u = {r["messages"][1]["content"].strip() for r in tr}
        va_u = {r["messages"][1]["content"].strip() for r in va}
        tr_cnt = Counter(classify_row(r)[0] for r in tr)
        va_cnt = Counter(classify_row(r)[0] for r in va)
        print(f"\n[Split check] train={len(tr)}, val={len(va)}, user_overlap={len(tr_u & va_u)}")
        print(f"  train: {dict(tr_cnt)}")
        print(f"  val  : {dict(va_cnt)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit pun SFT JSONL datasets.")
    parser.add_argument("--dataset", type=Path, default=Path("data/pun_dataset.jsonl"))
    parser.add_argument("--train", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--val", type=Path, default=Path("data/val.jsonl"))
    args = parser.parse_args()
    audit(args.dataset, args.train, args.val)


if __name__ == "__main__":
    main()
