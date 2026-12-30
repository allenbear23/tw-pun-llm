"""Curate pure comedy jokes in `generate` and separate bland shop/travel descriptions.

Keeps all `detect_pos` and `detect_neg` rows untouched.
Splits `generate` rows into:
1. High-signal pure jokes (Q&A / riddles with answers, dialogue/story twists, punchy jokes) -> kept in `pun_dataset.jsonl`
2. Bland shop/building/travel descriptions & ultra-short fragments -> saved to `data/dpo_rejected_bland_pool.jsonl`
   for optional Stage 2 DPO contrast / style separation.
Re-splits strictly stratified `train.jsonl` / `val.jsonl` and refreshes `grpo_prompts.jsonl`.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.ingest_batches import export_grpo_prompts
from src.phonetics.verifier import PhoneticVerifier

SHOP_TOPIC_RE = re.compile(
    r"(市|縣|區|鄉|鎮|路|街|村|店|館|廳|門市|建案|旅店|民宿|藥局|食堂|咖啡|茶飲|市集|"
    r"餐廳|商旅|飯店|農場|園區|診所|牙醫|婚紗|工廠|餅店|書局|書店|冰品|飲料店|滷味|"
    r"麵館|水餃店|燒肉|火鍋|招牌|慶典|防詐|春聯|筆名|聯名|下午茶|花海|編織|禮盒)"
)
SHOP_BODY_RE = re.compile(
    r"(位在|地址|營業時間|門市|建案|旅店|民宿|園區|文創|老街|一條街|地檢署|公車站|"
    r"開門|挑婚紗|挑禮盒|住進去|退房|訂房|沙灘超方便|路過的人|排隊買|公休|打烊|"
    r"視野開闊|小吊飾|提拉米蘇|觀光|景點|打卡|旗艦店|開幕|特惠|週年慶|聯名杯|茄芷袋|"
    r"產銷履歷|縣政府|燈會|農產|加工廠|休閒農場|品牌就叫)"
)
RIDDLE_CUE_RE = re.compile(r"(猜一|猜什麼|猜哪|請問.+[？?]|為什麼.+[？?]|什麼.+[？?]|哪一.+[？?]|誰.+[？?]|怎麼.+[？?])")


def classify_generate_row(row: Dict[str, Any], verifier: PhoneticVerifier) -> Tuple[bool, str]:
    """Return `(keep, bucket_reason)` for a generate training row."""
    u = row["messages"][1]["content"].strip()
    a = row["messages"][2]["content"].strip()
    m = re.search(r"「(.*?)」", u)
    topic = m.group(1).strip() if m else ""

    lines = [ln.strip() for ln in a.splitlines() if ln.strip()]
    joke_lines = [ln for ln in lines if ln.startswith(("笑話：", "笑話:"))]
    joke = re.sub(r"^笑話[：:]\s*", "", "\n".join(joke_lines)) if joke_lines else ""

    if len(joke) < 12:
        return False, "drop_fragment"

    # Q&A / riddle joke: must have answer text after question mark (excludes rhetorical proverbs ending in `？`)
    q_match = re.search(r"[？?]", joke)
    has_qa_answer = bool(q_match and len(joke[q_match.end() :].strip()) >= 2)
    has_riddle_cue = bool(RIDDLE_CUE_RE.search(joke))

    if has_qa_answer or has_riddle_cue:
        if SHOP_BODY_RE.search(joke):
            return False, "drop_shop_qa"
        return True, "keep_qa_riddle"

    # Drop shop/place/real-estate/tourism descriptions
    if SHOP_TOPIC_RE.search(topic) or SHOP_BODY_RE.search(joke):
        return False, "drop_shop_or_place"

    # Drop overly narrow multi-word topics (> 6 chars) that aren't Q&A riddles
    if len(topic) > 6:
        return False, "drop_narrow_topic"

    # Require tri-lingual phonetic verification for non-QA jokes
    ev = verifier.verify_generation(a)
    if not (ev["format_valid"] and ev["phonetic_valid"]):
        return False, "drop_unverified_phonetic"

    # Keep dialogue / story twists or concise punchy jokes (>= 15 chars)
    if re.search(r"(「|『|：|說|問|回|喊|笑|一天|有一次|小明|老師|老闆|同事|朋友|媽媽|爸爸|醫生)", joke) and len(joke) >= 16:
        return True, "keep_dialogue_story"
    if len(joke) >= 15:
        return True, "keep_punchy_oneliner"
    return False, "drop_bland"


def curate(
    dataset_path: Path,
    train_path: Path,
    val_path: Path,
    grpo_path: Path,
    rejected_pool_path: Path,
    seed: int = 42,
) -> Dict[str, Any]:
    verifier = PhoneticVerifier()
    by_task: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    rejected_bland: List[Dict[str, Any]] = []
    stats = Counter()

    with dataset_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            asst = row["messages"][2]["content"].strip()
            if asst.startswith("{"):
                obj = json.loads(asst)
                task = "detect_pos" if obj.get("is_pun") else "detect_neg"
                by_task[task].append(row)
            else:
                keep, reason = classify_generate_row(row, verifier)
                stats[reason] += 1
                if keep:
                    by_task["generate"].append(row)
                else:
                    rejected_bland.append({
                        "reason": reason,
                        "user": row["messages"][1]["content"],
                        "assistant": row["messages"][2]["content"],
                    })

    # Save rejected bland descriptions for Stage 2 DPO contrast pool
    rejected_pool_path.parent.mkdir(parents=True, exist_ok=True)
    with rejected_pool_path.open("w", encoding="utf-8") as rf:
        for item in rejected_bland:
            rf.write(json.dumps(item, ensure_ascii=False) + "\n")

    # Strictly stratified 90/10 split
    rng = random.Random(seed)
    train_rows: List[Dict[str, Any]] = []
    val_rows: List[Dict[str, Any]] = []
    for task in ("detect_pos", "detect_neg", "generate"):
        items = by_task[task]
        rng.shuffle(items)
        val_n = max(1, round(len(items) * 0.10)) if len(items) >= 2 else 0
        val_rows.extend(items[:val_n])
        train_rows.extend(items[val_n:])

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    all_rows = train_rows + val_rows
    rng.shuffle(all_rows)

    for path, rows in ((dataset_path, all_rows), (train_path, train_rows), (val_path, val_rows)):
        with path.open("w", encoding="utf-8") as out:
            for r in rows:
                out.write(json.dumps(r, ensure_ascii=False) + "\n")

    grpo_count = export_grpo_prompts(train_path, grpo_path)
    return {
        "output_total": len(all_rows),
        "train_total": len(train_rows),
        "val_total": len(val_rows),
        "task_counts": {k: len(v) for k, v in by_task.items()},
        "generate_curation_stats": dict(stats),
        "rejected_bland_pool_saved": len(rejected_bland),
        "grpo_prompts_exported": grpo_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Curate pure comedy jokes in generate subset.")
    parser.add_argument("--dataset", type=Path, default=Path("data/pun_dataset.jsonl"))
    parser.add_argument("--train", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--val", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--grpo-out", type=Path, default=Path("data/grpo_prompts.jsonl"))
    parser.add_argument("--rejected-pool", type=Path, default=Path("data/dpo_rejected_bland_pool.jsonl"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    report = curate(args.dataset, args.train, args.val, args.grpo_out, args.rejected_pool, seed=args.seed)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
