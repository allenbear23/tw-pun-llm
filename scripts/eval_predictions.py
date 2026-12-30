"""Evaluation metrics for Taiwan Traditional Chinese pun detection and generation.

Supports:
- Detection: JSON validity rate, Accuracy, Precision, Recall, F1, pun_phrase Exact Match
- Generation: CoT/Joke format pass rate and automated phonetic verification via pun_detector
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pun_detector import verify_generation_output


def evaluate_detection(pairs: Iterable[Tuple[str, Dict[str, Any], str]]) -> Dict[str, Any]:
    """Evaluate `(user_prompt, gold_obj, pred_raw_text)` triples."""
    tp = fp = tn = fn = json_ok = pun_em = 0
    errors: List[Dict[str, Any]] = []
    total = 0

    for user_q, gold_obj, pred_raw in pairs:
        total += 1
        gold_pun = bool(gold_obj.get("is_pun"))
        gold_phrase = str(gold_obj.get("pun_phrase", "")).strip()

        try:
            pred_obj = json.loads(pred_raw.strip())
            json_ok += 1
        except Exception:
            if gold_pun:
                fn += 1
            else:
                fp += 1
            errors.append({
                "type": "invalid_json",
                "user": user_q,
                "gold_is_pun": gold_pun,
                "pred_raw": pred_raw[:200],
            })
            continue

        pred_pun = bool(pred_obj.get("is_pun"))
        pred_phrase = str(pred_obj.get("pun_phrase", "")).strip()

        if gold_pun and pred_pun:
            tp += 1
            if gold_phrase and (pred_phrase == gold_phrase or gold_phrase in pred_phrase or pred_phrase in gold_phrase):
                pun_em += 1
        elif not gold_pun and pred_pun:
            fp += 1
            errors.append({"type": "FP", "user": user_q, "pred": pred_obj})
        elif not gold_pun and not pred_pun:
            tn += 1
        else:
            fn += 1
            errors.append({"type": "FN", "user": user_q, "gold": gold_obj, "pred": pred_obj})

    acc = (tp + tn) / max(total, 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)

    return {
        "total": total,
        "json_valid": json_ok,
        "json_valid_rate": round(json_ok / max(total, 1), 4),
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "pun_phrase_match_on_tp": round(pun_em / max(tp, 1), 4),
        "error_count": len(errors),
        "sample_errors": errors[:10],
    }


def evaluate_generation(outputs: Iterable[Tuple[str, str]]) -> Dict[str, Any]:
    """Evaluate `(user_prompt, pred_raw_text)` pairs for format & phonetic validity."""
    total = fmt_ok = phon_ok = mand_ok = 0
    failed: List[Dict[str, Any]] = []

    for user_q, pred_raw in outputs:
        total += 1
        res = verify_generation_output(pred_raw)
        if res["format_valid"]:
            fmt_ok += 1
        if res["phonetic_valid"]:
            phon_ok += 1
        if res.get("mandarin_verified"):
            mand_ok += 1
        if not res["format_valid"] or not res["phonetic_valid"]:
            failed.append({"user": user_q, "pred": pred_raw[:200], "check": res})

    return {
        "total": total,
        "format_valid_rate": round(fmt_ok / max(total, 1), 4),
        "phonetic_valid_rate": round(phon_ok / max(total, 1), 4),
        "mandarin_verified_rate": round(mand_ok / max(total, 1), 4),
        "sample_failures": failed[:10],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate JSONL predictions or self-check val.jsonl.")
    parser.add_argument(
        "--predictions",
        type=Path,
        default=Path("data/val.jsonl"),
        help="Path to predictions JSONL (fields: user, gold, pred) or standard messages JSONL for gold self-check.",
    )
    args = parser.parse_args()

    rows = [json.loads(l) for l in args.predictions.open("r", encoding="utf-8") if l.strip()]
    det_pairs: List[Tuple[str, Dict[str, Any], str]] = []
    gen_pairs: List[Tuple[str, str]] = []

    for r in rows:
        if "messages" in r:
            u = r["messages"][1]["content"]
            gold_raw = r["messages"][2]["content"].strip()
            pred_raw = r.get("prediction", gold_raw).strip()
        else:
            u = r["user"]
            gold_raw = r["gold"].strip()
            pred_raw = r["pred"].strip()

        if gold_raw.startswith("{"):
            det_pairs.append((u, json.loads(gold_raw), pred_raw))
        else:
            gen_pairs.append((u, pred_raw))

    report = {
        "detection": evaluate_detection(det_pairs) if det_pairs else None,
        "generation": evaluate_generation(gen_pairs) if gen_pairs else None,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
