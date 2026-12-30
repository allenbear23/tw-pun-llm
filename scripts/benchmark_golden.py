"""Stratified cross-version benchmark runner on `data/golden_test.jsonl` (200 unseen human items).

Computes:
- Overall Detection: JSON valid rate, Accuracy, Precision, Recall, F1, pun_phrase EM
- Per-category Detection breakdown: pos_mandarin, pos_taiwanese, pos_en_zh_mixed, pos_long,
  neg_en_mixed, neg_taiwanese, neg_long, neg_hard_noun
- Generation (40 topics): CoT/Joke format pass rate, tri-lingual phonetic pass rate, RLVR avg score

Usage:
  # Self-check benchmark script on gold labels (CPU):
  python3 scripts/benchmark_golden.py --self-check

  # Benchmark any trained LoRA/HF model on GPU:
  python3 scripts/benchmark_golden.py --model outputs/sft-7b-bf16-lora-final --out reports/v3_sft.json

  # Benchmark with Best-of-4 phonetic reranking + RAG detection:
  python3 scripts/benchmark_golden.py --model outputs/sft-7b-bf16-lora-final --use-rag --best-of-n 4
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_predictions import evaluate_detection, evaluate_generation
from src.inference.pipeline import PunInferencePipeline
from src.rewards.rlvr_rewards import score_single_completion
from src.schema import SYSTEM_PROMPT


def score_golden_results(
    golden_rows: List[Dict[str, Any]],
    predictions_by_id: Dict[str, str],
) -> Dict[str, Any]:
    """Compute overall and per-category metrics on golden_test.jsonl."""
    det_all = []
    det_by_cat: Dict[str, List[Any]] = defaultdict(list)
    gen_all = []
    gen_rlvr_scores: List[float] = []

    for row in golden_rows:
        gid = row["id"]
        cat = row["category"]
        u = row["user"]
        pred = predictions_by_id.get(gid, "")

        if row["task_type"] in ("detect_pos", "detect_neg"):
            triple = (u, row["gold"], pred)
            det_all.append(triple)
            det_by_cat[cat].append(triple)
        else:
            gen_all.append((u, pred))
            gen_rlvr_scores.append(score_single_completion(pred, task_type="generate")["total"])

    per_cat_report: Dict[str, Dict[str, Any]] = {}
    for cat, triples in sorted(det_by_cat.items()):
        rep = evaluate_detection(triples)
        per_cat_report[cat] = {
            "total": rep["total"],
            "accuracy": rep["accuracy"],
            "json_valid_rate": rep["json_valid_rate"],
            "pun_phrase_match_on_tp": rep["pun_phrase_match_on_tp"],
            "errors": rep["error_count"],
        }

    gen_rep = evaluate_generation(gen_all) if gen_all else None
    if gen_rep is not None:
        gen_rep["avg_rlvr_score"] = round(sum(gen_rlvr_scores) / max(len(gen_rlvr_scores), 1), 4)

    return {
        "golden_total": len(golden_rows),
        "detection_overall": evaluate_detection(det_all) if det_all else None,
        "detection_by_category": per_cat_report,
        "generation_overall": gen_rep,
    }


def run_model_benchmark(
    model_path: str,
    golden_rows: List[Dict[str, Any]],
    use_rag: bool = False,
    best_of_n: int = 1,
    max_seq_length: int = 1024,
) -> Dict[str, str]:
    """Load an Unsloth/PEFT model on GPU and run inference across all 200 golden items."""
    import torch
    from tqdm.auto import tqdm
    from unsloth import FastLanguageModel
    from unsloth.chat_templates import get_chat_template

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path,
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=True,
    )
    tokenizer = get_chat_template(tokenizer, chat_template="qwen-2.5")
    FastLanguageModel.for_inference(model)

    def gen_fn(sys_prompt: str, user_prompt: str, temperature: float, max_new_tokens: int) -> str:
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]
        inputs = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
        ).to(model.device)
        kwargs: Dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "use_cache": True,
            "do_sample": temperature > 0,
        }
        if temperature > 0:
            kwargs["temperature"] = temperature
            kwargs["top_p"] = 0.9
        with torch.no_grad():
            out = model.generate(input_ids=inputs, **kwargs)
        return tokenizer.decode(out[0][inputs.shape[-1] :], skip_special_tokens=True).strip()

    pipe = PunInferencePipeline(generate_fn=gen_fn)
    preds: Dict[str, str] = {}

    for row in tqdm(golden_rows, desc=f"Benchmarking {model_path}"):
        gid = row["id"]
        u = row["user"]
        if row["task_type"] in ("detect_pos", "detect_neg"):
            body = u.replace("偵測這句話有沒有諧音梗：", "", 1)
            res = pipe.detect(body, use_rag=use_rag, multi_pun=False, max_new_tokens=200)
            preds[gid] = json.dumps(res["result"], ensure_ascii=False)
        else:
            import re
            m = re.search(r"「(.*?)」", u)
            topic = m.group(1) if m else u
            if best_of_n > 1 or use_rag:
                res = pipe.generate_best_of_n(topic, n=best_of_n, temperature=0.8, use_rag=use_rag)
                preds[gid] = res["best"]["output"]
            else:
                preds[gid] = gen_fn(SYSTEM_PROMPT, u, 0.7, 220)
    return preds


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark tw-pun-llm models on golden_test.jsonl.")
    parser.add_argument("--golden", type=Path, default=Path("data/golden_test.jsonl"))
    parser.add_argument("--model", type=str, default=None, help="Path to LoRA adapter or HF model.")
    parser.add_argument("--from-predictions", type=Path, default=None, help="JSON mapping {id: pred_str}.")
    parser.add_argument("--self-check", action="store_true", help="Evaluate gold labels as upper-bound check.")
    parser.add_argument("--use-rag", action="store_true")
    parser.add_argument("--best-of-n", type=int, default=1)
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON report output path.")
    args = parser.parse_args()

    golden_rows = [json.loads(l) for l in args.golden.open("r", encoding="utf-8") if l.strip()]

    if args.self_check:
        preds = {}
        for r in golden_rows:
            if r["task_type"] in ("detect_pos", "detect_neg"):
                preds[r["id"]] = json.dumps(r["gold"], ensure_ascii=False)
            else:
                preds[r["id"]] = r["gold_reference"]
    elif args.from_predictions:
        preds = json.loads(args.from_predictions.read_text(encoding="utf-8"))
    elif args.model:
        preds = run_model_benchmark(args.model, golden_rows, use_rag=args.use_rag, best_of_n=args.best_of_n)
    else:
        parser.error("Provide one of --self-check, --from-predictions, or --model.")

    report = score_golden_results(golden_rows, preds)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
