"""Unified inference pipeline with RAG assistance and Best-of-N phonetic reranking.

Decoupled from the LLM runtime via a simple `generate_fn(system_prompt, user_prompt, temperature, max_new_tokens)`
callable so the exact same pipeline works with Unsloth, vLLM, llama.cpp/Ollama, or mock tests.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List, Optional, Sequence

from src.phonetics.verifier import PhoneticVerifier
from src.rag.engine import build_rag_detect_prompt, build_rag_generate_prompt, detect_puns
from src.rewards.rlvr_rewards import score_single_completion
from src.schema import (
    SYSTEM_PROMPT,
    SYSTEM_PROMPT_V3_MULTI,
    ControllableGenRequest,
    MultiPunDetection,
    SinglePunDetection,
)

GenerateFn = Callable[[str, str, float, int], str]
RewardScorerFn = Callable[[str, str], float]  # (user_prompt, candidate_output) -> float


def _extract_json_block(raw: str) -> str:
    """Extract first valid JSON object from raw model output."""
    s = raw.strip()
    if s.startswith("{") and s.endswith("}"):
        return s
    m = re.search(r"\{.*\}", s, flags=re.DOTALL)
    return m.group(0) if m else s


class PunInferencePipeline:
    """Two-stage RAG detection + Best-of-N phonetically verified generation."""

    def __init__(
        self,
        generate_fn: GenerateFn,
        lexicon: Optional[Sequence[str]] = None,
        moe_tw_dict_path: Optional[str] = None,
        reward_scorer: Optional[RewardScorerFn] = None,
    ) -> None:
        self.generate_fn = generate_fn
        self.lexicon = lexicon
        self.verifier = PhoneticVerifier(moe_tw_dict_path=moe_tw_dict_path)
        self.reward_scorer = reward_scorer

    def detect(
        self,
        sentence: str,
        use_rag: bool = True,
        multi_pun: bool = False,
        max_new_tokens: int = 256,
    ) -> Dict[str, Any]:
        """Run single- or multi-pun detection with optional RAG candidate injection."""
        rag_hits = detect_puns(sentence, lexicon=self.lexicon)[:5] if use_rag else []
        user_prompt = (
            build_rag_detect_prompt(sentence, lexicon=self.lexicon)
            if use_rag
            else f"偵測這句話有沒有諧音梗：{sentence}"
        )
        sys_prompt = SYSTEM_PROMPT_V3_MULTI if multi_pun else SYSTEM_PROMPT
        raw = self.generate_fn(sys_prompt, user_prompt, 0.0, max_new_tokens)
        json_str = _extract_json_block(raw)

        parsed: Dict[str, Any]
        valid_json = False
        self_identity_filtered = False
        try:
            if multi_pun:
                obj = MultiPunDetection.from_json(json_str)
                kept = [
                    p
                    for p in obj.puns
                    if not (p.pun_phrase and p.original_phrase and p.pun_phrase.strip().lower() == p.original_phrase.strip().lower())
                ]
                if obj.is_pun and len(kept) < len(obj.puns):
                    self_identity_filtered = True
                    obj.puns = kept
                    if not kept:
                        obj.is_pun = False
                        obj.summary = "未偵測到有效諧音替換（原詞與候選詞相同）。"
                parsed = json.loads(obj.to_json())
            else:
                obj = SinglePunDetection.from_json(json_str)
                if (
                    obj.is_pun
                    and obj.pun_phrase.strip()
                    and obj.original_phrase.strip()
                    and obj.pun_phrase.strip().lower() == obj.original_phrase.strip().lower()
                ):
                    self_identity_filtered = True
                    obj = SinglePunDetection(
                        is_pun=False,
                        pun_phrase="",
                        original_phrase="",
                        phonetic_match="",
                        explanation="一般陳述句，未構成有效諧音替換。",
                    )
                parsed = json.loads(obj.to_json())
            valid_json = True
        except Exception:
            parsed = {
                "is_pun": False,
                "pun_phrase": "",
                "original_phrase": "",
                "phonetic_match": "",
                "explanation": "JSON 解析失敗",
            }

        return {
            "result": parsed,
            "valid_json": valid_json,
            "self_identity_filtered": self_identity_filtered,
            "rag_candidates": rag_hits,
            "raw_output": raw,
        }

    def generate_best_of_n(
        self,
        topic: str,
        n: int = 8,
        temperature: float = 0.8,
        style: Optional[str] = None,
        dialect: Optional[str] = None,
        max_chars: Optional[int] = None,
        use_rag: bool = False,
        max_new_tokens: int = 256,
    ) -> Dict[str, Any]:
        """Sample `n` candidates, filter via tri-lingual RLVR phonetic score + optional Reward Model."""
        if use_rag:
            user_prompt = build_rag_generate_prompt(
                topic,
                lexicon=self.lexicon,
                style=style,
                dialect=dialect,
                max_chars=max_chars,
            )
        else:
            user_prompt = ControllableGenRequest(
                topic=topic, style=style, dialect=dialect, max_chars=max_chars
            ).to_user_prompt()

        candidates: List[Dict[str, Any]] = []
        for _ in range(max(1, n)):
            raw = self.generate_fn(SYSTEM_PROMPT, user_prompt, temperature, max_new_tokens)
            rlvr = score_single_completion(raw, task_type="generate", max_chars=max_chars)
            phonetic_check = self.verifier.verify_generation(raw)
            rm_score = float(self.reward_scorer(user_prompt, raw)) if self.reward_scorer else 0.0
            final_score = round(rlvr["total"] + rm_score, 4)

            candidates.append({
                "output": raw,
                "final_score": final_score,
                "rlvr_breakdown": rlvr,
                "rm_score": rm_score,
                "phonetic_check": phonetic_check,
            })

        candidates.sort(key=lambda c: c["final_score"], reverse=True)
        return {
            "prompt": user_prompt,
            "best": candidates[0],
            "all_candidates": candidates,
        }
