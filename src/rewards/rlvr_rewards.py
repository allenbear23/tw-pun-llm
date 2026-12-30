"""Verifiable reward functions (RLVR) compatible with TRL `GRPOTrainer`.

Each reward function accepts `completions` (either plain `List[str]` or TRL conversational
`List[List[Dict[str, str]]]`) and optional batch kwargs (`task_type`, `gold_is_pun`,
`gold_pun_phrase`, `max_chars`) and returns `List[float]`.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Sequence, Union

from src.phonetics.verifier import PhoneticVerifier

_VERIFIER = PhoneticVerifier()

LEAK_END_RE = re.compile(r"(（.*?諧音.*?）|\(.*?諧音.*?\)|，\s*諧音是|，\s*原詞為|因為.{1,8}同音)")


def _extract_text(completion: Union[str, List[Dict[str, Any]]]) -> str:
    if isinstance(completion, str):
        return completion.strip()
    if isinstance(completion, list) and completion:
        return str(completion[-1].get("content", "")).strip()
    return ""


def _infer_task(text: str, hint: Optional[str] = None) -> str:
    if hint in ("detect", "detect_pos", "detect_neg"):
        return "detect"
    if hint == "generate":
        return "generate"
    return "detect" if text.startswith("{") else "generate"


def format_reward_fn(
    completions: Sequence[Any],
    task_type: Optional[Sequence[str]] = None,
    **kwargs: Any,
) -> List[float]:
    """Reward strict schema adherence: +1.0 valid, -1.0 invalid."""
    rewards: List[float] = []
    for idx, comp in enumerate(completions):
        txt = _extract_text(comp)
        t = _infer_task(txt, task_type[idx] if task_type else None)

        if t == "detect":
            try:
                obj = json.loads(txt)
                if isinstance(obj, dict) and "is_pun" in obj:
                    has_v2 = all(k in obj for k in ("pun_phrase", "original_phrase", "phonetic_match", "explanation"))
                    has_v3 = isinstance(obj.get("puns"), list)
                    rewards.append(1.0 if (has_v2 or has_v3) else 0.2)
                else:
                    rewards.append(-1.0)
            except Exception:
                rewards.append(-1.0)
        else:
            lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
            has_core = bool(lines and lines[0].startswith(("讀音拆解：", "諧音核心：")) and ("->" in lines[0] or "→" in lines[0]))
            has_joke = any(ln.startswith(("笑話：", "笑話:")) for ln in lines[1:])
            has_setup = any(ln.startswith(("鋪陳設計：", "鋪陳設計:")) for ln in lines[1:])
            if has_core and has_joke:
                rewards.append(1.0 if (lines[0].startswith("讀音拆解：") or has_setup) else 0.7)
            else:
                rewards.append(-1.0)
    return rewards


def phonetic_accuracy_reward_fn(
    completions: Sequence[Any],
    task_type: Optional[Sequence[str]] = None,
    gold_is_pun: Optional[Sequence[Optional[bool]]] = None,
    gold_pun_phrase: Optional[Sequence[Optional[str]]] = None,
    **kwargs: Any,
) -> List[float]:
    """Reward verified phonetic accuracy (generate) or detection correctness (detect)."""
    rewards: List[float] = []
    for idx, comp in enumerate(completions):
        txt = _extract_text(comp)
        t = _infer_task(txt, task_type[idx] if task_type else None)

        if t == "detect":
            try:
                obj = json.loads(txt)
            except Exception:
                rewards.append(-1.0)
                continue

            pred_pun = bool(obj.get("is_pun"))
            pred_p_raw = str(obj.get("pun_phrase", "")).strip()
            pred_o_raw = str(obj.get("original_phrase", "")).strip()
            if pred_pun and pred_p_raw and pred_o_raw and pred_p_raw.lower() == pred_o_raw.lower():
                rewards.append(-1.5)
                continue

            g_pun = gold_is_pun[idx] if gold_is_pun and idx < len(gold_is_pun) else None
            g_phrase = gold_pun_phrase[idx] if gold_pun_phrase and idx < len(gold_pun_phrase) else None

            if g_pun is None:
                # Self-consistency check if no gold label passed
                if pred_pun:
                    ev = _VERIFIER.verify_pair(str(obj.get("pun_phrase", "")), str(obj.get("original_phrase", "")))
                    rewards.append(1.0 if ev["is_valid_pun_pair"] else 0.0)
                else:
                    rewards.append(0.5 if not obj.get("pun_phrase") else -0.5)
            else:
                if pred_pun == bool(g_pun):
                    score = 1.0
                    if g_pun and g_phrase:
                        pred_p = str(obj.get("pun_phrase", "")).strip()
                        if pred_p == g_phrase or g_phrase in pred_p:
                            score += 0.5
                    rewards.append(score)
                else:
                    rewards.append(-1.5)
        else:
            lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
            if lines:
                parts = re.split(r"->|→", lines[0], maxsplit=1)
                if len(parts) == 2:
                    lw = re.sub(r"^(?:讀音拆解|諧音核心)[：:]\s*", "", parts[0].strip())
                    lw = re.sub(r"[（(].*?[）)]", "", lw).strip()
                    rw = re.sub(r"^(?:同音／近音替換詞|同音替換詞|近音替換詞|替換詞)[：:]\s*", "", parts[1].strip())
                    rw = re.sub(r"[（(].*?[）)]", "", rw).strip()
                    if lw and rw and lw.lower() == rw.lower():
                        rewards.append(-2.0)
                        continue
            ev = _VERIFIER.verify_generation(txt)
            if not ev["format_valid"]:
                rewards.append(-1.0)
            elif ev["phonetic_valid"]:
                # Scale smoothly by phonetic similarity score in [0.7, 1.0] -> [1.0, 1.5]
                rewards.append(round(0.5 + ev["best_score"], 3))
            else:
                rewards.append(-1.0)
    return rewards


def _extract_joke_body(txt: str) -> str:
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    for i, ln in enumerate(lines):
        if ln.startswith(("笑話：", "笑話:")):
            joined = "\n".join(lines[i:])
            return re.sub(r"^笑話[：:]\s*", "", joined).strip()
    return ""


def non_leak_reward_fn(
    completions: Sequence[Any],
    task_type: Optional[Sequence[str]] = None,
    **kwargs: Any,
) -> List[float]:
    """Penalize jokes that over-explain the punchline at the end of `笑話：`."""
    rewards: List[float] = []
    for idx, comp in enumerate(completions):
        txt = _extract_text(comp)
        t = _infer_task(txt, task_type[idx] if task_type else None)
        if t == "detect":
            rewards.append(0.0)
            continue
        joke = _extract_joke_body(txt)
        if not joke:
            rewards.append(-0.5)
        elif LEAK_END_RE.search(joke):
            rewards.append(-0.5)
        else:
            rewards.append(0.5)
    return rewards


def style_length_reward_fn(
    completions: Sequence[Any],
    task_type: Optional[Sequence[str]] = None,
    max_chars: Optional[Sequence[Optional[int]]] = None,
    **kwargs: Any,
) -> List[float]:
    """Reward natural joke length (12-160 chars for Q&A/dialogue/story, or within `max_chars`)."""
    rewards: List[float] = []
    for idx, comp in enumerate(completions):
        txt = _extract_text(comp)
        t = _infer_task(txt, task_type[idx] if task_type else None)
        if t == "detect":
            rewards.append(0.0)
            continue
        joke = _extract_joke_body(txt)
        limit = max_chars[idx] if max_chars and idx < len(max_chars) and max_chars[idx] else 160
        n = len(joke)
        if 12 <= n <= limit:
            rewards.append(0.5)
        elif n < 12:
            rewards.append(-0.5)
        else:
            rewards.append(-0.25)
    return rewards


def score_single_completion(
    completion: str,
    task_type: Optional[str] = None,
    gold_is_pun: Optional[bool] = None,
    gold_pun_phrase: Optional[str] = None,
    max_chars: Optional[int] = None,
    weights: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Score one completion with component breakdown (used by Best-of-N & eval)."""
    w = weights or {
        "format": 1.0,
        "phonetic": 2.0,
        "non_leak": 0.5,
        "style_length": 0.5,
    }
    t_seq = [task_type] if task_type else None
    r_fmt = format_reward_fn([completion], task_type=t_seq)[0]
    r_pho = phonetic_accuracy_reward_fn(
        [completion],
        task_type=t_seq,
        gold_is_pun=[gold_is_pun] if gold_is_pun is not None else None,
        gold_pun_phrase=[gold_pun_phrase] if gold_pun_phrase is not None else None,
    )[0]
    r_noleak = non_leak_reward_fn([completion], task_type=t_seq)[0]
    r_len = style_length_reward_fn(
        [completion],
        task_type=t_seq,
        max_chars=[max_chars] if max_chars is not None else None,
    )[0]
    total = (
        w["format"] * r_fmt
        + w["phonetic"] * r_pho
        + w["non_leak"] * r_noleak
        + w["style_length"] * r_len
    )
    return {
        "total": round(total, 4),
        "format": r_fmt,
        "phonetic": r_pho,
        "non_leak": r_noleak,
        "style_length": r_len,
    }


def composite_reward_fn(
    completions: Sequence[Any],
    task_type: Optional[Sequence[str]] = None,
    gold_is_pun: Optional[Sequence[Optional[bool]]] = None,
    gold_pun_phrase: Optional[Sequence[Optional[str]]] = None,
    max_chars: Optional[Sequence[Optional[int]]] = None,
    weights: Optional[Dict[str, float]] = None,
    **kwargs: Any,
) -> List[float]:
    """Weighted composite RLVR reward suitable for TRL `GRPOTrainer`."""
    w = weights or {
        "format": 1.0,
        "phonetic": 2.0,
        "non_leak": 0.5,
        "style_length": 0.5,
    }
    r_fmt = format_reward_fn(completions, task_type=task_type)
    r_pho = phonetic_accuracy_reward_fn(
        completions,
        task_type=task_type,
        gold_is_pun=gold_is_pun,
        gold_pun_phrase=gold_pun_phrase,
    )
    r_noleak = non_leak_reward_fn(completions, task_type=task_type)
    r_len = style_length_reward_fn(completions, task_type=task_type, max_chars=max_chars)

    return [
        round(
            w["format"] * a + w["phonetic"] * b + w["non_leak"] * c + w["style_length"] * d,
            4,
        )
        for a, b, c, d in zip(r_fmt, r_pho, r_noleak, r_len)
    ]
