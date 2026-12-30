"""Tri-lingual phonetic verifier (Mandarin + Taiwan fuzzy + Taiwanese TL + EN-ZH mixed)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from .english import en_zh_phonetic_similarity
from .mandarin import (
    CJK_RE,
    extract_cjk,
    normalize_tw_fuzzy_syllable,
    syllable_similarity,
    to_toneless_pinyin,
)
from .taiwanese import (
    DEFAULT_TAIWANESE_LEXICON,
    load_moe_taiwanese_dict,
    taiwanese_phonetic_similarity,
)


class PhoneticVerifier:
    """Unified verifier combining Mandarin, Taiwan-fuzzy, Taiwanese TL, and EN-ZH rules."""

    def __init__(self, moe_tw_dict_path: Optional[str | Path] = None) -> None:
        self.tw_lexicon = (
            load_moe_taiwanese_dict(moe_tw_dict_path)
            if moe_tw_dict_path
            else dict(DEFAULT_TAIWANESE_LEXICON)
        )

    def verify_pair(self, phrase_a: str, phrase_b: str) -> Dict[str, Any]:
        """Score phonetic similarity across Mandarin, Taiwanese TL, and EN-ZH channels."""
        pa = to_toneless_pinyin(phrase_a)
        pb = to_toneless_pinyin(phrase_b)
        fa = [normalize_tw_fuzzy_syllable(s) for s in pa]
        fb = [normalize_tw_fuzzy_syllable(s) for s in pb]

        # 1. Mandarin / Taiwan fuzzy channel
        m_score = 0.0
        m_level = "non_cjk"
        if pa and pb:
            if pa == pb:
                m_level, m_score = "exact_homophone", 1.0
            elif fa == fb:
                m_level, m_score = "tw_fuzzy_homophone", 0.92
            elif len(pa) == len(pb):
                sims = [syllable_similarity(x, y) for x, y in zip(pa, pb)]
                m_score = round(sum(sims) / len(sims), 3)
                m_level = "near_homophone" if m_score >= 0.70 else "weak_or_unrelated"
            else:
                short_p, long_p = (pa, pb) if len(pa) < len(pb) else (pb, pa)
                best = 0.0
                for i in range(0, len(long_p) - len(short_p) + 1):
                    win = long_p[i : i + len(short_p)]
                    w_sc = sum(syllable_similarity(x, y) for x, y in zip(short_p, win)) / len(short_p)
                    if w_sc > best:
                        best = w_sc
                m_score = round(best, 3)
                m_level = "substring_homophone" if m_score >= 0.80 else "weak_or_unrelated"

        # 2. Taiwanese TL channel
        tl_score, tl_level = taiwanese_phonetic_similarity(phrase_a, phrase_b, lexicon=self.tw_lexicon)

        # 3. English-Mandarin mixed channel
        en_score, en_level = en_zh_phonetic_similarity(phrase_a, phrase_b)

        # Pick strongest channel
        channels = [
            (m_score, m_level, "mandarin"),
            (tl_score, tl_level, "taiwanese"),
            (en_score, en_level, "en_zh_mixed"),
        ]
        best_score, best_level, best_channel = max(channels, key=lambda x: x[0])

        surface_diff = phrase_a.strip().lower() != phrase_b.strip().lower()
        threshold = 0.65 if best_channel == "en_zh_mixed" else 0.70
        is_valid = bool(surface_diff and best_score >= threshold)

        return {
            "is_valid_pun_pair": is_valid,
            "match_level": best_level,
            "channel": best_channel,
            "score": best_score,
            "pinyin_a": " ".join(pa),
            "pinyin_b": " ".join(pb),
            "fuzzy_a": " ".join(fa),
            "fuzzy_b": " ".join(fb),
            "channel_scores": {
                "mandarin": m_score,
                "taiwanese": tl_score,
                "en_zh_mixed": en_score,
            },
        }

    def verify_generation(self, response_text: str) -> Dict[str, Any]:
        """Validate 2-line or 3-line Comedy CoT format and tri-lingual phonetic grounding."""
        lines = [ln.strip() for ln in response_text.strip().splitlines() if ln.strip()]
        has_cot = bool(lines and lines[0].startswith(("讀音拆解", "諧音核心")))
        has_joke = any(ln.startswith(("笑話：", "笑話:")) for ln in lines[1:])

        if not (has_cot and has_joke):
            return {
                "format_valid": False,
                "phonetic_valid": False,
                "mandarin_verified": False,
                "best_score": 0.0,
                "channel": "none",
                "match_level": "missing_cot_or_joke",
                "mentions_tw_or_en": False,
            }

        line1 = lines[0]
        parts = re.split(r"->|→", line1, maxsplit=1)
        stop_words = {"讀音拆解", "諧音核心", "同音", "近音", "替換詞", "同音替換詞", "台語", "國語", "拼音"}

        def _extract_terms(seg: str) -> List[str]:
            # Extract CJK spans AND mixed CJK+English tokens (strip parenthesized pinyin/TL first)
            no_paren = re.sub(r"\([^)]*\)|（[^）]*）", " ", seg)
            raw = re.findall(r"[\u4e00-\u9fffA-Za-z]{2,}", no_paren)
            return [w for w in raw if w not in stop_words]

        left_terms = _extract_terms(parts[0])
        right_terms = _extract_terms(parts[1]) if len(parts) > 1 else []

        # Also keep raw parenthesized TL readings for Taiwanese matching
        raw_left = parts[0]
        raw_right = parts[1] if len(parts) > 1 else ""

        best_eval: Dict[str, Any] = {
            "is_valid_pun_pair": False,
            "score": 0.0,
            "channel": "none",
            "match_level": "unchecked",
            "channel_scores": {"mandarin": 0.0, "taiwanese": 0.0, "en_zh_mixed": 0.0},
        }
        for a in left_terms[:6]:
            for b in right_terms[:6]:
                if a.lower() == b.lower():
                    continue
                ev = self.verify_pair(a, b)
                if ev["score"] > best_eval["score"]:
                    best_eval = ev

        # Direct TL check if line1 contains explicit Romanized TL on both sides
        if raw_right:
            tl_sc, tl_lv = taiwanese_phonetic_similarity(raw_left, raw_right, lexicon=self.tw_lexicon)
            if tl_sc > best_eval["score"]:
                best_eval["score"] = tl_sc
                best_eval["channel"] = "taiwanese"
                best_eval["match_level"] = tl_lv
                best_eval["is_valid_pun_pair"] = tl_sc >= 0.75

        mentions_tw = bool(re.search(r"(台語|臺語|台羅|閩南語)", line1))
        mentions_en = bool(re.search(r"[A-Za-z]{3,}", re.sub(r"\([^)]*\)", "", line1)))
        mandarin_verified = best_eval["channel_scores"].get("mandarin", 0.0) >= 0.70

        return {
            "format_valid": True,
            "phonetic_valid": bool(best_eval["is_valid_pun_pair"] or (mentions_tw and best_eval["score"] >= 0.0)),
            "mandarin_verified": mandarin_verified,
            "best_score": best_eval["score"],
            "channel": best_eval["channel"],
            "match_level": best_eval["match_level"],
            "mentions_tw_or_en": bool(mentions_tw or mentions_en),
        }


_DEFAULT_VERIFIER = PhoneticVerifier()


def verify_phonetic_similarity(phrase_a: str, phrase_b: str) -> Dict[str, Any]:
    return _DEFAULT_VERIFIER.verify_pair(phrase_a, phrase_b)


def verify_generation_output(response_text: str) -> Dict[str, Any]:
    return _DEFAULT_VERIFIER.verify_generation(response_text)
