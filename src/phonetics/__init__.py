"""Tri-lingual phonetic subsystem: Mandarin (Taiwan fuzzy), Taiwanese (TL/POJ), and EN-ZH mixed."""

from .english import en_zh_phonetic_similarity, english_approx_pinyin
from .mandarin import (
    CJK_RE,
    extract_cjk,
    normalize_tw_fuzzy_syllable,
    syllable_similarity,
    to_exact_pinyin_key,
    to_fuzzy_pinyin_key,
    to_toneless_pinyin,
)
from .taiwanese import (
    DEFAULT_TAIWANESE_LEXICON,
    load_moe_taiwanese_dict,
    normalize_tl_syllable,
    taiwanese_phonetic_similarity,
    text_to_tl_candidates,
)
from .verifier import (
    PhoneticVerifier,
    verify_generation_output,
    verify_phonetic_similarity,
)

__all__ = [
    "CJK_RE",
    "DEFAULT_TAIWANESE_LEXICON",
    "PhoneticVerifier",
    "en_zh_phonetic_similarity",
    "english_approx_pinyin",
    "extract_cjk",
    "load_moe_taiwanese_dict",
    "normalize_tl_syllable",
    "normalize_tw_fuzzy_syllable",
    "syllable_similarity",
    "taiwanese_phonetic_similarity",
    "text_to_tl_candidates",
    "to_exact_pinyin_key",
    "to_fuzzy_pinyin_key",
    "to_toneless_pinyin",
    "verify_generation_output",
    "verify_phonetic_similarity",
]
