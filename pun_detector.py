"""Backward-compatible facade for Taiwan phonetic pun detection, RAG, and verification.

All core logic now lives in `src/phonetics/` (Mandarin, Taiwanese TL, EN-ZH) and `src/rag/`.
"""

from __future__ import annotations

import json

from src.phonetics import (
    CJK_RE,
    PhoneticVerifier,
    en_zh_phonetic_similarity,
    extract_cjk,
    normalize_tw_fuzzy_syllable,
    taiwanese_phonetic_similarity,
    to_exact_pinyin_key,
    to_fuzzy_pinyin_key,
    to_toneless_pinyin,
    verify_generation_output,
    verify_phonetic_similarity,
)
from src.rag import (
    DEFAULT_LEXICON,
    DEFAULT_LEXICON_PATH,
    build_phonetic_index,
    build_rag_detect_prompt,
    build_rag_generate_prompt,
    detect_puns,
    export_lexicon,
    get_default_lexicon,
    load_lexicon_from_dataset,
    retrieve_similar_words,
)

__all__ = [
    "CJK_RE",
    "DEFAULT_LEXICON",
    "DEFAULT_LEXICON_PATH",
    "PhoneticVerifier",
    "build_phonetic_index",
    "build_rag_detect_prompt",
    "build_rag_generate_prompt",
    "detect_puns",
    "en_zh_phonetic_similarity",
    "export_lexicon",
    "extract_cjk",
    "get_default_lexicon",
    "load_lexicon_from_dataset",
    "normalize_tw_fuzzy_syllable",
    "retrieve_similar_words",
    "taiwanese_phonetic_similarity",
    "to_exact_pinyin_key",
    "to_fuzzy_pinyin_key",
    "to_toneless_pinyin",
    "verify_generation_output",
    "verify_phonetic_similarity",
]

if __name__ == "__main__":
    sample_sentences = [
        "這家店的招牌叫打草驚舌，名字很有趣。",
        "他講話總是一派狐言，大家聽完都笑出來。",
        "今天天氣很好，我去台北車站搭捷運。",
    ]
    for s in sample_sentences:
        print(f"輸入：{s}")
        print(json.dumps(detect_puns(s), ensure_ascii=False, indent=2))
    print("\n同音檢索「珍奶」：", retrieve_similar_words("珍奶", top_k=5))
    print("國語同音驗證「打草驚舌」vs「打草驚蛇」：", verify_phonetic_similarity("打草驚舌", "打草驚蛇"))
    print("台語同音驗證「芹菜」vs「勤」：", verify_phonetic_similarity("芹菜", "勤"))
    print("中英混合驗證「厚德路」vs「HOTEL」：", verify_phonetic_similarity("厚德路", "HOTEL"))
