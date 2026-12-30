"""English <-> Mandarin/Taiwanese approximate phonetic matching for mixed-language puns.

Zero heavy external dependencies: uses a compact rule-based English-to-approximate-pinyin
transliteration + phonetic skeleton similarity so mixed puns like:
- 厚德路 (hou de lu) ≈ HOTEL
- EMO吉 (emoji) ≈ emoji
- Call 龜 ≈ 苦瓜
- one 賽鼠 ≈ one size
- Tom 手山芋 ≈ 燙手山芋
- 我 lay 了 ≈ 我累了
can be automatically scored during verification and RLVR reward computation.
"""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

from .mandarin import normalize_tw_fuzzy_syllable, to_toneless_pinyin

LATIN_RE = re.compile(r"[A-Za-z]+")

# High-frequency English words appearing in Taiwan mixed-language puns -> approximate pinyin
COMMON_EN_PINYIN: Dict[str, List[str]] = {
    "hotel": ["hou", "de", "lu"],
    "emoji": ["i", "mo", "ji"],
    "gym": ["jin"],
    "ice": ["ai", "si"],
    "size": ["sai", "si"],
    "one": ["wan"],
    "call": ["ko"],
    "lay": ["lei"],
    "tour": ["tu"],
    "tom": ["tang"],
    "tony": ["tuo", "ni"],
    "judy": ["zu", "di"],
    "jason": ["jie", "shen"],
    "taiwan": ["tai", "wan"],
    "follow": ["fa", "lou"],
    "me": ["mi"],
    "sorry": ["suo", "li"],
    "thank": ["shuan"],
    "you": ["you"],
    "show": ["xiu"],
    "want": ["wan"],
    "god": ["ga"],
    "pass": ["pa", "si"],
    "all": ["o"],
    "pay": ["pei"],
    "buy": ["bai"],
    "good": ["gu", "de"],
    "get": ["ge"],
    "go": ["gou"],
    "yes": ["ye", "si"],
    "no": ["nou"],
    "high": ["hai"],
    "line": ["lai"],
    "ok": ["ou", "kei"],
    "hi": ["hai"],
    "bye": ["bai"],
    "hey": ["hei"],
    "coffee": ["ka", "fei"],
    "tea": ["ti"],
    "bread": ["bu", "lei"],
    "gonna": ["ga", "na"],
    "george": ["jiu", "ji"],
    "mary": ["mian", "li"],
    "uniqlo": ["you", "ni", "ku", "luo"],
    "city": ["si", "ti"],
    "cafe": ["ka", "fei"],
}


def _heuristic_en_skeleton(word: str) -> str:
    """Coarse consonant-vowel skeleton for unseen English words."""
    w = word.lower()
    w = re.sub(r"ph", "f", w)
    w = re.sub(r"ck", "k", w)
    w = re.sub(r"sh|ch", "s", w)
    w = re.sub(r"th", "s", w)
    w = re.sub(r"qu", "k", w)
    w = re.sub(r"([a-z])\1+", r"\1", w)
    return w


def english_approx_pinyin(text: str) -> List[str]:
    """Convert English tokens in `text` to approximate Mandarin pinyin syllables."""
    out: List[str] = []
    for tok in LATIN_RE.findall(text.lower()):
        if tok in COMMON_EN_PINYIN:
            out.extend(COMMON_EN_PINYIN[tok])
        else:
            out.append(_heuristic_en_skeleton(tok))
    return out


def _mixed_sequence(text: str) -> List[str]:
    """Convert mixed CJK + English string into a unified ordered phonetic token list."""
    tokens: List[str] = []
    for m in re.finditer(r"[\u4e00-\u9fff]+|[A-Za-z]+", text):
        seg = m.group(0)
        if re.match(r"[\u4e00-\u9fff]", seg):
            tokens.extend(normalize_tw_fuzzy_syllable(s) for s in to_toneless_pinyin(seg))
        else:
            tokens.extend(normalize_tw_fuzzy_syllable(s) for s in english_approx_pinyin(seg))
    return tokens


def _char_bigram_jaccard(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    sa = {a[i : i + 2] for i in range(max(1, len(a) - 1))}
    sb = {b[i : i + 2] for i in range(max(1, len(b) - 1))}
    return len(sa & sb) / max(len(sa | sb), 1)


def en_zh_phonetic_similarity(phrase_a: str, phrase_b: str) -> Tuple[float, str]:
    """Compute approximate phonetic similarity for Mandarin-English mixed pun pairs."""
    has_en = bool(LATIN_RE.search(phrase_a) or LATIN_RE.search(phrase_b))
    if not has_en:
        return 0.0, "no_english"

    seq_a = _mixed_sequence(phrase_a)
    seq_b = _mixed_sequence(phrase_b)
    if not seq_a or not seq_b:
        return 0.0, "empty_sequence"

    short_s, long_s = (seq_a, seq_b) if len(seq_a) <= len(seq_b) else (seq_b, seq_a)
    best = 0.0
    for i in range(0, len(long_s) - len(short_s) + 1):
        win = long_s[i : i + len(short_s)]
        sims = []
        for x, y in zip(short_s, win):
            if x == y:
                sims.append(1.0)
            elif x and y and x[0] == y[0]:
                sims.append(max(0.65, _char_bigram_jaccard(x, y)))
            else:
                sims.append(_char_bigram_jaccard(x, y))
        score = sum(sims) / len(short_s)
        if score > best:
            best = score

    # Fallback full-string skeleton comparison (handles multi-syllable English words like emoji vs EMO吉)
    skel_score = _char_bigram_jaccard("".join(seq_a), "".join(seq_b))
    final = round(max(best, skel_score), 3)
    label = "en_zh_mixed_match" if final >= 0.65 else "en_zh_weak"
    return final, label
