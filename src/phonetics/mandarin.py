"""Mandarin toneless pinyin and Taiwan colloquial fuzzy phonetic rules."""

from __future__ import annotations

import re
from typing import List, Tuple

from pypinyin import Style, lazy_pinyin

CJK_RE = re.compile(r"[\u4e00-\u9fff]+")


def extract_cjk(text: str) -> str:
    return "".join(CJK_RE.findall(text))


def to_toneless_pinyin(text: str) -> List[str]:
    """Convert CJK characters in `text` to lowercase toneless Mandarin pinyin syllables."""
    cjk = extract_cjk(text)
    if not cjk:
        return []
    return [s.lower() for s in lazy_pinyin(cjk, style=Style.NORMAL)]


def normalize_tw_fuzzy_syllable(syllable: str) -> str:
    """Apply Taiwan colloquial fuzzy phonetic rules to a single pinyin syllable.

    Rules:
    - Retroflex / dental merge: zh->z, ch->c, sh->s
    - Labiodental / velar merge: f->h
    - Front / back nasal merge: eng->en, ing->in, ang->an
    """
    s = syllable.lower().strip()
    if not s:
        return s

    if s.startswith(("zh", "ch", "sh")):
        s = s[0] + s[2:]

    if s.startswith("f"):
        s = "h" + s[1:]

    if s.endswith(("eng", "ing", "ang")):
        s = s[:-1]

    return s


def to_exact_pinyin_key(text: str) -> Tuple[str, ...]:
    return tuple(to_toneless_pinyin(text))


def to_fuzzy_pinyin_key(text: str) -> Tuple[str, ...]:
    return tuple(normalize_tw_fuzzy_syllable(s) for s in to_toneless_pinyin(text))


def syllable_similarity(a: str, b: str) -> float:
    """Return phonetic similarity in [0, 1] between two Mandarin pinyin syllables."""
    if a == b:
        return 1.0
    fa, fb = normalize_tw_fuzzy_syllable(a), normalize_tw_fuzzy_syllable(b)
    if fa == fb:
        return 0.92
    # l / n colloquial confusion
    if (fa.startswith("l") and fb.startswith("n") and fa[1:] == fb[1:]) or (
        fa.startswith("n") and fb.startswith("l") and fa[1:] == fb[1:]
    ):
        return 0.85
    if len(fa) >= 2 and len(fb) >= 2:
        if fa[1:] == fb[1:] and len(fa[1:]) >= 2:
            return 0.65
        if fa[0] == fb[0] and (fa.endswith(fb[-1]) or fb.endswith(fa[-1])):
            return 0.55
    return 0.0
