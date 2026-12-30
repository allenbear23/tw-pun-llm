"""Taiwanese Hokkien (Tâi-lô / POJ) phonetic normalizer and MOE dictionary adapter.

Supports:
- Stripping tone diacritics & tone digits from Tâi-lô (TL) and Pe̍h-ōe-jī (POJ)
- Converting common POJ spellings to TL (ch->ts, o͘->oo, oa->ua, oe->ue)
- Seed dictionary of high-frequency Taiwanese pun roots + optional external MOE dict CSV/JSON loader
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Seed Taiwanese Hanzi -> TL reading table for standalone verification & testing.
# Extend by loading full MOE Taiwanese dictionary via `load_moe_taiwanese_dict`.
DEFAULT_TAIWANESE_LEXICON: Dict[str, List[str]] = {
    "旺來": ["ong-lai"],
    "鳳梨": ["ong-lai", "hong-lai"],
    "芹菜": ["khin-tshai"],
    "勤": ["khin"],
    "苦瓜": ["khoo-kue"],
    "起家": ["khi-ke"],
    "雞": ["ke", "kue"],
    "家": ["ke", "ka"],
    "蛋": ["nng", "tan"],
    "等": ["tan"],
    "沒閒": ["bo-ing"],
    "無閒": ["bo-ing"],
    "認識": ["jin-sik", "lim-sik"],
    "飪室": ["jin-sik"],
    "攏總": ["long-tsong"],
    "全部": ["tsuan-poo"],
    "賣麵": ["be-mi"],
    "麥謎": ["be-mi"],
    "厝頭家": ["tshu-thau-ke"],
    "醋頭家": ["tshu-thau-ke"],
    "一起玩": ["tau-tin-sng"],
    "稻町森": ["tau-tin-sng"],
    "蛋糕": ["ke-nng-ko"],
    "給冷鴿": ["ke-nng-ko"],
    "跑掉了": ["tsau-khi-a"],
    "躁": ["tsau"],
    "覺悟": ["kak-goo"],
    "角五": ["kak-goo"],
    "趕緊": ["kuann-kin"],
    "寡緊": ["kuann-kin"],
    "膏膏纏": ["ko-ko-tinn"],
    "無頭神": ["bo-thau-sin"],
    "好育飼": ["ho-io-tshi"],
    "正經": ["tsing-king"],
    "種宮": ["tsing-king"],
    "歹參詳": ["phainn-tsham-siong"],
    "雞蛋糕": ["ke-nng-ko"],
    "鹽酥雞": ["iam-soo-ke"],
    "急救": ["kip-kiu"],
    "救急": ["kiu-kip"],
    "免利": ["bian-li"],
}


def strip_diacritics(text: str) -> str:
    """Remove combining tone marks from TL/POJ Romanization."""
    decomposed = unicodedata.normalize("NFD", text)
    cleaned = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFC", cleaned)


def normalize_tl_syllable(syllable: str) -> str:
    """Normalize a single TL or POJ syllable to toneless canonical TL form."""
    s = strip_diacritics(syllable).lower().strip()
    s = re.sub(r"[1-9]", "", s)  # strip numeric tones
    s = s.replace("o͘", "oo").replace("o.", "oo")
    # POJ -> TL equivalences
    s = re.sub(r"^chh", "tsh", s)
    s = re.sub(r"^ch", "ts", s)
    s = s.replace("oa", "ua").replace("oe", "ue")
    s = re.sub(r"[^a-z]", "", s)
    return s


def extract_tl_tokens(text: str) -> List[str]:
    """Extract normalized TL syllable tokens from Romanized Taiwanese text."""
    raw = strip_diacritics(text).lower()
    tokens = re.findall(r"[a-z]{2,8}(?:-[a-z]{1,8})*", raw)
    syllables: List[str] = []
    for tok in tokens:
        for part in tok.split("-"):
            norm = normalize_tl_syllable(part)
            if norm:
                syllables.append(norm)
    return syllables


def load_moe_taiwanese_dict(dict_path: str | Path) -> Dict[str, List[str]]:
    """Load an external MOE Taiwanese JSON/JSONL dictionary (`{"word": ["tl1", ...]}`)."""
    lex = {k: list(v) for k, v in DEFAULT_TAIWANESE_LEXICON.items()}
    path = Path(dict_path)
    if not path.exists():
        return lex

    if path.suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for k, v in data.items():
                readings = [v] if isinstance(v, str) else list(v)
                lex.setdefault(k, []).extend(readings)
    elif path.suffix == ".jsonl":
        for line in path.open("r", encoding="utf-8"):
            if not line.strip():
                continue
            obj = json.loads(line)
            w = str(obj.get("word", "")).strip()
            tl = str(obj.get("tl", "")).strip()
            if w and tl:
                lex.setdefault(w, []).append(tl)
    return lex


def text_to_tl_candidates(
    text: str, lexicon: Optional[Dict[str, List[str]]] = None
) -> List[Tuple[str, ...]]:
    """Return candidate normalized TL syllable tuples for a Hanzi or TL string."""
    lex = lexicon if lexicon is not None else DEFAULT_TAIWANESE_LEXICON
    cands: List[Tuple[str, ...]] = []

    # Direct dictionary lookup
    clean = text.strip()
    if clean in lex:
        for reading in lex[clean]:
            syls = tuple(normalize_tl_syllable(p) for p in re.split(r"[-\s]+", reading) if p)
            if syls:
                cands.append(syls)

    # Embedded Romanized TL inside string (e.g. "芹菜(khîn-tshài)")
    tl_toks = extract_tl_tokens(clean)
    if tl_toks:
        cands.append(tuple(tl_toks))

    return list(dict.fromkeys(cands))


def _tl_syllable_sim(a: str, b: str) -> float:
    if a == b:
        return 1.0
    # Strip trailing nasal marker `nn` or glottal `h` for near-homophone matching
    fa = re.sub(r"(nn|h)$", "", a)
    fb = re.sub(r"(nn|h)$", "", b)
    if fa and fa == fb:
        return 0.88
    # Unaspirated/aspirated stop closeness (p/ph, t/th, k/kh, ts/tsh)
    ua = re.sub(r"^(p|t|k|ts)h", r"\1", fa)
    ub = re.sub(r"^(p|t|k|ts)h", r"\1", fb)
    if ua and ua == ub:
        return 0.80
    return 0.0


def taiwanese_phonetic_similarity(
    phrase_a: str,
    phrase_b: str,
    lexicon: Optional[Dict[str, List[str]]] = None,
) -> Tuple[float, str]:
    """Compute best Taiwanese TL phonetic similarity between two phrases."""
    ca = text_to_tl_candidates(phrase_a, lexicon=lexicon)
    cb = text_to_tl_candidates(phrase_b, lexicon=lexicon)
    if not ca or not cb:
        return 0.0, "no_tl_reading"

    best = 0.0
    for sa in ca:
        for sb in cb:
            short_s, long_s = (sa, sb) if len(sa) <= len(sb) else (sb, sa)
            for i in range(0, len(long_s) - len(short_s) + 1):
                win = long_s[i : i + len(short_s)]
                score = sum(_tl_syllable_sim(x, y) for x, y in zip(short_s, win)) / len(short_s)
                if score > best:
                    best = score

    label = (
        "tl_exact" if best >= 0.99 else "tl_near_homophone" if best >= 0.75 else "tl_weak"
    )
    return round(best, 3), label
