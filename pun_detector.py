"""Taiwan Traditional Chinese phonetic pun detector & retriever.

Supports:
- Toneless Mandarin pinyin conversion via pypinyin
- Taiwan colloquial fuzzy phonetic normalization:
  - Retroflex / dental: zh->z, ch->c, sh->s
  - Nasal endings: eng->en, ing->in, ang->an
  - Labiodental / velar confusion: f->h
- Homophone / near-homophone retrieval (`retrieve_similar_words`)
- Sliding-window pun candidate detection (`detect_puns`)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from pypinyin import Style, lazy_pinyin

CJK_RE = re.compile(r"[\u4e00-\u9fff]+")

# Seed lexicon of common Taiwan idioms/phrases for standalone testing.
DEFAULT_LEXICON: List[str] = [
    "打草驚蛇", "偷雞摸狗", "投鼠忌器", "小肚雞腸", "騎虎難下",
    "畫龍點睛", "金蟬脫殼", "狗急跳牆", "防不勝防", "珠玉滿堂",
    "名揚四海", "數一數二", "心有所屬", "冰山一角", "一派胡言",
    "虎視眈眈", "屢試不爽", "潔身自愛", "無可救藥", "不可思議",
    "全力以赴", "一鳴驚人", "得心應手", "順理成章", "出類拔萃",
    "一心一意", "十全十美", "事半功倍", "雪中送炭", "錦上添花",
    "破釜沉舟", "臥薪嘗膽", "見機行事", "居安思危", "飲水思源",
    "馬到成功", "龍馬精神", "年年有餘", "恭喜發財", "大吉大利",
    "事事如意", "心想事成", "一步登天", "舉一反三", "觸類旁通",
    "不可多得", "無微不至", "精益求精", "名副其實", "貨真價實",
    "相見恨晚", "一見鍾情", "海枯石爛", "天長地久", "白頭偕老",
    "安全帽", "下酒菜", "大滿足", "日月潭", "想你了", "好不好",
]


def to_toneless_pinyin(text: str) -> List[str]:
    """Convert text to lowercase toneless Mandarin pinyin syllables."""
    return [s.lower() for s in lazy_pinyin(text, style=Style.NORMAL)]


def normalize_tw_fuzzy_syllable(syllable: str) -> str:
    """Apply Taiwan colloquial fuzzy phonetic rules to a single pinyin syllable."""
    s = syllable.lower().strip()
    if not s:
        return s

    # Retroflex -> dental (平翹舌)
    if s.startswith(("zh", "ch", "sh")):
        s = s[0] + s[2:]

    # f / h confusion (胡/福)
    if s.startswith("f"):
        s = "h" + s[1:]

    # Front / back nasal confusion (前後鼻音)
    if s.endswith("eng"):
        s = s[:-1]
    elif s.endswith("ing"):
        s = s[:-1]
    elif s.endswith("ang"):
        s = s[:-1]

    return s


def to_fuzzy_pinyin_key(text: str) -> Tuple[str, ...]:
    """Return tuple of Taiwan fuzzy-normalized pinyin syllables."""
    return tuple(normalize_tw_fuzzy_syllable(s) for s in to_toneless_pinyin(text))


def to_exact_pinyin_key(text: str) -> Tuple[str, ...]:
    """Return tuple of exact toneless pinyin syllables."""
    return tuple(to_toneless_pinyin(text))


def load_lexicon_from_dataset(dataset_path: str | Path) -> List[str]:
    """Extract unique original_phrase entries from a pun JSONL dataset."""
    phrases = set(DEFAULT_LEXICON)
    path = Path(dataset_path)
    if not path.exists():
        return sorted(phrases)

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            msgs = row.get("messages", [])
            if len(msgs) < 3:
                continue
            asst = msgs[2].get("content", "").strip()
            if not asst.startswith("{"):
                continue
            try:
                obj = json.loads(asst)
            except json.JSONDecodeError:
                continue
            orig = str(obj.get("original_phrase", "")).strip()
            if orig and CJK_RE.fullmatch(orig):
                phrases.add(orig)
    return sorted(phrases)


def build_phonetic_index(
    lexicon: Iterable[str],
) -> Tuple[Dict[Tuple[str, ...], List[str]], Dict[Tuple[str, ...], List[str]]]:
    """Build exact and Taiwan-fuzzy pinyin lookup dictionaries."""
    exact_index: Dict[Tuple[str, ...], List[str]] = {}
    fuzzy_index: Dict[Tuple[str, ...], List[str]] = {}

    for word in lexicon:
        w = word.strip()
        if not w:
            continue
        ek = to_exact_pinyin_key(w)
        fk = to_fuzzy_pinyin_key(w)
        exact_index.setdefault(ek, []).append(w)
        fuzzy_index.setdefault(fk, []).append(w)

    return exact_index, fuzzy_index


def retrieve_similar_words(
    query: str,
    lexicon: Sequence[str] = DEFAULT_LEXICON,
    top_k: int = 5,
    use_fuzzy: bool = True,
) -> List[Dict[str, str]]:
    """Retrieve homophone and Taiwan near-homophone words for `query`."""
    exact_index, fuzzy_index = build_phonetic_index(lexicon)
    q_exact = to_exact_pinyin_key(query)
    q_fuzzy = to_fuzzy_pinyin_key(query)

    results: List[Dict[str, str]] = []
    seen = {query}

    for cand in exact_index.get(q_exact, []):
        if cand not in seen:
            seen.add(cand)
            results.append({
                "word": cand,
                "match_type": "exact_pinyin",
                "query_pinyin": " ".join(q_exact),
                "candidate_pinyin": " ".join(to_exact_pinyin_key(cand)),
            })

    if use_fuzzy:
        for cand in fuzzy_index.get(q_fuzzy, []):
            if cand not in seen:
                seen.add(cand)
                results.append({
                    "word": cand,
                    "match_type": "tw_fuzzy_pinyin",
                    "query_pinyin": " ".join(q_exact),
                    "candidate_pinyin": " ".join(to_exact_pinyin_key(cand)),
                })

    return results[:top_k]


def detect_puns(
    sentence: str,
    lexicon: Optional[Sequence[str]] = None,
    min_len: int = 2,
    max_len: int = 5,
) -> List[Dict[str, object]]:
    """Detect pun candidates using a sliding window over CJK substrings."""
    vocab = lexicon if lexicon is not None else DEFAULT_LEXICON
    exact_index, fuzzy_index = build_phonetic_index(vocab)
    vocab_set = set(vocab)

    hits: List[Dict[str, object]] = []
    seen_pairs = set()

    for match in CJK_RE.finditer(sentence):
        span_text = match.group(0)
        span_start = match.start()
        n = len(span_text)

        for length in range(min(max_len, n), min_len - 1, -1):
            for i in range(0, n - length + 1):
                sub = span_text[i : i + length]
                if sub in vocab_set:
                    continue

                ek = to_exact_pinyin_key(sub)
                fk = to_fuzzy_pinyin_key(sub)

                matched_words: List[Tuple[str, str]] = []
                for orig in exact_index.get(ek, []):
                    if orig != sub:
                        matched_words.append((orig, "exact_pinyin"))
                for orig in fuzzy_index.get(fk, []):
                    if orig != sub and all(orig != m[0] for m in matched_words):
                        matched_words.append((orig, "tw_fuzzy_pinyin"))

                for orig, mtype in matched_words:
                    key = (sub, orig)
                    if key in seen_pairs:
                        continue
                    seen_pairs.add(key)
                    hits.append({
                        "pun_phrase": sub,
                        "original_phrase": orig,
                        "match_type": mtype,
                        "phonetic_match": f"{' '.join(ek)} / {' '.join(to_exact_pinyin_key(orig))}",
                        "start": span_start + i,
                        "end": span_start + i + length,
                    })

    return hits


if __name__ == "__main__":
    sample_sentences = [
        "這家店的招牌叫打草驚舌，名字很有趣。",
        "他講話總是一派狐言，大家聽完都笑出來。",
        "今天天氣很好，我去台北車站搭捷運。",
    ]
    for s in sample_sentences:
        print(f"輸入：{s}")
        print(json.dumps(detect_puns(s), ensure_ascii=False, indent=2))
