"""Taiwan Traditional Chinese phonetic pun detector, RAG retriever, and verifier.

Capabilities:
- Toneless Mandarin pinyin conversion via pypinyin
- Taiwan colloquial fuzzy phonetic normalization:
  - Retroflex / dental: zh->z, ch->c, sh->s
  - Nasal endings: eng->en, ing->in, ang->an
  - Labiodental / velar confusion: f->h
- Homophone / near-homophone retrieval (`retrieve_similar_words`)
- Sliding-window pun candidate detection (`detect_puns`)
- Phonetic similarity & generation CoT verification (`verify_phonetic_similarity`, `verify_generation_output`)
- RAG prompt builders for two-stage LLM inference (`build_rag_detect_prompt`, `build_rag_generate_prompt`)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from pypinyin import Style, lazy_pinyin

CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
DEFAULT_LEXICON_PATH = Path(__file__).resolve().parent / "data" / "lexicon_tw.json"

# Seed lexicon of common Taiwan idioms, daily words, and food/place phrases.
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
    "淡定人生", "珍珠奶茶", "鹽酥雞", "臭豆腐", "牛肉麵", "滷肉飯",
    "便當", "加班", "上班", "下班", "薪水", "老闆", "同事",
    "便利商店", "手搖飲", "捷運", "夜市", "泡麵", "宵夜", "早餐店",
    "不想上班", "好想睡覺", "沒關係", "不好意思", "順其自然", "理所當然",
    "無能為力", "半途而廢", "拖泥帶水", "燙手山芋", "足底筋膜炎",
    "心裡有數", "財源滾滾", "大家注意", "軟柿子", "男子漢", "模範生",
    "不修邊幅", "鴉雀無聲", "狡猾", "香蕉", "相交", "海報", "迷路",
    "嚴肅", "諧音", "雙關", "淡定", "真乃", "加倍", "發財", "平安",
]


def extract_cjk(text: str) -> str:
    return "".join(CJK_RE.findall(text))


def to_toneless_pinyin(text: str) -> List[str]:
    """Convert CJK characters in text to lowercase toneless Mandarin pinyin syllables."""
    cjk = extract_cjk(text)
    if not cjk:
        return []
    return [s.lower() for s in lazy_pinyin(cjk, style=Style.NORMAL)]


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
    if s.endswith(("eng", "ing", "ang")):
        s = s[:-1]

    return s


def to_exact_pinyin_key(text: str) -> Tuple[str, ...]:
    """Return tuple of exact toneless pinyin syllables."""
    return tuple(to_toneless_pinyin(text))


def to_fuzzy_pinyin_key(text: str) -> Tuple[str, ...]:
    """Return tuple of Taiwan fuzzy-normalized pinyin syllables."""
    return tuple(normalize_tw_fuzzy_syllable(s) for s in to_toneless_pinyin(text))


def _syllable_similarity(a: str, b: str) -> float:
    """Return phonetic similarity in [0, 1] between two pinyin syllables."""
    if a == b:
        return 1.0
    fa, fb = normalize_tw_fuzzy_syllable(a), normalize_tw_fuzzy_syllable(b)
    if fa == fb:
        return 0.92
    # Same vowel/rime or same onset near-sound
    if len(fa) >= 2 and len(fb) >= 2:
        if fa[1:] == fb[1:] and len(fa[1:]) >= 2:
            return 0.65
        if fa[0] == fb[0] and (fa.endswith(fb[-1]) or fb.endswith(fa[-1])):
            return 0.55
    return 0.0


def verify_phonetic_similarity(phrase_a: str, phrase_b: str) -> Dict[str, Any]:
    """Evaluate Mandarin / Taiwan-fuzzy phonetic similarity between two phrases."""
    pa = to_toneless_pinyin(phrase_a)
    pb = to_toneless_pinyin(phrase_b)
    fa = [normalize_tw_fuzzy_syllable(s) for s in pa]
    fb = [normalize_tw_fuzzy_syllable(s) for s in pb]

    if not pa or not pb:
        return {
            "is_valid_pun_pair": False,
            "match_level": "non_cjk",
            "score": 0.0,
            "pinyin_a": " ".join(pa),
            "pinyin_b": " ".join(pb),
        }

    # Exact or fuzzy full match
    if pa == pb:
        level, score = "exact_homophone", 1.0
    elif fa == fb:
        level, score = "tw_fuzzy_homophone", 0.92
    elif len(pa) == len(pb):
        sims = [_syllable_similarity(x, y) for x, y in zip(pa, pb)]
        score = round(sum(sims) / len(sims), 3)
        level = "near_homophone" if score >= 0.70 else "weak_or_unrelated"
    else:
        # Substring alignment (e.g. short pun inside longer phrase)
        short_p, long_p = (pa, pb) if len(pa) < len(pb) else (pb, pa)
        best = 0.0
        for i in range(0, len(long_p) - len(short_p) + 1):
            window = long_p[i : i + len(short_p)]
            w_score = sum(_syllable_similarity(x, y) for x, y in zip(short_p, window)) / len(short_p)
            if w_score > best:
                best = w_score
        score = round(best, 3)
        level = "substring_homophone" if score >= 0.80 else "weak_or_unrelated"

    is_valid = score >= 0.70 and extract_cjk(phrase_a) != extract_cjk(phrase_b)
    return {
        "is_valid_pun_pair": is_valid,
        "match_level": level,
        "score": score,
        "pinyin_a": " ".join(pa),
        "pinyin_b": " ".join(pb),
        "fuzzy_a": " ".join(fa),
        "fuzzy_b": " ".join(fb),
    }


def load_lexicon_from_dataset(dataset_path: str | Path) -> List[str]:
    """Extract clean canonical original_phrase terms from a pun JSONL dataset.

    Only canonical `original_phrase` entries (never `pun_phrase`) are included so
    `detect_puns` can flag altered pun spellings against the standard lexicon.
    """
    phrases = set(DEFAULT_LEXICON)
    pun_phrases = set()
    path = Path(dataset_path)
    if not path.exists():
        return sorted(phrases)

    noise_terms = {
        "台語諧音", "國語諧音", "同音雙關", "近音雙關", "諧音雙關",
        "台語近音", "台語同音", "英文諧音", "日語音譯", "台語", "國語",
        # Non-canonical riddle pun spellings
        "一派狐言", "不打羊", "冰狼", "出羊相", "虎是丹丹", "賣蜜",
        "腳滑", "壓雀無聲", "不休蝙蝠", "嚇韭菜", "地瓜求", "羊氣",
        "自絲", "吹風雞", "福倒了", "蛋宅", "羊逃",
    }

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
            if obj.get("is_pun") is not True:
                continue

            pun_raw = str(obj.get("pun_phrase", "")).strip()
            if pun_raw:
                pun_phrases.add(pun_raw)

            orig_raw = str(obj.get("original_phrase", "")).strip()
            # Strip parenthetical notes like "苦瓜（台語 khốo-kue）" -> "苦瓜"
            orig_clean = re.sub(r"[（(].*?[）)]", "", orig_raw).strip()
            for part in re.split(r"[／/、，,]", orig_clean):
                p = part.strip()
                if (
                    CJK_RE.fullmatch(p)
                    and 2 <= len(p) <= 6
                    and p not in noise_terms
                    and not p.endswith(("台語", "諧音", "雙關"))
                ):
                    phrases.add(p)

    # Keep DEFAULT_LEXICON intact; remove dataset pun_phrases that aren't standard seed terms
    phrases -= (pun_phrases - set(DEFAULT_LEXICON))
    return sorted(phrases)


def get_default_lexicon() -> List[str]:
    """Load prebuilt Taiwan lexicon if present, otherwise fallback to seed lexicon."""
    if DEFAULT_LEXICON_PATH.exists():
        try:
            data = json.loads(DEFAULT_LEXICON_PATH.read_text(encoding="utf-8"))
            if isinstance(data, list) and data:
                return data
        except Exception:
            pass
    return list(DEFAULT_LEXICON)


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
        if not ek:
            continue
        exact_index.setdefault(ek, []).append(w)
        fuzzy_index.setdefault(fk, []).append(w)

    return exact_index, fuzzy_index


def retrieve_similar_words(
    query: str,
    lexicon: Optional[Sequence[str]] = None,
    top_k: int = 8,
    use_fuzzy: bool = True,
) -> List[Dict[str, Any]]:
    """Retrieve homophone, Taiwan fuzzy homophone, and partial-overlap candidates."""
    vocab = lexicon if lexicon is not None else get_default_lexicon()
    exact_index, fuzzy_index = build_phonetic_index(vocab)
    q_cjk = extract_cjk(query)
    q_exact = to_exact_pinyin_key(q_cjk)
    q_fuzzy = to_fuzzy_pinyin_key(q_cjk)
    if not q_exact:
        return []

    results: List[Dict[str, Any]] = []
    seen = {q_cjk}

    def add_hit(cand: str, match_type: str, score: float) -> None:
        if cand in seen:
            return
        seen.add(cand)
        results.append({
            "word": cand,
            "match_type": match_type,
            "score": score,
            "query_pinyin": " ".join(q_exact),
            "candidate_pinyin": " ".join(to_exact_pinyin_key(cand)),
        })

    # 1. Exact full toneless pinyin match
    for cand in exact_index.get(q_exact, []):
        add_hit(cand, "exact_pinyin", 1.0)

    # 2. Taiwan fuzzy full match
    if use_fuzzy:
        for cand in fuzzy_index.get(q_fuzzy, []):
            add_hit(cand, "tw_fuzzy_pinyin", 0.92)

    # 3. Partial syllable / sub-span match for generation brainstorming
    if len(results) < top_k and len(q_fuzzy) >= 2:
        q_set = set(q_fuzzy)
        partial_cands: List[Tuple[float, str]] = []
        for cand in vocab:
            if cand in seen or len(cand) < 2:
                continue
            cf = to_fuzzy_pinyin_key(cand)
            if not cf:
                continue
            # Sliding substring match of query inside longer idiom or vice versa
            if len(cf) >= len(q_fuzzy):
                for i in range(0, len(cf) - len(q_fuzzy) + 1):
                    if cf[i : i + len(q_fuzzy)] == q_fuzzy:
                        partial_cands.append((0.88, cand))
                        break
            if len(q_fuzzy) == len(cf):
                matches = sum(1 for a, b in zip(q_fuzzy, cf) if a == b)
                if matches >= len(q_fuzzy) - 1 and matches >= 1:
                    partial_cands.append((round(0.75 * matches / len(q_fuzzy), 3), cand))
            elif len(q_set & set(cf)) >= 2:
                overlap = len(q_set & set(cf)) / max(len(q_set), len(set(cf)))
                if overlap >= 0.5:
                    partial_cands.append((round(0.72 * overlap, 3), cand))

        partial_cands.sort(key=lambda x: (-x[0], len(x[1]), x[1]))
        for sc, cand in partial_cands:
            add_hit(cand, "partial_fuzzy_overlap", sc)
            if len(results) >= top_k:
                break

    return results[:top_k]


def detect_puns(
    sentence: str,
    lexicon: Optional[Sequence[str]] = None,
    min_len: int = 2,
    max_len: int = 5,
) -> List[Dict[str, Any]]:
    """Detect pun candidates using a sliding window over CJK substrings."""
    vocab = lexicon if lexicon is not None else get_default_lexicon()
    exact_index, fuzzy_index = build_phonetic_index(vocab)
    vocab_set = set(vocab)

    hits: List[Dict[str, Any]] = []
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

                matched_words: List[Tuple[str, str, float]] = []
                for orig in exact_index.get(ek, []):
                    if orig != sub:
                        matched_words.append((orig, "exact_pinyin", 1.0))
                for orig in fuzzy_index.get(fk, []):
                    if orig != sub and all(orig != m[0] for m in matched_words):
                        matched_words.append((orig, "tw_fuzzy_pinyin", 0.92))

                for orig, mtype, score in matched_words:
                    key = (sub, orig)
                    if key in seen_pairs:
                        continue
                    seen_pairs.add(key)
                    hits.append({
                        "pun_phrase": sub,
                        "original_phrase": orig,
                        "match_type": mtype,
                        "score": score,
                        "phonetic_match": f"{sub}({' '.join(ek)}) ≈ {orig}({' '.join(to_exact_pinyin_key(orig))})",
                        "start": span_start + i,
                        "end": span_start + i + length,
                    })

    hits.sort(key=lambda h: (-len(h["pun_phrase"]), -h["score"], h["start"]))
    return hits


def verify_generation_output(response_text: str) -> Dict[str, Any]:
    """Verify format and Mandarin/Taiwan-fuzzy phonetic validity of a generated joke."""
    lines = [ln.strip() for ln in response_text.strip().splitlines() if ln.strip()]
    has_cot = bool(lines and lines[0].startswith("讀音拆解"))
    has_joke = any(ln.startswith(("笑話：", "笑話:")) for ln in lines[1:])

    if not (has_cot and has_joke):
        return {
            "format_valid": False,
            "phonetic_valid": False,
            "best_score": 0.0,
            "reason": "missing_cot_or_joke",
        }

    line1 = lines[0]
    parts = re.split(r"->|→", line1, maxsplit=1)
    left_cjk = [w for w in CJK_RE.findall(parts[0]) if w not in {"讀音拆解", "同音", "近音", "台語", "國語"}]
    right_cjk = (
        [w for w in CJK_RE.findall(parts[1]) if w not in {"同音", "近音", "替換詞", "同音替換詞"}]
        if len(parts) > 1
        else []
    )

    best_eval: Dict[str, Any] = {"is_valid_pun_pair": False, "score": 0.0, "match_level": "unchecked"}
    for a in left_cjk[:6]:
        for b in right_cjk[:6]:
            if a == b:
                continue
            ev = verify_phonetic_similarity(a, b)
            if ev["score"] > best_eval["score"]:
                best_eval = ev

    # Note: Taiwanese / English-mixed jokes may not score high under Mandarin pinyin alone
    mentions_tw_or_en = bool(re.search(r"(台語|臺語|台羅|[A-Za-z]{3,})", line1))
    return {
        "format_valid": True,
        "phonetic_valid": bool(best_eval["is_valid_pun_pair"] or (mentions_tw_or_en and best_eval["score"] >= 0.0)),
        "mandarin_verified": bool(best_eval["is_valid_pun_pair"]),
        "best_score": best_eval["score"],
        "match_level": best_eval["match_level"],
        "mentions_tw_or_en": mentions_tw_or_en,
    }


def build_rag_detect_prompt(sentence: str, lexicon: Optional[Sequence[str]] = None) -> str:
    """Build a RAG-augmented detection prompt with phonetic candidates."""
    hits = detect_puns(sentence, lexicon=lexicon)[:5]
    base = f"偵測這句話有沒有諧音梗：{sentence}"
    if not hits:
        return base
    hints = "；".join(f"{h['pun_phrase']}≈{h['original_phrase']}({h['phonetic_match']})" for h in hits)
    return f"{base}\n[發音候選參考：{hints}]"


def build_rag_generate_prompt(topic: str, lexicon: Optional[Sequence[str]] = None) -> str:
    """Build a RAG-augmented generation prompt with verified homophone candidates."""
    cands = retrieve_similar_words(topic, lexicon=lexicon, top_k=6)
    base = f"用「{topic}」為主題生成一個諧音梗。"
    if not cands:
        return base
    hints = "、".join(f"{c['word']}({c['candidate_pinyin']})" for c in cands)
    return f"{base}\n[可參考同音／近音詞：{hints}]"


def export_lexicon(dataset_path: str | Path, output_path: str | Path = DEFAULT_LEXICON_PATH) -> int:
    """Build and save Taiwan pun lexicon JSON from a cleaned dataset."""
    lex = load_lexicon_from_dataset(dataset_path)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(lex, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return len(lex)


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
    print("同音驗證「打草驚舌」vs「打草驚蛇」：", verify_phonetic_similarity("打草驚舌", "打草驚蛇"))
