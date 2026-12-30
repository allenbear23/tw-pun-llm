"""Surgical v2 cleaning and standardization pipeline for tw-pun-llm dataset.

Fixes identified in v1 audit:
1. Drops pure-English, pure-Japanese/Korean, non-pun loanword etymologies,
   corrupted/truncated user prompts, and contextless single-word normal nouns.
2. Strips category/hint prefix shortcuts (e.g. '台語歇後語：', '冷笑話梗：')
   and rewrites explicit hint leaks ('把成語「X」改成「Y」', '，原詞...').
3. Aligns `pun_phrase` so it appears verbatim in the user sentence.
4. Standardizes `phonetic_match` to toneless Mandarin pinyin (preserving
   Taiwanese TL / English) and fixes empty parentheses like `HOTEL()`.
5. Unifies `generate` prompt & CoT formatting and removes duplicate topics.
6. Performs deterministic stratified 90/10 split into train.jsonl / val.jsonl.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pypinyin import Style, lazy_pinyin

SYSTEM_PROMPT = (
    "你是繁體中文諧音梗專家，負責偵測句子中的諧音梗或根據主題生成諧音梗。"
    "偵測時請輸出 JSON；生成時先列出拼音與同音替換詞，再輸出笑話。"
)

DETECT_PREFIX = "偵測這句話有沒有諧音梗："

# Leading shortcut prefixes to strip from detect_pos bodies
SHORTCUT_PREFIXES = [
    "台語歇後語新選：",
    "台語歇後語：",
    "客家歇後語：",
    "婚禮/考試吉祥梗：",
    "超商或早餐店梗：",
    "海鮮冷笑話梗：",
    "動物冷笑話梗：",
    "動物成語改編：",
    "校園或飲料梗：",
    "站名或地名梗：",
    "品牌或歌名梗：",
    "春聯或品牌梗：",
    "咖啡甜點店名：",
    "龍年吉祥話：",
    "蛇年吉祥話：",
    "生肖吉祥話：",
    "婚禮吉祥話：",
    "早餐店招牌：",
    "冷笑話梗：",
    "日文名字梗：",
    "台語借音：",
    "成語改編：",
    "數字密碼：",
    "網路迷因：",
    "火星文：",
]

# Non-pun loanword etymologies or plain foreign names
DROP_DETECT_SUBSTRINGS = [
    "源自日語",
    "借自日語",
    "借自オートバイ",
    "借自トラック",
    "日語あっさり",
    "日語おじさん",
    "日語ライター",
    "日語おでん",
    "日語運ちゃん",
    "是英文 plus 音譯",
    "AIT 是美國在台協會縮寫",
    "ABBA 是樂團名",
    "DIAMOND 是鑽石",
    "OK超商英文OK mart",
    "OOOPEN CITY",
    "Life-ET",
    "パン達人手感烘焙",
    "Supiido 速必得",
    "歇腳亭Sharetea",
    "Windows 開著",
    "nibble a bit",
    "git them",
    "Unchained Bicycle",
    "I see the sea",
    "console it",
    "float: none",
    "Arr-2 D2",
    "Proper-tea",
    "7 ate 9",
    "소오름",
    "YBSG",
    ":root",
    "6owl door",
    "Ooh Cha Cha",
    "Jar Jars",
    "Mango Fett",
    "bulldozer",
    "ele-Vader",
    "Riddikulus-ly",
    "U.S. Bee",
    "C-through-PO",
    "Fields of Golf",
    "程式設計師最愛的咖啡是 Java",
    "把 Dune 改一個字母變 Dude",
    "イルカはいるか",
    "Execute me",
    "Yee找到工作會變成什麼",
    "Accio-lutely",
    "Adobe Wan Kenobi",
    "台灣百Ways標語大滿足",
    "肯恰那，叮叮叮叮叮",
    "石鍋い",
    "Amy+民宿",
    "《千年等一回》",
    # Corrupted / truncated prompts from earlier cleaning
    "Hypertension 高血壓。",
    "Bungalow 平房。",
    "南部客語毛蟹。",
    "小編說要放棄。",
    "鹽酥雞台語。",
]

# Contextless bare normal nouns erroneously labeled as is_pun=True
DROP_EXACT_POS_BODIES = {
    "中英。",
    "店名建案。",
    "補教。",
    "廣告笑話。",
    "英文。",
    "電扇。",
    "下雪。",
    "彩虹。",
    "梅花。",
    "颱風。",
    "海沙屋。",
    "海豹。",
    "蘋果的蘋。",
    "陳立老師。",
    "37。",
    "168。",
    "1314。",
}

# Pure English / JP / KR / loanword generate rows to drop
DROP_GEN_PATTERNS = [
    r"Riddikulus",
    r"ketchup\s*近\s*catch up",
    r"baa-baa\s*≈\s*barber",
    r"Apollo-gize",
    r"bagel\s*近\s*bay\+gull",
    r"Git\s*近\s*shit",
    r"hobbyte",
    r"Ice\s*≈\s*Nice",
    r"Opus One\s*近\s*All Pass",
    r"킹|콩|괜찮아|짜라빠빠|カエル|帰る|布団|ふっ跳んだ|ニューヨーク|オートバイ|天ぷら|おじさん|すごい|かわいい|パン",
    r"espresso\s*≈\s*express",
    r"sea\s*與\s*see",
    r"ele-Vader",
    r"thunderwear",
    r"Boo-hamas",
    r"Jaws\s*(?:近|→)\s*Paws",
    r"cache\s*近\s*cash",
    r"kimochi",
    r"spell-tacular",
    r"paddlewan",
    r"moo-vies",
    r"Lettuce\s*近\s*Let us",
    r"Toy Yoda",
    r"well-red",
    r"Sundae\s*近\s*Sunday",
    r"sole\s*=\s*soul",
    r"CSS selector",
    r"pi-thon",
    r"jam 果醬\s*=\s*jam 塞車",
    r"用「英文諧音」",
    r"用「英文動物」",
    r"用「英文食物」",
    r"用「海洋英文」",
    r"用「日語借詞」",
    r"用「台語外來語」",
]
DROP_GEN_RE = re.compile("|".join(DROP_GEN_PATTERNS))

# Explicit alignment fixes for surface pun_phrase vs implied original_phrase
SURFACE_ALIGNMENT_MAP = {
    ("不打羊", "不打烊"): ("不打烊", "不打羊"),
    ("冰狼", "檳榔"): ("檳榔", "冰狼"),
    ("出羊相", "出洋相"): ("出洋相", "出羊相"),
    ("虎是丹丹", "虎視眈眈"): ("虎視眈眈", "虎是丹丹"),
    ("賣蜜", "賣力"): ("賣力", "賣蜜"),
    ("香蕉", "相交"): ("相交", "香蕉"),
    ("腳滑", "狡猾"): ("狡猾", "腳滑"),
    ("壓雀", "鴉雀無聲"): ("鴉雀無聲", "壓雀無聲"),
    ("不休蝙蝠", "不修邊幅"): ("不修邊幅", "不休蝙蝠"),
    ("嚇韭菜", "下酒菜"): ("下酒菜", "嚇韭菜"),
    ("年年有魚", "年年有餘"): ("年年有餘", "年年有魚"),
    ("一派狐言", "一派胡言"): ("一派胡言", "一派狐言"),
    ("地瓜求", "地瓜球"): ("地瓜球", "地瓜求"),
    ("羊氣", "洋氣"): ("洋氣", "羊氣"),
    ("自絲", "自私"): ("自私", "自絲"),
    ("吹風雞", "吹風機"): ("吹風機", "吹風雞"),
    ("起司等吐司", "起司蛋吐司"): ("起司蛋吐司", "起司等吐司（台語蛋/等近音）"),
    ("福倒了", "福到了"): ("福到了", "福倒了"),
}


def cjk_pinyin(text: str) -> str:
    """Convert CJK characters in text to space-separated toneless pinyin."""
    cjk_only = "".join(re.findall(r"[\u4e00-\u9fff]", text))
    if not cjk_only:
        return ""
    return " ".join(lazy_pinyin(cjk_only, style=Style.NORMAL))


def strip_shortcut_prefix(body: str) -> Tuple[str, bool]:
    changed = False
    for pref in SHORTCUT_PREFIXES:
        if body.startswith(pref):
            body = body[len(pref) :].strip()
            changed = True
            break
    return body, changed


def rewrite_explicit_leaks(body: str, obj: Dict[str, Any]) -> Tuple[str, bool]:
    orig_body = body

    # 1. 把成語「X」改成「Y」，Z -> Y，Z
    m = re.match(r"^把成語「[^」]+」改成「([^」]+)」[，,]?(.*)$", body)
    if m:
        pun_w = m.group(1).strip()
        rest = m.group(2).strip()
        body = f"{pun_w}，{rest}" if rest else f"{pun_w}。"

    # 2. 把「X」講成「Y」。 -> 有人把這句念成「Y」。
    m2 = re.match(r"^把「[^」]+」[講改唸讀念]成「([^」]+)」[。！!]?$", body)
    if m2:
        pun_w = m2.group(1).strip()
        body = f"朋友開玩笑時說了一句「{pun_w}」。"

    # 3. Trailing ，原詞... / ，X與Y雙關 / ，因為台語 / ，蛋是等台語 / ，倒與到 / ，就是台語...
    body = re.sub(r"[，,]\s*原詞[^。！？]*", "", body)
    body = re.sub(r"[，,]\s*[^，。！？]*雙關[^。！？]*", "", body)
    body = re.sub(r"[，,]\s*因為台語[^。！？]*", "", body)
    body = re.sub(r"[，,]\s*蛋是等台語[^。！？]*", "", body)
    body = re.sub(r"[，,]\s*就是台語[^。！？]*", "", body)
    body = re.sub(r"[，,]\s*也就是台語[^。！？]*", "", body)
    body = re.sub(r"[，,]\s*倒與到[^。！？]*", "", body)
    body = re.sub(r"[，,]\s*魚就是餘[，,]?", "，", body)

    # 4. Safe stripping of trailing meta-explanations mentioning 台語/來自/取自 (only if pun_phrase stays present)
    pun = str(obj.get("pun_phrase", "")).strip()
    trail_patterns = [
        r"[，,]\s*(?:是|取自|名字來自|源自|唸起來是|聽起來像|就是)?台語[^。！？]*[。！？]?$",
        r"[，,]\s*[^，。！？]{0,8}台語[^。！？]*[。！？]?$",
        r"[，,]\s*益身(?:就是健身)?[。！？]?$",
        r"[，,]\s*沒花[。！？]?$",
    ]
    for pat in trail_patterns:
        cand = re.sub(pat, "", body).strip("，, ")
        if cand != body and len(cand) >= 4 and (not pun or pun in cand):
            body = cand

    body = body.strip()
    if body and body[-1] not in "。！？!?":
        body += "。"
    return body, (body != orig_body)


def fix_pun_phrase_alignment(body: str, obj: Dict[str, Any]) -> Tuple[str, Dict[str, Any], bool]:
    changed = False
    pun = str(obj.get("pun_phrase", "")).strip()
    orig = str(obj.get("original_phrase", "")).strip()

    if pun and pun in body:
        return body, obj, False

    # Case 1: Known riddle swap
    if (pun, orig) in SURFACE_ALIGNMENT_MAP:
        new_pun, new_orig = SURFACE_ALIGNMENT_MAP[(pun, orig)]
        if new_pun in body:
            obj["pun_phrase"] = new_pun
            obj["original_phrase"] = new_orig
            return body, obj, True

    # Case 2: Spacing difference between Latin and CJK (e.g. '益身GYM' vs '益身 GYM')
    if pun:
        pattern = re.sub(r"\s+", "", pun)
        regex = r"\s*".join(re.escape(ch) for ch in pattern)
        m = re.search(regex, body, flags=re.IGNORECASE)
        if m:
            obj["pun_phrase"] = m.group(0)
            return body, obj, True

    # Case 3: Compound slash-separated phrases (e.g. '街頭藝人／接駁車', '人生蔥蔥／能薑就／就蒜了')
    if "／" in pun:
        parts = [p.strip() for p in pun.split("／") if p.strip()]
        present = [p for p in parts if p in body]
        if present:
            obj["pun_phrase"] = present[0]
            if "／" in orig:
                oparts = [p.strip() for p in orig.split("／") if p.strip()]
                if oparts:
                    obj["original_phrase"] = oparts[0]
            return body, obj, True

    # Case 4: Specific multi-word or partial substring fixes
    special_fixes = {
        "無所事事咖啡": "無所事事",
        "蔥芹": "蔥",
        "食鰇魚好育飼": "食鰇魚",
        "食雞會起家": "食雞",
        "I'M SO GAY 鹽酥雞": "I'M SO GAY",
        "棗生桂子": "紅棗花生桂圓蓮子",
    }
    if pun in special_fixes and special_fixes[pun] in body:
        obj["pun_phrase"] = special_fixes[pun]
        return body, obj, True

    return body, obj, changed


def normalize_phonetic_match(obj: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
    pm = str(obj.get("phonetic_match", "")).strip()
    pun = str(obj.get("pun_phrase", "")).strip()
    orig = str(obj.get("original_phrase", "")).strip()
    orig_pm = pm

    # Clean broken empty parens like HOTEL() or emoji()
    pm = re.sub(r"\(\s*\)", "", pm).strip()

    has_latin = bool(re.search(r"[a-zA-Z]{2,}", pm))
    has_zhuyin = bool(re.search(r"[ㄅ-ㄩ]", pm))
    is_taiwanese = bool(re.search(r"(台語|臺語|閩南語|客語)", pm + orig + str(obj.get("explanation", ""))))

    # Convert Bopomofo-only or symbol-less Mandarin phonetic_match to toneless pinyin pair
    if (not has_latin) and (not is_taiwanese or not has_zhuyin):
        p_py = cjk_pinyin(pun)
        o_py = cjk_pinyin(orig)
        if p_py and o_py:
            if is_taiwanese and pm:
                # Keep original Taiwanese description while adding Mandarin/surface pinyin reference
                pm = f"{pun}({p_py}) ≈ {orig}({o_py})（{pm}）"
            else:
                pm = f"{pun}({p_py}) ≈ {orig}({o_py})"
        elif p_py and orig:
            pm = f"{pun}({p_py}) ≈ {orig}"
        elif pun and o_py:
            pm = f"{pun} ≈ {orig}({o_py})"
    elif has_zhuyin and not has_latin and is_taiwanese:
        # Keep Taiwanese note + add Mandarin pinyin if helpful
        p_py = cjk_pinyin(pun)
        if p_py:
            pm = f"{pun}({p_py})：{pm}"

    # Remove redundant spaces around slashes/arrows
    pm = re.sub(r"\s{2,}", " ", pm).strip()
    obj["phonetic_match"] = pm
    return obj, (pm != orig_pm)


GEN_JOKE_LEAK_RE = re.compile(r"([a-z]{2,}[1-4]\b|近音|同音|諧音|台語唸|原詞為)")
NEG_EN_RE = re.compile(r"[A-Za-z]{2,}")
NEG_TW_RE = re.compile(r"(台語|咱|伊|佇|予|毋|攏|啥|囡仔|食|轉來|無|好康|拍謝|甘蝦)")
NEG_SHOP_RE = re.compile(r"(店|門市|餐廳|咖啡|茶|館|攤|夜市|建案|旅店|民宿|藥局|食堂|工廠|農場|公園|醫院|莊園)")


def _length_bucket(body: str) -> str:
    n = len(body)
    if n < 15:
        return "<15"
    if n < 30:
        return "15-29"
    return ">=30"


def _is_gen_self_identical(line1: str) -> bool:
    """Return True if CoT line1 maps a phrase to itself (e.g. `婚約(...) -> 婚約(...)`)."""
    parts = re.split(r"->|→", line1, maxsplit=1)
    if len(parts) != 2:
        return False
    lw = re.sub(r"^(?:讀音拆解|諧音核心)[：:]\s*", "", parts[0].strip())
    lw = re.sub(r"[（(].*?[）)]", "", lw).strip()
    rw = re.sub(r"^(?:同音／近音替換詞|同音替換詞|近音替換詞|替換詞)[：:]\s*", "", parts[1].strip())
    rw = re.sub(r"[（(].*?[）)]", "", rw).strip()
    return bool(lw and rw and lw.lower() == rw.lower())


def stratified_downsample_neg(
    neg_rows: List[Dict[str, Any]],
    target_n: int,
    rng: random.Random,
    pos_rows: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Length-matched, hard-negative-priority downsampling of detect_neg.

    Matches `<15`, `15-29`, and `>=30` char proportions to `pos_rows` to eliminate
    length-shortcut bias, while prioritizing `en_mixed`, `taiwanese`, and `shop_noun`
    hard negatives inside every length bucket.
    """
    if len(neg_rows) <= target_n:
        return list(neg_rows), {"kept_all": len(neg_rows)}

    # Target per-length quotas derived from pos_rows (or balanced fallback)
    if pos_rows:
        pos_len_cnt = Counter(
            _length_bucket(re.sub(r"^偵測這句話有沒有諧音梗[：:]\s*", "", r["messages"][1]["content"].strip()))
            for r in pos_rows
        )
        pos_total = max(len(pos_rows), 1)
        len_targets = {
            b: round(target_n * pos_len_cnt[b] / pos_total)
            for b in ("<15", "15-29", ">=30")
        }
        # Adjust rounding diff on largest bucket
        diff = target_n - sum(len_targets.values())
        len_targets["15-29"] += diff
    else:
        len_targets = {
            "<15": round(target_n * 0.20),
            "15-29": round(target_n * 0.45),
            ">=30": target_n - round(target_n * 0.20) - round(target_n * 0.45),
        }

    # Partition neg_rows by length bucket, then by hard-negative priority inside each bucket
    by_len: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        b: {"en_mixed": [], "shop_noun": [], "taiwanese": [], "other": []}
        for b in ("<15", "15-29", ">=30")
    }
    for r in neg_rows:
        body = re.sub(r"^偵測這句話有沒有諧音梗[：:]\s*", "", r["messages"][1]["content"].strip())
        lb = _length_bucket(body)
        if NEG_EN_RE.search(body):
            by_len[lb]["en_mixed"].append(r)
        elif NEG_SHOP_RE.search(body):
            by_len[lb]["shop_noun"].append(r)
        elif NEG_TW_RE.search(body):
            by_len[lb]["taiwanese"].append(r)
        else:
            by_len[lb]["other"].append(r)

    selected: List[Dict[str, Any]] = []
    leftovers: List[Dict[str, Any]] = []
    taken_summary: Dict[str, int] = Counter()

    for lb in ("<15", "15-29", ">=30"):
        q = max(0, len_targets[lb])
        sub = by_len[lb]
        for arr in sub.values():
            rng.shuffle(arr)

        # Priority order inside each length bucket: en_mixed -> shop_noun -> taiwanese -> other
        # Reserve up to 35% for shop_noun, 25% for taiwanese, all en_mixed (up to 15%), rest other
        picks: List[Dict[str, Any]] = []
        sub_quotas = [
            ("en_mixed", min(len(sub["en_mixed"]), max(1, round(q * 0.15)) if sub["en_mixed"] else 0)),
            ("shop_noun", min(len(sub["shop_noun"]), round(q * 0.35))),
            ("taiwanese", min(len(sub["taiwanese"]), round(q * 0.25))),
        ]
        used_per_sub: Dict[str, int] = {}
        for name, sq in sub_quotas:
            picks.extend(sub[name][:sq])
            used_per_sub[name] = sq
            taken_summary[name] += sq

        # Fill remaining slots in this length bucket from `other`, then remaining hard sub-buckets
        rem_pool = list(sub["other"])
        for name in ("shop_noun", "taiwanese", "en_mixed"):
            rem_pool.extend(sub[name][used_per_sub[name] :])
        rng.shuffle(rem_pool)

        need_here = max(0, q - len(picks))
        picks.extend(rem_pool[:need_here])
        leftovers.extend(rem_pool[need_here:])

        selected.extend(picks)
        taken_summary[f"len_{lb}"] = len(picks)

    if len(selected) < target_n and leftovers:
        rng.shuffle(leftovers)
        need = target_n - len(selected)
        selected.extend(leftovers[:need])
        taken_summary["backfill"] = min(need, len(leftovers))
    elif len(selected) > target_n:
        rng.shuffle(selected)
        selected = selected[:target_n]

    return selected, dict(taken_summary)


def normalize_generate(user_text: str, asst_text: str) -> Optional[Tuple[str, str, str]]:
    """Return (new_user, new_asst, topic) or None if row should be dropped."""
    if DROP_GEN_RE.search(user_text + "\n" + asst_text):
        return None

    # Normalize user prompt to `用「<topic>」為主題生成一個諧音梗。`
    u = user_text.strip()
    topic = ""
    m = re.match(r"^用「(.+?)」為主題生成一個諧音梗。?$", u)
    if m:
        topic = m.group(1).strip()
    else:
        # Convert legacy `請根據主題生成一個...` prompts
        m2 = re.search(r"「(.+?)」", u)
        if m2:
            topic = m2.group(1).strip()
        elif "台灣電影片名" in u:
            topic = "台灣電影片名"
        else:
            return None
        u = f"用「{topic}」為主題生成一個諧音梗。"

    # Normalize assistant CoT (supports both 2-line legacy CoT and 3-line Comedy CoT)
    lines = [ln.strip() for ln in asst_text.strip().splitlines() if ln.strip()]
    if len(lines) < 2:
        return None

    line1 = lines[0]
    setup_line = ""
    rest = lines[1:]
    if rest and rest[0].startswith(("鋪陳設計：", "鋪陳設計:")):
        setup_line = rest[0]
        rest = rest[1:]
    if not rest:
        return None
    joke_lines = "\n".join(rest)

    if "->" not in line1 and "→" not in line1:
        # Convert `讀音拆解：X；同音替換詞：Y` or `讀音拆解：X，同音替換詞：Y`
        m_cot = re.match(
            r"^讀音拆解[：:]\s*(.+?)[；;，,]\s*(?:同音／近音替換詞|同音替換詞|近音替換詞|同音替換|替換詞)[：:]\s*(.+?)[。.]?$",
            line1,
        )
        if m_cot:
            line1 = f"讀音拆解：{m_cot.group(1).strip()} -> 同音／近音替換詞：{m_cot.group(2).strip()}"
        elif line1.startswith("讀音拆解：") or line1.startswith("讀音拆解:"):
            body1 = re.sub(r"^讀音拆解[：:]\s*", "", line1).rstrip("。")
            line1 = f"讀音拆解：{body1} -> 同音／近音替換詞：{topic}"

    # Drop self-identical CoT (A -> A) and jokes leaking pinyin/meta-explanation
    if _is_gen_self_identical(line1):
        return None
    if GEN_JOKE_LEAK_RE.search(joke_lines):
        return None

    if not (joke_lines.startswith("笑話：") or joke_lines.startswith("笑話:")):
        joke_lines = "笑話：" + joke_lines

    new_asst = f"{line1}\n{setup_line}\n{joke_lines}" if setup_line else f"{line1}\n{joke_lines}"
    return u, new_asst, topic


def clean_dataset(
    input_path: Path,
    output_path: Path,
    train_path: Path,
    val_path: Path,
    seed: int = 42,
    max_neg_ratio: Optional[float] = None,
    exclude_users: Optional[set[str]] = None,
) -> Dict[str, Any]:
    with input_path.open("r", encoding="utf-8") as fin:
        rows = [json.loads(line) for line in fin if line.strip()]
    stats = Counter()
    cleaned: List[Tuple[str, Dict[str, Any]]] = []
    seen_users = set(exclude_users or set())
    seen_gen_topics = set()

    for row in rows:
        msgs = row.get("messages", [])
        if len(msgs) != 3:
            stats["dropped_invalid_schema"] += 1
            continue
        user_text = msgs[1]["content"].strip()
        asst_text = msgs[2]["content"].strip()

        if asst_text.startswith("{"):
            obj = json.loads(asst_text)
            is_pun = obj.get("is_pun")
            body = re.sub(r"^偵測這句話有沒有諧音梗[：:]\s*", "", user_text)

            if is_pun is True:
                # 1. Drop off-scope / corrupted / bare-noun rows
                if body in DROP_EXACT_POS_BODIES or any(s in body for s in DROP_DETECT_SUBSTRINGS):
                    stats["dropped_pos_offscope_or_corrupt"] += 1
                    continue
                if re.search(r"[\u3040-\u30ff\uac00-\ud7af]", body + json.dumps(obj, ensure_ascii=False)):
                    stats["dropped_pos_foreign_script"] += 1
                    continue

                # 2. Strip shortcut prefix
                body, p_changed = strip_shortcut_prefix(body)
                if p_changed:
                    stats["fixed_pos_prefix_stripped"] += 1

                # 3. Rewrite explicit leaks
                body, l_changed = rewrite_explicit_leaks(body, obj)
                if l_changed:
                    stats["fixed_pos_explicit_leak"] += 1

                # 4. Align pun_phrase with body
                body, obj, a_changed = fix_pun_phrase_alignment(body, obj)
                if a_changed:
                    stats["fixed_pos_pun_alignment"] += 1

                # Final check: pun_phrase must appear in body and must NOT equal original_phrase
                pun_val = str(obj.get("pun_phrase", "")).strip()
                orig_val = str(obj.get("original_phrase", "")).strip()
                if pun_val and pun_val not in body:
                    stats["dropped_pos_unaligned"] += 1
                    continue
                if pun_val and orig_val and pun_val.lower() == orig_val.lower():
                    stats["dropped_pos_self_identical"] += 1
                    continue

                # 5. Normalize phonetic_match
                obj, pm_changed = normalize_phonetic_match(obj)
                if pm_changed:
                    stats["fixed_pos_phonetic_match"] += 1

                new_user = f"{DETECT_PREFIX}{body}"
                user_key = re.sub(r"\s+", "", new_user)
                if user_key in seen_users:
                    stats["dropped_duplicate_user"] += 1
                    continue
                seen_users.add(user_key)

                new_row = {
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": new_user},
                        {"role": "assistant", "content": json.dumps(obj, ensure_ascii=False)},
                    ]
                }
                cleaned.append(("detect_pos", new_row))

            elif is_pun is False:
                # Ensure clean negative schema
                obj["pun_phrase"] = ""
                obj["original_phrase"] = ""
                obj["phonetic_match"] = ""
                new_user = f"{DETECT_PREFIX}{body}"
                user_key = re.sub(r"\s+", "", new_user)
                if user_key in seen_users:
                    stats["dropped_duplicate_user"] += 1
                    continue
                seen_users.add(user_key)

                new_row = {
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": new_user},
                        {"role": "assistant", "content": json.dumps(obj, ensure_ascii=False)},
                    ]
                }
                cleaned.append(("detect_neg", new_row))
            else:
                stats["dropped_invalid_schema"] += 1
        else:
            res = normalize_generate(user_text, asst_text)
            if res is None:
                stats["dropped_gen_offscope_or_self"] += 1
                continue
            new_user, new_asst, topic = res
            user_key = re.sub(r"\s+", "", new_user)
            if topic in seen_gen_topics or user_key in seen_users:
                stats["dropped_gen_duplicate_topic"] += 1
                continue
            seen_gen_topics.add(topic)
            seen_users.add(user_key)

            new_row = {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": new_user},
                    {"role": "assistant", "content": new_asst},
                ]
            }
            cleaned.append(("generate", new_row))

    # Group by task and optionally downsample detect_neg with stratified priority
    rng = random.Random(seed)
    by_task: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for task, r in cleaned:
        by_task[task].append(r)

    neg_sampling_info: Dict[str, int] = {}
    if max_neg_ratio is not None and by_task["detect_pos"]:
        target_neg = max(1, round(len(by_task["detect_pos"]) * max_neg_ratio))
        if len(by_task["detect_neg"]) > target_neg:
            stats["downsampled_neg_excess"] = len(by_task["detect_neg"]) - target_neg
            by_task["detect_neg"], neg_sampling_info = stratified_downsample_neg(
                by_task["detect_neg"], target_neg, rng, pos_rows=by_task["detect_pos"]
            )

    train_rows: List[Dict[str, Any]] = []
    val_rows: List[Dict[str, Any]] = []
    for task in ("detect_pos", "detect_neg", "generate"):
        items = by_task[task]
        rng.shuffle(items)
        val_n = max(1, round(len(items) * 0.10)) if len(items) >= 2 else 0
        val_rows.extend(items[:val_n])
        train_rows.extend(items[val_n:])

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    all_rows = train_rows + val_rows
    rng.shuffle(all_rows)

    for path, data in ((output_path, all_rows), (train_path, train_rows), (val_path, val_rows)):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "input_total": len(rows),
        "output_total": len(all_rows),
        "train_total": len(train_rows),
        "val_total": len(val_rows),
        "task_counts": {k: len(v) for k, v in by_task.items()},
        "neg_sampling_buckets": neg_sampling_info,
        "stats": dict(stats),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean and standardize tw-pun-llm JSONL dataset.")
    parser.add_argument("--input", type=Path, default=Path("data/pun_dataset.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/pun_dataset.jsonl"))
    parser.add_argument("--train", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--val", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--max-neg-ratio", type=float, default=None, help="Max detect_neg/detect_pos ratio (e.g. 1.0).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary = clean_dataset(
        args.input,
        args.output,
        args.train,
        args.val,
        seed=args.seed,
        max_neg_ratio=args.max_neg_ratio,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
