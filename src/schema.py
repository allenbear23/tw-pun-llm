"""Unified data schemas for v2 single-pun, v3 multi-pun, controllable generation, and source metadata."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Literal, Optional

SYSTEM_PROMPT = (
    "你是繁體中文諧音梗專家，負責偵測句子中的諧音梗或根據主題生成諧音梗。"
    "偵測時請輸出 JSON；生成時先列出拼音與同音替換詞，再輸出笑話。"
)

SYSTEM_PROMPT_V3_MULTI = (
    "你是繁體中文諧音梗專家，支援單句與長文多諧音偵測及指定風格諧音生成。"
    "偵測時請輸出標準 JSON；生成時先列出讀音拆解與同音／近音替換詞，再輸出自然笑話。"
)

VALID_SCENES = (
    "招牌店名",
    "冷笑話",
    "新聞標題",
    "廣告標語",
    "台語俗諺",
    "中英混用",
    "社群貼文",
    "日常對話",
)

VALID_POOLS = ("A_招牌店名", "B_社群冷笑話", "C_閩南語辭典", "D_新聞廣告", "E_維基職場")


@dataclass
class PunSpan:
    """Single detected pun span (used both standalone in v2 and inside `puns[]` in v3)."""

    pun_phrase: str = ""
    original_phrase: str = ""
    phonetic_match: str = ""
    explanation: str = ""
    language_type: Literal["mandarin", "taiwanese", "en_zh_mixed", "tw_fuzzy", "unknown"] = "unknown"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SinglePunDetection:
    """v2-compatible single-pun detection output JSON."""

    is_pun: bool
    pun_phrase: str = ""
    original_phrase: str = ""
    phonetic_match: str = ""
    explanation: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, raw: str) -> "SinglePunDetection":
        obj = json.loads(raw.strip())
        return cls(
            is_pun=bool(obj.get("is_pun")),
            pun_phrase=str(obj.get("pun_phrase", "")),
            original_phrase=str(obj.get("original_phrase", "")),
            phonetic_match=str(obj.get("phonetic_match", "")),
            explanation=str(obj.get("explanation", "")),
        )


@dataclass
class MultiPunDetection:
    """v3 multi-pun detection output JSON for long posts, menus, or multi-pun jokes."""

    is_pun: bool
    puns: List[PunSpan] = field(default_factory=list)
    summary: str = ""

    def to_json(self) -> str:
        return json.dumps(
            {
                "is_pun": self.is_pun,
                "puns": [p.to_dict() for p in self.puns],
                "summary": self.summary,
            },
            ensure_ascii=False,
        )

    @classmethod
    def from_single(cls, single: SinglePunDetection) -> "MultiPunDetection":
        if not single.is_pun:
            return cls(is_pun=False, puns=[], summary=single.explanation)
        return cls(
            is_pun=True,
            puns=[
                PunSpan(
                    pun_phrase=single.pun_phrase,
                    original_phrase=single.original_phrase,
                    phonetic_match=single.phonetic_match,
                    explanation=single.explanation,
                )
            ],
            summary=single.explanation,
        )

    @classmethod
    def from_json(cls, raw: str) -> "MultiPunDetection":
        obj = json.loads(raw.strip())
        if "puns" in obj and isinstance(obj["puns"], list):
            spans = [
                PunSpan(
                    pun_phrase=str(p.get("pun_phrase", "")),
                    original_phrase=str(p.get("original_phrase", "")),
                    phonetic_match=str(p.get("phonetic_match", "")),
                    explanation=str(p.get("explanation", "")),
                    language_type=p.get("language_type", "unknown"),
                )
                for p in obj["puns"]
            ]
            return cls(is_pun=bool(obj.get("is_pun")), puns=spans, summary=str(obj.get("summary", "")))
        return cls.from_single(SinglePunDetection.from_json(raw))


@dataclass
class ControllableGenRequest:
    """Controllable pun generation request supporting style, dialect, and length constraints."""

    topic: str
    style: Optional[str] = None     # e.g. 招牌店名 / 冷笑話 / 廣告標語
    dialect: Optional[str] = None   # e.g. 國語 / 台語 / 中英混用
    max_chars: Optional[int] = None

    def to_user_prompt(self) -> str:
        if not (self.style or self.dialect or self.max_chars):
            return f"用「{self.topic}」為主題生成一個諧音梗。"
        parts = [f"用「{self.topic}」為主題"]
        if self.dialect:
            parts.append(f"以{self.dialect}")
        if self.style:
            parts.append(f"風格為「{self.style}」")
        if self.max_chars:
            parts.append(f"笑話控制在 {self.max_chars} 字內")
        return "，".join(parts) + "，生成一個諧音梗。"


@dataclass
class HumanSourceMetadata:
    """Sidecar metadata stored alongside SFT rows to enable Stage 2 DPO & stratified eval."""

    sample_id: str
    task_type: Literal["detect_pos", "detect_neg", "generate"]
    user_prompt: str
    assistant_output: str
    source_pool: str = ""       # e.g. A_招牌店名 / B_社群冷笑話 / C_閩南語辭典 / D_新聞廣告 / E_維基職場
    source_platform: str = ""   # e.g. ptt_joke / dcard / threads / moe_dict / news / street_sign
    scene: str = ""             # e.g. 招牌店名 / 冷笑話 / 新聞標題 / 廣告標語
    upvotes: Optional[int] = None
    downvotes: Optional[int] = None
    topic: str = ""
    url: str = ""

    def quality_score(self) -> Optional[float]:
        if self.upvotes is None:
            return None
        down = self.downvotes or 0
        return float(self.upvotes - down)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)
