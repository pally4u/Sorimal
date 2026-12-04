"""요약 문서의 구조: 구간 정리·개요(LLM 이 JSON 으로 채움) → 검사 → 마크다운 조립(코드가 함).

LLM 에는 구간 하나씩 JSON 으로 정리시키고, 문서 조립은 코드가 한다. 목차가 늘 같고, 긴 원문에서도
앞부분 정리가 합치는 과정에서 사라지지 않는다.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .document import EXTRA_FIELDS, OUTLINES, DocumentType, heading, type_label
from .errors import DomainError

MAX_POINTS = 6
MAX_ITEMS = 8
MAX_KEY_POINTS = 10


class SchemaError(DomainError):
    """LLM 이 돌려준 JSON 이 정해진 구조가 아니다."""


@dataclass(frozen=True)
class QaPair:
    question: str
    answer: str


@dataclass(frozen=True)
class ActionItem:
    task: str
    owner: str = ""
    due: str = ""


@dataclass(frozen=True)
class SectionNotes:
    title: str
    points: tuple[str, ...] = ()
    facts: tuple[str, ...] = ()
    qa: tuple[QaPair, ...] = ()
    conclusions: tuple[str, ...] = ()
    decisions: tuple[str, ...] = ()
    actions: tuple[ActionItem, ...] = ()
    open_issues: tuple[str, ...] = ()
    agreements: tuple[str, ...] = ()
    follow_ups: tuple[str, ...] = ()
    speaker: str = ""  # 발표 구간이면 발표자(코드가 붙인다. 모델 출력이 아니라 검사 대상이 아니다)

    def strings(self) -> list[str]:
        """검사(언어·수치)에 쓰는 모든 값."""
        out = [self.title, *self.points, *self.facts, *self.conclusions, *self.decisions]
        out += [*self.open_issues, *self.agreements, *self.follow_ups]
        for pair in self.qa:
            out += [pair.question, pair.answer]
        for action in self.actions:
            out += [action.task, action.owner, action.due]
        return [s for s in out if s]

    @property
    def is_empty(self) -> bool:
        return not any(s for s in self.strings() if s != self.title)


@dataclass(frozen=True)
class KeyPoint:
    text: str
    sections: tuple[int, ...] = ()


@dataclass(frozen=True)
class Overview:
    one_line: str
    key_points: tuple[KeyPoint, ...]
    purpose: str = ""

    def strings(self) -> list[str]:
        return [s for s in (self.one_line, self.purpose, *(k.text for k in self.key_points)) if s]


@dataclass(frozen=True)
class DocumentMeta:
    title: str | None
    duration_seconds: float | None
    transcript_chars: int
    model: str
    from_captions: bool = False  # 원문이 유튜브 자막이면 '받아쓴 글자' 대신 '자막 글자'


# ---------- JSON 스키마 (Ollama format, 프롬프트 예시에 쓴다) ----------

_STR = {"type": "string"}
_STR_LIST = {"type": "array", "items": _STR}
_QA_LIST = {
    "type": "array",
    "items": {"type": "object", "properties": {"q": _STR, "a": _STR}, "required": ["q", "a"]},
}
_ACTION_LIST = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {"task": _STR, "owner": _STR, "due": _STR},
        "required": ["task", "owner", "due"],
    },
}
_FIELD_SCHEMAS = {
    "qa": _QA_LIST,
    "actions": _ACTION_LIST,
    "conclusions": _STR_LIST,
    "decisions": _STR_LIST,
    "open_issues": _STR_LIST,
    "agreements": _STR_LIST,
    "follow_ups": _STR_LIST,
}


def section_fields(doc_type: DocumentType) -> tuple[str, ...]:
    return ("title", "points", "facts", *EXTRA_FIELDS[doc_type])


def section_schema(doc_type: DocumentType) -> dict:
    props: dict = {"title": _STR, "points": _STR_LIST, "facts": _STR_LIST}
    for name in EXTRA_FIELDS[doc_type]:
        props[name] = _FIELD_SCHEMAS[name]
    return {"type": "object", "properties": props, "required": list(props)}


def overview_schema(doc_type: DocumentType) -> dict:
    props: dict = {
        "one_line": _STR,
        "key_points": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"text": _STR, "sections": {"type": "array", "items": {"type": "integer"}}},
                "required": ["text", "sections"],
            },
        },
    }
    if doc_type is DocumentType.INTERVIEW:
        props["purpose"] = _STR
    return {"type": "object", "properties": props, "required": list(props)}


# ---------- 해석 (작은 모델의 흔한 어긋남은 너그럽게 받는다) ----------


def parse_section(data: object, doc_type: DocumentType) -> SectionNotes:
    if not isinstance(data, dict):
        raise SchemaError("JSON 객체가 아닙니다.")
    extra = EXTRA_FIELDS[doc_type]
    notes = SectionNotes(
        title=_text(data.get("title")),
        points=_texts(data.get("points"), MAX_POINTS),
        facts=_texts(data.get("facts"), MAX_ITEMS),
        qa=_qa(data.get("qa")) if "qa" in extra else (),
        conclusions=_texts(data.get("conclusions"), MAX_ITEMS) if "conclusions" in extra else (),
        decisions=_texts(data.get("decisions"), MAX_ITEMS) if "decisions" in extra else (),
        actions=_actions(data.get("actions")) if "actions" in extra else (),
        open_issues=_texts(data.get("open_issues"), MAX_ITEMS) if "open_issues" in extra else (),
        agreements=_texts(data.get("agreements"), MAX_ITEMS) if "agreements" in extra else (),
        follow_ups=_texts(data.get("follow_ups"), MAX_ITEMS) if "follow_ups" in extra else (),
    )
    if not notes.title and not notes.points:
        raise SchemaError("title 과 points 가 모두 비어 있습니다.")
    return notes


def parse_overview(data: object, doc_type: DocumentType, section_count: int) -> Overview:
    if not isinstance(data, dict):
        raise SchemaError("JSON 객체가 아닙니다.")
    one_line = _text(data.get("one_line"))
    if not one_line:
        raise SchemaError("one_line 이 비어 있습니다.")
    raw = data.get("key_points")
    if not isinstance(raw, list):
        raise SchemaError("key_points 가 배열이 아닙니다.")
    points: list[KeyPoint] = []
    for item in raw:
        if isinstance(item, str):
            text, refs = item.strip(), ()
        elif isinstance(item, dict):
            text = _text(item.get("text"))
            refs = tuple(
                sorted({int(r) for r in item.get("sections") or [] if _is_int(r) and 1 <= int(r) <= section_count})
            )
        else:
            continue
        if text:
            points.append(KeyPoint(text, refs))
    if not points:
        raise SchemaError("key_points 가 0건입니다.")
    purpose = _text(data.get("purpose")) if doc_type is DocumentType.INTERVIEW else ""
    return Overview(one_line, tuple(points[:MAX_KEY_POINTS]), purpose)


def _is_int(value: object) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    return isinstance(value, str) and value.strip().isdigit()


def _text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def _texts(value: object, limit: int) -> tuple[str, ...]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return ()
    out: list[str] = []
    for item in value:
        text = _text(item)
        if text and text not in out:
            out.append(text)
    return tuple(out[:limit])


def _qa(value: object) -> tuple[QaPair, ...]:
    if not isinstance(value, list):
        return ()
    pairs = []
    for item in value:
        if isinstance(item, dict):
            q, a = _text(item.get("q") or item.get("question")), _text(item.get("a") or item.get("answer"))
            if q or a:
                pairs.append(QaPair(q, a))
    return tuple(pairs[:MAX_ITEMS])


def _actions(value: object) -> tuple[ActionItem, ...]:
    if not isinstance(value, list):
        return ()
    items = []
    for item in value:
        if isinstance(item, str) and item.strip():
            items.append(ActionItem(item.strip()))
        elif isinstance(item, dict) and _text(item.get("task")):
            items.append(ActionItem(_text(item.get("task")), _text(item.get("owner")), _text(item.get("due"))))
    return tuple(items[:MAX_ITEMS])


# ---------- 검사 ----------

PART_NAMES = ("앞부분", "중간", "뒷부분")


def key_point_target(section_count: int) -> int:
    return max(3, min(MAX_KEY_POINTS, section_count // 2))


def coverage_gaps(overview: Overview, section_count: int) -> list[str]:
    """핵심 내용이 원문 앞·중간·뒤(3등분)를 고루 다루는지. 빠진 부분의 이름을 돌려준다."""
    if section_count < 3:
        return []
    covered = {_part(ref, section_count) for kp in overview.key_points for ref in kp.sections}
    return [name for i, name in enumerate(PART_NAMES) if i not in covered]


def _part(section_index: int, section_count: int) -> int:
    return min(2, (section_index - 1) * 3 // section_count)


_NUMBER = re.compile(r"\d[\d,.]*\d|\d")
_SPACED_THOUSANDS = re.compile(r"(\d),\s+(\d{3})(?!\d)")


def join_spaced_thousands(text: str) -> str:
    """자막은 '2억 3, 400만'처럼 쉼표 뒤를 띄운다. 숫자를 읽기 전에 '3,400'으로 붙인다."""
    return _SPACED_THOUSANDS.sub(r"\1,\2", text)
_LATIN_WORD = re.compile(r"[A-Za-z][A-Za-z0-9&+\-]*[A-Za-z0-9]")


def unverified_terms(values: list[str], source: str, language: str) -> list[str]:
    """정리에 나온 두 자리 이상 숫자와 영문 낱말 중 원문에 없는 것. 지어낸 수치·이름을 찾는 데 쓴다.

    영어 요약은 낱말 전체가 영문이라 숫자만 본다.
    """
    plain = join_spaced_thousands(source).replace(",", "")
    lowered = source.lower()
    found: list[str] = []
    for value in values:
        for number in _NUMBER.findall(value):
            digits = number.replace(",", "").rstrip(".")
            if len(re.sub(r"\D", "", digits)) >= 2 and digits not in plain and number not in found:
                found.append(number)
        if language != "en":
            for word in _LATIN_WORD.findall(value):
                if word.lower() not in lowered and word not in found:
                    found.append(word)
    return found


def is_thin(notes: SectionNotes, section_chars: int, max_chars: int) -> bool:
    """긴 구간인데 요점이 1개 이하면 빈약하다(한 번 더 확인한다)."""
    return section_chars >= max_chars // 2 and len(notes.points) <= 1


# ---------- 조립 ----------


def render_document(
    doc_type: DocumentType,
    language: str,
    meta: DocumentMeta,
    overview: Overview | None,
    sections: list[SectionNotes],
) -> str:
    h = lambda key: heading(key, language, doc_type)  # noqa: E731
    lines: list[str] = []
    if meta.title:
        lines += [f"# {meta.title}", ""]
    lines += [_meta_line(doc_type, language, meta, len(sections)), ""]

    for item in OUTLINES[doc_type]:
        body = _render_item(item, doc_type, language, overview, sections)
        if body:
            lines += [f"## {h(item)}", *body, ""]
    return "\n".join(lines).rstrip() + "\n"


def _meta_line(doc_type: DocumentType, language: str, meta: DocumentMeta, section_count: int) -> str:
    parts = [f"{heading('meta.type', language)} {type_label(doc_type, language)}"]
    if meta.duration_seconds:
        parts.append(f"{heading('meta.duration', language)} {_duration(meta.duration_seconds)}")
    chars_key = 'meta.chars.captions' if meta.from_captions else 'meta.chars'
    parts.append(f"{heading(chars_key, language)} {meta.transcript_chars:,}")
    parts.append(f"{heading('meta.sections', language)} {section_count}")
    parts.append(f"{heading('meta.model', language)} {meta.model}")
    return "> " + " · ".join(parts)


def _duration(seconds: float) -> str:
    total = int(round(seconds))
    h, rest = divmod(total, 3600)
    m, s = divmod(rest, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _render_item(
    item: str, doc_type: DocumentType, language: str, overview: Overview | None, sections: list[SectionNotes]
) -> list[str]:
    part = heading("part", language)
    if item == "one_line":
        return [overview.one_line] if overview else []
    if item == "purpose":
        return [overview.purpose] if overview and overview.purpose else []
    if item == "key_points":
        if not overview:
            return [f"- {s.title}" for s in sections if s.title]
        out = []
        for kp in overview.key_points:
            refs = f" ({part} {', '.join(str(r) for r in kp.sections)})" if kp.sections else ""
            out.append(f"- {kp.text}{refs}")
        return out
    if item == "sections":
        out = []
        facts_label = heading("facts", language, doc_type)
        for i, notes in enumerate(sections, start=1):
            title = notes.title or heading("untitled", language)
            suffix = f" — {notes.speaker}" if notes.speaker else ""
            out += ["", f"### {i}. {title}{suffix}", *(f"- {p}" for p in notes.points)]
            if notes.facts:
                out += ["", f"**{facts_label}**: {' · '.join(notes.facts)}"]
        return out[1:] if out else []
    if item == "qa":
        out = []
        for pair in (p for s in sections for p in s.qa):
            if pair.question:
                out.append(f"- **Q.** {pair.question}")
            if pair.answer:
                out.append(f"  **A.** {pair.answer}" if pair.question else f"- **A.** {pair.answer}")
        return out
    if item == "actions":
        owner, due = heading("owner", language), heading("due", language)
        out = []
        for action in (a for s in sections for a in s.actions):
            extra = [f"{owner}: {action.owner}"] if action.owner else []
            extra += [f"{due}: {action.due}"] if action.due else []
            out.append(f"- [ ] {action.task}" + (f" ({', '.join(extra)})" if extra else ""))
        return out
    values = _unique(v for s in sections for v in getattr(s, item))
    return [f"- {v}" for v in values]


def _unique(values) -> list[str]:
    seen: list[str] = []
    for value in values:
        if value not in seen:
            seen.append(value)
    return seen


@dataclass
class SummaryStats:
    """실측 보고용 지표. 목표값이 아니다(분량을 맞추려고 지어내게 하지 않는다)."""

    sections: int = 0
    calls: int = 0
    boundary: str = ""
    transcript_chars: int = 0
    summary_chars: int = 0

    @property
    def ratio(self) -> float:
        return round(self.summary_chars / self.transcript_chars, 4) if self.transcript_chars else 0.0

    def as_dict(self) -> dict:
        return {
            "sections": self.sections,
            "calls": self.calls,
            "boundary": self.boundary,
            "transcript_chars": self.transcript_chars,
            "summary_chars": self.summary_chars,
            "ratio": self.ratio,
        }
