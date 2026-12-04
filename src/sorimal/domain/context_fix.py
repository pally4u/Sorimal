"""문맥 교정: 자동 생성 자막(음성 인식) 원문에서 모델이 문맥으로 찾은 오인식을 발음으로 검증하고, 그 묶음 안에서만 고친다.

용어 찾기(term_discovery)는 같은 말이 여러 모양으로 틀린 묶음만 잡는다. 한두 번 나오는 오인식('캐신 기능',
'자유령 AI', '동치성')은 문맥을 봐야 알 수 있어 모델에게 원문 묶음(약 3,000자)을 보여 주고 후보를 받는다.
모델은 후보만 내고 확정은 규칙이 한다.

받아들이는 조건
- 틀린 표기가 그 묶음 원문에 실제로 있다(띄어쓰기 무시)
- 바른 표기가 원문의 다른 곳이나 용어(작업 용어·용어집)에 있다 — 모델이 바른 표기를 지어내지 않았다는 근거
- 틀린 표기가 원문 전체에 MAX_WRONG_OCCURRENCES 번 이하로 나온다(자주 나오는 표기는 맞는 말일 가능성이 크다)
- 한쪽이 다른 쪽을 품지 않고, 끝 조사만 다르지 않다('피클로' → '피클'·'피클에'는 오인식이 아니다)
- 틀린 표기가 주소·파일 이름(점·빗금)이 아니고, 용어(작업 용어·용어집)에 바른 표기로 올라 있지 않다
- 두 표기가 다르고, 둘 다 읽기(한글 발음)를 만들 수 있다
- 첫소리가 같고 자모 거리 비율이 FIX_MAX_RATIO 이하다(발음이 먼 '고쳐 쓰기'는 받지 않는다)
- 한 글자 낱말이 아니고, 표기 길이가 MAX_FIX_CHARS 이하다
바꾸는 범위는 그 묶음뿐이다. 같은 표기가 다른 곳에서는 맞는 말일 수 있다('정지'가 어디서는 '정리'의 오인식).

실측(gemma4:e2b, 68분 대담 자막): 근거·횟수·조사 조건 없이 받은 5곳 중 4곳이 틀린 교정이었다
('에이전틱' → '에이전트', '엔트로픽' → '엔트리픽', '피클로' → '피클'). 작은 모델은 바른 표기를 지어내므로
원문·용어집이 뒷받침하는 표기로 맞추는 것만 받는다. 뒷받침이 없는 오인식은 고치지 않고 사람이 보게 둔다.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace

from .autocorrect import _jamo_seq, _levenshtein
from .corrections import CorrectionRule, apply_corrections, make_rule
from .errors import DomainError
from .glossary import read_text
from .models import Transcript

CHUNK_CHARS = 3000
FIX_MAX_RATIO = 0.45  # term_discovery.VERIFY_MAX_RATIO 와 같은 기준
MAX_FIX_CHARS = 30
MAX_FIXES_PER_CHUNK = 20
MAX_WRONG_OCCURRENCES = 2

FIX_SCHEMA = {
    "type": "object",
    "properties": {
        "fixes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"wrong": {"type": "string"}, "right": {"type": "string"}},
                "required": ["wrong", "right"],
            },
        }
    },
    "required": ["fixes"],
}


@dataclass(frozen=True)
class Chunk:
    start: int  # 첫 구간 번호
    end: int  # 마지막 구간 다음 번호
    text: str


@dataclass(frozen=True)
class Fix:
    wrong: str
    right: str


def chunks(transcript: Transcript, max_chars: int = CHUNK_CHARS) -> tuple[Chunk, ...]:
    """구간을 잘라 먹지 않고 max_chars 안팎으로 묶는다."""
    out: list[Chunk] = []
    start, size, texts = 0, 0, []
    for i, seg in enumerate(transcript.segments):
        text = seg.text.strip()
        if texts and size + len(text) > max_chars:
            out.append(Chunk(start, i, "\n".join(texts)))
            start, size, texts = i, 0, []
        if text:
            texts.append(text)
            size += len(text) + 1
    if texts:
        out.append(Chunk(start, len(transcript.segments), "\n".join(texts)))
    return tuple(out)


def parse_fixes(raw: str) -> tuple[Fix, ...]:
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return ()
    items = data.get("fixes") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return ()
    out: list[Fix] = []
    for item in items[:MAX_FIXES_PER_CHUNK]:
        if not isinstance(item, dict):
            continue
        wrong, right = item.get("wrong"), item.get("right")
        if isinstance(wrong, str) and isinstance(right, str):
            out.append(Fix(" ".join(wrong.split()), " ".join(right.split())))
    return tuple(out)


def rejection(fix: Fix, text: str, whole: str | None = None, terms: tuple[str, ...] = ()) -> str | None:
    """받아들이지 않는 이유. 받아들이면 None. text 는 그 묶음, whole 은 원문 전체(없으면 text)."""
    whole = text if whole is None else whole
    if not fix.wrong or not fix.right:
        return "빈 표기"
    if len(fix.wrong) > MAX_FIX_CHARS or len(fix.right) > MAX_FIX_CHARS:
        return "너무 긴 표기"
    if _key(fix.wrong) == _key(fix.right):
        return "같은 표기"
    if len(_key(fix.wrong)) < 2:
        return "한 글자"
    if not re.search(_pattern(fix.wrong), text, re.IGNORECASE):
        return "원문에 없는 표기"
    wrong_key, right_key = _key(fix.wrong), _key(fix.right)
    if wrong_key in right_key or right_key in wrong_key or _strip_josa(wrong_key) == _strip_josa(right_key):
        return "조사·글자만 다름"
    if re.search(r"[./\\:@]", fix.wrong):
        return "주소·파일 이름"
    if any(_key(t) == wrong_key for t in terms):
        return "용어집에 있는 표기"
    if len(re.findall(_pattern(fix.wrong), whole, re.IGNORECASE)) > MAX_WRONG_OCCURRENCES:
        return "자주 나오는 표기"
    if not _supported(fix.right, whole, terms):
        return "바른 표기의 근거 없음"
    a, b = read_text(fix.wrong), read_text(fix.right)
    if not a or not b:
        return "읽기 불가"
    sa, sb = _jamo_seq(a.replace(" ", "")), _jamo_seq(b.replace(" ", ""))
    if sa[:1] != sb[:1]:
        return "첫소리가 다름"
    if _levenshtein(sa, sb) / max(len(sa), len(sb), 1) > FIX_MAX_RATIO:
        return "발음이 멂"
    return None


def apply_in_chunk(transcript: Transcript, chunk: Chunk, fixes: tuple[Fix, ...]) -> tuple[Transcript, dict[str, int]]:
    """검증한 교정을 그 묶음의 구간에만 적용한다. (새 원문, 틀린 표기 → 바꾼 건수)."""
    rules: list[CorrectionRule] = []
    for fix in fixes:
        try:
            rules.append(make_rule(fix.wrong, fix.right))
        except DomainError:
            continue
    if not rules:
        return transcript, {}
    part = replace(transcript, segments=transcript.segments[chunk.start : chunk.end])
    result = apply_corrections(part, tuple(rules))
    if not result.total:
        return transcript, {}
    segments = transcript.segments[: chunk.start] + result.transcript.segments + transcript.segments[chunk.end :]
    return replace(transcript, segments=segments), result.counts


def _pattern(text: str) -> str:
    return r"\s*".join(re.escape(t) for t in text.split())


def _supported(right: str, whole: str, terms: tuple[str, ...]) -> bool:
    """바른 표기가 원문 어딘가(띄어쓰기 무시)나 용어 목록에 있는가."""
    key = _key(right)
    return any(_key(t) == key for t in terms) or bool(re.search(_pattern(right), whole, re.IGNORECASE))


_JOSA = ("에서", "에게", "한테", "으로", "로", "에", "을", "를", "이", "가", "은", "는", "의", "도", "와", "과")


def _strip_josa(key: str) -> str:
    """끝 조사 하나를 뗀 줄기. 줄기가 두 글자 이상 남을 때만 뗀다."""
    for josa in _JOSA:
        if key.endswith(josa) and len(key) - len(josa) >= 2:
            return key[: -len(josa)]
    return key


def _key(text: str) -> str:
    return re.sub(r"\s+", "", text).casefold()
