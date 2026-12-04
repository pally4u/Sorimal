"""요약 사실 확인: 구간 정리의 항목을 원문과 대조한 결과를 코드가 판정하고, 걸린 항목에 '원문 확인' 표시를 붙인다.

모델은 항목마다 판정(ok·wrong·unsupported)과 근거 인용을 낸다. 코드는 아래를 직접 본다.
- 근거 인용이 실제 원문에 있는가(띄어쓰기·문장부호를 빼고 비교, 대부분 겹치면 인정). 인용이 원문에 없으면
  항목 낱말의 앞 두 글자가 원문에 얼마나 있는지(WORD_COVERAGE_OK) 다시 본다. 작은 모델은 맞는 항목에도 인용을
  고쳐 적어(실측: 대담 98항목 중 표시 12개의 절반 이상이 이 경우, 원문에 실제로 있는 내용) 인용만 보면 거짓 경보가 많다.
  지어낸 항목은 낱말 자체가 원문에 없어(대조군 0.29~0.50, 원문에 있는 항목 0.69~0.88) 이 단계에서 걸린다.
- 주요 수치(facts)는 '10개'·'65종'처럼 짧아 모델이 맥락을 못 찾고 unsupported 로 판정한다(실측 특강 5건 중 4건이
  원문에 그대로 있었다). 수치는 숫자를 코드가 대조하므로, 모델의 unsupported 는 낱말도 원문에 없을 때만 건다.
  틀렸다(wrong)는 판정은 그대로 건다.
- 자막은 '2억 3, 400만'처럼 쉼표 뒤를 띄우므로 숫자를 읽기 전에 붙인다. 숫자는 단위(만·억·천·조)까지 대조한다
  (실측: 원문 '70만 명'을 '100만 명'으로 적은 수치가 원문 다른 곳의 '100' 때문에 통과했다).
- 항목의 숫자가 원문에 있는가(모델 판정과 상관없이 코드가 본다).
- 모델이 wrong·unsupported 로 판정했는가.
걸린 항목은 빼지 않고 표시만 붙인다(대표님 결정 — 작은 모델의 잘못된 판정으로 정보를 잃지 않게).
판정을 받지 못한 항목은 '확인 불가'로 따로 센다(통과로 치지 않는다).

실측 배경: 자막 기반 요약 두 건에서 진행자 채널 구독자 수를 출연자 회사 사용자 수로 적고, 두 수치를 한 계산으로
뒤섞는 등 원문과 다른 항목이 글머리 1~4% 나왔다. 숫자 자체는 원문에 있어 기존 수치 대조로는 잡히지 않았다.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from difflib import SequenceMatcher

from .summary_doc import KeyPoint, Overview, SectionNotes, join_spaced_thousands

CHECK_FIELDS = ("points", "facts", "conclusions")
VERDICTS = ("ok", "wrong", "unsupported")
MIN_EVIDENCE_CHARS = 6  # 이보다 짧은 인용은 근거로 보지 않는다
EVIDENCE_MATCH = 0.8  # 인용(정규화)의 이 비율 이상이 원문 한 곳과 이어서 겹치면 원문에 있다고 본다
PROPAGATE_OVERLAP = 0.5  # 개요 항목 낱말의 이 비율 이상이 걸린 항목과 겹치면 개요 항목에도 표시한다
MIN_PROPAGATE_WORDS = 3  # 짧은 한 줄 요약이 주제어 두어 개만 겹쳐 걸리지 않게
WORD_COVERAGE_OK = 0.6  # 인용이 원문에 없을 때, 항목 낱말(앞 두 글자)의 이 비율 이상이 원문에 있으면 걸지 않는다

VERIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "checks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "n": {"type": "integer"},
                    "verdict": {"type": "string", "enum": list(VERDICTS)},
                    "evidence": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["n", "verdict", "evidence"],
            },
        }
    },
    "required": ["checks"],
}

_NORMALIZE = re.compile(r"[\s\W_]+", re.UNICODE)
_STEM_WORD = re.compile(r"\d[\d,.]*[만억천조]?|[가-힣]+|[0-9A-Za-z]+")
_HANGUL_WORD = re.compile(r"[가-힣]+")
# 숫자는 단위(만·억·천·조)까지 붙여 본다 — '100만 명'이 원문의 '100'이나 '70만'으로 통과하지 않게
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*(?:\s*[만억천조])?")
_WORD = re.compile(r"[가-힣]{2,}|[A-Za-z][A-Za-z0-9]+|\d+")


@dataclass(frozen=True)
class Claim:
    field: str  # points·facts·conclusions·one_line·key_points
    index: int
    text: str


@dataclass(frozen=True)
class Flag:
    claim: Claim
    reason: str


@dataclass(frozen=True)
class Judgement:
    flags: tuple[Flag, ...]
    checked: int  # 판정을 받은 항목 수
    unchecked: int  # 판정을 받지 못한 항목 수(확인 불가)


def section_claims(notes: SectionNotes) -> tuple[Claim, ...]:
    out: list[Claim] = []
    for field in CHECK_FIELDS:
        for i, text in enumerate(getattr(notes, field)):
            if text.strip():
                out.append(Claim(field, i, text))
    return tuple(out)


def overview_claims(overview: Overview) -> tuple[Claim, ...]:
    out = [Claim("one_line", 0, overview.one_line)] if overview.one_line.strip() else []
    out += [Claim("key_points", i, kp.text) for i, kp in enumerate(overview.key_points) if kp.text.strip()]
    return tuple(out)


def evidence_found(evidence: str, source: str) -> bool:
    """근거 인용이 원문에 있는가. 띄어쓰기·문장부호는 빼고, 인용의 EVIDENCE_MATCH 이상이 원문 한 곳과 이어서 겹쳐야 한다."""
    quote = _NORMALIZE.sub("", evidence or "").lower()
    if len(quote) < MIN_EVIDENCE_CHARS:
        return False
    text = _NORMALIZE.sub("", source or "").lower()
    if quote in text:
        return True
    match = SequenceMatcher(None, text, quote, autojunk=False).find_longest_match(0, len(text), 0, len(quote))
    return match.size / len(quote) >= EVIDENCE_MATCH


def word_coverage(claim: str, source: str) -> float:
    """항목 낱말이 원문에 있는 비율. 한글 낱말은 조사·어미가 바뀌어도 맞게 앞 두 글자로 본다(한 글자 낱말은 뺀다)."""
    stems = [w[:2] if _HANGUL_WORD.fullmatch(w) else w.lower() for w in _STEM_WORD.findall(claim or "") if len(w) >= 2]
    if not stems:
        return 1.0
    text = _NORMALIZE.sub("", join_spaced_thousands(source or "")).lower()
    stems = [s.replace(",", "") for s in stems]
    return sum(1 for s in stems if s in text) / len(stems)


def judge(claims: tuple[Claim, ...], data: object, source: str) -> Judgement:
    """모델 판정(data = {"checks": [...]})과 원문으로 걸린 항목을 정한다."""
    checks = _checks_by_number(data, len(claims))
    source_numbers = _numbers(source)
    flags: list[Flag] = []
    checked = unchecked = 0
    for n, claim in enumerate(claims, start=1):
        missing = sorted(_numbers(claim.text) - source_numbers)
        check = checks.get(n)
        if check is None:
            unchecked += 1
            if missing:
                flags.append(Flag(claim, f"원문에 없는 숫자 {', '.join(missing)}"))
            continue
        checked += 1
        verdict, evidence, reason = check
        if missing:
            flags.append(Flag(claim, f"원문에 없는 숫자 {', '.join(missing)}"))
        elif verdict == "wrong":
            flags.append(Flag(claim, reason or "원문과 다름"))
        elif verdict == "unsupported":
            if claim.field != "facts" or word_coverage(claim.text, source) < WORD_COVERAGE_OK:
                flags.append(Flag(claim, reason or "원문에서 근거를 찾지 못함"))
        elif not evidence_found(evidence, source) and word_coverage(claim.text, source) < WORD_COVERAGE_OK:
            flags.append(Flag(claim, "근거로 낸 인용과 항목의 낱말이 원문에 없음"))
    return Judgement(tuple(flags), checked, unchecked)


def mark_section(notes: SectionNotes, flags: tuple[Flag, ...], mark: str) -> SectionNotes:
    changes: dict[str, list[str]] = {}
    for flag in flags:
        field = flag.claim.field
        values = changes.setdefault(field, list(getattr(notes, field)))
        values[flag.claim.index] = _with_mark(values[flag.claim.index], mark)
    return replace(notes, **{k: tuple(v) for k, v in changes.items()})


def mark_overview(overview: Overview, flags: tuple[Flag, ...], mark: str) -> Overview:
    one_line = overview.one_line
    points = list(overview.key_points)
    for flag in flags:
        if flag.claim.field == "one_line":
            one_line = _with_mark(one_line, mark)
        elif flag.claim.field == "key_points":
            kp = points[flag.claim.index]
            points[flag.claim.index] = KeyPoint(_with_mark(kp.text, mark), kp.sections)
    return replace(overview, one_line=one_line, key_points=tuple(points))


def propagated(claims: tuple[Claim, ...], flagged_texts: list[str]) -> tuple[Flag, ...]:
    """개요 항목이 구간에서 걸린 항목을 옮겨 적었으면 개요 항목에도 표시한다(낱말 겹침으로 판단)."""
    flagged = [_words(t) for t in flagged_texts]
    out: list[Flag] = []
    for claim in claims:
        words = _words(claim.text)
        if words and any(
            len(words & f) >= MIN_PROPAGATE_WORDS and len(words & f) / len(words) >= PROPAGATE_OVERLAP for f in flagged
        ):
            out.append(Flag(claim, "구간 정리에서 원문 확인이 필요한 항목을 옮겨 적음"))
    return tuple(out)


def merge_flags(*groups: tuple[Flag, ...]) -> tuple[Flag, ...]:
    seen: set[tuple[str, int]] = set()
    out: list[Flag] = []
    for group in groups:
        for flag in group:
            key = (flag.claim.field, flag.claim.index)
            if key not in seen:
                seen.add(key)
                out.append(flag)
    return tuple(out)


def _with_mark(text: str, mark: str) -> str:
    return text if text.endswith(mark) else f"{text.rstrip()} {mark}"


def _checks_by_number(data: object, count: int) -> dict[int, tuple[str, str, str]]:
    if not isinstance(data, dict) or not isinstance(data.get("checks"), list):
        return {}
    out: dict[int, tuple[str, str, str]] = {}
    for item in data["checks"]:
        if not isinstance(item, dict):
            continue
        n, verdict = item.get("n"), item.get("verdict")
        if not isinstance(n, int) or not 1 <= n <= count or verdict not in VERDICTS or n in out:
            continue
        evidence = item.get("evidence") if isinstance(item.get("evidence"), str) else ""
        reason = item.get("reason") if isinstance(item.get("reason"), str) else ""
        out[n] = (verdict, evidence.strip(), " ".join(reason.split()))
    return out


def _numbers(text: str) -> set[str]:
    joined = join_spaced_thousands(text or "")
    return {re.sub(r"[,\s]", "", n) for n in _NUMBER.findall(joined)}


def _words(text: str) -> set[str]:
    return {w.lower() for w in _WORD.findall(text or "")}
