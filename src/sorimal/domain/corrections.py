"""받아쓰기 교정 사전: "틀린 표기 => 바른 표기" 규칙으로 원문을 고친다.

- 사람이 정한 규칙만 적용한다(지어낼 위험이 없다). 몇 건을 바꿨는지 규칙별로 센다.
- 틀린 표기의 띄어쓰기는 무시한다("채치 GPT" 규칙이 "채치GPT"도 고친다). 영문은 대소문자를 가리지 않는다.
- 모든 규칙을 한 번에 훑는다. 바꾼 결과를 다른 규칙이 다시 바꾸지 않는다.
- 바른 표기가 틀린 표기를 품은 규칙("GPT => ChatGPT")은 이미 바른 표기인 곳을 건드리지 않는다.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace

from .errors import DomainError
from .models import Transcript

MAX_RULES = 500
MAX_RULE_CHARS = 60
_ARROWS = ("=>", "→", "->")


@dataclass(frozen=True)
class CorrectionRule:
    wrong: str
    right: str

    def as_line(self) -> str:
        return f"{self.wrong} => {self.right}"


@dataclass(frozen=True)
class CorrectionResult:
    transcript: Transcript
    counts: dict[str, int]  # 틀린 표기 → 바꾼 건수 (0건인 규칙은 빠진다)

    @property
    def total(self) -> int:
        return sum(self.counts.values())


def parse_rules(text: str) -> tuple[CorrectionRule, ...]:
    """한 줄에 규칙 하나. 빈 줄과 '#' 으로 시작하는 줄은 건너뛴다. 잘못된 줄은 줄 번호와 함께 알린다."""
    rules: list[CorrectionRule] = []
    seen: dict[str, int] = {}
    for number, raw in enumerate((text or "").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        rule = _parse_line(line, number)
        key = _key(rule.wrong)
        if key in seen:
            raise DomainError(f"교정 사전 {number}번째 줄: '{rule.wrong}' 은(는) {seen[key]}번째 줄과 겹칩니다.")
        seen[key] = number
        rules.append(rule)
    if len(rules) > MAX_RULES:
        raise DomainError(f"교정 규칙은 {MAX_RULES}개까지 둘 수 있습니다(지금 {len(rules)}개).")
    return tuple(rules)


def make_rule(wrong: str, right: str) -> CorrectionRule:
    return _validated(" ".join(wrong.split()), " ".join(right.split()), None)


def format_rules(rules: tuple[CorrectionRule, ...]) -> str:
    return "\n".join(rule.as_line() for rule in rules)


def add_rule(rules: tuple[CorrectionRule, ...], rule: CorrectionRule) -> tuple[CorrectionRule, ...]:
    """같은 틀린 표기가 있으면 바른 표기를 바꾸고, 없으면 끝에 더한다."""
    key = _key(rule.wrong)
    kept = tuple(r for r in rules if _key(r.wrong) != key)
    if len(kept) >= MAX_RULES:
        raise DomainError(f"교정 규칙은 {MAX_RULES}개까지 둘 수 있습니다.")
    return (*kept, rule)


def correct_text(text: str, rules: tuple[CorrectionRule, ...]) -> tuple[str, dict[str, int]]:
    if not rules or not text:
        return text, {}
    ordered = sorted(rules, key=lambda r: len(_key(r.wrong)), reverse=True)  # 긴 표기를 먼저 맞춘다
    pattern = re.compile("|".join(f"(?P<r{i}>{_pattern(r.wrong)})" for i, r in enumerate(ordered)), re.IGNORECASE)
    counts: dict[str, int] = {}

    def swap(match: re.Match[str]) -> str:
        rule = ordered[int(match.lastgroup[1:])]  # type: ignore[index]
        if match.group(0) == rule.right or _inside_right(text, match.start(), match.end(), rule.right):
            return match.group(0)
        counts[rule.wrong] = counts.get(rule.wrong, 0) + 1
        return rule.right

    return pattern.sub(swap, text), counts


def apply_corrections(transcript: Transcript, rules: tuple[CorrectionRule, ...]) -> CorrectionResult:
    if not rules:
        return CorrectionResult(transcript, {})
    counts: dict[str, int] = {}
    segments = []
    for seg in transcript.segments:
        text, found = correct_text(seg.text, rules)
        for wrong, n in found.items():
            counts[wrong] = counts.get(wrong, 0) + n
        segments.append(replace(seg, text=text) if found else seg)
    return CorrectionResult(replace(transcript, segments=tuple(segments)), counts)


def describe_counts(counts: dict[str, int], limit: int = 5) -> str:
    """'채치 GPT 5건, 엔트로픽 3건 …' 처럼 많이 바꾼 순서로 적는다."""
    top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    listed = ", ".join(f"{wrong} {n}건" for wrong, n in top[:limit])
    return listed + (f" 외 {len(top) - limit}개 규칙" if len(top) > limit else "")


# ---------- 내부 ----------


def _parse_line(line: str, number: int) -> CorrectionRule:
    for arrow in _ARROWS:
        if arrow in line:
            wrong, right = line.split(arrow, 1)
            return _validated(" ".join(wrong.split()), " ".join(right.split()), number)
    raise DomainError(f"교정 사전 {number}번째 줄: '틀린 표기 => 바른 표기' 형식으로 쓰세요.")


def _validated(wrong: str, right: str, number: int | None) -> CorrectionRule:
    where = f"교정 사전 {number}번째 줄: " if number else "교정 규칙: "
    if not wrong or not right:
        raise DomainError(f"{where}틀린 표기와 바른 표기를 모두 쓰세요.")
    if len(wrong) > MAX_RULE_CHARS or len(right) > MAX_RULE_CHARS:
        raise DomainError(f"{where}표기는 {MAX_RULE_CHARS}자 이하로 쓰세요.")
    if _key(wrong) == _key(right):
        raise DomainError(f"{where}틀린 표기와 바른 표기가 같습니다(띄어쓰기·대소문자만 다른 규칙은 둘 수 없습니다).")
    if len(_key(wrong)) < 2:
        raise DomainError(f"{where}틀린 표기는 두 글자 이상이어야 합니다(한 글자는 다른 낱말까지 바꿉니다).")
    return CorrectionRule(wrong, right)


def _key(text: str) -> str:
    return re.sub(r"\s+", "", text).lower()


def _pattern(wrong: str) -> str:
    return r"\s*".join(re.escape(token) for token in wrong.split())


def _inside_right(text: str, start: int, end: int, right: str) -> bool:
    """맞은 자리가 이미 바른 표기의 일부인지(예: 'GPT => ChatGPT' 규칙과 원문 'ChatGPT')."""
    if len(right) <= end - start:
        return False
    lo = max(0, start - len(right))
    window = text[lo : end + len(right)].lower()
    target = right.lower()
    pos = window.find(target)
    while pos != -1:
        if lo + pos <= start and lo + pos + len(target) >= end:
            return True
        pos = window.find(target, pos + 1)
    return False
