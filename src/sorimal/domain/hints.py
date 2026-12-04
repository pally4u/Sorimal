"""받아쓰기 용어 힌트: 고유명사·전문 용어를 받아쓰기 모델에 미리 알려 표기를 맞춘다.

출처는 세 가지이고 이 순서로 앞에 둔다(받아쓰기 모델의 프롬프트 한도에서 잘릴 때 앞쪽이 남는다).
1. 사용자가 직접 넣은 용어
2. 교정 사전의 바른 표기(이미 틀린 적이 있는 말)
3. 유튜브 제목·설명·챕터에서 뽑은 용어(영문 고유명사, 이름+직함, 기관명, 해시태그)
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .errors import DomainError

MAX_TERMS = 60
MAX_TERM_CHARS = 40
MIN_TERM_CHARS = 2

_SPLIT = re.compile(r"[\n,;、]+")
_SPACES = re.compile(r"\s+")
_URL = re.compile(r"https?://\S+|www\.\S+")
_HASHTAG = re.compile(r"#([0-9A-Za-z가-힣_]{3,40})")
# 영문 고유명사: 대문자가 들어간 낱말과 이어진 대문자·숫자 낱말('Busan Data Week', 'ChatGPT', 'GPT-5')
_LATIN = re.compile(r"\b(?=[A-Za-z0-9&+.\-]*[A-Z])[A-Za-z][A-Za-z0-9&+.\-]*[A-Za-z0-9](?:\s+[A-Z0-9][A-Za-z0-9&+.\-]*)*")
# 이름·기관명 뒤에는 조사·'님' 하나까지만 붙을 수 있다('교수법'처럼 낱말 가운데는 잡지 않는다)
_TAIL = r"(?=(?:[이가은는을를의에와과도로님께]|에서|으로)?(?![가-힣]))"
PERSON_TITLES = (
    "교수", "대표", "대표이사", "이사", "원장", "서기관", "사무관", "단장", "담당관", "시장", "의장", "박사", "소장",
    "센터장", "본부장", "부장", "팀장", "과장", "국장", "청장", "장관", "차관", "의원", "위원장", "회장", "사장",
    "상무", "전무", "연구원", "책임연구원", "수석", "변호사", "작가", "기자", "CEO", "CTO",
)
_PERSON = re.compile(r"(?<![가-힣])([가-힣]{2,4})\s?(" + "|".join(sorted(PERSON_TITLES, key=len, reverse=True)) + r")" + _TAIL)
_ORG_SUFFIXES = (
    "대학교", "대학", "연구원", "진흥원", "재단", "센터", "협회", "공사", "공단", "기술원", "위원회", "그룹", "테크",
)
_ORG = re.compile(r"(?<![가-힣])([가-힣A-Za-z0-9]{2,20}(?:" + "|".join(_ORG_SUFFIXES) + r"))" + _TAIL)
_COMMON_LATIN = {"the", "and", "for", "with", "from", "this", "that", "you", "your", "our", "http", "https", "www", "com"}
_CHAPTER_TIME = re.compile(r"^\s*\(?\d{1,2}(?::\d{2}){1,2}\)?\s*[-–:]?\s*")


@dataclass(frozen=True)
class MergedTerms:
    terms: tuple[str, ...]
    counts: tuple[int, ...]  # 출처별로 새로 들어간 개수(앞 출처와 겹친 것은 세지 않는다)
    dropped: int  # 상한(MAX_TERMS)을 넘어 뺀 개수


def clean_term(raw: str) -> str:
    return _SPACES.sub(" ", raw.strip().lstrip("#")).strip(" .·-")


def parse_terms(text: str) -> tuple[str, ...]:
    """사용자가 넣은 용어(줄바꿈·쉼표로 구분)를 읽는다."""
    terms: list[str] = []
    seen: set[str] = set()
    for raw in _SPLIT.split(text or ""):
        term = clean_term(raw)
        if not term:
            continue
        if len(term) < MIN_TERM_CHARS or len(term) > MAX_TERM_CHARS:
            raise DomainError(f"용어 '{term[:20]}' 는 {MIN_TERM_CHARS}~{MAX_TERM_CHARS}자여야 합니다.")
        key = term.casefold()
        if key not in seen:
            seen.add(key)
            terms.append(term)
    if len(terms) > MAX_TERMS:
        raise DomainError(f"용어는 {MAX_TERMS}개까지 넣을 수 있습니다(지금 {len(terms)}개).")
    return tuple(terms)


def merge_terms(*groups: tuple[str, ...]) -> MergedTerms:
    terms: list[str] = []
    counts: list[int] = []
    seen: set[str] = set()
    dropped = 0
    for group in groups:
        added = 0
        for raw in group:
            term = clean_term(raw)
            key = term.casefold()
            if not term or key in seen:
                continue
            seen.add(key)
            if len(terms) >= MAX_TERMS:
                dropped += 1
                continue
            terms.append(term)
            added += 1
        counts.append(added)
    return MergedTerms(tuple(terms), tuple(counts), dropped)


def extract_terms(title: str | None, description: str | None = None, chapters: tuple[str, ...] = ()) -> tuple[str, ...]:
    """영상 제목·챕터·설명에서 받아쓰기에 도움이 될 용어를 뽑는다(제목 → 챕터 → 설명 순서)."""
    found: list[str] = []
    for text in (title or "", *(_CHAPTER_TIME.sub("", c) for c in chapters), description or ""):
        found += _from_text(_URL.sub(" ", text))
    return merge_terms(tuple(found)).terms


def _from_text(text: str) -> list[str]:
    out = [m.group(1) for m in _HASHTAG.finditer(text)]
    text = _HASHTAG.sub(" ", text)
    out += [f"{m.group(1)} {m.group(2)}" for m in _PERSON.finditer(text)]
    out += [m.group(1) for m in _ORG.finditer(text)]
    for m in _LATIN.finditer(text):
        phrase = m.group(0).strip(".-")
        if len(phrase) < 3 or phrase.casefold() in _COMMON_LATIN or not any(c.isupper() for c in phrase):
            continue
        out.append(phrase)
    return [t for t in (clean_term(t) for t in out) if MIN_TERM_CHARS <= len(t) <= MAX_TERM_CHARS]
