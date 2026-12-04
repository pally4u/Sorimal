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
# 영문 고유명사: 대문자가 들어간 낱말과 이어진 대문자·숫자 낱말('Busan Data Week', 'ChatGPT', 'GPT-5', 'Gemini 2.0').
# 마침표는 낱말 안('2.0', 'Node.js')에만 허용해 문장 경계('Experimental. Watch')를 넘지 않는다.
_REST = r"[A-Za-z0-9&+\-]*(?:\.[A-Za-z0-9]+)*"
_LATIN = re.compile(r"\b(?=[A-Za-z0-9&+.\-]*[A-Z])[A-Za-z]" + _REST + r"(?:[ \t]+[A-Z0-9]" + _REST + r")*")
_HANGUL = re.compile(r"[가-힣]")
_LATIN_LETTER = re.compile(r"[A-Za-z]")
KOREAN_TEXT_RATIO = 0.3  # 글자 가운데 한글이 이만큼 넘으면 한국어 글로 본다
_LEADING_COMMON = re.compile(r"^(?:The|A|An|Our|Your|This|That)\s+")
_TRAILING_DATE = re.compile(r"(?:\s+\d{2,4}[./-]\d{1,2}(?:[./-]\d{1,2})?)+$")  # 'KBS 2023.02.06' 의 날짜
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


def parse_terms(text: str, limit: int = MAX_TERMS, what: str = "용어") -> tuple[str, ...]:
    """사용자가 넣은 용어(줄바꿈·쉼표로 구분)를 읽는다."""
    terms: list[str] = []
    seen: set[str] = set()
    for raw in _SPLIT.split(text or ""):
        term = clean_term(raw)
        if not term:
            continue
        if len(term) < MIN_TERM_CHARS or len(term) > MAX_TERM_CHARS:
            raise DomainError(f"{what} '{term[:20]}' 는 {MIN_TERM_CHARS}~{MAX_TERM_CHARS}자여야 합니다.")
        key = term.casefold()
        if key not in seen:
            seen.add(key)
            terms.append(term)
    if len(terms) > limit:
        raise DomainError(f"{what}는 {limit}개까지 넣을 수 있습니다(지금 {len(terms)}개).")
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
    texts = [_URL.sub(" ", t) for t in (title or "", *(_CHAPTER_TIME.sub("", c) for c in chapters), description or "")]
    whole = "\n".join(texts)
    korean = is_korean_text(whole)
    found: list[str] = []
    for text in texts:
        found += _from_text(text, korean, whole)
    return merge_terms(tuple(found)).terms


def is_korean_text(text: str) -> bool:
    hangul = len(_HANGUL.findall(text))
    letters = hangul + len(_LATIN_LETTER.findall(text))
    return letters > 0 and hangul / letters >= KOREAN_TEXT_RATIO


def _strong_latin(phrase: str, whole: str) -> bool:
    """영어 글에서는 문장 첫 낱말·제목식 대문자('Building', 'Subscribe')가 흔하므로 확실한 것만 남긴다.

    숫자가 있거나('Gemini 2.0'), 첫 글자 말고도 대문자가 있거나('ChatGPT', 'Live API'),
    문장 가운데에서 두 번 넘게 나온 낱말('using Gemini', 'about Gemini')만 고유명사로 본다.
    """
    inner_upper = any(c.isupper() for word in phrase.split() for c in word[1:])
    if inner_upper or any(c.isdigit() for c in phrase):
        return True
    mid_sentence = 0
    for m in re.finditer(r"\b" + re.escape(phrase) + r"\b", whole):
        before = whole[: m.start()].rstrip(" \t")
        if before and before[-1] not in ".:!?→\n":
            mid_sentence += 1
    return mid_sentence >= 2


def _from_text(text: str, korean: bool = True, whole: str = "") -> list[str]:
    out = [m.group(1) for m in _HASHTAG.finditer(text)]
    text = _HASHTAG.sub(" ", text)
    # 이름은 세 글자가 대부분이다. 두·네 글자는 '님'이 붙을 때만 이름으로 본다('하원 의원', '인공지능 연구원' 제외)
    out += [
        f"{m.group(1)} {m.group(2)}"
        for m in _PERSON.finditer(text)
        if len(m.group(1)) == 3 or text[m.end() : m.end() + 1] == "님"
    ]
    out += [m.group(1) for m in _ORG.finditer(text)]
    for m in _LATIN.finditer(text):
        phrase = _TRAILING_DATE.sub("", _LEADING_COMMON.sub("", m.group(0).strip(".-")))
        if len(phrase) < 3 or phrase.casefold() in _COMMON_LATIN or not any(c.isupper() for c in phrase):
            continue
        if not korean and not _strong_latin(phrase, whole or text):
            continue
        out.append(phrase)
    return [t for t in (clean_term(t) for t in out) if MIN_TERM_CHARS <= len(t) <= MAX_TERM_CHARS]
