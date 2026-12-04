"""구간 정리에서 근거 없는 질의응답과 수치 항목을 걸러 낸다(코드가 원문과 대조한다).

작은 모델은 목차를 채우려고 발표 문장을 질문으로 바꾸거나, 숫자 없는 낱말·날짜만 있는 항목·요점과 같은
수치를 '주요 수치'에 넣는다. 지시만으로는 막히지 않아 원문 대조로 뺀다. 뺀 건수는 경고로 드러낸다.

질의응답을 남기는 조건
- 질문·답이 모두 비어 있지 않고 자리표시('...')가 아니다
- 답이 질문을 되풀이하지 않는다(답의 낱말 대부분이 질문 낱말이면 뺀다)
- 원문에 그 질문과 낱말이 겹치는 질문 문장(물음표·의문 어미)이 있다

수치 항목을 남기는 조건
- 숫자가 있고, 그 숫자가 모두 원문에 있다
- 날짜만 있는 항목, 숫자가 6개를 넘는 나열(추첨 번호 등)이 아니다
- 제목에 있는 숫자(행사 연도 등)만 있는 항목이 아니다
- 요점에 이미 그 숫자가 모두 나온 항목이 아니다(같은 내용 되풀이)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace

from .summary_doc import QaPair, SectionNotes

QUESTION_OVERLAP = 0.34  # 질문 낱말 중 원문 질문 문장과 겹쳐야 하는 비율
ECHO_OVERLAP = 0.6  # 답 낱말 중 이 비율 이상이 질문 낱말이면 되풀이로 본다(동사 활용이 달라 낮게 잡는다)
MAX_FACT_NUMBERS = 6

_SENTENCE = re.compile(r"[^.!?。？！\n]+[.!?。？！]?")
# 의문 어미: ~까(요)·~나요·~ㄴ가(요)·~는지요·짧은 ~냐. '그러니까요'는 질문이 아니라 뺀다.
_QUESTION_END = re.compile(r"(\?|？|(?<!니)까요?|나요|(?<=[는은인런한운된좋])가요?|는지요|(?<![가-힣]{3})냐)\.?\s*$")
_WORD = re.compile(r"[가-힣]+|[A-Za-z][A-Za-z0-9]*|\d+")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
# 숫자를 한글로 쓴 수량('세 배', '두 가지'). 낱말 가운데('조건')는 잡지 않게 앞에 한글이 없을 때만 본다.
_KOREAN_COUNT = re.compile(
    r"(?<![가-힣])(한|두|세|네|다섯|여섯|일곱|여덟|아홉|열|스무|서른|백|천)\s*"
    r"(배|명|개|건|곳|번|차례|가지|시간|달|해|퍼센트|분의)(?![가-힣]{2})"
)
_DATE_ONLY = re.compile(r"^[\s\d년월일분기주시초.~\-–·,/()올해작년내년상반기하반기]+$")
_PLACEHOLDER = re.compile(r"^[\s.…·\-_?!]*$")
# 낱말 끝 조사·어미를 대강 떼어 비교한다(형태소 분석 없이)
_SUFFIXES = tuple(sorted((
    "에서는", "으로는", "에게는", "이라는", "라는", "에서", "으로", "에게", "까지", "부터", "처럼", "보다",
    "은", "는", "이", "가", "을", "를", "의", "에", "로", "와", "과", "도", "만", "인가요", "인가", "나요",
    "까요", "는가", "입니까", "습니까", "인지", "는지", "이다", "였나요", "했나요", "하나요", "한가요",
), key=len, reverse=True))  # 긴 것부터 뗀다
_STOPWORDS = {"무엇", "어떻게", "어떤", "무슨", "왜", "언제", "어디", "누구", "얼마", "있나요", "있는", "대한", "것은", "것이", "것을", "그", "이", "저", "수", "등"}


@dataclass(frozen=True)
class ScreenResult:
    notes: SectionNotes
    dropped_qa: int
    dropped_facts: int


def screen_section(notes: SectionNotes, source: str, title: str | None = None) -> ScreenResult:
    questions = [_words(s) for s in question_sentences(source)]
    vocabulary = _words(source)
    qa = tuple(pair for pair in notes.qa if _qa_supported(pair, questions, vocabulary))
    source_numbers = _numbers(source)
    title_numbers = _numbers(title or "")
    point_numbers = _numbers(" ".join(notes.points))
    facts = tuple(f for f in notes.facts if _fact_kept(f, source_numbers, title_numbers, point_numbers))
    return ScreenResult(
        replace(notes, qa=qa, facts=facts),
        dropped_qa=len(notes.qa) - len(qa),
        dropped_facts=len(notes.facts) - len(facts),
    )


def question_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE.findall(text) if _QUESTION_END.search(s.strip())]


def is_placeholder(text: str) -> bool:
    return not text or bool(_PLACEHOLDER.match(text))


# ---------- 질의응답 ----------


def _qa_supported(pair: QaPair, source_questions: list[set[str]], vocabulary: set[str]) -> bool:
    if is_placeholder(pair.question) or is_placeholder(pair.answer):
        return False
    q_words = _words(pair.question)
    a_words = _words(pair.answer)
    if not q_words or not a_words:
        return False
    if len(a_words & q_words) / len(a_words) >= ECHO_OVERLAP:
        return False
    if not q_words & vocabulary:
        # 질문 낱말이 원문에 하나도 없으면 요약 언어가 원문과 달라 대조할 수 없다(확인 불가 → 남긴다).
        return True
    for words in source_questions:
        shared = q_words & words
        if len(shared) >= 2 and len(shared) / len(q_words) >= QUESTION_OVERLAP:
            return True
    return False


def _words(text: str) -> set[str]:
    out: set[str] = set()
    for raw in _WORD.findall(text):
        word = _stem(raw.lower())
        if len(word) >= 2 and word not in _STOPWORDS:
            out.add(word)
    return out


def _stem(word: str) -> str:
    for suffix in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 2:
            return word[: -len(suffix)]
    return word


# ---------- 수치 ----------


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in _NUMBER.findall(text)}


def _fact_kept(fact: str, source: set[str], title: set[str], points: set[str]) -> bool:
    if is_placeholder(fact):
        return False
    numbers = _numbers(fact)
    if not numbers:
        # 한글 수량만 있는 항목. 수량 말고 내용이 더 있어야 한다('두 가지'만 있는 항목은 뺀다).
        return bool(_KOREAN_COUNT.search(fact)) and bool(_KOREAN_COUNT.sub("", fact).strip())
    if _DATE_ONLY.match(fact) or len(_NUMBER.findall(fact)) > MAX_FACT_NUMBERS:
        return False
    if not numbers <= source:
        return False
    if numbers <= title:
        return False
    return not numbers <= points
