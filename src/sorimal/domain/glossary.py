"""용어집: 바른 표기와 그 한글 읽기. 받아쓴 뒤 발음이 비슷한 틀린 표기를 바른 표기로 맞추는 데 쓴다.

- 사람은 바른 표기만 넣는다(틀린 표기를 하나하나 적지 않는다). 기본 용어집은 함께 들어 있다.
- 읽기는 소리 나는 대로 공백 없이 적는다("ChatGPT = 챗지피티"). 영문 약어·한글이 섞인 표기는 읽기를 자동으로 만든다.
- 영문 낱말 읽기는 아는 낱말(chat → 챗, open → 오픈)만 쓰고, 모르는 낱말은 글자를 하나씩 읽는다("EPT" → 이피티).
  받아쓰기가 틀리게 적은 영문은 대개 약어 조각("EPT", "pt")이라 글자 읽기로 충분하다.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .hints import parse_terms

MAX_USER_GLOSSARY = 300

LETTER_READINGS = {
    "A": "에이", "B": "비", "C": "씨", "D": "디", "E": "이", "F": "에프", "G": "지", "H": "에이치", "I": "아이",
    "J": "제이", "K": "케이", "L": "엘", "M": "엠", "N": "엔", "O": "오", "P": "피", "Q": "큐", "R": "알", "S": "에스",
    "T": "티", "U": "유", "V": "브이", "W": "더블유", "X": "엑스", "Y": "와이", "Z": "지",
}
# 영문 낱말 가운데 받아쓰기에 자주 섞이는 것의 읽기(소문자 기준)
WORD_READINGS = {
    "chat": "챗", "open": "오픈", "deep": "딥", "seek": "시크", "face": "페이스", "hub": "허브", "git": "깃",
    "co": "코", "pilot": "파일럿", "data": "데이터", "cloud": "클라우드", "smart": "스마트", "big": "빅",
    "meta": "메타", "net": "넷", "web": "웹", "app": "앱", "bot": "봇", "lab": "랩", "labs": "랩스", "tech": "테크",
}

_HANGUL = re.compile(r"[가-힣]")
_LATIN_RUN = re.compile(r"[A-Za-z]+")
_TOKEN = re.compile(r"[가-힣]+|[A-Za-z]+|\d+")
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+")

# 기본 용어집: AI·IT 분야에서 받아쓰기가 자주 틀리는 이름. "바른 표기 = 읽기1, 읽기2"
BASE_GLOSSARY_TEXT = """
ChatGPT = 챗지피티
OpenAI = 오픈에이아이
Claude = 클로드
Anthropic = 앤트로픽, 엔트로픽
Gemini = 제미나이, 제미니
Copilot = 코파일럿
Microsoft = 마이크로소프트
NVIDIA = 엔비디아
DeepSeek = 딥시크
Perplexity = 퍼플렉시티
Midjourney = 미드저니
Hugging Face = 허깅페이스
Llama = 라마
Mistral = 미스트랄
Kubernetes = 쿠버네티스
GitHub = 깃허브
Python = 파이썬
Whisper = 위스퍼
LLM = 엘엘엠
AGI = 에이지아이
AI = 에이아이
AX = 에이엑스
DX = 디엑스
API = 에이피아이
GPU = 지피유
CPU = 씨피유
NPU = 엔피유
RAG = 알에이지, 래그
MCP = 엠씨피
SaaS = 사스
IoT = 아이오티
ICT = 아이씨티
OCR = 오씨알
STT = 에스티티
TTS = 티티에스
MICE = 마이스
ESG = 이에스지
KPI = 케이피아이
PoC = 피오씨
GPT = 지피티
"""


@dataclass(frozen=True)
class GlossaryTerm:
    term: str
    readings: tuple[str, ...]  # 한글 읽기(공백 없음). 비어 있으면 읽기를 몰라 발음 맞추기에 쓰지 않는다.

    @property
    def hangul_only(self) -> bool:
        return bool(_HANGUL.search(self.term)) and not _LATIN_RUN.search(self.term)


def parse_glossary(text: str) -> tuple[GlossaryTerm, ...]:
    out: list[GlossaryTerm] = []
    for line in text.strip().splitlines():
        term, _, readings = line.partition("=")
        listed = tuple(r.replace(" ", "") for r in readings.split(",") if r.strip())
        out.append(GlossaryTerm(term.strip(), listed or auto_readings(term.strip())))
    return tuple(out)


BASE_GLOSSARY = parse_glossary(BASE_GLOSSARY_TEXT)


def auto_readings(term: str) -> tuple[str, ...]:
    """바른 표기에서 읽기를 만든다. 모르는 영문 낱말이 있으면 읽기를 만들지 않는다(빈 값)."""
    reading = read_text(term, strict=True)
    return (reading,) if reading else ()


def read_text(text: str, strict: bool = False) -> str | None:
    """표기를 한글 읽기로 바꾼다. 한글은 그대로, 영문은 아는 낱말 읽기 또는 글자 읽기, 숫자는 버린다.

    strict 이면 대문자 약어가 아닌 모르는 영문 낱말이 있을 때 None 을 돌려준다(바른 표기의 읽기를 지어내지 않는다).
    """
    out: list[str] = []
    for token in _TOKEN.findall(text):
        if _HANGUL.match(token):
            out.append(token)
        elif token.isdigit():
            continue
        else:
            reading = _read_latin(token, strict)
            if reading is None:
                return None
            out.append(reading)
    return "".join(out)


def _read_latin(token: str, strict: bool) -> str | None:
    if token.lower() in WORD_READINGS:
        return WORD_READINGS[token.lower()]
    parts = _CAMEL.findall(token) if not token.isupper() and not token.islower() else [token]
    out: list[str] = []
    for part in parts:
        if part.lower() in WORD_READINGS:
            out.append(WORD_READINGS[part.lower()])
        elif part.isupper() or not strict:
            out.append("".join(LETTER_READINGS[c] for c in part.upper()))
        else:
            return None
    return "".join(out)


def parse_user_glossary(text: str) -> tuple[str, ...]:
    """설정의 '내 용어집'(바른 표기만, 한 줄에 하나 또는 쉼표로 구분)을 읽는다."""
    return parse_terms(text, limit=MAX_USER_GLOSSARY, what="용어집 표기")


def glossary_for(terms: tuple[str, ...]) -> tuple[GlossaryTerm, ...]:
    """작업의 용어(직접 입력·교정 사전·유튜브 정보)를 기본 용어집 앞에 붙인다. 같은 표기는 한 번만."""
    seen = {t.term.casefold() for t in BASE_GLOSSARY}
    extra: list[GlossaryTerm] = []
    for term in terms:
        key = term.casefold()
        if key in seen:
            continue
        seen.add(key)
        readings = auto_readings(term)
        if readings:
            extra.append(GlossaryTerm(term, readings))
    return (*extra, *BASE_GLOSSARY)
