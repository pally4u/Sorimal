"""행사 녹음에서 발표(강연) 단위를 찾는다: 사회자의 발표자 소개 ~ 발표 뒤 감사 인사.

행사·세미나 녹음은 여러 발표가 이어진다. 주제 흐름만으로 구간을 나누면 한 구간에 두 발표가 섞이거나
사회자 멘트가 발표 내용으로 정리된다. 사회자의 소개 문장을 찾아 발표 경계로 쓴다.

발표 시작(소개 문장) 조건 — 실측(부산 데이터위크 원문)에서 뽑은 형태
- '이름 직함님'이 있고('포스텍 최민호 교수님을', '문지호 서기관님께서')
- 그 문장이나 다음 문장에 소개 동사가 있고('모시겠습니다', '발표를 진행해 주시겠습니다', '받아주시기 바랍니다')
- 그 문장이나 앞 문장에 발표 낱말이 있다('발표', '강연', '주제로' 등)
  → 경품 추첨('오하린 단장님을 무대 위로 모시겠습니다')·기념 촬영은 발표 낱말이 없어 빠진다.
발표 끝: 소개 뒤 같은 이름이 감사·박수와 함께 다시 나오는 문장('박서준 이사님께 다시 한번 큰 박수').
끝 인사를 못 찾으면 다음 발표 시작 직전까지를 발표로 본다.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .hints import PERSON_TITLES

MAX_INTRO_LEAD_CHARS = 120  # 앞 문장을 소개로 함께 묶는 최대 길이('이어서 두 번째 발표를 소개해 드리겠습니다.')

_PERSON = re.compile(
    r"(?<![가-힣])([가-힣]{2,4})\s?(" + "|".join(sorted(PERSON_TITLES, key=len, reverse=True)) + r")\s?님"
)
INTRO_VERB = re.compile(
    r"모시겠습니다|모시도록\s?하겠습니다|모셔\s?보겠습니다|모셔\s?오겠습니다|진행해\s?주시겠습니다|발표해\s?주시겠습니다|"
    r"강연해\s?주시겠습니다|받아\s?주시기\s?바랍니다|맞아\s?주시기\s?바랍니다|소개해\s?드리겠습니다"
)
_TALK_WORD = re.compile(r"발표|강연|강의|기조|주제로|세션")
_THANKS = re.compile(r"감사|박수|수고|고생")
# 발표 뒤 인사. 발표 중 진행 멘트('리모컨 한 번만 전달해주시면 감사하겠습니다')와 구분한다.
_CLOSING = re.compile(r"다시\s?한\s?번|박수|좋은\s?(?:강연|발표|말씀)|멋진\s?(?:강연|발표)|감사의\s?말씀")


@dataclass(frozen=True)
class Talk:
    start: int  # 소개 문장(또는 그 앞 안내 문장)의 문장 번호(0부터)
    end: int  # 발표가 끝난 다음 문장 번호(끝 인사 포함, 미포함 경계)
    speaker: str  # '최민호 교수'
    closed: bool  # 끝 인사를 찾았는가


def find_talks(sentences: list[str]) -> list[Talk]:
    starts: list[tuple[int, str, str]] = []  # (시작 문장, 표시 이름, 이름)
    for i, sentence in enumerate(sentences):
        intro = _intro(sentences, i)
        if intro is None:
            continue
        name, label = intro
        if starts and starts[-1][2] == name and i - starts[-1][0] <= 3:
            continue  # 같은 소개가 두 문장에 걸친 경우
        starts.append((_lead(sentences, i), label, name))
    talks: list[Talk] = []
    for k, (start, label, name) in enumerate(starts):
        limit = starts[k + 1][0] if k + 1 < len(starts) else len(sentences)
        end = _thanks(sentences, start + 1, limit, name)
        talks.append(Talk(start, end + 1 if end is not None else limit, label, end is not None))
    return talks


def has_intro(text: str) -> bool:
    """문장으로 나눠 볼 만한 소개 문장이 들어 있는가(받아쓰기 조각을 문장으로 쪼갤지 정할 때 쓴다)."""
    return bool(INTRO_VERB.search(text) and _PERSON.search(text))


def _intro(sentences: list[str], i: int) -> tuple[str, str] | None:
    sentence = sentences[i]
    person = _PERSON.search(sentence)
    if person is None:
        return None
    following = sentences[i + 1] if i + 1 < len(sentences) else ""
    previous = sentences[i - 1] if i > 0 else ""
    if not (INTRO_VERB.search(sentence) or INTRO_VERB.search(following)):
        return None
    if not (_TALK_WORD.search(sentence) or _TALK_WORD.search(previous)):
        return None
    if _THANKS.search(sentence) and not INTRO_VERB.search(sentence):
        return None  # 끝난 발표에 대한 인사
    if re.search(r"앞서|아까|방금", sentence):
        return None  # '앞서 발표해 주셨던 강유진 교수님께서 말씀해 주셨던 것처럼'
    name, title = person.group(1), person.group(2)
    return name, f"{name} {title}"


def _lead(sentences: list[str], i: int) -> int:
    """'이어서 두 번째 발표를 소개해 드리겠습니다.' 같은 앞 안내 문장도 발표 쪽으로 묶는다."""
    if i == 0:
        return i
    previous = sentences[i - 1]
    if len(previous) <= MAX_INTRO_LEAD_CHARS and _TALK_WORD.search(previous) and not _PERSON.search(previous):
        return i - 1
    return i


def _thanks(sentences: list[str], lo: int, hi: int, name: str) -> int | None:
    for j in range(lo, hi):
        sentence = sentences[j]
        if name in sentence and _CLOSING.search(sentence) and not INTRO_VERB.search(sentence):
            return j
    return None
