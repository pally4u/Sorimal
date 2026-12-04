"""받아쓴 원문의 결함을 찾아 경고로 드러낸다(원문은 고치지 않는다).

Whisper 는 음악·박수·무음 구간에서 학습 데이터의 흔한 문구('다음 영상에서 만나요')를 지어내거나,
같은 말을 되풀이하거나, 말소리를 통째로 놓친다. 요약 모델은 이것을 사실로 받아 정리하므로
요약 전에 어디가 의심스러운지 사람에게 보여 준다.

검사
- 환각 문구: 짧은 구간(30자 이하)이 흔한 환각 문구를 담고 있다
- 문장 반복: 25자 이상인 같은 문장이 두 번 이상 나온다(영상이 두 번 재생됐거나 되풀이 받아쓰기)
- 말 되풀이: 한 구간 안에서 같은 말(6~40자)이 세 번 이상 잇달아 나온다
- 긴 빈틈: 시각 정보가 있을 때, 받아쓴 구간 사이가 3분 이상 비어 있다
- 빈 발표: 사회자가 발표자를 소개했는데 다음 발표·끝 인사까지 본문이 1,500자(약 2~3분 분량)에 못 미친다
"""
from __future__ import annotations

import re
from collections import Counter

from .models import Transcript
from .segmentation import sentences_from_transcript
from .talks import find_talks

SHORT_SEGMENT_CHARS = 30
MIN_REPEAT_SENTENCE_CHARS = 25
GAP_SECONDS = 180.0
MIN_TALK_CHARS = 1500
MAX_LISTED = 3

# 무음·음악 구간에서 Whisper 가 자주 지어내는 문구(방송·유튜브 자막에서 학습된 것)
HALLUCINATION_PHRASES = (
    "다음 영상에서 만나요",
    "다음 영상에서 뵙겠습니다",
    "시청해 주셔서 감사합니다",
    "시청해주셔서 감사합니다",
    "구독과 좋아요",
    "구독 좋아요",
    "좋아요와 구독",
    "알림 설정",
    "MBC 뉴스",
    "KBS 뉴스",
    "SBS 뉴스",
    "자막 제공",
    "자막 by",
    "한글자막",
    "Thank you for watching",
    "Thanks for watching",
    "Please subscribe",
)

_SENTENCE = re.compile(r"[^.!?。？！\n]+[.!?。？！]?")
_SPACES = re.compile(r"\s+")
_NOISE = re.compile(r"[\s,·、，]+")  # 문장 비교에서 무시하는 띄어쓰기·쉼표
# 되풀이 단위는 낱말 경계에서 시작한다('서 데이터를 모아'처럼 가운데서 잘린 단위를 내지 않게)
_LOOP = re.compile(r"(?:(?<=\s)|^)(\S.{4,38}?\S)(?:\s*\1){2,}")


def check_transcript(transcript: Transcript) -> list[str]:
    """의심 항목을 종류마다 경고 한 줄로 돌려준다. 없으면 빈 목록."""
    timed = any(seg.end > 0 for seg in transcript.segments)
    warnings = [
        _hallucinations(transcript, timed),
        _repeated_sentences(transcript),
        _loops(transcript, timed),
        _gaps(transcript) if timed else "",
        _empty_talks(transcript),
    ]
    return [w for w in warnings if w]


def _where(index: int, start: float, timed: bool) -> str:
    return _clock(start) if timed else f"{index + 1}번째 줄"


def _clock(seconds: float) -> str:
    total = int(seconds)
    h, rest = divmod(total, 3600)
    m, s = divmod(rest, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _listed(items: list[str]) -> str:
    more = f" 외 {len(items) - MAX_LISTED}곳" if len(items) > MAX_LISTED else ""
    return ", ".join(items[:MAX_LISTED]) + more


def _hallucinations(transcript: Transcript, timed: bool) -> str:
    found: list[str] = []
    for i, seg in enumerate(transcript.segments):
        text = seg.text.strip()
        if len(text) > SHORT_SEGMENT_CHARS:
            continue
        lowered = text.lower()
        if any(p.lower() in lowered for p in HALLUCINATION_PHRASES):
            found.append(f"'{text}'({_where(i, seg.start, timed)})")
    if not found:
        return ""
    return (
        f"받아쓰기 환각으로 흔한 문구 {len(found)}건: {_listed(found)} — 음악·박수·무음 구간에서 생기는 경우가 많습니다. "
        "실제 발언이 아니면 원문에서 지우세요."
    )


def _repeated_sentences(transcript: Transcript) -> str:
    # 문장은 구간을 이어 붙인 뒤 나눈다. 같은 영상이 두 번 들어가도 구간 경계가 달라 구간 안에서는 같은 문장이 안 나온다.
    joined = " ".join(seg.text.strip() for seg in transcript.segments)
    counts: Counter[str] = Counter()
    first: dict[str, str] = {}
    for sentence in _SENTENCE.findall(joined):
        key = _NOISE.sub("", sentence)
        if len(key) < MIN_REPEAT_SENTENCE_CHARS:
            continue
        counts[key] += 1
        first.setdefault(key, sentence.strip())
    repeated = [f"'{first[k][:20]}…' {n}회" for k, n in counts.items() if n > 1]
    if not repeated:
        return ""
    return (
        f"같은 문장이 되풀이된 곳 {len(repeated)}건: {_listed(repeated)} — 같은 영상이 두 번 재생됐거나 "
        "받아쓰기가 되풀이된 것일 수 있습니다."
    )


def _loops(transcript: Transcript, timed: bool) -> str:
    found: list[str] = []
    for i, seg in enumerate(transcript.segments):
        match = _LOOP.search(_SPACES.sub(" ", seg.text))
        if match and match.group(1).strip():
            found.append(f"'{match.group(1).strip()}'({_where(i, seg.start, timed)})")
    if not found:
        return ""
    return f"같은 말이 세 번 넘게 잇달아 나오는 곳 {len(found)}건: {_listed(found)} — 받아쓰기가 되풀이에 빠진 것일 수 있습니다."


def _gaps(transcript: Transcript) -> str:
    found: list[str] = []
    segments = transcript.segments
    for prev, cur in zip(segments, segments[1:]):
        if cur.start - prev.end >= GAP_SECONDS:
            found.append(f"{_clock(prev.end)}~{_clock(cur.start)}")
    if not found:
        return ""
    return (
        f"받아쓴 내용이 3분 넘게 없는 곳 {len(found)}곳: {_listed(found)} — 음악·영상이거나 말소리를 놓친 것일 수 있으니 "
        "원본에서 확인하세요."
    )


def _empty_talks(transcript: Transcript) -> str:
    sentences = [s.text for s in sentences_from_transcript(transcript)]
    short = []
    for talk in find_talks(sentences):
        chars = sum(len(s) for s in sentences[talk.start : talk.end])
        if chars < MIN_TALK_CHARS:
            short.append(f"{talk.speaker}({chars}자)")
    if not short:
        return ""
    return (
        f"발표 본문이 거의 없는 곳 {len(short)}곳: {_listed(short)} — 사회자 소개 뒤 발표 내용이 받아써지지 않았습니다. "
        "발표 음성이 녹음되지 않았거나 받아쓰기가 놓친 것일 수 있으니 원본을 확인하세요. 요약에는 이 발표 내용이 빠집니다."
    )
