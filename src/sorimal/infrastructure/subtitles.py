"""WebVTT 자막을 구간 목록으로 읽는다 (유튜브 자막 형식)."""
from __future__ import annotations

import html
import re

from ..domain.models import Segment

_TIME = re.compile(
    r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{3})\s*-->\s*(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{3})"
)
# 블록은 정말 빈 줄로만 나눈다. 유튜브 자동 생성 자막은 시간 줄 바로 아래에 공백 한 칸짜리 줄을 둔다.
_BLOCK_GAP = re.compile(r"\r?\n\r?\n")
_TAG = re.compile(r"<[^>]*>")
_SPACE = re.compile(r"\s+")
_SPEAKER_MARK = re.compile(r"^(?:>>|-)\s*")  # 자동 생성 자막의 화자 바뀜 표시
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"


def _seconds(h: str | None, m: str, s: str, ms: str) -> float:
    return int(h or 0) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def _clean(line: str) -> str:
    return _SPACE.sub(" ", html.unescape(_TAG.sub("", line))).strip()


def _cues(text: str):
    """(시작, 끝, 글 줄들). WEBVTT 머리말·NOTE·STYLE 처럼 시간 줄이 없는 블록은 건너뛴다."""
    for block in _BLOCK_GAP.split(text.replace(_BOM, "")):
        lines = block.strip().splitlines()
        at = next((i for i, line in enumerate(lines) if "-->" in line), None)
        if at is None:
            continue
        m = _TIME.search(lines[at])
        if m:
            start = _seconds(m.group(1), m.group(2), m.group(3), m.group(4))
            end = _seconds(m.group(5), m.group(6), m.group(7), m.group(8))
            yield start, max(start, end), lines[at + 1:]


def parse_vtt(text: str, rolling: bool = False) -> tuple[Segment, ...]:
    """시간 줄(-->) 아래 글을 구간으로 만든다. 서식·낱말 시각 태그와 HTML 엔티티를 벗긴다.

    - 기본(올린 사람 자막): 한 자막의 여러 줄을 한 구간으로 잇고, 바로 앞 구간과 글이 같으면 뺀다.
    - rolling(유튜브 자동 생성 자막): 앞 자막의 줄이 다음 자막 첫 줄로 다시 나오며 한 줄씩 올라간다.
      줄 단위로 보아 바로 앞에 낸 줄과 같은 줄은 빼고 새 줄만 구간으로 낸다. 화자 바뀜 표시(>>)는 지운다.
    """
    out: list[Segment] = []
    last = None
    for start, end, lines in _cues(text):
        if rolling:
            for raw in lines:
                line = _clean(raw)
                if not line or line == last:
                    continue
                last = line
                body = _SPEAKER_MARK.sub("", line).strip()
                if body:
                    out.append(Segment(start, end, body))
            continue
        body = _clean(" ".join(lines))
        if body and not (out and out[-1].text == body):
            out.append(Segment(start, end, body))
    return tuple(out)
