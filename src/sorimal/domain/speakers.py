"""화자 구분 결과(구간별 화자)를 받아쓰기 구간에 배정하는 규칙."""
from __future__ import annotations

from collections.abc import Iterable, Sequence

from .models import Segment, SpeakerTurn


def assign_speakers(segments: Sequence[Segment], turns: Iterable[SpeakerTurn]) -> tuple[Segment, ...]:
    """각 받아쓰기 구간에 가장 많이 겹치는 화자를 붙인다.

    겹치는 화자가 없으면 시간상 가장 가까운 화자를 붙인다. 화자 이름은 처음 등장한 순서대로
    "화자 1", "화자 2" … 로 바꾼다. turns 가 비어 있으면 구간을 그대로 돌려준다.
    """
    turn_list = sorted(turns, key=lambda t: t.start)
    if not turn_list:
        return tuple(segments)

    labelled: list[tuple[Segment, str]] = []
    for seg in segments:
        overlap: dict[str, float] = {}
        for turn in turn_list:
            amount = min(seg.end, turn.end) - max(seg.start, turn.start)
            if amount > 0:
                overlap[turn.speaker] = overlap.get(turn.speaker, 0.0) + amount
        if overlap:
            raw = max(overlap.items(), key=lambda kv: kv[1])[0]
        else:
            mid = (seg.start + seg.end) / 2
            raw = min(turn_list, key=lambda t: _distance(mid, t)).speaker
        labelled.append((seg, raw))

    names: dict[str, str] = {}
    result: list[Segment] = []
    for seg, raw in labelled:
        if raw not in names:
            names[raw] = f"화자 {len(names) + 1}"
        result.append(Segment(seg.start, seg.end, seg.text, names[raw]))
    return tuple(result)


def _distance(point: float, turn: SpeakerTurn) -> float:
    if turn.start <= point <= turn.end:
        return 0.0
    return min(abs(point - turn.start), abs(point - turn.end))
