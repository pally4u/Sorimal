"""유튜브 자막 고르기 — 받아쓰기 대신 쓸 자막을 정한다.

1. 올린 사람이 만든 자막 중 영상 언어에 맞는 것.
2. 없으면 유튜브 자동 생성 자막 중 원래 언어 트랙(-orig). 번역 트랙은 쓰지 않는다.
다른 언어 자막만 있으면 번역일 수 있어 쓰지 않는다(원문 요약이 번역의 번역이 된다).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .models import Segment


def _base(code: str) -> str:
    return code.strip().lower().replace("_", "-").split("-")[0]


def pick_caption_language(available: tuple[str, ...], preferred: tuple[str | None, ...]) -> str | None:
    """쓸 자막 언어 코드. 없으면 None.

    - preferred(설정한 받아쓰기 언어, 영상 언어) 중 앞의 것부터, 기본 코드가 같은 자막을 고른다(ko = ko-KR).
      같은 기본 코드가 여럿이면 정확히 같은 코드 → 짧은 코드 순.
    - 원하는 언어를 하나도 모르면 자막이 하나뿐일 때만 그것을 쓴다.
    """
    tracks = [code for code in available if code and code.strip()]
    wanted = [_base(p) for p in preferred if p and p.strip()]
    for want in (p.strip().lower().replace("_", "-") for p in preferred if p and p.strip()):
        same = [code for code in tracks if _base(code) == _base(want)]
        if same:
            return sorted(same, key=lambda c: (c.lower().replace("_", "-") != want, len(c), c))[0]
    if not wanted and len(tracks) == 1:
        return tracks[0]
    return None


ORIGINAL_SUFFIX = "-orig"  # yt-dlp 가 자동 생성 자막의 원래 언어 트랙에 붙이는 표시


def pick_auto_caption_language(original_languages: tuple[str, ...], setting_language: str | None) -> str | None:
    """자동 생성 자막의 원래 언어 트랙 중 쓸 언어. 없으면 None.

    받아쓰기 언어를 설정했으면 그 언어 트랙만, 설정이 자동이면 원래 언어 트랙이 하나뿐일 때만 쓴다
    (여럿이면 어느 것이 영상의 말인지 알 수 없다). 유튜브의 영상 언어(info["language"])로 고르지 않는다 —
    한국어로 말하는 영상이 en-US 로 표시된 실례가 있다(L-20261204-pally4u-7).
    """
    tracks = tuple(code for code in original_languages if code and code.strip())
    if setting_language and setting_language.strip():
        return pick_caption_language(tracks, (setting_language,))
    return tracks[0] if len(tracks) == 1 else None


# ---------- 자막 원문 정리 ----------
# 유튜브 자막은 2~3초 조각(한 줄 13~16자)으로 와서 원문 줄의 60~70% 가 문장 중간에서 끊긴다(실측 두 영상).
# 소리 표시([음악]·[웃음])와 다른 문자의 잡음(태국 문자 'เฮ' 등)도 섞인다. 말이 아니므로 빼고 조각을 문장으로 잇는다.

MERGE_GAP_SECONDS = 2.0  # 조각 사이가 이만큼 비면 문장이 끝난 것으로 본다
MAX_MERGED_CHARS = 300  # 문장 끝 표시 없이 이어지는 말은 이 길이에서 끊는다

_SOUND_TAG = re.compile(r"\[[^\[\]\n]{1,20}\]")
_SENTENCE_END = re.compile(r"[.?!…。？！][\"'”’)\]]*$")
_SPACES = re.compile(r"\s+")


@dataclass(frozen=True)
class TidyResult:
    segments: tuple[Segment, ...]
    sound_tags: int  # 뺀 소리 표시 수
    noise_tokens: int  # 뺀 다른 문자 잡음 낱말 수
    pieces: int  # 정리 전 조각 수(빈 조각 제외)


def _allowed_letter(ch: str) -> bool:
    code = ord(ch)
    return (
        code < 0x250  # 라틴(악센트 포함)
        or 0xAC00 <= code <= 0xD7A3 or 0x1100 <= code <= 0x11FF or 0x3130 <= code <= 0x318F  # 한글
        or 0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF  # 한자
        or 0x3040 <= code <= 0x30FF  # 가나
    )


def _is_noise(token: str) -> bool:
    letters = [ch for ch in token if ch.isalpha()]
    return bool(letters) and not any(_allowed_letter(ch) for ch in letters)


def _clean_piece(text: str) -> tuple[str, int, int]:
    tags = len(_SOUND_TAG.findall(text))
    words = _SOUND_TAG.sub(" ", text).split()
    kept = [w for w in words if not _is_noise(w)]
    return " ".join(kept), tags, len(words) - len(kept)


def tidy_caption_segments(segments: tuple[Segment, ...]) -> TidyResult:
    """소리 표시·다른 문자 잡음을 빼고, 조각을 문장 단위로 잇는다.

    문장 끝 표시(. ? ! …)가 나오거나, 다음 조각까지 MERGE_GAP_SECONDS 이상 비거나, MAX_MERGED_CHARS 를 넘으면 끊는다.
    시각은 첫 조각의 시작~마지막 조각의 끝. 화자 표시가 있는 조각은 화자가 바뀌는 곳에서도 끊는다.
    """
    out: list[Segment] = []
    tags = noise = pieces = 0
    buffer: list[str] = []
    start = end = 0.0
    speaker = None

    def flush() -> None:
        nonlocal buffer
        if buffer:
            out.append(Segment(start, end, _SPACES.sub(" ", " ".join(buffer)).strip(), speaker))
        buffer = []

    for seg in segments:
        if not seg.text.strip():
            continue
        pieces += 1
        text, t, n = _clean_piece(seg.text)
        tags += t
        noise += n
        if not text:
            continue
        if buffer and (seg.speaker != speaker or seg.start - end >= MERGE_GAP_SECONDS):
            flush()
        if not buffer:
            start, speaker = seg.start, seg.speaker
        buffer.append(text)
        end = max(end, seg.end) if buffer[:-1] else seg.end
        joined = " ".join(buffer)
        if _SENTENCE_END.search(text) or len(joined) >= MAX_MERGED_CHARS:
            flush()
    flush()
    return TidyResult(tuple(out), tags, noise, pieces)
