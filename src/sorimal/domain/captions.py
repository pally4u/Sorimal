"""유튜브 자막 고르기 — 받아쓰기 대신 쓸 자막을 정한다.

1. 올린 사람이 만든 자막 중 영상 언어에 맞는 것.
2. 없으면 유튜브 자동 생성 자막 중 원래 언어 트랙(-orig). 번역 트랙은 쓰지 않는다.
다른 언어 자막만 있으면 번역일 수 있어 쓰지 않는다(원문 요약이 번역의 번역이 된다).
"""
from __future__ import annotations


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
