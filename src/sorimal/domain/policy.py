"""작업 요청 규칙 — 어떤 입력을 어떤 방식·공급자로 처리할 수 있는가."""
from __future__ import annotations

from pathlib import PurePath
from urllib.parse import urlparse

from .errors import DomainError
from .models import ProcessingMode, SourceType
from .providers import ProviderKind

YOUTUBE_HOSTS = frozenset(
    {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com", "youtu.be", "www.youtu.be"}
)

# 받아쓰기 입력으로 받는 확장자 (faster-whisper 가 PyAV 로 디코드할 수 있는 흔한 형식)
AUDIO_EXTENSIONS = frozenset(
    {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".oga", ".opus", ".flac", ".webm", ".mp4", ".mkv", ".wma", ".amr"}
)


def is_youtube_url(url: str) -> bool:
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return False
    return parsed.scheme in ("http", "https") and (parsed.hostname or "").lower() in YOUTUBE_HOSTS


def ensure_audio_filename(filename: str) -> str:
    """허용 확장자인지 확인하고 소문자 확장자를 돌려준다."""
    suffix = PurePath(filename or "").suffix.lower()
    if suffix not in AUDIO_EXTENSIONS:
        allowed = ", ".join(sorted(AUDIO_EXTENSIONS))
        raise DomainError(f"지원하지 않는 파일 형식입니다({suffix or '확장자 없음'}). 지원 형식: {allowed}")
    return suffix


def validate_job_request(
    *,
    source_type: SourceType,
    mode: ProcessingMode,
    provider: ProviderKind,
    url: str | None,
    rights_confirmed: bool,
) -> None:
    if source_type is SourceType.YOUTUBE:
        if mode is not ProcessingMode.WHISPER:
            raise DomainError("유튜브는 Whisper 받아쓰기 방식만 지원합니다.")
        if not url or not is_youtube_url(url):
            raise DomainError("유튜브 주소(youtube.com 또는 youtu.be)를 입력하세요.")
        if not rights_confirmed:
            raise DomainError("본인 영상이거나 유튜브 이용약관상 허용되는 범위인지 확인해야 진행할 수 있습니다.")
        return

    if mode is ProcessingMode.AI_DIRECT and not provider.accepts_audio:
        raise DomainError(
            f"{provider.label} 은(는) 음성을 직접 받지 못합니다. "
            "Whisper 방식을 고르거나, 설정에서 Gemini·OpenAI 를 선택하세요."
        )
