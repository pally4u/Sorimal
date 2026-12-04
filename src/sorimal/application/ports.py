"""응용 계층이 바깥(인프라)에 요구하는 인터페이스."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from ..domain.eta import StageSample
from ..domain.models import CaptionSource, Job, Segment, SpeakerTurn, Transcript
from ..domain.providers import ProviderKind
from ..domain.settings import LlmSettings, Settings, WhisperDevice, WhisperSpeed


class ProgressCallback(Protocol):
    def __call__(self, fraction: float, message: str | None = None) -> None: ...


@dataclass(frozen=True)
class VideoInfo:
    """영상 정보(제목·설명·챕터 제목). 받아쓰기 용어 힌트를 뽑는 데 쓴다."""

    title: str | None = None
    description: str | None = None
    chapters: tuple[str, ...] = ()


@dataclass(frozen=True)
class DownloadedAudio:
    path: Path
    title: str | None = None
    description: str | None = None
    chapters: tuple[str, ...] = ()
    duration: float | None = None  # 영상 길이(초). 모르면 None


@dataclass(frozen=True)
class CaptionLookup:
    """유튜브 자막 확인 결과. segments 가 있으면 받아쓰기 대신 쓴다."""

    info: VideoInfo
    duration: float | None = None
    language: str | None = None  # 고른 자막 언어. 맞는 자막이 없으면 None
    source: CaptionSource | None = None  # 고른 자막의 출처(올린 사람 / 자동 생성)
    segments: tuple[Segment, ...] = ()
    languages: tuple[str, ...] = ()  # 올린 사람이 만든 자막 언어 전부
    auto_languages: tuple[str, ...] = ()  # 자동 생성 자막의 원래 언어 트랙(번역 트랙 제외)


class AudioDownloader(Protocol):
    def download(self, url: str, workdir: Path, progress: ProgressCallback) -> DownloadedAudio: ...

    def captions(self, url: str, language: str | None) -> CaptionLookup:
        """오디오는 받지 않고 영상 정보와, 영상 언어에 맞는 자막(올린 사람 → 자동 생성 원래 언어)을 가져온다."""
        ...

    def info(self, url: str) -> VideoInfo:
        """오디오는 받지 않고 영상 정보만 가져온다."""
        ...


@dataclass(frozen=True)
class TranscribeOptions:
    model: str
    device: WhisperDevice
    language: str | None = None
    speed: WhisperSpeed = WhisperSpeed.FAST
    hotwords: tuple[str, ...] = ()  # 앞쪽이 중요한 용어. 받아쓰기 모델의 프롬프트 한도를 넘으면 뒤쪽을 뺀다


@dataclass
class TranscriptionResult:
    transcript: Transcript
    engine: str  # 예: "faster-whisper large-v3-turbo / cuda int8_float16"
    warnings: list[str] = field(default_factory=list)


class Transcriber(Protocol):
    def transcribe(self, audio: Path, options: TranscribeOptions, progress: ProgressCallback) -> TranscriptionResult: ...

    def cuda_available(self) -> bool: ...

    def release(self) -> None:
        """받아쓰기 모델을 메모리(VRAM)에서 내린다. 요약 모델(Ollama)이 GPU 를 온전히 쓰게 한다."""
        ...


class Diarizer(Protocol):
    def available(self) -> bool: ...

    def diarize(self, audio: Path, hf_token: str, num_speakers: int | None) -> list[SpeakerTurn]: ...


class TextLlm(Protocol):
    provider: ProviderKind
    model: str

    def complete(self, system: str, prompt: str) -> str: ...

    def complete_json(self, system: str, prompt: str, schema: dict) -> str:
        """JSON 하나를 돌려받는다. 지원하는 공급자는 구조화 출력(스키마·JSON 모드)을 쓰고,
        나머지는 프롬프트 지시만 따른다. 해석·검증은 호출한 쪽이 한다."""
        ...


class Embedder(Protocol):
    model: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


@dataclass(frozen=True)
class EmbeddingStatus:
    model: str
    enabled: bool
    installed: bool | None  # None = 확인 불가(서버에 연결하지 못함)
    message: str
    install_command: str


class EmbedderFactory(Protocol):
    def embedder(self, settings: Settings) -> Embedder | None:
        """임베딩을 끈 설정이면 None."""
        ...

    def status(self, settings: Settings) -> EmbeddingStatus: ...


class AudioLlm(Protocol):
    provider: ProviderKind
    model: str

    def analyze_audio(self, audio: Path, system: str, prompt: str) -> str: ...


class LlmFactory(Protocol):
    def text_llm(self, settings: LlmSettings) -> TextLlm: ...

    def audio_llm(self, settings: LlmSettings) -> AudioLlm: ...

    def list_models(self, settings: LlmSettings, provider: ProviderKind) -> list[str]: ...


class SettingsRepository(Protocol):
    def load(self) -> Settings: ...

    def save(self, settings: Settings) -> None: ...


class JobRepository(Protocol):
    def add(self, job: Job) -> None: ...

    def get(self, job_id: str) -> Job | None: ...

    def list(self) -> list[Job]: ...


class ResultStore(Protocol):
    def new_upload_path(self, suffix: str) -> Path: ...

    def workdir(self, job_id: str) -> Path: ...

    def save_outputs(self, job: Job) -> None: ...

    def output_path(self, job_id: str, kind: str) -> Path | None: ...

    def cleanup_workdir(self, job_id: str) -> None: ...


class SpeedHistory(Protocol):
    """이 PC 에서 끝낸 작업의 단계별 속도 기록(예상 시간 계산용)."""

    def load(self) -> list[StageSample]: ...

    def add(self, samples: list[StageSample]) -> None: ...


class TaskRunner(Protocol):
    """작업을 백그라운드로 실행한다(테스트에서는 즉시 실행)."""

    def submit(self, fn, /, *args) -> object: ...
