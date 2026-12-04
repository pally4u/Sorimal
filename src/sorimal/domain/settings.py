"""사용자 설정 모델과 기본값."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from .corrections import CorrectionRule
from .errors import DomainError
from .providers import ProviderKind


class WhisperDevice(str, Enum):
    AUTO = "auto"  # GPU(CUDA)가 있으면 GPU, 없으면 CPU
    CPU = "cpu"
    CUDA = "cuda"


class WhisperPreset(str, Enum):
    FAST = "fast"
    BALANCED = "balanced"
    ACCURATE = "accurate"

    @property
    def model_name(self) -> str:
        return _PRESET_MODELS[self]


class WhisperSpeed(str, Enum):
    """받아쓰기 방식. 오디오 배속은 쓰지 않는다(1.5배속에서 문장 묶음 누락을 실측으로 확인)."""

    FAST = "fast"  # 묶음 처리(batch 8) + beam 1 — 실측 약 1.6배 빠름, 차이는 대부분 고유명사 표기
    ACCURATE = "accurate"  # 순차 처리 + beam 5 + 앞 문장 문맥

    @property
    def label(self) -> str:
        return "빠르게" if self is WhisperSpeed.FAST else "정확하게"


_PRESET_MODELS = {
    WhisperPreset.FAST: "small",
    WhisperPreset.BALANCED: "large-v3-turbo",
    WhisperPreset.ACCURATE: "large-v3",
}

DEFAULT_MODELS: dict[ProviderKind, str] = {
    # 4GB GPU 에서 GPU 만으로 도는 추천 모델(사고 모드는 끈다). 큰 GPU 면 qwen3:8b, gemma4:e4b 등으로 바꾼다.
    ProviderKind.OLLAMA: "gemma4:e2b-it-qat",
    ProviderKind.OPENAI: "gpt-5-mini",
    ProviderKind.GEMINI: "gemini-flash-latest",
    ProviderKind.CLAUDE: "claude-opus-5-5",
    ProviderKind.OPENAI_COMPATIBLE: "",
}

# AI 직접 분석에 쓰는 오디오 입력 모델 (비워 두면 요약 모델을 그대로 쓴다)
DEFAULT_AUDIO_MODELS: dict[ProviderKind, str] = {
    ProviderKind.OPENAI: "gpt-audio",
}

DEFAULT_BASE_URLS: dict[ProviderKind, str] = {
    ProviderKind.OLLAMA: "http://localhost:11434",
    ProviderKind.OPENAI_COMPATIBLE: "http://localhost:1234/v1",
}

# 구간 하나의 최대 글자 수(품질 상한). 실제 구간은 주제 경계에서 나뉘고, Ollama 는 num_ctx 로도 제한한다.
# 작은 로컬 모델은 긴 입력에서 가운데 내용을 놓치므로(Lost in the Middle) 더 짧게 잡는다.
DEFAULT_CHUNK_CHARS: dict[ProviderKind, int] = {
    ProviderKind.OLLAMA: 4000,
    ProviderKind.OPENAI_COMPATIBLE: 4000,
}
CLOUD_CHUNK_CHARS = 16000
DEFAULT_EMBEDDING_MODEL = "bge-m3"
MIN_CHUNK_CHARS = 1000
MIN_OLLAMA_NUM_CTX = 2048


@dataclass
class ProviderConfig:
    model: str = ""
    api_key: str = ""
    base_url: str = ""
    audio_model: str = ""


@dataclass
class LlmSettings:
    provider: ProviderKind = ProviderKind.OLLAMA
    providers: dict[ProviderKind, ProviderConfig] = field(default_factory=dict)
    chunk_chars: int | None = None  # None 이면 공급자 기본값
    summary_language: str = "ko"
    ollama_num_ctx: int = 16384  # Ollama 기본 컨텍스트(수천 토큰)로는 긴 원문이 잘린다
    ollama_think: bool = False  # 사고(think) 모드. 켜면 응답이 수 배 느려진다(Gemma 4 e2b 실측 70~128초/건)

    def config(self, kind: ProviderKind | None = None) -> ProviderConfig:
        kind = kind or self.provider
        if kind not in self.providers:
            self.providers[kind] = default_provider_config(kind)
        return self.providers[kind]

    def effective_chunk_chars(self) -> int:
        if self.chunk_chars is not None:
            return self.chunk_chars
        return DEFAULT_CHUNK_CHARS.get(self.provider, CLOUD_CHUNK_CHARS)


AUTO_LANGUAGE = "auto"  # 받아쓰기 언어 자동 감지
DEFAULT_WHISPER_LANGUAGE = "ko"


def normalize_language(value: str | None) -> str:
    """받아쓰기 언어 코드를 정리한다. 빈 값은 기본(ko), 'auto' 는 자동 감지."""
    code = (value or "").strip().lower()
    return code or DEFAULT_WHISPER_LANGUAGE


@dataclass
class WhisperSettings:
    device: WhisperDevice = WhisperDevice.AUTO
    preset: WhisperPreset = WhisperPreset.BALANCED
    language: str = DEFAULT_WHISPER_LANGUAGE  # 'auto' 면 자동 감지. 유튜브 자막 언어 고르기에도 쓴다
    speed: WhisperSpeed = WhisperSpeed.FAST

    @property
    def fixed_language(self) -> str | None:
        """정해 둔 언어 코드. 자동 감지면 None."""
        code = normalize_language(self.language)
        return None if code == AUTO_LANGUAGE else code


@dataclass
class EmbeddingSettings:
    """구간 경계를 찾는 임베딩 모델(Ollama). 없거나 실패하면 쉼·문장 경계로만 나눈다."""

    enabled: bool = True
    model: str = DEFAULT_EMBEDDING_MODEL


@dataclass
class DiarizationSettings:
    hf_token: str = ""


@dataclass
class Settings:
    llm: LlmSettings = field(default_factory=LlmSettings)
    whisper: WhisperSettings = field(default_factory=WhisperSettings)
    diarization: DiarizationSettings = field(default_factory=DiarizationSettings)
    embedding: EmbeddingSettings = field(default_factory=EmbeddingSettings)
    corrections: tuple[CorrectionRule, ...] = ()  # 받아쓰기 교정 사전(틀린 표기 => 바른 표기)
    glossary: tuple[str, ...] = ()  # 내 용어집(바른 표기만). 받아쓰기 힌트와 발음 맞추기에 쓴다

    def validate(self) -> None:
        if self.embedding.enabled and not self.embedding.model.strip():
            raise DomainError("임베딩 모델 이름을 입력하세요(쓰지 않으려면 '임베딩 사용'을 끄세요).")
        if self.llm.chunk_chars is not None and self.llm.chunk_chars < MIN_CHUNK_CHARS:
            raise DomainError(f"나눠 보낼 글자 수는 {MIN_CHUNK_CHARS} 이상이어야 합니다.")
        if self.llm.ollama_num_ctx < MIN_OLLAMA_NUM_CTX:
            raise DomainError(f"Ollama 컨텍스트 길이는 {MIN_OLLAMA_NUM_CTX} 이상이어야 합니다.")
        if not normalize_language(self.whisper.language).isalpha():
            raise DomainError("받아쓰기 언어는 'ko', 'en' 같은 언어 코드나 'auto'(자동 감지)로 입력하세요.")


def default_provider_config(kind: ProviderKind) -> ProviderConfig:
    return ProviderConfig(
        model=DEFAULT_MODELS.get(kind, ""),
        base_url=DEFAULT_BASE_URLS.get(kind, ""),
        audio_model=DEFAULT_AUDIO_MODELS.get(kind, ""),
    )


def default_settings() -> Settings:
    llm = LlmSettings(providers={kind: default_provider_config(kind) for kind in ProviderKind})
    return Settings(llm=llm)
