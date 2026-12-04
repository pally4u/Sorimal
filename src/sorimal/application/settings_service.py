"""설정 조회·변경 유스케이스. 비밀 값(API 키·토큰)은 밖으로 내보내지 않는다."""
from __future__ import annotations

from dataclasses import dataclass, field, replace

from ..domain.corrections import add_rule, format_rules, make_rule, parse_rules
from ..domain.glossary import BASE_GLOSSARY, parse_user_glossary
from ..domain.errors import DomainError
from ..domain.providers import ProviderKind
from ..domain.settings import Settings, WhisperDevice, WhisperPreset, WhisperSpeed, normalize_language
from .errors import LlmError
from .ports import Diarizer, EmbedderFactory, EmbeddingStatus, LlmFactory, SettingsRepository, Transcriber


def mask_secret(value: str) -> str:
    if not value:
        return ""
    return f"…{value[-4:]}" if len(value) >= 8 else "설정됨"


@dataclass
class ProviderView:
    kind: ProviderKind
    label: str
    accepts_audio: bool
    requires_api_key: bool
    uses_base_url: bool
    model: str
    base_url: str
    audio_model: str
    api_key_set: bool
    api_key_hint: str


@dataclass
class SettingsView:
    provider: ProviderKind
    providers: list[ProviderView]
    chunk_chars: int | None
    effective_chunk_chars: int
    summary_language: str
    ollama_num_ctx: int
    ollama_think: bool
    whisper_device: WhisperDevice
    whisper_preset: WhisperPreset
    whisper_model: str
    whisper_language: str
    whisper_speed: WhisperSpeed
    hf_token_set: bool
    hf_token_hint: str
    embedding_enabled: bool
    embedding_model: str
    corrections_text: str
    corrections_count: int
    glossary_text: str
    glossary_count: int
    base_glossary: tuple[str, ...]


@dataclass
class ProviderUpdate:
    """None 은 '그대로 둠'. api_key 에 빈 문자열을 주면 저장된 키를 지운다."""

    model: str | None = None
    base_url: str | None = None
    audio_model: str | None = None
    api_key: str | None = None


@dataclass
class SettingsUpdate:
    provider: ProviderKind | None = None
    providers: dict[ProviderKind, ProviderUpdate] = field(default_factory=dict)
    chunk_chars: int | None = None  # 0 이면 공급자 기본값으로 되돌림
    summary_language: str | None = None
    ollama_num_ctx: int | None = None
    ollama_think: bool | None = None
    whisper_device: WhisperDevice | None = None
    whisper_preset: WhisperPreset | None = None
    whisper_language: str | None = None  # 'auto' 면 자동 감지, 빈 문자열이면 기본(ko)
    whisper_speed: WhisperSpeed | None = None
    hf_token: str | None = None  # 빈 문자열이면 삭제
    embedding_enabled: bool | None = None
    embedding_model: str | None = None
    corrections_text: str | None = None  # 교정 사전 전체(한 줄에 '틀린 표기 => 바른 표기')
    glossary_text: str | None = None  # 내 용어집 전체(바른 표기만, 한 줄에 하나)


@dataclass
class EnvironmentInfo:
    cuda_available: bool
    diarization_available: bool


class SettingsService:
    def __init__(
        self,
        repo: SettingsRepository,
        llm_factory: LlmFactory,
        transcriber: Transcriber,
        diarizer: Diarizer,
        embedders: EmbedderFactory | None = None,
    ) -> None:
        self._repo = repo
        self._llm_factory = llm_factory
        self._transcriber = transcriber
        self._diarizer = diarizer
        self._embedders = embedders

    def view(self) -> SettingsView:
        return _to_view(self._repo.load())

    def update(self, update: SettingsUpdate) -> SettingsView:
        settings = self._repo.load()
        llm = settings.llm
        if update.provider is not None:
            llm.provider = update.provider
        for kind, patch in update.providers.items():
            config = llm.config(kind)
            if patch.model is not None:
                config.model = patch.model.strip()
            if patch.base_url is not None:
                config.base_url = _check_url(patch.base_url.strip())
            if patch.audio_model is not None:
                config.audio_model = patch.audio_model.strip()
            if patch.api_key is not None:
                config.api_key = patch.api_key.strip()
        if update.chunk_chars is not None:
            llm.chunk_chars = None if update.chunk_chars == 0 else update.chunk_chars
        if update.summary_language is not None:
            llm.summary_language = update.summary_language.strip() or "ko"
        if update.ollama_num_ctx is not None:
            llm.ollama_num_ctx = update.ollama_num_ctx
        if update.ollama_think is not None:
            llm.ollama_think = update.ollama_think
        if update.whisper_speed is not None:
            settings.whisper.speed = update.whisper_speed
        if update.embedding_enabled is not None:
            settings.embedding.enabled = update.embedding_enabled
        if update.embedding_model is not None:
            settings.embedding.model = update.embedding_model.strip()
        if update.whisper_device is not None:
            settings.whisper.device = update.whisper_device
        if update.whisper_preset is not None:
            settings.whisper.preset = update.whisper_preset
        if update.whisper_language is not None:
            settings.whisper.language = normalize_language(update.whisper_language)
        if update.hf_token is not None:
            settings.diarization.hf_token = update.hf_token.strip()
        if update.corrections_text is not None:
            settings.corrections = parse_rules(update.corrections_text)
        if update.glossary_text is not None:
            settings.glossary = parse_user_glossary(update.glossary_text)
        settings.validate()
        self._repo.save(settings)
        return _to_view(settings)

    def add_correction(self, wrong: str, right: str) -> SettingsView:
        """교정 후보 화면에서 규칙 하나를 더한다(같은 틀린 표기가 있으면 바른 표기를 바꾼다)."""
        settings = self._repo.load()
        settings.corrections = add_rule(settings.corrections, make_rule(wrong, right))
        self._repo.save(settings)
        return _to_view(settings)

    def environment(self) -> EnvironmentInfo:
        return EnvironmentInfo(
            cuda_available=self._transcriber.cuda_available(),
            diarization_available=self._diarizer.available(),
        )

    def embedding_status(self) -> EmbeddingStatus:
        settings = self._repo.load()
        if self._embedders is None:
            model = settings.embedding.model
            return EmbeddingStatus(model, settings.embedding.enabled, None, "임베딩 구성이 없어 확인하지 못했습니다.", f"ollama pull {model}")
        return self._embedders.status(settings)

    def list_models(self, provider: ProviderKind) -> list[str]:
        settings = self._repo.load()
        models = self._llm_factory.list_models(settings.llm, provider)
        if not models:
            raise LlmError(f"{provider.label} 에서 모델 목록이 0건으로 왔습니다. 주소·키·서버 상태를 확인하세요.")
        return models

    def test_llm(self, provider: ProviderKind) -> str:
        settings = self._repo.load()
        llm = self._llm_factory.text_llm(replace(settings.llm, provider=provider))
        answer = llm.complete("", "연결 확인용 요청입니다. 'OK' 라고만 답하세요.")
        if not answer.strip():
            raise LlmError(f"{provider.label} ({llm.model}) 가 빈 응답을 돌려주었습니다.")
        return answer.strip()[:200]


def _check_url(url: str) -> str:
    if url and not url.startswith(("http://", "https://")):
        raise DomainError("서버 주소는 http:// 또는 https:// 로 시작해야 합니다.")
    return url


def _to_view(settings: Settings) -> SettingsView:
    llm = settings.llm
    providers = []
    for kind in ProviderKind:
        config = llm.config(kind)
        providers.append(
            ProviderView(
                kind=kind,
                label=kind.label,
                accepts_audio=kind.accepts_audio,
                requires_api_key=kind.requires_api_key,
                uses_base_url=kind.uses_base_url,
                model=config.model,
                base_url=config.base_url,
                audio_model=config.audio_model,
                api_key_set=bool(config.api_key),
                api_key_hint=mask_secret(config.api_key),
            )
        )
    return SettingsView(
        provider=llm.provider,
        providers=providers,
        chunk_chars=llm.chunk_chars,
        effective_chunk_chars=llm.effective_chunk_chars(),
        summary_language=llm.summary_language,
        ollama_num_ctx=llm.ollama_num_ctx,
        ollama_think=llm.ollama_think,
        whisper_device=settings.whisper.device,
        whisper_preset=settings.whisper.preset,
        whisper_model=settings.whisper.preset.model_name,
        whisper_language=settings.whisper.language,
        whisper_speed=settings.whisper.speed,
        hf_token_set=bool(settings.diarization.hf_token),
        hf_token_hint=mask_secret(settings.diarization.hf_token),
        embedding_enabled=settings.embedding.enabled,
        embedding_model=settings.embedding.model,
        corrections_text=format_rules(settings.corrections),
        corrections_count=len(settings.corrections),
        glossary_text="\n".join(settings.glossary),
        glossary_count=len(settings.glossary),
        base_glossary=tuple(t.term for t in BASE_GLOSSARY),
    )
