from __future__ import annotations

from ...application.errors import LlmConfigError
from ...domain.providers import ProviderKind
from ...domain.settings import LlmSettings, ProviderConfig


class SdkLlmFactory:
    """설정에 따라 공급자 어댑터를 만든다. SDK 는 쓰는 순간에만 불러온다."""

    def text_llm(self, settings: LlmSettings):
        return self._build(settings.provider, settings.config(), settings)

    def audio_llm(self, settings: LlmSettings):
        kind = settings.provider
        if not kind.accepts_audio:
            raise LlmConfigError(f"{kind.label} 은(는) 음성을 직접 받지 못합니다.")
        return self._build(kind, settings.config(), settings)

    def list_models(self, settings: LlmSettings, provider: ProviderKind) -> list[str]:
        return self._build(provider, settings.config(provider), settings, require_model=False).list_models()

    def _build(self, kind: ProviderKind, config: ProviderConfig, settings: LlmSettings, require_model: bool = True):
        if kind.requires_api_key and not config.api_key:
            raise LlmConfigError(f"{kind.label} API 키가 등록되어 있지 않습니다. 설정에서 등록하세요.")
        if require_model and not config.model.strip():
            raise LlmConfigError(f"{kind.label} 에서 쓸 모델 이름을 설정에서 입력하세요.")
        if kind is ProviderKind.OLLAMA:
            from .ollama_llm import OllamaLlm

            return OllamaLlm(config.model, config.base_url, settings.ollama_num_ctx, think=settings.ollama_think)
        if kind is ProviderKind.GEMINI:
            from .gemini_llm import GeminiLlm

            return GeminiLlm(config.model, config.api_key, config.audio_model)
        if kind is ProviderKind.CLAUDE:
            from .claude_llm import ClaudeLlm

            return ClaudeLlm(config.model, config.api_key)
        if kind in (ProviderKind.OPENAI, ProviderKind.OPENAI_COMPATIBLE):
            from .openai_llm import OpenAILlm

            if kind is ProviderKind.OPENAI_COMPATIBLE and not config.base_url:
                raise LlmConfigError("OpenAI 호환 서버 주소(base URL)를 설정에서 입력하세요.")
            base_url = config.base_url if kind is ProviderKind.OPENAI_COMPATIBLE else ""
            return OpenAILlm(config.model, config.api_key, base_url, config.audio_model, provider=kind)
        raise LlmConfigError(f"지원하지 않는 공급자입니다: {kind}")
