from __future__ import annotations

from enum import Enum


class ProviderKind(str, Enum):
    """요약에 쓸 LLM 공급자."""

    OLLAMA = "ollama"
    OPENAI = "openai"
    GEMINI = "gemini"
    CLAUDE = "claude"
    OPENAI_COMPATIBLE = "openai_compatible"

    @property
    def label(self) -> str:
        return _LABELS[self]

    @property
    def accepts_audio(self) -> bool:
        """음성 파일을 직접 받아 분석할 수 있는 공급자인가 (AI 직접 분석 허용 여부)."""
        return self in _AUDIO_CAPABLE

    @property
    def requires_api_key(self) -> bool:
        return self in _KEY_REQUIRED

    @property
    def uses_base_url(self) -> bool:
        return self in _BASE_URL


_LABELS = {
    ProviderKind.OLLAMA: "Ollama (로컬)",
    ProviderKind.OPENAI: "OpenAI (GPT)",
    ProviderKind.GEMINI: "Google Gemini",
    ProviderKind.CLAUDE: "Anthropic Claude",
    ProviderKind.OPENAI_COMPATIBLE: "OpenAI 호환 서버 (LM Studio·vLLM·OpenRouter 등)",
}

# Claude·Ollama 는 텍스트만 받는다. OpenAI 호환 서버는 서버마다 달라 보장할 수 없으므로 제외한다.
_AUDIO_CAPABLE = frozenset({ProviderKind.OPENAI, ProviderKind.GEMINI})
_KEY_REQUIRED = frozenset({ProviderKind.OPENAI, ProviderKind.GEMINI, ProviderKind.CLAUDE})
_BASE_URL = frozenset({ProviderKind.OLLAMA, ProviderKind.OPENAI_COMPATIBLE})
