from __future__ import annotations

from ...application.errors import LlmError
from ...domain.providers import ProviderKind
from .base import call_llm

MAX_TOKENS = 16000
# 서버 측 거절 대체(fallbacks="default")를 지원하는 모델. 그 밖의 모델에 넘기면 400 이 난다.
FALLBACK_MODELS = frozenset(
    {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}
)
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class ClaudeLlm:
    """Anthropic Claude — 텍스트 요약 전용(Claude API 는 오디오 입력을 받지 않는다)."""

    provider = ProviderKind.CLAUDE

    def __init__(self, model: str, api_key: str, client=None) -> None:
        import anthropic

        self.model = model
        self._client = client or anthropic.Anthropic(api_key=api_key)

    def complete(self, system: str, prompt: str) -> str:
        def run() -> str:
            params = {
                "model": self.model,
                "max_tokens": MAX_TOKENS,
                "messages": [{"role": "user", "content": prompt}],
            }
            if system:
                params["system"] = system
            if self.model in FALLBACK_MODELS:
                response = self._client.beta.messages.create(**params, betas=[FALLBACK_BETA], fallbacks="default")
            else:
                response = self._client.messages.create(**params)

            if response.stop_reason == "refusal":
                details = getattr(response, "stop_details", None)
                category = getattr(details, "category", None)
                raise LlmError(f"Claude 가 이 요청을 거절했습니다 (category={category}).")
            if response.stop_reason == "max_tokens":
                raise LlmError("Claude 응답이 최대 길이에서 잘렸습니다. 나눠 보낼 글자 수를 줄여 보세요.")
            return "".join(block.text for block in response.content if block.type == "text").strip()

        return call_llm(self.provider, self.model, run)

    def complete_json(self, system: str, prompt: str, schema: dict) -> str:
        # 형식은 프롬프트의 JSON 예시로 지시하고, 해석·검증은 응용 계층이 한다.
        return self.complete(system, prompt)

    def list_models(self) -> list[str]:
        return call_llm(self.provider, self.model, lambda: sorted(m.id for m in self._client.models.list()))
