from __future__ import annotations

from ...domain.providers import ProviderKind
from .base import call_llm, strip_thinking


class OllamaLlm:
    provider = ProviderKind.OLLAMA

    def __init__(self, model: str, host: str, num_ctx: int, think: bool = False, client=None) -> None:
        import ollama

        self.model = model
        self._num_ctx = num_ctx
        self._think = think
        self._client = client or ollama.Client(host=host or None)

    def complete(self, system: str, prompt: str) -> str:
        return self._chat(system, prompt, None)

    def complete_json(self, system: str, prompt: str, schema: dict) -> str:
        # format=스키마 로 출력 문법을 강제한다. 구조화 출력은 temperature 0 이 안정적이다.
        return self._chat(system, prompt, schema)

    def _chat(self, system: str, prompt: str, schema: dict | None) -> str:
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        # num_ctx 를 넘기지 않으면 Ollama 기본 컨텍스트(수천 토큰)에서 긴 원문이 소리 없이 잘린다.
        options: dict = {"num_ctx": self._num_ctx}
        kwargs: dict = {"think": self._think}
        if schema is not None:
            options["temperature"] = 0
            kwargs["format"] = schema

        def run() -> str:
            response = self._client.chat(model=self.model, messages=messages, options=options, **kwargs)
            return strip_thinking(response.message.content)

        return call_llm(self.provider, self.model, run)

    def list_models(self) -> list[str]:
        return call_llm(self.provider, self.model, lambda: sorted(m.model for m in self._client.list().models))
