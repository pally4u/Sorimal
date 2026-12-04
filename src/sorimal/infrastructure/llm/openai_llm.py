from __future__ import annotations

import base64
import tempfile
from pathlib import Path

from ...application.errors import LlmError
from ...domain.providers import ProviderKind
from ..audio import to_wav_16k_mono
from .base import call_llm, strip_thinking


class OpenAILlm:
    """OpenAI 및 OpenAI 호환 서버(LM Studio·vLLM·OpenRouter 등) — Chat Completions API."""

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str = "",
        audio_model: str = "",
        provider: ProviderKind = ProviderKind.OPENAI,
        client=None,
    ) -> None:
        import openai

        self.provider = provider
        self.model = model
        self._audio_model = audio_model or model
        # 로컬 호환 서버는 키가 없어도 되지만 SDK 는 빈 키를 거부하므로 자리값을 넣는다.
        self._client = client or openai.OpenAI(api_key=api_key or "not-needed", base_url=base_url or None)

    def complete(self, system: str, prompt: str) -> str:
        return self._chat(system, prompt, json_mode=False)

    def complete_json(self, system: str, prompt: str, schema: dict) -> str:
        # 공식 OpenAI 는 JSON 모드를 쓴다. 호환 서버는 지원이 제각각이라 프롬프트 지시만 따른다.
        return self._chat(system, prompt, json_mode=self.provider is ProviderKind.OPENAI)

    def _chat(self, system: str, prompt: str, json_mode: bool) -> str:
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        extra = {"response_format": {"type": "json_object"}} if json_mode else {}

        def run() -> str:
            response = self._client.chat.completions.create(model=self.model, messages=messages, **extra)
            choice = response.choices[0]
            if choice.finish_reason == "length":
                raise LlmError(f"{self.provider.label} 응답이 최대 길이에서 잘렸습니다. 나눠 보낼 글자 수를 줄여 보세요.")
            return strip_thinking(choice.message.content)

        return call_llm(self.provider, self.model, run)

    def analyze_audio(self, audio: Path, system: str, prompt: str) -> str:
        """오디오 입력 모델(gpt-audio 등)에 음성을 직접 보낸다. 입력 형식은 wav·mp3 만 허용된다."""

        def run() -> str:
            with tempfile.TemporaryDirectory() as tmp:
                if audio.suffix.lower() == ".mp3":
                    data, fmt = audio.read_bytes(), "mp3"
                else:
                    data, fmt = to_wav_16k_mono(audio, Path(tmp) / "input.wav").read_bytes(), "wav"
            messages = ([{"role": "system", "content": system}] if system else []) + [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "input_audio", "input_audio": {"data": base64.b64encode(data).decode(), "format": fmt}},
                    ],
                }
            ]
            response = self._client.chat.completions.create(model=self._audio_model, messages=messages)
            return strip_thinking(response.choices[0].message.content)

        return call_llm(self.provider, self._audio_model, run)

    def list_models(self) -> list[str]:
        return call_llm(self.provider, self.model, lambda: sorted(m.id for m in self._client.models.list()))
