from __future__ import annotations

import logging
import tempfile
import time
from pathlib import Path

from ...application.errors import LlmError
from ...domain.providers import ProviderKind
from ..audio import mime_type, to_wav_16k_mono
from .base import call_llm

log = logging.getLogger(__name__)

# Gemini 가 오디오로 받는다고 문서화한 형식. 그 밖의 형식은 WAV 로 바꿔 올린다.
_GEMINI_AUDIO = {".wav", ".mp3", ".aac", ".ogg", ".flac", ".aiff", ".aif"}
_UPLOAD_WAIT_SECONDS = 300


class GeminiLlm:
    provider = ProviderKind.GEMINI

    def __init__(self, model: str, api_key: str, audio_model: str = "", client=None) -> None:
        from google import genai

        self.model = model
        self._audio_model = audio_model or model
        self._client = client or genai.Client(api_key=api_key)

    def complete(self, system: str, prompt: str) -> str:
        return call_llm(self.provider, self.model, lambda: self._generate(self.model, system, prompt))

    def complete_json(self, system: str, prompt: str, schema: dict) -> str:
        return call_llm(self.provider, self.model, lambda: self._generate(self.model, system, prompt, json_mode=True))

    def analyze_audio(self, audio: Path, system: str, prompt: str) -> str:
        def run() -> str:
            with tempfile.TemporaryDirectory() as tmp:
                path = audio if audio.suffix.lower() in _GEMINI_AUDIO else to_wav_16k_mono(audio, Path(tmp) / "input.wav")
                uploaded = self._client.files.upload(file=str(path), config={"mime_type": mime_type(path)})
            try:
                uploaded = self._wait_active(uploaded)
                return self._generate(self._audio_model, system, [prompt, uploaded])
            finally:
                try:
                    self._client.files.delete(name=uploaded.name)
                except Exception:  # noqa: BLE001 — 업로드 파일은 48시간 뒤 자동 삭제된다
                    log.warning("Gemini 업로드 파일 삭제 실패: %s", uploaded.name, exc_info=True)

        return call_llm(self.provider, self._audio_model, run)

    def list_models(self) -> list[str]:
        def run() -> list[str]:
            names = []
            for m in self._client.models.list():
                actions = getattr(m, "supported_actions", None) or []
                if "generateContent" in actions:
                    names.append(m.name.removeprefix("models/"))
            return sorted(names)

        return call_llm(self.provider, self.model, run)

    def _generate(self, model: str, system: str, contents, json_mode: bool = False) -> str:
        from google.genai import types

        params: dict = {}
        if system:
            params["system_instruction"] = system
        if json_mode:
            params["response_mime_type"] = "application/json"
        config = types.GenerateContentConfig(**params) if params else None
        response = self._client.models.generate_content(model=model, contents=contents, config=config)
        text = response.text
        if not text:
            reason = None
            if getattr(response, "candidates", None):
                reason = getattr(response.candidates[0], "finish_reason", None)
            feedback = getattr(response, "prompt_feedback", None)
            raise LlmError(f"Gemini 가 빈 응답을 돌려주었습니다 (finish_reason={reason}, prompt_feedback={feedback}).")
        return text.strip()

    def _wait_active(self, uploaded):
        deadline = time.monotonic() + _UPLOAD_WAIT_SECONDS
        while _state(uploaded) == "PROCESSING":
            if time.monotonic() > deadline:
                raise LlmError("Gemini 에 올린 음성 파일 처리가 5분 안에 끝나지 않았습니다.")
            time.sleep(2)
            uploaded = self._client.files.get(name=uploaded.name)
        if _state(uploaded) == "FAILED":
            raise LlmError("Gemini 가 올린 음성 파일을 처리하지 못했습니다(state=FAILED).")
        return uploaded


def _state(uploaded) -> str:
    state = getattr(uploaded, "state", None)
    return getattr(state, "name", str(state or ""))
