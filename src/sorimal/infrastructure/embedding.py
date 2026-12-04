"""Ollama 임베딩(bge-m3 등). 구간 경계를 찾는 데만 쓴다."""
from __future__ import annotations

from ..application.errors import EmbeddingError
from ..application.ports import EmbeddingStatus
from ..domain.providers import ProviderKind
from ..domain.settings import Settings

EMBED_BATCH = 64
_SIZE_HINTS = {"bge-m3": "약 1.2GB"}


def install_command(model: str) -> str:
    return f"ollama pull {model}"


def _client(host: str):
    import ollama

    return ollama.Client(host=host or None)


class OllamaEmbedder:
    def __init__(self, model: str, host: str, client=None) -> None:
        self.model = model
        self._client = client or _client(host)

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), EMBED_BATCH):
            batch = texts[start : start + EMBED_BATCH]
            last = start + EMBED_BATCH >= len(texts)
            try:
                # 마지막 묶음에서 keep_alive=0 으로 임베딩 모델을 바로 내린다. 4GB GPU 에서 요약 모델이 VRAM 을 온전히 쓰게 한다.
                response = self._client.embed(model=self.model, input=batch, keep_alive=0 if last else None)
            except Exception as exc:  # noqa: BLE001 — 연결·모델 없음 등은 모두 대체 경로로 보낸다
                raise EmbeddingError(_describe(self.model, exc)) from exc
            got = list(response.embeddings or [])
            if len(got) != len(batch):
                raise EmbeddingError(f"임베딩 결과 수({len(got)})가 요청 수({len(batch)})와 다릅니다.")
            vectors.extend([list(v) for v in got])
        return vectors


def _describe(model: str, exc: Exception) -> str:
    if getattr(exc, "status_code", None) == 404:
        return f"임베딩 모델 '{model}' 이 설치되어 있지 않습니다. `{install_command(model)}` 로 받으세요."
    return f"임베딩 모델 '{model}' 호출 실패: {type(exc).__name__}: {exc}"


class OllamaEmbedderFactory:
    def __init__(self, client_factory=_client) -> None:
        self._client_factory = client_factory

    def embedder(self, settings: Settings) -> OllamaEmbedder | None:
        if not settings.embedding.enabled:
            return None
        host = settings.llm.config(ProviderKind.OLLAMA).base_url
        return OllamaEmbedder(settings.embedding.model, host, client=self._client_factory(host))

    def status(self, settings: Settings) -> EmbeddingStatus:
        model = settings.embedding.model.strip()
        command = install_command(model)
        if not settings.embedding.enabled:
            return EmbeddingStatus(model, False, None, "임베딩을 쓰지 않습니다. 구간은 쉼·문장 경계로만 나눕니다.", command)
        host = settings.llm.config(ProviderKind.OLLAMA).base_url
        try:
            self._client_factory(host).show(model)
        except Exception as exc:  # noqa: BLE001
            if getattr(exc, "status_code", None) == 404:
                size = _SIZE_HINTS.get(model.split(":")[0])
                tail = f"(내려받기 {size})" if size else ""
                return EmbeddingStatus(
                    model, True, False, f"'{model}' 이 Ollama 에 설치되어 있지 않습니다. 아래 명령으로 받으세요{tail}.", command
                )
            return EmbeddingStatus(
                model,
                True,
                None,
                f"Ollama 서버({host or '기본 주소'})에 연결하지 못해 확인하지 못했습니다: {type(exc).__name__}. "
                "Ollama 를 실행했는지 확인하세요.",
                command,
            )
        return EmbeddingStatus(model, True, True, f"'{model}' 이 설치되어 있습니다.", command)
