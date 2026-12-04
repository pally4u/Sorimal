"""v0.2 인프라: JSON 출력·사고 끔·임베딩·Whisper 받아쓰기 방식·설정 저장."""
from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest

from sorimal.application.errors import EmbeddingError
from sorimal.application.ports import TranscribeOptions
from sorimal.domain.models import Job, ProcessingMode, SourceType, Summary, Transcript, Segment
from sorimal.domain.document import DocumentType
from sorimal.domain.settings import WhisperDevice, WhisperSpeed, default_settings
from sorimal.infrastructure.embedding import EMBED_BATCH, OllamaEmbedder, OllamaEmbedderFactory
from sorimal.infrastructure.llm.factory import SdkLlmFactory
from sorimal.infrastructure.llm.gemini_llm import GeminiLlm
from sorimal.infrastructure.llm.ollama_llm import OllamaLlm
from sorimal.infrastructure.llm.openai_llm import OpenAILlm
from sorimal.infrastructure.storage import FileResultStore, JsonSettingsRepository
from sorimal.infrastructure.whisper import FasterWhisperTranscriber

SCHEMA = {"type": "object", "properties": {"title": {"type": "string"}}, "required": ["title"]}


class _OllamaClient:
    def __init__(self):
        self.calls = []

    def chat(self, **kw):
        self.calls.append(kw)
        return SimpleNamespace(message=SimpleNamespace(content='{"title": "t"}'))


class TestStructuredOutput:
    def test_Ollama_는_스키마와_temperature_0_사고_끔(self):
        client = _OllamaClient()
        llm = OllamaLlm("gemma4:e2b-it-qat", "", 16384, client=client)
        assert llm.complete_json("sys", "q", SCHEMA) == '{"title": "t"}'
        kw = client.calls[0]
        assert kw["format"] == SCHEMA and kw["options"] == {"num_ctx": 16384, "temperature": 0}
        assert kw["think"] is False
        llm.complete("sys", "q")
        assert "format" not in client.calls[1] and client.calls[1]["think"] is False

    def test_사고_모드_설정을_넘긴다(self):
        s = default_settings()
        s.llm.ollama_think = True
        llm = SdkLlmFactory().text_llm(s.llm)
        assert llm._think is True and llm.model == "gemma4:e2b-it-qat"

    def test_OpenAI_공식만_JSON_모드(self):
        calls = []
        completions = SimpleNamespace(
            create=lambda **kw: calls.append(kw)
            or SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="{}"))])
        )
        client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
        from sorimal.domain.providers import ProviderKind

        OpenAILlm("gpt", "k", client=client).complete_json("s", "q", SCHEMA)
        OpenAILlm("local", "", "http://x/v1", provider=ProviderKind.OPENAI_COMPATIBLE, client=client).complete_json(
            "s", "q", SCHEMA
        )
        assert calls[0]["response_format"] == {"type": "json_object"}
        assert "response_format" not in calls[1]

    def test_Gemini_는_JSON_MIME(self):
        seen = {}
        client = SimpleNamespace(
            models=SimpleNamespace(generate_content=lambda **kw: seen.update(kw) or SimpleNamespace(text="{}"))
        )
        GeminiLlm("g", "k", client=client).complete_json("sys", "q", SCHEMA)
        assert seen["config"].response_mime_type == "application/json"
        assert seen["config"].system_instruction == "sys"


# ---------- 임베딩 ----------
class _EmbedClient:
    def __init__(self, show_error: Exception | None = None, embed_error: Exception | None = None):
        self.calls = []
        self.show_error = show_error
        self.embed_error = embed_error

    def embed(self, model, input, keep_alive=None):
        if self.embed_error:
            raise self.embed_error
        self.calls.append((model, len(input), keep_alive))
        return SimpleNamespace(embeddings=[[float(len(t)), 1.0] for t in input])

    def show(self, model):
        if self.show_error:
            raise self.show_error
        return SimpleNamespace()


class _NotFound(Exception):
    status_code = 404


class TestEmbedding:
    def test_묶어_보내고_마지막에_모델을_내린다(self):
        client = _EmbedClient()
        vectors = OllamaEmbedder("bge-m3", "", client=client).embed(["가"] * (EMBED_BATCH + 3))
        assert len(vectors) == EMBED_BATCH + 3
        assert client.calls == [("bge-m3", EMBED_BATCH, None), ("bge-m3", 3, 0)]

    def test_없는_모델은_설치_명령을_알려준다(self):
        client = _EmbedClient(embed_error=_NotFound("model 'bge-m3' not found"))
        with pytest.raises(EmbeddingError, match="ollama pull bge-m3"):
            OllamaEmbedder("bge-m3", "", client=client).embed(["가"])

    def test_결과_수가_다르면_실패(self):
        client = _EmbedClient()
        client.embed = lambda model, input, keep_alive=None: SimpleNamespace(embeddings=[[1.0]])
        with pytest.raises(EmbeddingError, match="다릅니다"):
            OllamaEmbedder("bge-m3", "", client=client).embed(["가", "나"])

    @pytest.mark.parametrize(
        "error,installed,message",
        [
            (None, True, "설치되어 있습니다"),
            (_NotFound("missing"), False, "약 1.2GB"),
            (ConnectionError("refused"), None, "연결하지 못해 확인하지 못했습니다"),
        ],
    )
    def test_설치_상태는_설치_미설치_확인불가_셋(self, error, installed, message):
        factory = OllamaEmbedderFactory(client_factory=lambda host: _EmbedClient(show_error=error))
        status = factory.status(default_settings())
        assert status.installed is installed and message in status.message
        assert status.install_command == "ollama pull bge-m3" and status.model == "bge-m3"

    def test_끄면_임베더가_없다(self):
        s = default_settings()
        s.embedding.enabled = False
        factory = OllamaEmbedderFactory(client_factory=lambda host: _EmbedClient())
        assert factory.embedder(s) is None
        assert factory.status(s).enabled is False and factory.status(s).installed is None

    def test_Ollama_주소를_쓴다(self):
        hosts = []
        s = default_settings()
        s.llm.config(s.llm.provider).base_url = "http://gpu-box:11434"
        OllamaEmbedderFactory(client_factory=lambda host: hosts.append(host) or _EmbedClient()).embedder(s)
        assert hosts == ["http://gpu-box:11434"]


# ---------- Whisper 받아쓰기 방식 ----------
class _CharTokenizer:
    """글자 하나를 토큰 하나로 센다(용어 힌트 한도 시험용)."""

    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=list(text))


class _FakeModel:
    def __init__(self):
        self.calls = []
        self.hf_tokenizer = _CharTokenizer()

    def transcribe(self, path, **kw):
        self.calls.append(("sequential", kw))
        return iter([SimpleNamespace(start=0.0, end=1.0, text=" 순차 ")]), SimpleNamespace(duration=1.0, language="ko")


def _install_fake_faster_whisper(monkeypatch, batched_errors: list[Exception]):
    calls = []

    class Pipeline:
        def __init__(self, model):
            self.model = model

        def transcribe(self, path, **kw):
            calls.append(kw)
            if batched_errors:
                raise batched_errors.pop(0)
            return iter([SimpleNamespace(start=0.0, end=1.0, text=" 묶음 ")]), SimpleNamespace(duration=1.0, language="ko")

    module = ModuleType("faster_whisper")
    module.BatchedInferencePipeline = Pipeline
    monkeypatch.setitem(sys.modules, "faster_whisper", module)
    return calls


def _transcriber(monkeypatch, model):
    t = FasterWhisperTranscriber()
    monkeypatch.setattr(t, "_model", lambda name, device: model)
    monkeypatch.setattr("sorimal.infrastructure.whisper.cuda_device_count", lambda: 0)
    return t


def _noop(fraction, message=None):
    pass


class TestWhisperSpeed:
    def test_빠르게는_묶음8_beam1(self, monkeypatch, tmp_path):
        calls = _install_fake_faster_whisper(monkeypatch, [])
        model = _FakeModel()
        result = _transcriber(monkeypatch, model).transcribe(
            tmp_path / "a.wav", TranscribeOptions("turbo", WhisperDevice.AUTO, "ko"), _noop
        )
        assert calls == [{"language": "ko", "batch_size": 8, "beam_size": 1, "hotwords": None}]
        assert result.transcript.plain_text() == "묶음" and "빠르게(묶음 8, beam 1)" in result.engine
        assert result.warnings == [] and model.calls == []

    def test_메모리가_모자라면_줄이고_그래도_안_되면_순차(self, monkeypatch, tmp_path):
        oom = RuntimeError("CUDA failed with error out of memory")
        calls = _install_fake_faster_whisper(monkeypatch, [oom, oom])
        model = _FakeModel()
        result = _transcriber(monkeypatch, model).transcribe(
            tmp_path / "a.wav", TranscribeOptions("turbo", WhisperDevice.AUTO), _noop
        )
        assert [c["batch_size"] for c in calls] == [8, 4]
        assert model.calls[0][1]["beam_size"] == 1 and result.transcript.plain_text() == "순차"
        assert len(result.warnings) == 3 and "순차 처리" in result.warnings[-1]

    def test_정확하게는_순차_beam5_vad(self, monkeypatch, tmp_path):
        calls = _install_fake_faster_whisper(monkeypatch, [])
        model = _FakeModel()
        result = _transcriber(monkeypatch, model).transcribe(
            tmp_path / "a.wav", TranscribeOptions("turbo", WhisperDevice.AUTO, speed=WhisperSpeed.ACCURATE), _noop
        )
        assert calls == [] and model.calls[0][1] == {"language": None, "vad_filter": True, "beam_size": 5, "hotwords": None}
        assert "정확하게" in result.engine

    def test_용어_힌트를_넘기고_한도를_넘으면_앞쪽만_넣는다(self, monkeypatch, tmp_path):
        calls = _install_fake_faster_whisper(monkeypatch, [])
        terms = ("ChatGPT", "Anthropic")
        _transcriber(monkeypatch, _FakeModel()).transcribe(
            tmp_path / "a.wav", TranscribeOptions("turbo", WhisperDevice.AUTO, hotwords=terms), _noop
        )
        assert calls[0]["hotwords"] == "ChatGPT, Anthropic"
        model = _FakeModel()
        many = tuple(f"용어{i:02d}" for i in range(20))  # " 용어00, 용어01, …" 6개가 35글자, 7개면 41글자 → 순차 한도 40 토큰이면 6개
        result = _transcriber(monkeypatch, model).transcribe(
            tmp_path / "a.wav", TranscribeOptions("turbo", WhisperDevice.AUTO, speed=WhisperSpeed.ACCURATE, hotwords=many), _noop
        )
        assert model.calls[0][1]["hotwords"] == "용어00, 용어01, 용어02, 용어03, 용어04, 용어05"
        assert result.warnings == [
            "용어 힌트 20개 중 앞의 6개만 받아쓰기에 넣었습니다(받아쓰기 모델의 프롬프트 한도 40 토큰). 중요한 용어를 앞에 두세요."
        ]

    def test_해제하면_모델_캐시를_비운다(self):
        t = FasterWhisperTranscriber()
        t._models[("turbo", "cuda")] = object()
        t.release()
        assert t._models == {}


# ---------- 설정 저장·메타 ----------
def test_새_설정을_저장하고_다시_읽는다(tmp_path):
    repo = JsonSettingsRepository(tmp_path / "settings.json")
    s = default_settings()
    s.whisper.speed = WhisperSpeed.ACCURATE
    s.llm.ollama_think = True
    s.embedding.enabled = False
    s.embedding.model = "nomic-embed-text"
    repo.save(s)
    loaded = repo.load()
    assert loaded.whisper.speed is WhisperSpeed.ACCURATE and loaded.llm.ollama_think is True
    assert loaded.embedding.enabled is False and loaded.embedding.model == "nomic-embed-text"


def test_예전_설정_파일은_새_기본값으로_읽는다(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text('{"llm": {"provider": "ollama"}, "whisper": {"device": "auto"}}', encoding="utf-8")
    loaded = JsonSettingsRepository(path).load()
    assert loaded.whisper.speed is WhisperSpeed.FAST and loaded.llm.ollama_think is False
    assert loaded.embedding.enabled is True and loaded.embedding.model == "bge-m3"


def test_메타에_문서_유형과_지표를_남긴다(tmp_path):
    import json

    store = FileResultStore(tmp_path)
    job = Job.new(SourceType.AUDIO_FILE, "a.mp3", ProcessingMode.WHISPER, False, doc_type=DocumentType.MEETING)
    job.transcript = Transcript((Segment(0, 1, "안녕"),))
    job.summary = Summary("요약", "ollama", "m", stats={"sections": 3, "ratio": 0.05})
    store.save_outputs(job)
    meta = json.loads((tmp_path / "outputs" / job.id / "meta.json").read_text(encoding="utf-8"))
    assert meta["doc_type"] == "meeting" and meta["summary_stats"] == {"sections": 3, "ratio": 0.05}
