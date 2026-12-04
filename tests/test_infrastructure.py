import json
from types import SimpleNamespace

import pytest

from sorimal.application.errors import LlmConfigError, LlmError, SettingsError, TranscribeError
from sorimal.domain.models import Job, ProcessingMode, Segment, SourceType, Summary, Transcript
from sorimal.domain.providers import ProviderKind
from sorimal.domain.settings import WhisperDevice, default_settings
from sorimal.infrastructure.diarization import annotation_to_turns
from sorimal.infrastructure.llm.base import strip_thinking
from sorimal.infrastructure.llm.claude_llm import FALLBACK_BETA, ClaudeLlm
from sorimal.infrastructure.llm.factory import SdkLlmFactory
from sorimal.infrastructure.llm.gemini_llm import GeminiLlm
from sorimal.infrastructure.llm.ollama_llm import OllamaLlm
from sorimal.infrastructure.llm.openai_llm import OpenAILlm
from sorimal.infrastructure.storage import FileResultStore, JsonSettingsRepository
from sorimal.infrastructure.whisper import resolve_device


# ---------- 설정 파일 ----------
class TestJsonSettingsRepository:
    def test_파일이_없으면_기본값(self, tmp_path):
        s = JsonSettingsRepository(tmp_path / "settings.json").load()
        assert s.llm.provider is ProviderKind.OLLAMA

    def test_저장_후_다시_읽으면_같다(self, tmp_path):
        repo = JsonSettingsRepository(tmp_path / "settings.json")
        s = default_settings()
        s.llm.provider = ProviderKind.CLAUDE
        s.llm.config(ProviderKind.CLAUDE).api_key = "sk-ant-test"
        s.llm.chunk_chars = 8000
        s.whisper.device = WhisperDevice.CPU
        s.diarization.hf_token = "hf_abc"
        repo.save(s)
        loaded = repo.load()
        assert loaded.llm.provider is ProviderKind.CLAUDE
        assert loaded.llm.config(ProviderKind.CLAUDE).api_key == "sk-ant-test"
        assert loaded.llm.chunk_chars == 8000 and loaded.whisper.device is WhisperDevice.CPU
        assert loaded.diarization.hf_token == "hf_abc"
        assert json.loads((tmp_path / "settings.json").read_text(encoding="utf-8"))["llm"]["provider"] == "claude"

    @pytest.mark.parametrize(
        "content",
        ["{깨진 json", "[]", '{"llm": {"provider": "없는공급자"}}', '{"llm": {"chunk_chars": "많이"}}'],
    )
    def test_깨진_파일은_기본값으로_덮지_않고_오류(self, tmp_path, content):
        path = tmp_path / "settings.json"
        path.write_text(content, encoding="utf-8")
        with pytest.raises(SettingsError):
            JsonSettingsRepository(path).load()
        assert path.read_text(encoding="utf-8") == content  # 원본을 건드리지 않는다

    def test_모르는_키는_무시하고_없는_공급자는_기본값(self, tmp_path):
        path = tmp_path / "settings.json"
        path.write_text('{"llm": {"provider": "gemini", "extra": 1}, "future": true}', encoding="utf-8")
        s = JsonSettingsRepository(path).load()
        assert s.llm.provider is ProviderKind.GEMINI
        assert s.llm.config().model == "gemini-flash-latest"


# ---------- 결과 저장 ----------
class TestFileResultStore:
    def _done_job(self) -> Job:
        job = Job.new(SourceType.AUDIO_FILE, "a.mp3", ProcessingMode.WHISPER, False)
        job.title = "회의"
        job.transcript = Transcript((Segment(0, 1, "안녕"),))
        job.summary = Summary("## 요약", "ollama", "m")
        return job

    def test_원문_요약_메타를_저장한다(self, tmp_path):
        store = FileResultStore(tmp_path)
        job = self._done_job()
        store.save_outputs(job)
        assert store.output_path(job.id, "transcript").read_text(encoding="utf-8") == "안녕\n"
        assert store.output_path(job.id, "summary").read_text(encoding="utf-8") == "## 요약\n"
        meta = json.loads(store.output_path(job.id, "meta").read_text(encoding="utf-8"))
        assert meta["title"] == "회의" and meta["summary_model"] == "m"

    @pytest.mark.parametrize("job_id,kind", [("../../etc", "summary"), ("g" * 32, "summary"), ("0" * 32, "../x")])
    def test_경로_조작을_막는다(self, tmp_path, job_id, kind):
        store = FileResultStore(tmp_path)
        assert store.output_path(job_id, kind) is None
        with pytest.raises(ValueError):
            store.workdir("../escape")

    def test_작업_폴더_정리(self, tmp_path):
        store = FileResultStore(tmp_path)
        job = self._done_job()
        (store.workdir(job.id) / "input.mp3").write_bytes(b"x")
        store.cleanup_workdir(job.id)
        assert not (tmp_path / "work" / job.id).exists()
        store.cleanup_workdir(job.id)  # 이미 없어도 오류 없음

    def test_업로드_경로는_매번_다르다(self, tmp_path):
        store = FileResultStore(tmp_path)
        assert store.new_upload_path(".mp3") != store.new_upload_path(".mp3")


# ---------- Whisper 장치 선택 ----------
class TestResolveDevice:
    def test_자동(self):
        assert resolve_device(WhisperDevice.AUTO, 1) == "cuda"
        assert resolve_device(WhisperDevice.AUTO, 0) == "cpu"

    def test_CPU_지정(self):
        assert resolve_device(WhisperDevice.CPU, 2) == "cpu"

    def test_GPU_지정인데_없으면_오류(self):
        with pytest.raises(TranscribeError, match="GPU"):
            resolve_device(WhisperDevice.CUDA, 0)


# ---------- 화자 구분 결과 변환 ----------
class _FakeAnnotation:
    def itertracks(self, yield_label=False):
        yield SimpleNamespace(start=0.0, end=1.5), "A", "SPEAKER_00"
        yield SimpleNamespace(start=1.5, end=3.0), "B", "SPEAKER_01"


def test_pyannote_설치_여부_확인은_예외_없이_bool(monkeypatch):
    import importlib.util

    from sorimal.infrastructure.diarization import PyannoteDiarizer

    def missing_parent(name):
        raise ModuleNotFoundError(f"No module named '{name.split('.')[0]}'")

    monkeypatch.setattr(importlib.util, "find_spec", missing_parent)
    assert PyannoteDiarizer().available() is False
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    assert PyannoteDiarizer().available() is True


def test_실제_조립한_앱의_설정_API(tmp_path):
    """가짜 구현이 아니라 bootstrap 으로 조립한 실제 구성요소로 설정 화면 API 를 부른다."""
    from fastapi.testclient import TestClient

    from sorimal.bootstrap import build_container
    from sorimal.presentation.api import create_app

    client = TestClient(create_app(build_container(home=tmp_path)))
    r = client.get("/api/settings")
    assert r.status_code == 200, r.text
    assert isinstance(r.json()["diarization_available"], bool)
    assert isinstance(r.json()["cuda_available"], bool)


def test_pyannote_결과_변환_3x_4x():
    turns = annotation_to_turns(_FakeAnnotation())
    assert [(t.start, t.end, t.speaker) for t in turns] == [(0.0, 1.5, "SPEAKER_00"), (1.5, 3.0, "SPEAKER_01")]
    wrapped = SimpleNamespace(speaker_diarization=_FakeAnnotation())  # 4.x DiarizeOutput
    assert annotation_to_turns(wrapped) == turns


# ---------- LLM 어댑터 (SDK 클라이언트를 가짜로 바꿔 검증) ----------
def test_think_블록_제거():
    assert strip_thinking("<think>고민</think>\n답") == "답"
    assert strip_thinking(None) == ""


class TestOllama:
    def test_num_ctx_를_넘기고_시스템_메시지를_붙인다(self):
        calls = {}

        class Client:
            def chat(self, **kw):
                calls.update(kw)
                return SimpleNamespace(message=SimpleNamespace(content="<think>x</think>요약"))

            def list(self):
                return SimpleNamespace(models=[SimpleNamespace(model="b"), SimpleNamespace(model="a")])

        llm = OllamaLlm("qwen3:8b", "http://localhost:11434", 16384, client=Client())
        assert llm.complete("시스템", "질문") == "요약"
        assert calls["options"] == {"num_ctx": 16384}
        assert calls["messages"][0] == {"role": "system", "content": "시스템"}
        assert llm.list_models() == ["a", "b"]

    def test_SDK_예외는_LlmError(self):
        class Client:
            def chat(self, **kw):
                raise ConnectionError("refused")

        with pytest.raises(LlmError, match="Ollama .* ConnectionError: refused"):
            OllamaLlm("m", "", 4096, client=Client()).complete("", "q")


class _FakeOpenAI:
    def __init__(self, content="요약", finish="stop"):
        self.calls = []
        outer = self

        class Completions:
            def create(self, **kw):
                outer.calls.append(kw)
                return SimpleNamespace(choices=[SimpleNamespace(finish_reason=finish, message=SimpleNamespace(content=content))])

        self.chat = SimpleNamespace(completions=Completions())
        self.models = SimpleNamespace(list=lambda: [SimpleNamespace(id="z"), SimpleNamespace(id="a")])


class TestOpenAI:
    def test_요약(self):
        client = _FakeOpenAI()
        llm = OpenAILlm("gpt-x", "sk", client=client)
        assert llm.complete("sys", "q") == "요약"
        assert client.calls[0]["model"] == "gpt-x"
        assert llm.list_models() == ["a", "z"]

    def test_잘린_응답은_실패(self):
        with pytest.raises(LlmError, match="잘렸"):
            OpenAILlm("gpt-x", "sk", client=_FakeOpenAI(finish="length")).complete("", "q")

    def test_mp3_는_그대로_오디오_모델로_보낸다(self, tmp_path):
        audio = tmp_path / "a.mp3"
        audio.write_bytes(b"ID3data")
        client = _FakeOpenAI(content="=====원문=====\n안녕\n=====요약=====\n요약")
        llm = OpenAILlm("gpt-x", "sk", audio_model="gpt-audio", client=client)
        assert "요약" in llm.analyze_audio(audio, "sys", "prompt")
        sent = client.calls[0]
        assert sent["model"] == "gpt-audio"
        part = sent["messages"][1]["content"][1]
        assert part["type"] == "input_audio" and part["input_audio"]["format"] == "mp3"


class TestClaude:
    def _client(self, stop_reason="end_turn", text="요약"):
        calls = {"beta": [], "plain": []}
        response = SimpleNamespace(
            stop_reason=stop_reason,
            stop_details=SimpleNamespace(category="cyber"),
            content=[SimpleNamespace(type="thinking", text="숨김"), SimpleNamespace(type="text", text=text)],
        )

        def beta_create(**kw):
            calls["beta"].append(kw)
            return response

        def plain_create(**kw):
            calls["plain"].append(kw)
            return response

        client = SimpleNamespace(
            beta=SimpleNamespace(messages=SimpleNamespace(create=beta_create)),
            messages=SimpleNamespace(create=plain_create),
        )
        return client, calls

    def test_대체_지원_모델은_fallbacks_default_로_호출(self):
        client, calls = self._client()
        assert ClaudeLlm("claude-opus-5-5", "k", client=client).complete("sys", "q") == "요약"
        kw = calls["beta"][0]
        assert kw["fallbacks"] == "default" and kw["betas"] == [FALLBACK_BETA] and kw["system"] == "sys"
        assert "thinking" not in kw and "temperature" not in kw

    def test_그_밖의_모델은_일반_호출(self):
        client, calls = self._client()
        ClaudeLlm("claude-haiku-4-5", "k", client=client).complete("", "q")
        assert calls["plain"] and not calls["beta"]
        assert "system" not in calls["plain"][0]

    @pytest.mark.parametrize("reason,message", [("refusal", "거절.*cyber"), ("max_tokens", "잘렸")])
    def test_거절과_잘림은_실패(self, reason, message):
        client, _ = self._client(stop_reason=reason)
        with pytest.raises(LlmError, match=message):
            ClaudeLlm("claude-opus-5-5", "k", client=client).complete("", "q")


class TestGemini:
    def test_빈_응답은_실패(self):
        response = SimpleNamespace(text=None, candidates=[SimpleNamespace(finish_reason="SAFETY")], prompt_feedback=None)
        client = SimpleNamespace(models=SimpleNamespace(generate_content=lambda **kw: response))
        with pytest.raises(LlmError, match="SAFETY"):
            GeminiLlm("gemini-x", "k", client=client).complete("sys", "q")

    def test_오디오_업로드_후_분석하고_지운다(self, tmp_path):
        audio = tmp_path / "a.mp3"
        audio.write_bytes(b"ID3data")
        log = []
        uploaded = SimpleNamespace(name="files/1", state=SimpleNamespace(name="ACTIVE"))
        client = SimpleNamespace(
            files=SimpleNamespace(
                upload=lambda **kw: log.append(("upload", kw["config"]["mime_type"])) or uploaded,
                delete=lambda **kw: log.append(("delete", kw["name"])),
                get=lambda **kw: uploaded,
            ),
            models=SimpleNamespace(
                generate_content=lambda **kw: log.append(("generate", kw["model"])) or SimpleNamespace(text="결과")
            ),
        )
        assert GeminiLlm("gemini-x", "k", client=client).analyze_audio(audio, "sys", "p") == "결과"
        assert log == [("upload", "audio/mpeg"), ("generate", "gemini-x"), ("delete", "files/1")]


# ---------- 공급자 선택 ----------
class TestFactory:
    def test_키가_필요한_공급자는_키가_없으면_실패(self):
        s = default_settings()
        s.llm.provider = ProviderKind.OPENAI
        with pytest.raises(LlmConfigError, match="API 키"):
            SdkLlmFactory().text_llm(s.llm)

    def test_공급자별_어댑터(self):
        s = default_settings()
        factory = SdkLlmFactory()
        assert isinstance(factory.text_llm(s.llm), OllamaLlm)
        for kind, cls in [(ProviderKind.CLAUDE, ClaudeLlm), (ProviderKind.GEMINI, GeminiLlm), (ProviderKind.OPENAI, OpenAILlm)]:
            s.llm.provider = kind
            s.llm.config().api_key = "test-key-1234"
            assert isinstance(factory.text_llm(s.llm), cls)

    def test_호환_서버는_주소가_필요(self):
        s = default_settings()
        s.llm.provider = ProviderKind.OPENAI_COMPATIBLE
        s.llm.config().model = "local-model"
        s.llm.config().base_url = ""
        with pytest.raises(LlmConfigError, match="주소"):
            SdkLlmFactory().text_llm(s.llm)

    def test_오디오를_못_받는_공급자로_직접_분석_불가(self):
        s = default_settings()
        s.llm.provider = ProviderKind.CLAUDE
        s.llm.config().api_key = "k"
        with pytest.raises(LlmConfigError, match="음성"):
            SdkLlmFactory().audio_llm(s.llm)


def test_safe_console_survives_cp949_stdout(monkeypatch):
    import io
    import sys

    from sorimal.__main__ import safe_console

    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding="cp949")
    monkeypatch.setattr(sys, "stdout", stream)
    monkeypatch.setattr(sys, "stderr", stream)
    safe_console()
    print("Sorimal — ⚠️ 데이터 폴더")
    stream.flush()
    assert "데이터 폴더".encode("cp949") in raw.getvalue()


def test_llm_error_adds_billing_hint_for_low_credit():
    import pytest

    from sorimal.application.errors import LlmError
    from sorimal.domain.providers import ProviderKind
    from sorimal.infrastructure.llm.base import call_llm, error_hint

    def boom():
        raise RuntimeError(
            "Error code: 400 - {'type': 'error', 'error': {'type': 'invalid_request_error', "
            "'message': 'Your credit balance is too low to access the Anthropic API.'}}"
        )

    with pytest.raises(LlmError) as info:
        call_llm(ProviderKind.CLAUDE, "claude-opus-5-5", boom)
    message = str(info.value)
    assert "credit balance is too low" in message  # 원문 오류는 그대로 남긴다
    assert "크레딧" in message and "채팅 구독은 API 크레딧과 별개" in message
    assert "키가 올바르지" in error_hint("AuthenticationError: Error code: 401 invalid x-api-key")
    assert "한도" in error_hint("ClientError: 429 RESOURCE_EXHAUSTED")
    assert error_hint("ConnectionError: refused") == ""
