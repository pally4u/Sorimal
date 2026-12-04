from pathlib import Path

import pytest

from fakes import (
    FakeDiarizer,
    FakeDownloader,
    FakeLlm,
    FakeLlmFactory,
    FakeTranscriber,
    ImmediateRunner,
    MemoryJobs,
    MemorySettingsRepo,
    TmpStore,
)
from sorimal.application.errors import LlmError, NotFoundError
from sorimal.application.jobs import CreateJobCommand, JobService
from sorimal.application.prompts import parse_direct_transcript
from sorimal.application.settings_service import (
    ProviderUpdate,
    SettingsService,
    SettingsUpdate,
    mask_secret,
)
from sorimal.domain.document import DocumentType
from sorimal.domain.errors import DomainError
from sorimal.domain.models import JobStatus, ProcessingMode, SourceType, SpeakerTurn
from sorimal.domain.providers import ProviderKind
from sorimal.domain.settings import WhisperDevice, WhisperPreset, default_settings


def _noop(fraction, message=None):
    pass


# ---------- AI 직접 분석 응답 해석 ----------
class TestParseDirect:
    def test_표시_줄_뒤를_원문으로_쓰고_예전_요약은_버린다(self):
        text, warnings = parse_direct_transcript("앞말 =====원문===== 안녕 =====요약===== 요약문")
        assert (text, warnings) == ("안녕", [])

    def test_표시_줄이_없으면_응답_전체를_원문으로_쓰고_경고(self):
        text, warnings = parse_direct_transcript("그냥 응답")
        assert text == "그냥 응답" and len(warnings) == 1


# ---------- 작업 ----------
def _service(tmp_path: Path, **overrides):
    parts = dict(
        jobs=MemoryJobs(),
        settings=MemorySettingsRepo(),
        downloader=FakeDownloader(),
        transcriber=FakeTranscriber(),
        diarizer=FakeDiarizer(),
        llm_factory=FakeLlmFactory(),
        store=TmpStore(tmp_path),
        runner=ImmediateRunner(),
    )
    parts.update(overrides)
    return JobService(**parts), parts


def _upload(tmp_path: Path, name="회의.mp3", data=b"ID3fake") -> Path:
    path = tmp_path / "incoming-upload"
    path.write_bytes(data)
    return path


class TestJobService:
    def test_음성파일_위스퍼_흐름(self, tmp_path):
        service, parts = _service(tmp_path)
        job = service.create(
            CreateJobCommand(SourceType.AUDIO_FILE, upload_path=_upload(tmp_path), upload_name="회의.mp3")
        )
        assert job.status is JobStatus.DONE, job.error
        assert job.progress == 1.0 and job.title == "회의"
        assert "소리말 테스트" in job.transcript.plain_text()
        assert job.summary.provider == "ollama"
        assert parts["store"].saved == [job.id] and parts["store"].cleaned == [job.id]
        assert parts["transcriber"].calls[0].model == "large-v3-turbo"

    def test_설정한_위스퍼_장치와_언어를_넘긴다(self, tmp_path):
        repo = MemorySettingsRepo()
        repo.settings.whisper.device = WhisperDevice.CPU
        repo.settings.whisper.preset = WhisperPreset.FAST
        repo.settings.whisper.language = "ko"
        service, parts = _service(tmp_path, settings=repo)
        service.create(CreateJobCommand(SourceType.AUDIO_FILE, upload_path=_upload(tmp_path), upload_name="a.wav"))
        opts = parts["transcriber"].calls[0]
        assert (opts.device, opts.model, opts.language) == (WhisperDevice.CPU, "small", "ko")

    def test_유튜브는_내려받은_뒤_받아쓴다(self, tmp_path):
        service, parts = _service(tmp_path)
        job = service.create(
            CreateJobCommand(SourceType.YOUTUBE, url="https://youtu.be/abc", rights_confirmed=True)
        )
        assert job.status is JobStatus.DONE, job.error
        assert parts["downloader"].calls == ["https://youtu.be/abc"]
        assert job.title == "테스트 영상"

    def test_받아쓰기_0건이면_실패(self, tmp_path):
        service, _ = _service(tmp_path, transcriber=FakeTranscriber(segments=[]))
        job = service.create(CreateJobCommand(SourceType.AUDIO_FILE, upload_path=_upload(tmp_path), upload_name="a.mp3"))
        assert job.status is JobStatus.FAILED and "0건" in job.error

    def test_화자_구분을_적용한다(self, tmp_path):
        repo = MemorySettingsRepo()
        repo.settings.diarization.hf_token = "hf_test_token"
        service, parts = _service(tmp_path, settings=repo)
        job = service.create(
            CreateJobCommand(
                SourceType.AUDIO_FILE, upload_path=_upload(tmp_path), upload_name="a.mp3", diarize=True, num_speakers=2
            )
        )
        assert job.status is JobStatus.DONE, job.error
        assert job.transcript.plain_text().startswith("[화자 1]")
        assert parts["diarizer"].calls == [("hf_test_token", 2)]

    def test_화자_구분_0건은_경고로_드러낸다(self, tmp_path):
        repo = MemorySettingsRepo()
        repo.settings.diarization.hf_token = "hf_x"
        service, _ = _service(tmp_path, settings=repo, diarizer=FakeDiarizer(turns=[]))
        job = service.create(
            CreateJobCommand(SourceType.AUDIO_FILE, upload_path=_upload(tmp_path), upload_name="a.mp3", diarize=True)
        )
        assert job.status is JobStatus.DONE
        assert any("0건" in w for w in job.warnings)

    def test_받아쓰기_경고를_작업에_남긴다(self, tmp_path):
        service, _ = _service(tmp_path, transcriber=FakeTranscriber(warnings=["GPU 실행 실패 → CPU"]))
        job = service.create(CreateJobCommand(SourceType.AUDIO_FILE, upload_path=_upload(tmp_path), upload_name="a.mp3"))
        assert job.warnings == ["GPU 실행 실패 → CPU"]

    def test_요약이_실패해도_원문은_남고_저장된다(self, tmp_path):
        llm = FakeLlm(error=LlmError("Ollama (m) 호출 실패: ConnectionError"))
        service, parts = _service(tmp_path, llm_factory=FakeLlmFactory(llm))
        job = service.create(CreateJobCommand(SourceType.AUDIO_FILE, upload_path=_upload(tmp_path), upload_name="a.mp3"))
        assert job.status is JobStatus.FAILED and "호출 실패" in job.error
        assert job.transcript is not None
        assert parts["store"].saved == [job.id]

    def test_AI_직접_분석(self, tmp_path):
        repo = MemorySettingsRepo()
        repo.settings.llm.provider = ProviderKind.GEMINI
        repo.settings.llm.config().api_key = "gemini-key-1234"
        transcriber = FakeTranscriber()
        service, _ = _service(tmp_path, settings=repo, transcriber=transcriber)
        job = service.create(
            CreateJobCommand(
                SourceType.AUDIO_FILE,
                mode=ProcessingMode.AI_DIRECT,
                upload_path=_upload(tmp_path),
                upload_name="a.m4a",
                diarize=True,
            )
        )
        assert job.status is JobStatus.DONE, job.error
        assert transcriber.calls == []  # 위스퍼를 거치지 않는다
        assert job.transcript.plain_text() == "[화자 1] 안녕하세요"
        # 요약은 받아쓰기 흐름과 같은 구간 요약(같은 목차)
        assert "## 한 줄 요약\n테스트 요약" in job.summary.text and "## 흐름별 상세" in job.summary.text

    def test_문서_유형과_받아쓰기_방식을_쓰고_받아쓰기_모델을_내린다(self, tmp_path):
        from sorimal.domain.settings import WhisperSpeed

        repo = MemorySettingsRepo()
        repo.settings.whisper.speed = WhisperSpeed.ACCURATE
        transcriber = FakeTranscriber()
        llm = FakeLlm()
        service, _ = _service(tmp_path, settings=repo, transcriber=transcriber, llm_factory=FakeLlmFactory(llm))
        job = service.create(
            CreateJobCommand(
                SourceType.AUDIO_FILE, upload_path=_upload(tmp_path), upload_name="a.mp3", doc_type=DocumentType.MEETING
            )
        )
        assert job.status is JobStatus.DONE, job.error
        assert job.doc_type is DocumentType.MEETING and transcriber.calls[0].speed is WhisperSpeed.ACCURATE
        assert transcriber.released == 1
        assert "decisions" in llm.schemas[0]["properties"] and "문서 유형: 회의" in llm.prompts[0]
        assert "## 안건별 논의" in job.summary.text
        # 구간 정리 + 구간 사실 확인 + 개요 + 개요 사실 확인
        assert job.summary.stats["sections"] == 1 and job.summary.stats["calls"] == 4

    def test_긴_원문은_임베딩으로_구간을_나눈다(self, tmp_path):
        from fakes import FakeEmbedder, FakeEmbedderFactory
        from sorimal.domain.models import Segment

        segments = [Segment(i * 10.0, i * 10.0 + 9, f"{i}번째 문장 " + "말" * 200 + ".") for i in range(40)]
        embedder = FakeEmbedder()
        service, _ = _service(
            tmp_path, transcriber=FakeTranscriber(segments), embedders=FakeEmbedderFactory(embedder)
        )
        job = service.create(CreateJobCommand(SourceType.AUDIO_FILE, upload_path=_upload(tmp_path), upload_name="a.mp3"))
        assert job.status is JobStatus.DONE, job.error
        assert embedder.calls and job.summary.stats["sections"] >= 2
        assert job.summary.stats["boundary"].startswith("임베딩(fake-embed)")

    def test_임베딩을_끄면_부르지_않는다(self, tmp_path):
        from fakes import FakeEmbedder, FakeEmbedderFactory
        from sorimal.domain.models import Segment

        repo = MemorySettingsRepo()
        repo.settings.embedding.enabled = False
        segments = [Segment(i * 10.0, i * 10.0 + 9, "말" * 200 + ".") for i in range(40)]
        embedder = FakeEmbedder()
        service, _ = _service(
            tmp_path, settings=repo, transcriber=FakeTranscriber(segments), embedders=FakeEmbedderFactory(embedder)
        )
        job = service.create(CreateJobCommand(SourceType.AUDIO_FILE, upload_path=_upload(tmp_path), upload_name="a.mp3"))
        assert job.status is JobStatus.DONE and embedder.calls == []
        assert job.summary.stats["boundary"] == "쉼·문장 경계"
        assert not any("임베딩" in w for w in job.warnings)

    @pytest.mark.parametrize(
        "cmd_kwargs,setup,message",
        [
            (dict(mode=ProcessingMode.AI_DIRECT), None, "직접 받지 못합니다"),  # 기본 공급자 Ollama
            (dict(diarize=True), None, "Hugging Face 토큰"),
            (dict(upload_name="문서.pdf"), None, "지원하지 않는 파일 형식"),
            (dict(), lambda s: setattr(s.llm, "provider", ProviderKind.CLAUDE), "API 키"),
            (dict(), lambda s: setattr(s.llm.config(), "model", " "), "모델 이름"),
        ],
    )
    def test_만들_때_규칙을_검사하고_업로드를_지운다(self, tmp_path, cmd_kwargs, setup, message):
        repo = MemorySettingsRepo()
        if setup:
            setup(repo.settings)
        service, parts = _service(tmp_path, settings=repo)
        upload = _upload(tmp_path)
        kwargs = dict(upload_path=upload, upload_name="a.mp3")
        kwargs.update(cmd_kwargs)
        with pytest.raises(DomainError, match=message):
            service.create(CreateJobCommand(SourceType.AUDIO_FILE, **kwargs))
        assert not upload.exists()
        assert parts["jobs"].list() == []

    def test_화자_구분_미설치면_거부(self, tmp_path):
        repo = MemorySettingsRepo()
        repo.settings.diarization.hf_token = "hf_x"
        service, _ = _service(tmp_path, settings=repo, diarizer=FakeDiarizer(installed=False))
        with pytest.raises(DomainError, match="설치"):
            service.create(
                CreateJobCommand(SourceType.AUDIO_FILE, upload_path=_upload(tmp_path), upload_name="a.mp3", diarize=True)
            )

    def test_0바이트_파일은_거부(self, tmp_path):
        service, _ = _service(tmp_path)
        with pytest.raises(DomainError, match="0바이트"):
            service.create(
                CreateJobCommand(SourceType.AUDIO_FILE, upload_path=_upload(tmp_path, data=b""), upload_name="a.mp3")
            )

    def test_없는_작업_조회(self, tmp_path):
        service, _ = _service(tmp_path)
        with pytest.raises(NotFoundError):
            service.get("nope")


# ---------- 설정 ----------
class TestSettingsService:
    def _svc(self, repo=None, factory=None):
        return SettingsService(repo or MemorySettingsRepo(), factory or FakeLlmFactory(), FakeTranscriber(cuda=True), FakeDiarizer())

    def test_비밀값은_끝_4자리만_보인다(self):
        assert mask_secret("sk-abcdefgh1234") == "…1234"
        assert mask_secret("short") == "설정됨"
        assert mask_secret("") == ""

    def test_키_저장_유지_삭제(self):
        repo = MemorySettingsRepo()
        svc = self._svc(repo)
        view = svc.update(SettingsUpdate(providers={ProviderKind.OPENAI: ProviderUpdate(api_key=" sk-secret-9999 ")}))
        openai = next(p for p in view.providers if p.kind is ProviderKind.OPENAI)
        assert openai.api_key_set and openai.api_key_hint == "…9999"
        assert repo.settings.llm.config(ProviderKind.OPENAI).api_key == "sk-secret-9999"
        assert "sk-secret" not in repr(view)  # 화면용 값에 키 원문이 없다

        svc.update(SettingsUpdate(providers={ProviderKind.OPENAI: ProviderUpdate(model="gpt-x")}))
        assert repo.settings.llm.config(ProviderKind.OPENAI).api_key == "sk-secret-9999"  # None 은 유지

        svc.update(SettingsUpdate(providers={ProviderKind.OPENAI: ProviderUpdate(api_key="")}))
        assert repo.settings.llm.config(ProviderKind.OPENAI).api_key == ""

    def test_공급자와_위스퍼_설정_변경(self):
        repo = MemorySettingsRepo()
        view = self._svc(repo).update(
            SettingsUpdate(
                provider=ProviderKind.CLAUDE,
                whisper_device=WhisperDevice.CPU,
                whisper_preset=WhisperPreset.ACCURATE,
                whisper_language="KO",
                chunk_chars=5000,
                hf_token="hf_abcdefgh",
            )
        )
        assert view.provider is ProviderKind.CLAUDE and view.whisper_model == "large-v3"
        assert view.whisper_language == "ko" and view.effective_chunk_chars == 5000
        assert view.hf_token_set and repo.saved == 1
        view = self._svc(repo).update(SettingsUpdate(chunk_chars=0))
        assert view.chunk_chars is None and view.effective_chunk_chars == 16000

    def test_잘못된_주소는_거부하고_저장하지_않는다(self):
        repo = MemorySettingsRepo()
        with pytest.raises(DomainError):
            self._svc(repo).update(SettingsUpdate(providers={ProviderKind.OLLAMA: ProviderUpdate(base_url="localhost:11434")}))
        assert repo.saved == 0

    def test_모델_목록_0건은_실패(self):
        with pytest.raises(LlmError, match="0건"):
            self._svc(factory=FakeLlmFactory(models=[])).list_models(ProviderKind.OLLAMA)

    def test_연결_확인은_지정한_공급자로(self):
        factory = FakeLlmFactory(FakeLlm(answer="OK"))
        assert self._svc(factory=factory).test_llm(ProviderKind.GEMINI) == "OK"
        assert factory.text_calls == [ProviderKind.GEMINI]

    def test_환경_정보(self):
        env = self._svc().environment()
        assert env.cuda_available and env.diarization_available

    def test_받아쓰기_방식_사고_모드_임베딩_설정(self):
        from sorimal.domain.settings import WhisperSpeed

        repo = MemorySettingsRepo()
        view = self._svc(repo).update(
            SettingsUpdate(
                whisper_speed=WhisperSpeed.ACCURATE,
                ollama_think=True,
                embedding_enabled=False,
                embedding_model=" nomic-embed-text ",
            )
        )
        assert view.whisper_speed is WhisperSpeed.ACCURATE and view.ollama_think is True
        assert view.embedding_enabled is False and view.embedding_model == "nomic-embed-text"

    def test_임베딩_모델을_비우면_거부(self):
        with pytest.raises(DomainError, match="임베딩 모델"):
            self._svc().update(SettingsUpdate(embedding_model=" "))

    def test_임베딩_상태(self):
        from fakes import FakeEmbedderFactory

        repo = MemorySettingsRepo()
        svc = SettingsService(repo, FakeLlmFactory(), FakeTranscriber(), FakeDiarizer(), FakeEmbedderFactory(installed=False))
        status = svc.embedding_status()
        assert status.installed is False and status.install_command == "ollama pull bge-m3"
        # 임베딩 구성이 없으면 '확인 불가'(설치됨으로 보이지 않는다)
        assert self._svc().embedding_status().installed is None
