"""내 용어집: 바른 표기만 등록하면 받아쓰기 힌트와 발음 맞추기에 함께 쓴다."""
import json

import pytest
from fastapi.testclient import TestClient

from fakes import (
    FakeDiarizer,
    FakeDownloader,
    FakeEmbedderFactory,
    FakeLlmFactory,
    FakeTranscriber,
    ImmediateRunner,
    MemoryJobs,
    MemorySettingsRepo,
    TmpStore,
)
from sorimal.application.jobs import CreateJobCommand, JobService
from sorimal.application.settings_service import SettingsService, SettingsUpdate
from sorimal.domain.errors import DomainError
from sorimal.domain.glossary import MAX_USER_GLOSSARY
from sorimal.domain.models import JobStatus, Segment, SourceType
from sorimal.domain.settings import default_settings
from sorimal.infrastructure.storage import FileResultStore, InMemoryJobRepository, JsonSettingsRepository
from sorimal.presentation.api import Container, create_app

H = {"x-sorimal": "1"}


def _svc(repo):
    return SettingsService(repo, FakeLlmFactory(), FakeTranscriber(), FakeDiarizer())


class TestSettings:
    def test_바른_표기만_한_줄에_하나씩_저장하고_보여_준다(self):
        repo = MemorySettingsRepo()
        view = _svc(repo).update(SettingsUpdate(glossary_text="벡스코\n부산데이터위크, 녹산산단\n\n벡스코"))
        assert repo.settings.glossary == ("벡스코", "부산데이터위크", "녹산산단")
        assert view.glossary_text == "벡스코\n부산데이터위크\n녹산산단" and view.glossary_count == 3
        assert "ChatGPT" in view.base_glossary

    def test_너무_많으면_저장하지_않는다(self):
        repo = MemorySettingsRepo()
        text = "\n".join(f"용어{i:03d}" for i in range(MAX_USER_GLOSSARY + 1))
        with pytest.raises(DomainError, match=f"용어집 표기는 {MAX_USER_GLOSSARY}개까지"):
            _svc(repo).update(SettingsUpdate(glossary_text=text))
        assert repo.saved == 0

    def test_설정_파일에_저장하고_다시_읽는다(self, tmp_path):
        repo = JsonSettingsRepository(tmp_path / "settings.json")
        settings = default_settings()
        settings.glossary = ("벡스코", "부산데이터위크")
        repo.save(settings)
        assert json.loads((tmp_path / "settings.json").read_text(encoding="utf-8"))["glossary"] == ["벡스코", "부산데이터위크"]
        assert repo.load().glossary == ("벡스코", "부산데이터위크")


def _service(tmp_path, glossary=(), segments=()):
    settings = default_settings()
    settings.glossary = tuple(glossary)
    transcriber = FakeTranscriber(list(segments))
    service = JobService(
        jobs=MemoryJobs(),
        settings=MemorySettingsRepo(settings),
        downloader=FakeDownloader(),
        transcriber=transcriber,
        diarizer=FakeDiarizer(),
        llm_factory=FakeLlmFactory(),
        store=TmpStore(tmp_path),
        runner=ImmediateRunner(),
    )
    return service, transcriber


def _job(service, tmp_path):
    upload = tmp_path / "incoming"
    upload.write_bytes(b"ID3fake")
    return service.create(CreateJobCommand(SourceType.AUDIO_FILE, upload_path=upload, upload_name="강연.mp3"))


class TestJobFlow:
    def test_받아쓰기_힌트에_넣고_발음이_비슷한_표기를_맞춘다(self, tmp_path):
        segments = [Segment(0.0, 2.0, "백스코에서 열린 부산 데이터 위커 행사입니다.")]
        service, transcriber = _service(tmp_path, ["벡스코", "부산데이터위크"], segments)
        job = _job(service, tmp_path)
        assert job.status is JobStatus.DONE, job.error
        assert transcriber.calls[0].hotwords == ("벡스코", "부산데이터위크")
        assert job.notes[0] == "용어 힌트 2개를 받아쓰기에 넣었습니다(내 용어집 2개)."
        assert job.transcript.plain_text() == "벡스코에서 열린 부산데이터위크 행사입니다."
        assert job.notes[1].startswith("발음이 비슷한 표기 2곳을 용어집 표기로 바꿨습니다(")

    def test_용어집이_비어도_기본_용어집은_쓴다(self, tmp_path):
        service, transcriber = _service(tmp_path, (), [Segment(0.0, 2.0, "최치 pt는 대화형 AI 입니다.")])
        job = _job(service, tmp_path)
        assert transcriber.calls[0].hotwords == ()  # 기본 용어집은 받아쓰기 힌트에 넣지 않는다(한도가 작다)
        assert job.transcript.plain_text() == "ChatGPT는 대화형 AI 입니다."


def test_설정_API에_내_용어집과_기본_용어집이_보인다(tmp_path):
    repo = MemorySettingsRepo()
    store = FileResultStore(tmp_path)
    jobs = JobService(
        jobs=InMemoryJobRepository(),
        settings=repo,
        downloader=FakeDownloader(),
        transcriber=FakeTranscriber(),
        diarizer=FakeDiarizer(),
        llm_factory=FakeLlmFactory(),
        store=store,
        runner=ImmediateRunner(),
    )
    settings = SettingsService(repo, FakeLlmFactory(), FakeTranscriber(), FakeDiarizer(), FakeEmbedderFactory())
    client = TestClient(create_app(Container(jobs=jobs, settings=settings, store=store)))
    out = client.put("/api/settings", json={"glossary_text": "벡스코\n녹산산단"}, headers=H).json()
    assert out["glossary_text"] == "벡스코\n녹산산단" and out["glossary_count"] == 2
    assert "ChatGPT" in out["base_glossary"] and "Anthropic" in out["base_glossary"]
