"""받아쓰기·요약 품질 기능(교정 사전 등)이 작업 흐름·설정·저장·API 에 이어지는지."""
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from fakes import (
    FakeDiarizer,
    FakeDownloader,
    FakeEmbedderFactory,
    FakeLlm,
    FakeLlmFactory,
    FakeTranscriber,
    ImmediateRunner,
    MemoryJobs,
    MemorySettingsRepo,
    TmpStore,
)
from sorimal.application.jobs import CreateJobCommand, JobService
from sorimal.application.settings_service import SettingsService, SettingsUpdate
from sorimal.domain.corrections import CorrectionRule, parse_rules
from sorimal.domain.errors import DomainError
from sorimal.domain.models import JobStatus, ProcessingMode, Segment, SourceType
from sorimal.domain.providers import ProviderKind
from sorimal.domain.settings import default_settings
from sorimal.infrastructure.storage import FileResultStore, InMemoryJobRepository, JsonSettingsRepository
from sorimal.presentation.api import Container, create_app

H = {"x-sorimal": "1"}
SEGMENTS = [Segment(0.0, 2.0, "채치 GPT 와 엔트로픽 이야기."), Segment(2.0, 4.0, "채치GPT 는 대화형입니다.")]
PLAIN = [Segment(0.0, 2.0, "오늘은 데이터 이야기를 합니다."), Segment(2.0, 4.0, "엔트로픽 발표도 있습니다.")]  # 용어집에 걸리는 틀린 표기 없음


def _settings(rules: str = ""):
    s = default_settings()
    s.corrections = parse_rules(rules)
    return s


def _service(tmp_path: Path, settings=None, **overrides):
    parts = dict(
        jobs=MemoryJobs(),
        settings=MemorySettingsRepo(settings or _settings()),
        downloader=FakeDownloader(),
        transcriber=FakeTranscriber(SEGMENTS),
        diarizer=FakeDiarizer(),
        llm_factory=FakeLlmFactory(),
        store=TmpStore(tmp_path),
        runner=ImmediateRunner(),
    )
    parts.update(overrides)
    return JobService(**parts), parts


def _upload(tmp_path: Path) -> Path:
    path = tmp_path / "incoming-upload"
    path.write_bytes(b"ID3fake")
    return path


def _audio_job(service, tmp_path, **kw):
    return service.create(
        CreateJobCommand(SourceType.AUDIO_FILE, upload_path=_upload(tmp_path), upload_name="강연.mp3", **kw)
    )


class TestCorrectionFlow:
    def test_받아쓴_원문에_교정_사전을_적용하고_교정_전_원문을_남긴다(self, tmp_path):
        service, parts = _service(tmp_path, _settings("채치 GPT => ChatGPT\n엔트로픽 => Anthropic\n없는말 => 무관"))
        job = _audio_job(service, tmp_path)
        assert job.status is JobStatus.DONE, job.error
        assert job.transcript.plain_text() == "ChatGPT 와 Anthropic 이야기.\nChatGPT 는 대화형입니다."
        assert "채치 GPT" in job.raw_transcript.plain_text()
        assert job.notes == [
            "용어 힌트 3개를 받아쓰기에 넣었습니다(교정 사전 3개).",
            "교정 사전으로 3건을 바꿨습니다(채치 GPT 2건, 엔트로픽 1건). 교정 전 원문도 저장합니다.",
        ]
        prompts = "\n".join(parts["llm_factory"].llm.prompts)
        assert "ChatGPT" in prompts and "채치" not in prompts  # 요약 모델은 교정한 원문만 본다

    def test_맞는_표기가_0건이면_원문을_그대로_쓰고_알린다(self, tmp_path):
        service, _ = _service(tmp_path, _settings("없는말 => 무관"), transcriber=FakeTranscriber(PLAIN))
        job = _audio_job(service, tmp_path)
        assert job.raw_transcript is None and job.transcript.plain_text() == "오늘은 데이터 이야기를 합니다.\n엔트로픽 발표도 있습니다."
        assert job.notes[-1] == "교정 사전: 규칙 1개 중 원문에 맞는 표기가 0건이었습니다."

    def test_사전이_비면_아무_기록도_없다(self, tmp_path):
        service, _ = _service(tmp_path, transcriber=FakeTranscriber(PLAIN))
        job = _audio_job(service, tmp_path)
        assert job.notes == [] and job.raw_transcript is None

    def test_사전이_없어도_기본_용어집으로_발음이_비슷한_표기를_맞춘다(self, tmp_path):
        service, parts = _service(tmp_path)
        job = _audio_job(service, tmp_path)
        assert job.status is JobStatus.DONE, job.error
        assert job.transcript.plain_text() == "ChatGPT 와 엔트로픽 이야기.\nChatGPT 는 대화형입니다."
        assert job.raw_transcript.plain_text() == "채치 GPT 와 엔트로픽 이야기.\n채치GPT 는 대화형입니다."
        assert job.notes == [
            "발음이 비슷한 표기 2곳을 용어집 표기로 바꿨습니다(채치 GPT → ChatGPT 1곳, 채치GPT → ChatGPT 1곳). "
            "교정 전 원문도 저장합니다. 잘못 바뀐 것은 교정 전 원문에서 확인하세요."
        ]
        assert "채치" not in "\n".join(parts["llm_factory"].llm.prompts)

    def test_교정_사전을_먼저_적용하고_남은_표기를_용어집으로_맞춘다(self, tmp_path):
        segments = [Segment(0.0, 2.0, "엔트로픽 과 최치 pt는 다릅니다.")]
        service, _ = _service(tmp_path, _settings("엔트로픽 => Anthropic"), transcriber=FakeTranscriber(segments))
        job = _audio_job(service, tmp_path)
        assert job.transcript.plain_text() == "Anthropic 과 ChatGPT는 다릅니다."
        assert job.raw_transcript.plain_text() == "엔트로픽 과 최치 pt는 다릅니다."  # 두 단계 모두의 교정 전
        assert job.notes[-2].startswith("교정 사전으로 1건을 바꿨습니다(엔트로픽 1건)")
        assert job.notes[-1].startswith("발음이 비슷한 표기 1곳을 용어집 표기로 바꿨습니다(최치 pt → ChatGPT 1곳)")

    def test_AI_직접_분석_원문에도_적용한다(self, tmp_path):
        llm = FakeLlm(audio_answer="=====원문=====\n엔트로픽 발표")
        service, _ = _service(tmp_path, _settings("엔트로픽 => Anthropic"), llm_factory=FakeLlmFactory(llm))
        service_settings = service._settings.load()
        service_settings.llm.provider = ProviderKind.GEMINI
        service_settings.llm.config().api_key = "key"
        job = _audio_job(service, tmp_path, mode=ProcessingMode.AI_DIRECT)
        assert job.status is JobStatus.DONE, job.error
        assert job.transcript.plain_text() == "Anthropic 발표"


class TestTranscriptCheckFlow:
    def test_교정한_원문의_결함을_경고로_남긴다(self, tmp_path):
        segments = [Segment(0.0, 5.0, "엔트로픽 발표를 시작합니다."), Segment(300.0, 302.0, "다음 영상에서 만나요.")]
        service, _ = _service(tmp_path, _settings("엔트로픽 => Anthropic"), transcriber=FakeTranscriber(segments))
        job = _audio_job(service, tmp_path)
        assert job.status is JobStatus.DONE, job.error
        assert any(w.startswith("받아쓰기 환각으로 흔한 문구 1건: '다음 영상에서 만나요.'(5:00)") for w in job.warnings)
        assert any(w.startswith("받아쓴 내용이 3분 넘게 없는 곳 1곳: 0:05~5:00") for w in job.warnings)

    def test_깨끗한_원문은_결함_경고가_없다(self, tmp_path):
        service, _ = _service(tmp_path)
        job = _audio_job(service, tmp_path)
        assert not any("환각" in w or "되풀이" in w or "3분 넘게" in w for w in job.warnings)


class TestCorrectionSettings:
    def _svc(self, repo):
        return SettingsService(repo, FakeLlmFactory(), FakeTranscriber(), FakeDiarizer())

    def test_사전_전체를_글로_바꾸고_보여_준다(self):
        repo = MemorySettingsRepo()
        view = self._svc(repo).update(SettingsUpdate(corrections_text="# 메모\n채치 GPT => ChatGPT\n\n엔트로픽 → Anthropic"))
        assert view.corrections_count == 2
        assert view.corrections_text == "채치 GPT => ChatGPT\n엔트로픽 => Anthropic"
        assert repo.settings.corrections[1] == CorrectionRule("엔트로픽", "Anthropic")

    def test_잘못된_사전은_저장하지_않는다(self):
        repo = MemorySettingsRepo()
        with pytest.raises(DomainError, match="1번째 줄"):
            self._svc(repo).update(SettingsUpdate(corrections_text="형식없음"))
        assert repo.saved == 0

    def test_규칙_하나_더하기(self):
        repo = MemorySettingsRepo(_settings("엔트로픽 => 앤트로픽"))
        view = self._svc(repo).add_correction("엔트로픽", "Anthropic")
        assert view.corrections_text == "엔트로픽 => Anthropic"
        view = self._svc(repo).add_correction("황선은", "황선웅")
        assert view.corrections_count == 2

    def test_설정_파일에_저장하고_다시_읽는다(self, tmp_path):
        repo = JsonSettingsRepository(tmp_path / "settings.json")
        settings = _settings("채치 GPT => ChatGPT")
        repo.save(settings)
        data = json.loads((tmp_path / "settings.json").read_text(encoding="utf-8"))
        assert data["corrections"] == [{"wrong": "채치 GPT", "right": "ChatGPT"}]
        assert repo.load().corrections == settings.corrections

    def test_설정_파일의_잘못된_규칙은_읽기_실패로_알린다(self, tmp_path):
        path = tmp_path / "settings.json"
        path.write_text(json.dumps({"corrections": [{"wrong": "가", "right": "나"}]}), encoding="utf-8")
        with pytest.raises(Exception, match="두 글자"):
            JsonSettingsRepository(path).load()


@pytest.fixture
def api(tmp_path):
    repo = MemorySettingsRepo(_settings("채치 GPT => ChatGPT"))
    store = FileResultStore(tmp_path)
    factory = FakeLlmFactory()
    transcriber = FakeTranscriber(SEGMENTS)
    jobs = JobService(
        jobs=InMemoryJobRepository(),
        settings=repo,
        downloader=FakeDownloader(),
        transcriber=transcriber,
        diarizer=FakeDiarizer(),
        llm_factory=factory,
        store=store,
        runner=ImmediateRunner(),
    )
    container = Container(
        jobs=jobs,
        settings=SettingsService(repo, factory, transcriber, FakeDiarizer(), FakeEmbedderFactory()),
        store=store,
    )
    return TestClient(create_app(container)), repo


class TestCorrectionApi:
    def test_설정에_사전이_보이고_바꿀_수_있다(self, api):
        client, repo = api
        assert client.get("/api/settings").json()["corrections_text"] == "채치 GPT => ChatGPT"
        res = client.put("/api/settings", json={"corrections_text": "엔트로픽 => Anthropic"}, headers=H)
        assert res.status_code == 200 and res.json()["corrections_count"] == 1
        bad = client.put("/api/settings", json={"corrections_text": "형식없음"}, headers=H)
        assert bad.status_code == 400 and "1번째 줄" in bad.json()["detail"]

    def test_규칙_하나_더하기(self, api):
        client, repo = api
        res = client.post("/api/corrections", json={"wrong": "엔트로픽", "right": "Anthropic"}, headers=H)
        assert res.status_code == 200 and res.json()["corrections_count"] == 2
        bad = client.post("/api/corrections", json={"wrong": "가", "right": "나"}, headers=H)
        assert bad.status_code == 400

    def test_작업_처리_기록과_교정_전_원문_내려받기(self, api):
        client, _ = api
        res = client.post(
            "/api/jobs", data={"source_type": "audio_file"}, files={"file": ("강연.mp3", b"ID3fake")}, headers=H
        )
        job_id = res.json()["id"]
        detail = client.get(f"/api/jobs/{job_id}").json()
        assert detail["status"] == "done" and detail["raw_transcript_available"] is True
        assert detail["notes"][-1].startswith("교정 사전으로 2건")
        assert "ChatGPT" in detail["transcript"]
        raw = client.get(f"/api/jobs/{job_id}/download/transcript_raw")
        assert raw.status_code == 200 and "채치 GPT" in raw.text
        assert "%EC%9B%90%EB%AC%B8_%EA%B5%90%EC%A0%95%EC%A0%84" in raw.headers["content-disposition"]  # 원문_교정전


YT = "https://www.youtube.com/watch?v=abc"


class TestTermsFlow:
    def test_직접_입력_교정_사전_유튜브_정보를_합쳐_받아쓰기에_넘긴다(self, tmp_path):
        downloader = FakeDownloader("BUSAN DATA WEEK 2026", "기조강연 최민호 교수 #부산데이터위크", ("00:00 Anthropic 소개",))
        transcriber = FakeTranscriber(SEGMENTS)
        service, _ = _service(tmp_path, _settings("엔트로픽 => Anthropic"), downloader=downloader, transcriber=transcriber)
        job = service.create(
            CreateJobCommand(SourceType.YOUTUBE, url=YT, rights_confirmed=True, terms_text="ChatGPT\n최민호 교수")
        )
        assert job.status is JobStatus.DONE, job.error
        expected = ("ChatGPT", "최민호 교수", "Anthropic", "BUSAN DATA WEEK 2026", "부산데이터위크")
        assert transcriber.calls[0].hotwords == expected and job.terms == expected
        # 앞에는 "자막이 없어 음성을 받아썼다"는 기록이 온다(자막 확인이 먼저)
        assert "용어 힌트 5개를 받아쓰기에 넣었습니다(직접 입력 2개, 교정 사전 1개, 유튜브 정보 2개)." in job.notes

    def test_용어가_없으면_힌트도_기록도_없다(self, tmp_path):
        transcriber = FakeTranscriber(PLAIN)
        service, _ = _service(tmp_path, transcriber=transcriber)
        job = _audio_job(service, tmp_path)
        assert transcriber.calls[0].hotwords == () and job.notes == []

    def test_잘못된_용어는_작업을_만들지_않고_올린_파일을_지운다(self, tmp_path):
        service, parts = _service(tmp_path)
        upload = _upload(tmp_path)
        with pytest.raises(DomainError, match="2~40자"):
            service.create(CreateJobCommand(SourceType.AUDIO_FILE, upload_path=upload, upload_name="a.mp3", terms_text="가"))
        assert not upload.exists() and parts["jobs"].list() == []

    def test_AI_직접_분석에는_프롬프트로_넘긴다(self, tmp_path):
        llm = FakeLlm(audio_answer="=====원문=====\nAnthropic 발표")
        service, _ = _service(tmp_path, llm_factory=FakeLlmFactory(llm))
        settings = service._settings.load()
        settings.llm.provider = ProviderKind.GEMINI
        settings.llm.config().api_key = "key"
        job = _audio_job(service, tmp_path, mode=ProcessingMode.AI_DIRECT, terms_text="Anthropic")
        assert job.status is JobStatus.DONE, job.error
        assert "이 표기로 쓴다(들리지 않은 용어는 쓰지 않는다): Anthropic" in llm.prompts[0]

    def test_유튜브_정보에서_후보만_뽑는다(self, tmp_path):
        downloader = FakeDownloader("Busan Data Week", "주최 부산정보산업진흥원")
        service, _ = _service(tmp_path, downloader=downloader)
        assert service.suggest_terms(YT, True) == ("Busan Data Week", "부산정보산업진흥원")
        assert downloader.calls == []  # 오디오는 받지 않는다
        with pytest.raises(DomainError, match="이용약관"):
            service.suggest_terms(YT, False)
        with pytest.raises(DomainError, match="유튜브 주소"):
            service.suggest_terms("https://example.com/v", True)


class TestTermsApi:
    def test_작업_생성에_용어를_받고_상세에_보여_준다(self, api):
        client, _ = api
        res = client.post(
            "/api/jobs",
            data={"source_type": "audio_file", "terms": "Anthropic, 최민호 교수"},
            files={"file": ("강연.mp3", b"ID3fake")},
            headers=H,
        )
        detail = client.get(f"/api/jobs/{res.json()['id']}").json()
        assert detail["terms"] == ["Anthropic", "최민호 교수", "ChatGPT"]
        bad = client.post(
            "/api/jobs", data={"source_type": "audio_file", "terms": "가"}, files={"file": ("a.mp3", b"ID3")}, headers=H
        )
        assert bad.status_code == 400 and "2~40자" in bad.json()["detail"]

    def test_유튜브_용어_후보(self, api):
        client, _ = api
        res = client.post("/api/youtube/terms", json={"url": YT, "rights_confirmed": True}, headers=H)
        assert res.status_code == 200 and res.json() == {"terms": []}  # 가짜 영상 제목 '테스트 영상'에는 고유명사가 없다
        res = client.post("/api/youtube/terms", json={"url": YT}, headers=H)
        assert res.status_code == 400


VARIANT_SEGMENTS = [
    Segment(0.0, 5.0, "의사결정이 중요합니다. 의사결정 구조를 봅니다."),
    Segment(5.0, 9.0, "의사격정이 늦으면 부산 데이터 위기 행사도 늦습니다."),
]


class TestCandidatesAndResummary:
    def test_작업이_끝나면_교정_후보를_남긴다(self, tmp_path):
        service, _ = _service(tmp_path, transcriber=FakeTranscriber(VARIANT_SEGMENTS))
        job = _audio_job(service, tmp_path, terms_text="부산데이터위크")
        assert [(v.wrong, v.right, v.from_hint) for v in job.candidates] == [
            ("부산 데이터 위기", "부산데이터위크", True),
            ("의사격정", "의사결정", False),
        ]

    def test_지금_교정_사전으로_다시_요약하고_받아쓰기는_다시_하지_않는다(self, tmp_path):
        transcriber = FakeTranscriber(VARIANT_SEGMENTS)
        settings = _settings("의사격정 => 의사결정")
        service, parts = _service(tmp_path, settings, transcriber=transcriber)
        first = _audio_job(service, tmp_path)
        settings.corrections = parse_rules("의사격정 => 의사결정\n부산 데이터 위기 => 부산데이터위크")
        again = service.resummarize(first.id)
        assert again.status is JobStatus.DONE, again.error
        assert len(transcriber.calls) == 1  # 받아쓰기는 한 번만
        assert again.id != first.id and again.based_on == first.id and again.title == first.title
        assert "부산데이터위크" in again.transcript.plain_text() and "의사격정" not in again.transcript.plain_text()
        assert "의사격정" in again.raw_transcript.plain_text()  # 원래 작업의 교정 전 원문에서 시작한다
        assert again.notes[0].startswith("받아쓰기는 다시 하지 않고")
        assert again.candidates == ()

    def test_원문이_없거나_진행_중이면_다시_요약할_수_없다(self, tmp_path):
        service, parts = _service(tmp_path, runner=_NoRun())
        job = _audio_job(service, tmp_path)
        with pytest.raises(DomainError, match="끝난 뒤에"):
            service.resummarize(job.id)
        job.fail("실패")
        with pytest.raises(DomainError, match="원문이 없는"):
            service.resummarize(job.id)


class _NoRun:
    def submit(self, fn, *args):
        pass


class TestCandidatesApi:
    def test_상세에_후보가_보이고_다시_요약을_만든다(self, api):
        client, repo = api
        res = client.post("/api/jobs", data={"source_type": "audio_file"}, files={"file": ("강연.mp3", b"ID3fake")}, headers=H)
        job_id = res.json()["id"]
        assert client.get(f"/api/jobs/{job_id}").json()["candidates"] == []
        again = client.post(f"/api/jobs/{job_id}/resummarize", headers=H)
        assert again.status_code == 201 and again.json()["based_on"] == job_id
        assert client.post("/api/jobs/0123456789abcdef0123456789abcdef/resummarize", headers=H).status_code == 404


def test_유튜브_용어_후보_빈_주소는_한국어로_안내한다(api):
    client, _ = api
    res = client.post("/api/youtube/terms", json={"url": "", "rights_confirmed": True}, headers=H)
    assert res.status_code == 400 and "유튜브 주소" in res.json()["detail"]
