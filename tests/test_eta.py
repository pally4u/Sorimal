"""처리 단계 기록과 남은 시간 예상."""
import json
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient

from fakes import (
    FakeDiarizer,
    FakeDownloader,
    FakeEmbedderFactory,
    FakeLlmFactory,
    FakeTranscriber,
    ImmediateRunner,
    MemorySettingsRepo,
)
from sorimal.application.jobs import CreateJobCommand, JobService
from sorimal.application.settings_service import SettingsService
from sorimal.domain.eta import (
    MAX_SAMPLES,
    StageSample,
    estimate_for_media,
    estimate_remaining,
    planned_stages,
    stage_rates,
    stage_samples,
    timeline,
)
from sorimal.domain.models import Job, JobStatus, ProcessingMode, SourceType, Summary, Transcript, now_utc
from sorimal.infrastructure.storage import FileResultStore, InMemoryJobRepository, JsonSpeedHistory
from sorimal.presentation.api import Container, create_app

S = JobStatus


def _job(mode=ProcessingMode.WHISPER, diarize=False, source=SourceType.AUDIO_FILE) -> Job:
    return Job.new(source, "회의.m4a", mode, diarize)


def _at(job: Job, status: JobStatus, seconds_ago: float, fraction: float = 0.0) -> None:
    """status 단계로 넘어가 seconds_ago 초 전에 시작한 것으로 맞춘다."""
    job.advance(status, "")
    job.stages[-1].started_at = now_utc() - timedelta(seconds=seconds_ago)
    if fraction:
        job.report_stage_progress(fraction)


# ---- 지나갈 단계 ----
def test_지나갈_단계는_처리_방식에_따라_다르다():
    assert planned_stages(_job()) == (S.PREPARING, S.TRANSCRIBING, S.CORRECTING, S.SUMMARIZING)
    assert planned_stages(_job(diarize=True)) == (S.PREPARING, S.TRANSCRIBING, S.DIARIZING, S.CORRECTING, S.SUMMARIZING)
    # AI 직접 분석은 화자 구분 단계를 따로 두지 않는다(AI 가 받아쓰며 나눈다)
    assert planned_stages(_job(ProcessingMode.AI_DIRECT, diarize=True)) == (S.PREPARING, S.TRANSCRIBING, S.CORRECTING, S.SUMMARIZING)
    again = _job()
    again.based_on = "a" * 32
    assert planned_stages(again) == (S.PREPARING, S.CORRECTING, S.SUMMARIZING)


def test_단계마다_시작과_끝을_남기고_실패한_단계를_표시한다():
    job = _job()
    job.advance(S.PREPARING, "")
    job.advance(S.TRANSCRIBING, "")
    assert [r.status for r in job.stages] == [S.PREPARING, S.TRANSCRIBING]
    assert job.stages[0].ended_at is not None and job.stages[1].ended_at is None
    job.fail("받아쓰기 실패")
    assert job.stages[1].failed and job.stages[1].ended_at is not None
    states = [(v.status, v.state) for v in timeline(job, now_utc())]
    assert states == [(S.PREPARING, "done"), (S.TRANSCRIBING, "failed"), (S.CORRECTING, "wait"), (S.SUMMARIZING, "wait")]


def test_완료하면_마지막_단계를_닫는다():
    job = _job()
    for status in (S.PREPARING, S.TRANSCRIBING, S.CORRECTING, S.SUMMARIZING):
        job.advance(status, "")
    job.complete(Transcript.from_text("안녕"), Summary("요약", "ollama", "m"))
    assert all(r.ended_at is not None and not r.failed for r in job.stages)
    assert [v.state for v in timeline(job, now_utc())] == ["done"] * 4


def test_단계가_바뀌면_단계_안_진행률을_0으로_돌린다():
    job = _job()
    _at(job, S.PREPARING, 1, fraction=1.0)
    assert job.stage_fraction == 1.0
    job.advance(S.TRANSCRIBING, "")
    assert job.stage_fraction == 0.0


# ---- 남은 시간 ----
def test_지금_단계는_진행률로_늘여_잡고_남은_단계는_이전_기록으로_잡는다():
    job = _job()
    job.media_seconds = 600.0
    _at(job, S.PREPARING, 2)
    _at(job, S.TRANSCRIBING, 60, fraction=0.5)  # 60초에 절반 → 60초 남음
    samples = [StageSample("correcting", 600, 30), StageSample("summarizing", 300, 60)]  # 0.05, 0.2 초/초
    est = estimate_remaining(job, samples, now_utc())
    assert est.partial is False
    assert est.remaining == pytest.approx(60 + 0.05 * 600 + 0.2 * 600, abs=1.0)


def test_근거가_하나도_없으면_모른다고_한다():
    job = _job()
    _at(job, S.PREPARING, 2)
    _at(job, S.TRANSCRIBING, 1, fraction=0.01)  # 너무 이르다
    est = estimate_remaining(job, [], now_utc())
    assert est.remaining is None and est.partial is True


def test_일부만_알면_아는_만큼과_모자람을_함께_돌려준다():
    job = _job()
    _at(job, S.PREPARING, 2)
    _at(job, S.TRANSCRIBING, 30, fraction=0.25)  # 90초 남음, 원본 길이는 아직 모름
    est = estimate_remaining(job, [StageSample("summarizing", 100, 10)], now_utc())
    assert est.remaining == pytest.approx(90, abs=1.0)
    assert est.partial is True  # 원본 길이를 몰라 바로잡기·요약 시간을 더하지 못했다


def test_진행률이_이르면_이전_기록으로_지금_단계를_잡는다():
    job = _job()
    job.media_seconds = 100.0
    _at(job, S.PREPARING, 2)
    _at(job, S.TRANSCRIBING, 3, fraction=0.01)
    samples = [StageSample("transcribing:whisper", 200, 100), StageSample("correcting", 200, 10), StageSample("summarizing", 200, 40)]
    est = estimate_remaining(job, samples, now_utc())
    assert est.remaining == pytest.approx(47 + 5 + 20, abs=1.0)  # 0.5·0.05·0.2 초/초 × 100초, 지금 단계는 3초 지남
    assert est.partial is False


def test_끝난_작업과_실패한_작업():
    job = _job()
    for status in (S.PREPARING, S.TRANSCRIBING, S.CORRECTING, S.SUMMARIZING):
        job.advance(status, "")
    job.complete(Transcript.from_text("안녕"), Summary("요약", "ollama", "m"))
    assert estimate_remaining(job, [], now_utc()).remaining == 0.0
    failed = _job()
    failed.advance(S.PREPARING, "")
    failed.fail("x")
    assert estimate_remaining(failed, [], now_utc()).remaining is None


def test_속도는_원본_길이로_가중하고_짧은_원본은_뺀다():
    samples = [
        StageSample("summarizing", 600, 60),   # 0.1 초/초
        StageSample("summarizing", 1800, 360),  # 0.2 초/초 — 긴 기록이 더 무겁다
        StageSample("summarizing", 57, 26),    # 짧은 원본: 고정 시간이 커서 뺀다
        StageSample("summarizing", 0, 5),
    ]
    assert stage_rates(samples) == {"summarizing": pytest.approx(420 / 2400)}
    assert stage_rates([StageSample("correcting", 57, 1)]) == {}


def test_원본_길이만으로_예상은_기록이_모자라면_None():
    keys = ("transcribing:whisper", "correcting", "summarizing")
    samples = [StageSample("transcribing:whisper", 600, 120), StageSample("correcting", 600, 30)]
    assert estimate_for_media(samples, 3600, keys) is None
    samples.append(StageSample("summarizing", 300, 75))  # 10분보다 짧은 기록만 있으면 안내하지 않는다
    assert estimate_for_media(samples, 3600, keys) is None
    samples.append(StageSample("summarizing", 600, 150))
    assert estimate_for_media(samples, 3600, keys) == pytest.approx(3600 * (0.2 + 0.05 + 0.25))


def test_속도_기록은_끝난_작업에서만_원본_길이를_알_때_뽑는다():
    job = _job()
    for status in (S.PREPARING, S.TRANSCRIBING, S.CORRECTING, S.SUMMARIZING):
        job.advance(status, "")
    job.complete(Transcript.from_text("안녕"), Summary("요약", "ollama", "m"))
    assert stage_samples(job, now_utc()) == []  # 원본 길이를 모름
    job.media_seconds = 120.0
    keys = [s.key for s in stage_samples(job, now_utc())]
    assert keys == ["preparing:audio_file", "transcribing:whisper", "correcting", "summarizing"]


# ---- 속도 기록 파일 ----
def test_속도_기록_파일은_상한까지만_남긴다(tmp_path):
    history = JsonSpeedHistory(tmp_path / "speed.json")
    assert history.load() == []
    history.add([StageSample("summarizing", 100, float(i)) for i in range(MAX_SAMPLES + 5)])
    loaded = history.load()
    assert len(loaded) == MAX_SAMPLES and loaded[0].seconds == 5.0


def test_깨진_속도_기록은_비우고_형식이_틀린_줄은_뺀다(tmp_path):
    path = tmp_path / "speed.json"
    path.write_text("{깨짐", encoding="utf-8")
    assert JsonSpeedHistory(path).load() == []
    path.write_text(json.dumps([{"key": "correcting", "media_seconds": 10, "seconds": 1}, {"key": "x"}]), encoding="utf-8")
    assert JsonSpeedHistory(path).load() == [StageSample("correcting", 10.0, 1.0)]


# ---- 작업 흐름과 API ----
@pytest.fixture
def app(tmp_path):
    repo = MemorySettingsRepo()
    store = FileResultStore(tmp_path)
    factory = FakeLlmFactory()
    transcriber = FakeTranscriber()
    history = JsonSpeedHistory(tmp_path / "speed_history.json")
    jobs = JobService(
        jobs=InMemoryJobRepository(),
        settings=repo,
        downloader=FakeDownloader(),
        transcriber=transcriber,
        diarizer=FakeDiarizer(),
        llm_factory=factory,
        store=store,
        runner=ImmediateRunner(),
        history=history,
    )
    container = Container(
        jobs=jobs,
        settings=SettingsService(repo, factory, transcriber, FakeDiarizer(), FakeEmbedderFactory(installed=False)),
        store=store,
    )
    return TestClient(create_app(container)), jobs, history, tmp_path


def _upload(jobs: JobService, tmp_path, name="incoming"):
    upload = tmp_path / name
    upload.write_bytes(b"ID3fake")
    return jobs.create(CreateJobCommand(SourceType.AUDIO_FILE, upload_path=upload, upload_name="talk.mp3"))


def test_작업은_단계를_거치며_기록되고_끝나면_속도를_남긴다(app):
    _, jobs, history, tmp_path = app
    job = _upload(jobs, tmp_path)
    assert job.status is S.DONE
    assert [r.status for r in job.stages] == [S.PREPARING, S.TRANSCRIBING, S.CORRECTING, S.SUMMARIZING]
    assert job.media_seconds == 4.0  # 받아쓰기 결과의 길이
    assert {s.key for s in history.load()} == {"preparing:audio_file", "transcribing:whisper", "correcting", "summarizing"}


def test_다시_요약은_원문_준비_바로잡기_요약만_거친다(app):
    _, jobs, _, tmp_path = app
    first = _upload(jobs, tmp_path)
    again = jobs.resummarize(first.id)
    assert again.status is S.DONE
    assert [r.status for r in again.stages] == [S.PREPARING, S.CORRECTING, S.SUMMARIZING]
    assert again.media_seconds == 4.0


def test_유튜브는_받은_영상_길이를_원본_길이로_쓴다(tmp_path):
    from sorimal.application.ports import DownloadedAudio
    from fakes import MemoryJobs, TmpStore

    class LongVideo(FakeDownloader):
        def download(self, url, workdir, progress):
            got = super().download(url, workdir, progress)
            return DownloadedAudio(path=got.path, title=got.title, duration=3600.0)

    class NoDuration(FakeTranscriber):
        def transcribe(self, audio, options, progress):
            result = super().transcribe(audio, options, progress)
            result.transcript = Transcript(result.transcript.segments, language="ko", duration=None)
            return result

    jobs = JobService(
        jobs=MemoryJobs(), settings=MemorySettingsRepo(), downloader=LongVideo(), transcriber=NoDuration(),
        diarizer=FakeDiarizer(), llm_factory=FakeLlmFactory(), store=TmpStore(tmp_path), runner=ImmediateRunner(),
    )
    job = jobs.create(CreateJobCommand(SourceType.YOUTUBE, url="https://youtu.be/abc", rights_confirmed=True))
    assert job.status is S.DONE and job.media_seconds == 3600.0


def test_API는_단계와_예상_시간과_교정_전_원문을_돌려준다(app):
    client, jobs, _, tmp_path = app
    job = _upload(jobs, tmp_path)
    body = client.get(f"/api/jobs/{job.id}").json()
    assert [(s["status"], s["state"]) for s in body["stages"]] == [
        ("preparing", "done"), ("transcribing", "done"), ("correcting", "done"), ("summarizing", "done"),
    ]
    assert all(s["seconds"] is not None for s in body["stages"])
    assert body["eta_seconds"] == 0.0 and body["eta_partial"] is False
    assert body["media_seconds"] == 4.0
    assert body["candidate_count"] == 0
    assert body["stage_fraction"] == 1.0  # 마지막(요약) 단계를 끝까지 마쳤다
    assert body["raw_transcript"] is None  # 바뀐 것이 없으면 교정 전 원문도 없다
    listed = client.get("/api/jobs").json()[0]
    assert listed["stages"][0]["state"] == "done" and "transcript" not in listed


def test_1시간_예상은_기록이_없으면_null_있으면_초(app):
    client, jobs, history, tmp_path = app
    assert client.get("/api/estimate", params={"media_seconds": 3600}).json() == {"media_seconds": 3600.0, "seconds": None}
    history.add([
        StageSample("transcribing:whisper", 600, 120),
        StageSample("correcting", 600, 6),
        StageSample("summarizing", 600, 180),
    ])
    body = client.get("/api/estimate", params={"media_seconds": 3600}).json()
    assert body["seconds"] == pytest.approx(3600 * (0.2 + 0.01 + 0.3))
    assert client.get("/api/estimate", params={"media_seconds": 0}).status_code == 422
