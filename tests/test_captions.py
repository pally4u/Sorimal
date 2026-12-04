"""유튜브 자막: 영상 언어에 맞는 자막(올린 사람 → 자동 생성 원래 언어)이 있으면 받아쓰기 없이 자막으로 요약한다."""
from dataclasses import fields, replace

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
from sorimal.application.errors import DownloadError
from sorimal.application.jobs import CreateJobCommand, JobService
from sorimal.application.ports import CaptionLookup, VideoInfo
from sorimal.application.settings_service import SettingsService
from sorimal.domain.captions import pick_auto_caption_language, pick_caption_language
from sorimal.domain.corrections import CorrectionRule
from sorimal.domain.eta import planned_stages, stage_key
from sorimal.domain.models import CaptionSource, Job, JobStatus as S, ProcessingMode, Segment, SourceType
from sorimal.domain.settings import default_settings
from sorimal.domain.term_discovery import TERM_SCHEMA
from sorimal.infrastructure.storage import FileResultStore, InMemoryJobRepository
from sorimal.infrastructure.subtitles import parse_vtt
from sorimal.presentation.api import Container, create_app

URL = "https://youtu.be/abcdefghijk"
H = {"x-sorimal": "1"}  # 변경 요청에 필요한 전용 헤더(CSRF 방지)
CAPTION_LINES = (
    Segment(0.0, 3.0, "쏘리말 정기 회의를 시작합니다."),
    Segment(3.0, 7.0, "오늘은 새 화면의 예상 시간 표시를 정합니다."),
    Segment(7.0, 11.0, "다음 회의는 목요일 오후 두 시입니다."),
)


def _captions(language="ko", segments=CAPTION_LINES, languages=("ko",), source=CaptionSource.UPLOADER, auto_languages=()):
    return CaptionLookup(
        info=VideoInfo("가상 팀 회의", "회의 기록 영상", ("시작", "결정")),
        duration=11.0,
        language=language,
        source=source if language else None,
        segments=segments,
        languages=languages,
        auto_languages=auto_languages,
    )


def _auto(segments=CAPTION_LINES):
    return _captions(segments=segments, languages=(), source=CaptionSource.AUTO, auto_languages=("ko",))


def _service(tmp_path, downloader, settings=None, transcriber=None):
    factory = FakeLlmFactory()
    transcriber = transcriber or FakeTranscriber()
    jobs = JobService(
        jobs=MemoryJobs(), settings=MemorySettingsRepo(settings), downloader=downloader, transcriber=transcriber,
        diarizer=FakeDiarizer(), llm_factory=factory, store=TmpStore(tmp_path), runner=ImmediateRunner(),
    )
    return jobs, transcriber, factory


def _youtube(jobs, **kw):
    return jobs.create(CreateJobCommand(SourceType.YOUTUBE, url=URL, rights_confirmed=True, **kw))


# ---- 자막 언어 고르기 (도메인) ----
@pytest.mark.parametrize(
    ("available", "preferred", "expected"),
    [
        (("ko",), ("ko", None), "ko"),
        (("en", "ko-KR"), (None, "ko"), "ko-KR"),  # 설정이 자동이면 영상 언어로
        (("ko", "ko-KR"), ("ko-KR", None), "ko-KR"),  # 정확히 같은 코드가 먼저
        (("en",), (None, "ko"), None),  # 영상 언어와 다른 자막(번역일 수 있음)은 쓰지 않는다
        (("en",), (None, None), "en"),  # 언어를 모르면 자막이 하나뿐일 때만
        (("en", "ja"), (None, None), None),
        ((), ("ko", "ko"), None),
    ],
)
def test_자막_언어는_설정_언어나_영상_언어와_맞는_것만_고른다(available, preferred, expected):
    assert pick_caption_language(available, preferred) == expected


@pytest.mark.parametrize(
    ("originals", "setting", "expected"),
    [
        (("ko",), None, "ko"),  # 원래 언어 트랙이 하나면 그것
        (("ko",), "ko", "ko"),
        (("ko",), "en", None),  # 설정한 언어와 다르면 쓰지 않는다
        (("en-US", "id", "ko"), None, None),  # 여럿이면 어느 것이 영상의 말인지 모른다
        (("en-US", "id", "ko"), "ko", "ko"),  # 받아쓰기 언어를 설정하면 고를 수 있다
        ((), None, None),
    ],
)
def test_자동_생성_자막은_원래_언어_트랙이_분명할_때만_쓴다(originals, setting, expected):
    assert pick_auto_caption_language(originals, setting) == expected


# ---- VTT 읽기 (인프라) ----
def test_VTT_자막을_구간으로_읽고_태그와_반복을_뺀다():
    text = (
        "﻿WEBVTT\nKind: captions\nLanguage: ko\n\n"
        "NOTE 메모 블록\n\n"
        "00:00:01.000 --> 00:00:03.500 align:start position:0%\n<c.colorE5E5E5>첫 번째</c> 문장&amp;입니다\n\n"
        "00:00:03.500 --> 00:00:05.000\n첫 번째 문장&amp;입니다\n\n"  # 바로 앞과 같은 글
        "00:00:05.000 --> 00:00:06.000\n   \n\n"  # 빈 구간
        "1:02:03.250 --> 1:02:04.000\n두 줄로\n나뉜 자막\n"
    )
    segments = parse_vtt(text)
    assert [(s.start, s.end, s.text) for s in segments] == [
        (1.0, 3.5, "첫 번째 문장&입니다"),
        (3723.25, 3724.0, "두 줄로 나뉜 자막"),
    ]


def test_VTT_가_비었으면_구간_0개():
    assert parse_vtt("WEBVTT\n\n") == ()
    assert parse_vtt("WEBVTT\n\n", rolling=True) == ()


def test_자동_생성_자막은_올라가며_반복되는_줄을_한_번씩만_읽는다():
    # 유튜브 자동 생성 자막 모양: 낱말 시각 태그 + 앞 줄이 다음 자막 첫 줄로 다시 나옴 + 10ms 짜리 반복 자막
    text = "\n".join([
        "WEBVTT", "Kind: captions", "Language: ko", "",
        "00:00:00.100 --> 00:00:01.990 align:start position:0%", " ",
        "가상<00:00:00.200><c> 회의를</c><00:00:00.500><c> 시작합니다</c>", "",
        "00:00:01.990 --> 00:00:02.000 align:start position:0%", "가상 회의를 시작합니다", " ", "",
        "00:00:02.000 --> 00:00:02.789 align:start position:0%", "가상 회의를 시작합니다", "안건은 두 가지입니다.", "",
        "00:00:02.789 --> 00:00:02.799 align:start position:0%", "안건은 두 가지입니다.", " ", "",
        "00:00:02.799 --> 00:00:03.490 align:start position:0%", "안건은 두 가지입니다.", "&gt;&gt; 첫<00:00:03.000><c> 번째는요?</c>", "",
    ])
    segments = parse_vtt(text, rolling=True)
    assert [s.text for s in segments] == ["가상 회의를 시작합니다", "안건은 두 가지입니다.", "첫 번째는요?"]
    assert [s.start for s in segments] == [0.1, 2.0, 2.799]


# ---- 작업 흐름 (응용) ----
def test_자막이_있으면_오디오를_받지_않고_자막으로_요약한다(tmp_path):
    downloader = FakeDownloader(captions=_captions())
    jobs, transcriber, factory = _service(tmp_path, downloader)
    job = _youtube(jobs, terms_text="정기 회의")
    assert job.status is S.DONE, job.error
    assert downloader.calls == [] and transcriber.calls == []  # 오디오도 받아쓰기도 없음
    assert job.caption_source is CaptionSource.UPLOADER and job.engine == "유튜브 올린 사람이 만든 자막 (ko)"
    assert [r.status for r in job.stages] == [S.PREPARING, S.CORRECTING, S.SUMMARIZING]
    assert job.title == "가상 팀 회의" and job.media_seconds == 11.0
    assert job.transcript.plain_text().splitlines()[1] == "오늘은 새 화면의 예상 시간 표시를 정합니다."
    assert "자막: 유튜브 올린 사람이 만든 자막(ko, 3줄)로 요약했습니다 — 음성은 받아쓰지 않았습니다." in job.notes
    assert any("표기 확인에 씁니다" in n for n in job.notes)  # 받아쓰기에 넣었다고 하지 않는다
    assert TERM_SCHEMA not in factory.llm.schemas  # 용어 찾기(LLM)를 부르지 않았다


def test_자막에는_교정_사전만_적용하고_발음_맞추기는_하지_않는다(tmp_path):
    settings = replace(default_settings(), glossary=("소리말",))
    # 같은 글을 받아쓰기로 받으면 발음 맞추기가 '쏘리말'을 '소리말'로 바꾼다 — 그래서 자막에서 그대로인 것이 의미가 있다
    whisper_jobs, _, _ = _service(tmp_path / "w", FakeDownloader(), settings, FakeTranscriber(list(CAPTION_LINES)))
    assert "소리말 정기" in _youtube(whisper_jobs).transcript.plain_text()

    jobs, _, _ = _service(tmp_path / "c", FakeDownloader(captions=_captions()), settings)
    job = _youtube(jobs)
    assert "쏘리말 정기" in job.transcript.plain_text()
    assert any("교정 사전만 적용" in n for n in job.notes)

    ruled = replace(settings, corrections=(CorrectionRule("목요일", "금요일"),))
    jobs, _, _ = _service(tmp_path / "r", FakeDownloader(captions=_captions()), ruled)
    job = _youtube(jobs)
    assert "금요일 오후" in job.transcript.plain_text() and job.raw_transcript is not None


def test_자동_생성_자막은_받아쓰기처럼_발음_맞추기까지_모두_적용한다(tmp_path):
    settings = replace(default_settings(), glossary=("소리말",))
    downloader = FakeDownloader(captions=_auto())
    jobs, transcriber, _ = _service(tmp_path, downloader, settings)
    job = _youtube(jobs)
    assert job.status is S.DONE and job.caption_source is CaptionSource.AUTO
    assert downloader.calls == [] and transcriber.calls == []
    assert job.engine == "유튜브 자동 생성 자막 (ko)"
    assert "소리말 정기" in job.transcript.plain_text()  # 자동 생성 자막도 음성 인식이라 교정한다
    assert not any("교정 사전만 적용" in n for n in job.notes)


def test_자막_사용은_선택_사항이_아니다():
    # 자막이 있으면 늘 쓰고 없을 때만 받아쓴다 — 끄는 옵션을 두지 않는다
    assert "use_captions" not in {f.name for f in fields(CreateJobCommand)}


def test_자막이_없으면_받아쓰고_이유를_남긴다(tmp_path):
    downloader = FakeDownloader()
    jobs, transcriber, _ = _service(tmp_path, downloader)
    job = _youtube(jobs)
    assert job.status is S.DONE and not job.from_captions and len(transcriber.calls) == 1
    assert "자막: 유튜브 자막이 없어(올린 사람 자막·자동 생성 자막 모두 없음) 음성을 받아썼습니다." in job.notes
    assert S.TRANSCRIBING in [r.status for r in job.stages]


def test_영상_언어와_맞는_자막을_고르지_못하면_받아쓰고_있던_자막을_알린다(tmp_path):
    lookup = _captions(language=None, segments=(), languages=("en", "ja"), auto_languages=("en-US", "ko"))
    jobs, transcriber, _ = _service(tmp_path, FakeDownloader(captions=lookup))
    job = _youtube(jobs)
    assert not job.from_captions and len(transcriber.calls) == 1
    assert any("올린 사람 자막 en, ja · 자동 생성 자막 en-US, ko" in n for n in job.notes)


def test_자막이_0줄이거나_확인에_실패하면_경고하고_받아쓴다(tmp_path):
    jobs, transcriber, _ = _service(tmp_path / "a", FakeDownloader(captions=_captions(segments=())))
    job = _youtube(jobs)
    assert job.status is S.DONE and not job.from_captions and len(transcriber.calls) == 1
    assert any("글이 0줄" in w for w in job.warnings)

    broken = FakeDownloader(caption_error=DownloadError("연결이 끊겼습니다"))
    jobs, transcriber, _ = _service(tmp_path / "b", broken)
    job = _youtube(jobs)
    assert job.status is S.DONE and len(transcriber.calls) == 1
    assert any("자막을 확인하지 못해" in w and "연결이 끊겼습니다" in w for w in job.warnings)


def test_자막_언어는_설정한_받아쓰기_언어를_먼저_넘긴다(tmp_path):
    settings = default_settings()
    settings = replace(settings, whisper=replace(settings.whisper, language="ko"))
    downloader = FakeDownloader(captions=_captions())
    jobs, _, _ = _service(tmp_path, downloader, settings)
    _youtube(jobs)
    assert downloader.caption_calls == [(URL, "ko")]


def test_자막으로_만든_작업을_다시_요약해도_자막_작업으로_남는다(tmp_path):
    jobs, transcriber, factory = _service(tmp_path, FakeDownloader(captions=_captions()))
    again = jobs.resummarize(_youtube(jobs).id)
    assert again.status is S.DONE and again.from_captions and transcriber.calls == []
    assert TERM_SCHEMA not in factory.llm.schemas


# ---- 단계와 속도 기록 (도메인) ----
def test_자막_작업은_받아쓰기_단계가_없고_준비_속도를_따로_센다():
    job = Job.new(SourceType.YOUTUBE, URL, ProcessingMode.WHISPER, diarize=True)
    assert S.TRANSCRIBING in planned_stages(job)
    assert stage_key(job, S.PREPARING) == "preparing:youtube"
    job.caption_source = CaptionSource.AUTO
    assert job.from_captions
    assert planned_stages(job) == (S.PREPARING, S.CORRECTING, S.SUMMARIZING)
    assert stage_key(job, S.PREPARING) == "preparing:youtube_captions"


# ---- API (표현) ----
@pytest.fixture
def client(tmp_path):
    repo = MemorySettingsRepo()
    jobs = JobService(
        jobs=InMemoryJobRepository(), settings=repo, downloader=FakeDownloader(captions=_captions()),
        transcriber=FakeTranscriber(), diarizer=FakeDiarizer(), llm_factory=FakeLlmFactory(),
        store=FileResultStore(tmp_path), runner=ImmediateRunner(),
    )
    container = Container(
        settings=SettingsService(repo, FakeLlmFactory(), FakeTranscriber(), FakeDiarizer(), FakeEmbedderFactory()),
        jobs=jobs,
        store=FileResultStore(tmp_path),
    )
    return TestClient(create_app(container))


def test_API는_자막이_있으면_늘_자막으로_요약하고_자막_여부를_돌려준다(client):
    base = {"source_type": "youtube", "url": URL, "rights_confirmed": "true"}
    created = client.post("/api/jobs", data=base, headers=H)
    assert created.status_code == 201, created.text
    detail = client.get(f"/api/jobs/{created.json()['id']}").json()
    assert detail["from_captions"] is True and detail["caption_source"] == "uploader"
    assert [s["status"] for s in detail["stages"]] == ["preparing", "correcting", "summarizing"]

    # 예전 화면이 보내던 끄기 값이 와도 자막을 쓴다(옵션이 없어졌다)
    old = client.post("/api/jobs", data={**base, "use_captions": "false"}, headers=H).json()
    assert old["from_captions"] is True


# ---- yt-dlp 어댑터 (인프라): 올린 사람 자막 → 자동 생성 원래 언어(-orig). 번역 트랙은 쓰지 않는다 ----
class _Response:
    def __init__(self, body: bytes) -> None:
        self.body = body

    def read(self) -> bytes:
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _fake_ytdlp(monkeypatch, info):
    import yt_dlp

    opened: list[str] = []

    class FakeYDL:
        def __init__(self, options):
            assert options["skip_download"] is True

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_info(self, url, download=False):
            assert download is False
            return info

        def urlopen(self, url):
            opened.append(url)
            return _Response("WEBVTT\n\n00:00:00.000 --> 00:00:02.000\n가상 자막 첫 줄\n".encode("utf-8"))

    monkeypatch.setattr(yt_dlp, "YoutubeDL", FakeYDL)
    return opened


def test_어댑터는_올린_사람_자막의_VTT_를_받는다(monkeypatch):
    from sorimal.infrastructure.youtube import YtDlpDownloader

    opened = _fake_ytdlp(monkeypatch, {
        "title": "가상 영상", "duration": 90, "language": "ko",
        "subtitles": {
            "ko": [{"ext": "json3", "url": "https://x/ko.json3"}, {"ext": "vtt", "url": "https://x/ko.vtt"}],
            "live_chat": [{"ext": "json", "url": "https://x/chat"}],
        },
        "automatic_captions": {"ko-orig": [{"ext": "vtt", "url": "https://x/auto.vtt"}]},
    })
    lookup = YtDlpDownloader().captions(URL, None)
    assert opened == ["https://x/ko.vtt"]  # 자동 생성 자막이 있어도 올린 사람 자막이 먼저
    assert lookup.language == "ko" and lookup.source is CaptionSource.UPLOADER and lookup.duration == 90.0
    assert lookup.languages == ("ko",) and lookup.auto_languages == ("ko",)
    assert [s.text for s in lookup.segments] == ["가상 자막 첫 줄"] and lookup.info.title == "가상 영상"


def test_어댑터는_올린_사람_자막이_없으면_자동_생성_원래_언어_트랙을_받는다(monkeypatch):
    from sorimal.infrastructure.youtube import YtDlpDownloader

    opened = _fake_ytdlp(monkeypatch, {
        "title": "가상 영상", "language": "ko", "subtitles": {},
        "automatic_captions": {
            "en": [{"ext": "vtt", "url": "https://x/en-translated.vtt"}],  # 번역 트랙
            "ko": [{"ext": "vtt", "url": "https://x/ko.vtt"}],
            "ko-orig": [{"ext": "json3", "url": "https://x/ko-orig.json3"}, {"ext": "vtt", "url": "https://x/ko-orig.vtt"}],
        },
    })
    lookup = YtDlpDownloader().captions(URL, None)
    assert opened == ["https://x/ko-orig.vtt"]
    assert lookup.language == "ko" and lookup.source is CaptionSource.AUTO and lookup.auto_languages == ("ko",)
    assert [s.text for s in lookup.segments] == ["가상 자막 첫 줄"]


def test_어댑터는_원래_언어_표시가_없는_자동_생성_자막은_쓰지_않는다(monkeypatch):
    from sorimal.infrastructure.youtube import YtDlpDownloader

    opened = _fake_ytdlp(monkeypatch, {
        "title": "가상 영상", "language": "ko", "subtitles": {},
        "automatic_captions": {"ko": [{"ext": "vtt", "url": "https://x/auto.vtt"}]},  # 번역인지 원래 언어인지 모른다
    })
    lookup = YtDlpDownloader().captions(URL, "ko")
    assert opened == [] and lookup.language is None and lookup.source is None and lookup.segments == ()


def test_어댑터는_원래_언어_트랙이_여럿이면_영상_언어_표시를_믿지_않고_자막을_쓰지_않는다(monkeypatch):
    from sorimal.infrastructure.youtube import YtDlpDownloader

    opened = _fake_ytdlp(monkeypatch, {
        "title": "가상 영상", "language": "en-US", "subtitles": {},
        "automatic_captions": {
            "en-US-orig": [{"ext": "vtt", "url": "https://x/en-orig.vtt"}],
            "ko-orig": [{"ext": "vtt", "url": "https://x/ko-orig.vtt"}],
        },
    })
    # 한국어로 말하는 영상이 en-US 로 표시된 실례가 있어 영상 언어로 고르지 않는다(받아쓰기로 간다)
    assert YtDlpDownloader().captions(URL, None).source is None and opened == []
    # 받아쓰기 언어를 정해 두면 그 트랙을 쓴다
    lookup = YtDlpDownloader().captions(URL, "ko")
    assert opened == ["https://x/ko-orig.vtt"] and lookup.language == "ko" and lookup.source is CaptionSource.AUTO
