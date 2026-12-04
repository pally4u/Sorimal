import pytest

from sorimal.domain.errors import DomainError
from sorimal.domain.models import (
    Job,
    JobStatus,
    ProcessingMode,
    Segment,
    SourceType,
    SpeakerTurn,
    Summary,
    Transcript,
)
from sorimal.domain.policy import ensure_audio_filename, is_youtube_url, validate_job_request
from sorimal.domain.providers import ProviderKind
from sorimal.domain.settings import (
    CLOUD_CHUNK_CHARS,
    Settings,
    WhisperPreset,
    default_settings,
)
from sorimal.domain.speakers import assign_speakers


def _job(mode=ProcessingMode.WHISPER) -> Job:
    return Job.new(SourceType.AUDIO_FILE, "a.mp3", mode, diarize=False)


# ---------- 작업 상태 ----------
class TestJob:
    def test_정상_흐름은_진행률이_줄지_않고_완료된다(self):
        job = _job()
        seen = [job.progress]
        for status in (JobStatus.PREPARING, JobStatus.TRANSCRIBING, JobStatus.DIARIZING, JobStatus.SUMMARIZING):
            job.advance(status, status.value)
            job.report_stage_progress(0.5)
            seen.append(job.progress)
        job.complete(Transcript((Segment(0, 1, "말"),)), Summary("요약", "ollama", "m"))
        seen.append(job.progress)
        assert seen == sorted(seen)
        assert job.status is JobStatus.DONE and job.progress == 1.0

    def test_허용하지_않는_전이는_막는다(self):
        job = _job()
        with pytest.raises(DomainError):
            job.advance(JobStatus.SUMMARIZING, "건너뛰기")

    def test_AI_직접_분석은_준비에서_바로_요약으로_갈_수_있다(self):
        job = _job(ProcessingMode.AI_DIRECT)
        job.advance(JobStatus.PREPARING, "")
        job.advance(JobStatus.SUMMARIZING, "")
        assert job.status is JobStatus.SUMMARIZING

    def test_빈_원문이나_빈_요약으로는_완료할_수_없다(self):
        job = _job()
        for status in (JobStatus.PREPARING, JobStatus.TRANSCRIBING, JobStatus.SUMMARIZING):
            job.advance(status, "")
        with pytest.raises(DomainError):
            job.complete(Transcript(()), Summary("요약", "p", "m"))
        with pytest.raises(DomainError):
            job.complete(Transcript((Segment(0, 1, "말"),)), Summary("  ", "p", "m"))

    def test_실패는_끝난_작업을_바꾸지_않는다(self):
        job = _job()
        job.fail("첫 오류")
        job.fail("두 번째 오류")
        assert job.status is JobStatus.FAILED and job.error == "첫 오류"

    def test_화자_수_범위를_검사한다(self):
        with pytest.raises(DomainError):
            Job.new(SourceType.AUDIO_FILE, "a.mp3", ProcessingMode.WHISPER, True, num_speakers=0)


# ---------- 원문 ----------
class TestTranscript:
    def test_화자가_없으면_구간을_줄로_잇는다(self):
        t = Transcript((Segment(0, 1, " 첫 문장 "), Segment(1, 2, ""), Segment(2, 3, "둘째")))
        assert t.plain_text() == "첫 문장\n둘째"

    def test_같은_화자의_연속_구간은_한_문단이다(self):
        t = Transcript(
            (
                Segment(0, 1, "가", "화자 1"),
                Segment(1, 2, "나", "화자 1"),
                Segment(2, 3, "다", "화자 2"),
                Segment(3, 4, "라", "화자 1"),
            )
        )
        assert t.plain_text() == "[화자 1] 가 나\n\n[화자 2] 다\n\n[화자 1] 라"

    def test_from_text는_빈_줄을_버린다(self):
        t = Transcript.from_text("하나\n\n  \n둘")
        assert [s.text for s in t.segments] == ["하나", "둘"]
        assert Transcript.from_text("  \n").is_empty


# ---------- 요청 규칙 ----------
class TestPolicy:
    @pytest.mark.parametrize(
        "url,ok",
        [
            ("https://www.youtube.com/watch?v=abc", True),
            ("https://youtu.be/abc", True),
            ("http://m.youtube.com/watch?v=abc", True),
            ("https://music.youtube.com/watch?v=abc", True),
            ("https://evil.com/youtube.com", False),
            ("https://youtube.com.evil.com/watch", False),
            ("ftp://youtube.com/x", False),
            ("youtube.com/watch?v=abc", False),
            ("", False),
        ],
    )
    def test_유튜브_주소_판별(self, url, ok):
        assert is_youtube_url(url) is ok

    def test_유튜브는_위스퍼만_허용한다(self):
        with pytest.raises(DomainError, match="Whisper"):
            validate_job_request(
                source_type=SourceType.YOUTUBE,
                mode=ProcessingMode.AI_DIRECT,
                provider=ProviderKind.GEMINI,
                url="https://youtu.be/x",
                rights_confirmed=True,
            )

    def test_유튜브는_이용_범위_확인이_필요하다(self):
        with pytest.raises(DomainError, match="이용약관"):
            validate_job_request(
                source_type=SourceType.YOUTUBE,
                mode=ProcessingMode.WHISPER,
                provider=ProviderKind.OLLAMA,
                url="https://youtu.be/x",
                rights_confirmed=False,
            )

    @pytest.mark.parametrize("provider", [ProviderKind.CLAUDE, ProviderKind.OLLAMA, ProviderKind.OPENAI_COMPATIBLE])
    def test_오디오를_못_받는_공급자는_직접_분석_불가(self, provider):
        with pytest.raises(DomainError, match="직접 받지 못합니다"):
            validate_job_request(
                source_type=SourceType.AUDIO_FILE,
                mode=ProcessingMode.AI_DIRECT,
                provider=provider,
                url=None,
                rights_confirmed=False,
            )

    @pytest.mark.parametrize("provider", [ProviderKind.GEMINI, ProviderKind.OPENAI])
    def test_오디오를_받는_공급자는_직접_분석_가능(self, provider):
        validate_job_request(
            source_type=SourceType.AUDIO_FILE,
            mode=ProcessingMode.AI_DIRECT,
            provider=provider,
            url=None,
            rights_confirmed=False,
        )

    def test_확장자_검사(self):
        assert ensure_audio_filename("회의.M4A") == ".m4a"
        with pytest.raises(DomainError):
            ensure_audio_filename("문서.pdf")
        with pytest.raises(DomainError):
            ensure_audio_filename("확장자없음")


# ---------- 화자 배정 ----------
class TestSpeakers:
    def test_가장_많이_겹치는_화자를_붙이고_등장_순서로_이름을_바꾼다(self):
        segs = [Segment(0, 2, "a"), Segment(2, 5, "b"), Segment(5, 6, "c")]
        turns = [SpeakerTurn(0, 2.5, "SPEAKER_07"), SpeakerTurn(2.5, 6, "SPEAKER_02")]
        out = assign_speakers(segs, turns)
        assert [s.speaker for s in out] == ["화자 1", "화자 2", "화자 2"]

    def test_겹침이_없으면_가장_가까운_화자(self):
        out = assign_speakers([Segment(10, 11, "a")], [SpeakerTurn(0, 1, "A"), SpeakerTurn(12, 13, "B")])
        assert out[0].speaker == "화자 1"  # B 가 더 가깝고, 처음 등장했으므로 화자 1

    def test_화자_결과가_없으면_그대로(self):
        segs = (Segment(0, 1, "a"),)
        assert assign_speakers(segs, []) == segs


# ---------- 설정 ----------
class TestSettings:
    def test_기본값(self):
        s = default_settings()
        assert s.llm.provider is ProviderKind.OLLAMA
        assert s.llm.config(ProviderKind.CLAUDE).model == "claude-opus-5-5"
        assert s.llm.effective_chunk_chars() == 4000
        assert s.llm.config(ProviderKind.OLLAMA).model == "gemma4:e2b-it-qat" and s.llm.ollama_think is False
        assert s.whisper.speed.value == "fast"
        assert s.embedding.enabled and s.embedding.model == "bge-m3"
        s.llm.provider = ProviderKind.GEMINI
        assert s.llm.effective_chunk_chars() == CLOUD_CHUNK_CHARS
        assert WhisperPreset.BALANCED.model_name == "large-v3-turbo"

    def test_비어_있는_공급자_설정은_기본값으로_채운다(self):
        s = Settings()
        assert s.llm.config(ProviderKind.OLLAMA).base_url == "http://localhost:11434"

    @pytest.mark.parametrize(
        "mutate",
        [
            lambda s: setattr(s.llm, "chunk_chars", 10),
            lambda s: setattr(s.embedding, "model", " "),
            lambda s: setattr(s.llm, "ollama_num_ctx", 100),
            lambda s: setattr(s.whisper, "language", "k-o"),
        ],
    )
    def test_잘못된_값은_거부(self, mutate):
        s = default_settings()
        mutate(s)
        with pytest.raises(DomainError):
            s.validate()
