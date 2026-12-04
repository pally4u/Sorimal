"""작업(받아쓰기 → 화자 구분 → 요약) 유스케이스."""
from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass, replace
from pathlib import Path

from ..domain.autocorrect import auto_correct
from ..domain.captions import tidy_caption_segments
from ..domain.corrections import apply_corrections, describe_counts
from ..domain.document import DEFAULT_DOCUMENT_TYPE, DocumentType
from ..domain.errors import DomainError
from ..domain.eta import Estimate, estimate_for_media, estimate_remaining, stage_samples
from ..domain.glossary import glossary_for
from ..domain.hints import extract_terms, merge_terms, parse_terms
from ..domain.models import CaptionSource, Job, JobStatus, ProcessingMode, SourceType, Summary, Transcript, now_utc
from ..domain.policy import ensure_audio_filename, is_youtube_url, validate_job_request
from ..domain.providers import ProviderKind
from ..domain.segmentation import section_budget
from ..domain.settings import Settings
from ..domain.speakers import assign_speakers
from ..domain.transcript_check import check_transcript
from ..domain.term_discovery import TERM_SCHEMA, find_suspect_groups, parse_term, verified_rules
from ..domain.context_fix import FIX_SCHEMA, apply_in_chunk, chunks, parse_fixes, rejection
from ..domain.variants import find_variants
from .document_summarizer import DocumentSummarizer
from .errors import ApplicationError, DownloadError, LlmError, NotFoundError, TranscribeError
from .ports import (
    AudioDownloader,
    Diarizer,
    EmbedderFactory,
    JobRepository,
    LlmFactory,
    ProgressCallback,
    ResultStore,
    SettingsRepository,
    SpeedHistory,
    TaskRunner,
    TranscribeOptions,
    Transcriber,
)
from .prompts import (
    CONTEXT_FIX_SYSTEM_PROMPT,
    DIRECT_SYSTEM_PROMPT,
    TERM_SYSTEM_PROMPT,
    context_fix_prompt,
    direct_audio_prompt,
    parse_direct_transcript,
    term_prompt,
)

log = logging.getLogger(__name__)


@dataclass
class CreateJobCommand:
    source_type: SourceType
    mode: ProcessingMode = ProcessingMode.WHISPER
    url: str | None = None
    upload_path: Path | None = None  # 표현 계층이 미리 저장해 둔 업로드 파일
    upload_name: str | None = None
    diarize: bool = False
    num_speakers: int | None = None
    rights_confirmed: bool = False
    doc_type: DocumentType = DEFAULT_DOCUMENT_TYPE
    terms_text: str = ""  # 사용자가 넣은 고유명사·용어(줄바꿈·쉼표로 구분)


@dataclass(frozen=True)
class _Prepared:
    audio: Path | None  # 자막을 쓰면 오디오를 받지 않는다
    auto_terms: tuple[str, ...] = ()
    transcript: Transcript | None = None  # 유튜브 자막에서 만든 원문


def _no_caption_reason(uploader: tuple[str, ...], auto: tuple[str, ...]) -> str:
    """자막을 쓰지 못한 이유(사용자에게 보이는 문장)."""
    if not uploader and not auto:
        return "유튜브 자막이 없어(올린 사람 자막·자동 생성 자막 모두 없음)"
    found = []
    if uploader:
        found.append(f"올린 사람 자막 {', '.join(uploader)}")
    if auto:
        found.append(f"자동 생성 자막 {', '.join(auto)}")
    return f"영상 언어에 맞는 자막을 고르지 못해({' · '.join(found)}, 받아쓰기 언어를 설정하면 고를 수 있습니다)"


MAX_NOTED_CORRECTIONS = 8  # 작업 화면 안내에 보여 줄 발음 맞추기 종류 수

class JobService:
    def __init__(
        self,
        *,
        jobs: JobRepository,
        settings: SettingsRepository,
        downloader: AudioDownloader,
        transcriber: Transcriber,
        diarizer: Diarizer,
        llm_factory: LlmFactory,
        store: ResultStore,
        runner: TaskRunner,
        embedders: EmbedderFactory | None = None,
        history: SpeedHistory | None = None,
    ) -> None:
        self._jobs = jobs
        self._settings = settings
        self._downloader = downloader
        self._transcriber = transcriber
        self._diarizer = diarizer
        self._llm_factory = llm_factory
        self._store = store
        self._runner = runner
        self._embedders = embedders
        self._history = history

    # ---- 조회 ----
    def get(self, job_id: str) -> Job:
        job = self._jobs.get(job_id)
        if job is None:
            raise NotFoundError("작업을 찾을 수 없습니다.")
        return job

    def list(self) -> list[Job]:
        return sorted(self._jobs.list(), key=lambda j: j.created_at, reverse=True)

    def estimate(self, job: Job) -> Estimate:
        """남은 처리 시간. 근거가 없으면 remaining=None."""
        return estimate_remaining(job, self._samples(), now_utc())

    def estimate_for_media(self, media_seconds: float) -> float | None:
        """원본 길이만으로 받아쓰기(Whisper)·바로잡기·요약에 걸릴 시간. 이 PC 기록이 없으면 None."""
        return estimate_for_media(self._samples(), media_seconds, ("transcribing:whisper", "correcting", "summarizing"))

    def _samples(self):
        if self._history is None:
            return []
        try:
            return self._history.load()
        except OSError as exc:
            log.warning("속도 기록을 읽지 못했습니다: %s", exc)
            return []

    def output_path(self, job_id: str, kind: str) -> Path:
        self.get(job_id)
        path = self._store.output_path(job_id, kind)
        if path is None or not path.is_file():
            raise NotFoundError("결과 파일이 없습니다.")
        return path

    # ---- 생성 ----
    def create(self, cmd: CreateJobCommand) -> Job:
        try:
            settings = self._settings.load()
            self._validate(cmd, settings)
            user_terms = parse_terms(cmd.terms_text)
            label = cmd.url if cmd.source_type is SourceType.YOUTUBE else cmd.upload_name
            job = Job.new(cmd.source_type, label or "", cmd.mode, cmd.diarize, cmd.num_speakers, cmd.doc_type)
        except Exception:
            self._discard_upload(cmd)
            raise
        self._jobs.add(job)
        self._runner.submit(self._run, job, cmd, settings, user_terms)
        return job

    def suggest_terms(self, url: str, rights_confirmed: bool) -> tuple[str, ...]:
        """유튜브 제목·설명·챕터에서 용어 후보를 뽑는다(오디오는 받지 않는다)."""
        if not is_youtube_url(url):
            raise DomainError("유튜브 주소(youtube.com 또는 youtu.be)를 입력하세요.")
        if not rights_confirmed:
            raise DomainError("본인 영상이거나 유튜브 이용약관상 허용되는 범위인지 확인해야 진행할 수 있습니다.")
        info = self._downloader.info(url)
        return extract_terms(info.title, info.description, info.chapters)

    def _validate(self, cmd: CreateJobCommand, settings: Settings) -> None:
        provider = settings.llm.provider
        validate_job_request(
            source_type=cmd.source_type,
            mode=cmd.mode,
            provider=provider,
            url=cmd.url,
            rights_confirmed=cmd.rights_confirmed,
        )
        if cmd.source_type is SourceType.AUDIO_FILE:
            if cmd.upload_path is None or not cmd.upload_path.is_file():
                raise DomainError("음성 파일을 올려 주세요.")
            ensure_audio_filename(cmd.upload_name or cmd.upload_path.name)
            if cmd.upload_path.stat().st_size == 0:
                raise DomainError("올린 파일의 크기가 0바이트입니다.")
        if cmd.diarize and cmd.mode is ProcessingMode.WHISPER:
            if not self._diarizer.available():
                raise DomainError('화자 구분 기능이 설치되어 있지 않습니다. pip install "sorimal[diarization]" 후 다시 실행하세요.')
            if not settings.diarization.hf_token:
                raise DomainError("화자 구분에는 Hugging Face 토큰이 필요합니다. 설정에서 등록하세요.")
        self._validate_llm(settings)

    @staticmethod
    def _validate_llm(settings: Settings) -> None:
        provider = settings.llm.provider
        config = settings.llm.config()
        if provider.requires_api_key and not config.api_key:
            raise DomainError(f"{provider.label} API 키가 등록되어 있지 않습니다. 설정에서 등록하세요.")
        if not (config.model or "").strip():
            raise DomainError(f"{provider.label} 에서 쓸 모델 이름을 설정에서 입력하세요.")

    @staticmethod
    def _discard_upload(cmd: CreateJobCommand) -> None:
        if cmd.upload_path is not None:
            cmd.upload_path.unlink(missing_ok=True)

    # ---- 다시 요약 ----
    def resummarize(self, job_id: str) -> Job:
        """받아쓴 원문으로 다시 요약한다. 받아쓰기는 다시 하지 않고, 지금 교정 사전·요약 설정을 쓴다."""
        original = self.get(job_id)
        if not original.status.is_terminal:
            raise DomainError("작업이 끝난 뒤에 다시 요약할 수 있습니다.")
        base = original.raw_transcript or original.transcript  # 교정 전 원문에 지금 사전을 다시 적용한다
        if base is None:
            raise DomainError("받아쓴 원문이 없는 작업은 다시 요약할 수 없습니다.")
        settings = self._settings.load()
        self._validate_llm(settings)
        job = Job.new(
            original.source_type, original.source_label, original.mode, original.diarize, original.num_speakers, original.doc_type
        )
        job.title = original.title
        job.terms = original.terms
        job.engine = original.engine
        job.caption_source = original.caption_source
        job.based_on = original.id
        job.media_seconds = original.media_seconds or base.duration
        self._jobs.add(job)
        self._runner.submit(self._run_resummary, job, base, settings)
        return job

    def _run_resummary(self, job: Job, base: Transcript, settings: Settings) -> None:
        def work() -> None:
            job.advance(JobStatus.PREPARING, "원문 준비 중")
            job.note("받아쓰기는 다시 하지 않고, 원래 작업의 교정 전 원문에 지금 교정 사전을 적용해 다시 요약했습니다.")
            transcript = self._correct(job, base, settings)
            job.attach_transcript(transcript)
            self._summarize(job, transcript, settings)

        self._execute(job, work)

    # ---- 실행 (작업자 스레드) ----
    def _run(self, job: Job, cmd: CreateJobCommand, settings: Settings, user_terms: tuple[str, ...] = ()) -> None:
        def work() -> None:
            job.advance(JobStatus.PREPARING, "준비 중")
            prepared = self._prepare(job, cmd, settings)
            self._set_terms(job, user_terms, settings, prepared.auto_terms)
            if prepared.transcript is not None:
                self._run_captions(job, prepared.transcript, settings)
            elif job.mode is ProcessingMode.AI_DIRECT:
                self._run_direct(job, prepared.audio, settings)
            else:
                self._run_whisper(job, prepared.audio, settings)

        self._execute(job, work)

    def _execute(self, job: Job, work) -> None:
        try:
            work()
        except (DomainError, ApplicationError) as exc:
            job.fail(str(exc))
        except Exception as exc:  # noqa: BLE001 — 작업자 스레드는 어떤 오류도 작업 상태로 남긴다
            log.exception("작업 %s 실패", job.id)
            job.fail(f"예상하지 못한 오류: {type(exc).__name__}: {exc}")
        finally:
            self._save_outputs(job)
            self._record_speed(job)
            try:
                self._store.cleanup_workdir(job.id)
            except OSError as exc:
                job.warn(f"임시 파일을 지우지 못했습니다: {exc}")

    def _prepare(self, job: Job, cmd: CreateJobCommand, settings: Settings) -> _Prepared:
        workdir = self._store.workdir(job.id)
        if cmd.source_type is SourceType.YOUTUBE:
            assert cmd.url is not None
            # 유튜브 자막이 있으면 늘 그것을 쓴다(선택 사항이 아니다). 없을 때만 오디오를 받아 받아쓴다.
            prepared = self._from_captions(job, cmd.url, settings)
            if prepared is not None:
                return prepared
            job.report_stage_progress(0.0, "유튜브 오디오를 받는 중")
            downloaded = self._downloader.download(cmd.url, workdir, self._progress(job))
            job.title = downloaded.title
            job.media_seconds = downloaded.duration
            auto = extract_terms(downloaded.title, downloaded.description, downloaded.chapters)
            return _Prepared(downloaded.path, auto)
        assert cmd.upload_path is not None
        target = workdir / f"input{ensure_audio_filename(cmd.upload_name or cmd.upload_path.name)}"
        shutil.move(str(cmd.upload_path), target)
        job.title = Path(cmd.upload_name or target.name).stem
        return _Prepared(target)

    def _from_captions(self, job: Job, url: str, settings: Settings) -> _Prepared | None:
        """영상 언어에 맞는 유튜브 자막(올린 사람 → 자동 생성 원래 언어)이 있으면 원문으로 쓴다.
        없거나 확인하지 못하면 None(음성을 받아쓴다). 자막 관련 기록은 "자막:" 으로 시작한다(화면이 단계별로 나눈다)."""
        job.report_stage_progress(0.0, "유튜브 자막을 확인하는 중")
        try:
            lookup = self._downloader.captions(url, settings.whisper.fixed_language)
        except DownloadError as exc:
            job.warn(f"자막: 유튜브 자막을 확인하지 못해 음성을 받아썼습니다 — {exc}")
            return None
        if lookup.language is None or lookup.source is None:
            job.note(f"자막: {_no_caption_reason(lookup.languages, lookup.auto_languages)} 음성을 받아썼습니다.")
            return None
        kind = "올린 사람이 만든 자막" if lookup.source is CaptionSource.UPLOADER else "자동 생성 자막"
        tidy = tidy_caption_segments(lookup.segments)
        transcript = Transcript(tidy.segments, language=lookup.language, duration=lookup.duration)
        if transcript.is_empty:
            job.warn(f"자막: 유튜브 {kind}({lookup.language})을 읽었지만 글이 0줄이라 음성을 받아썼습니다.")
            return None
        info = lookup.info
        job.title = info.title
        job.media_seconds = lookup.duration
        job.caption_source = lookup.source
        job.engine = f"유튜브 {kind} ({lookup.language})"
        job.note(f"자막: 유튜브 {kind}({lookup.language}, {len(lookup.segments)}줄)로 요약했습니다 — 음성은 받아쓰지 않았습니다.")
        removed = []
        if tidy.sound_tags:
            removed.append(f"소리 표시([음악]·[웃음] 등) {tidy.sound_tags}개")
        if tidy.noise_tokens:
            removed.append(f"다른 문자 잡음 {tidy.noise_tokens}개")
        dropped = f"{'·'.join(removed)}를 빼고 " if removed else ""
        job.note(f"자막: {dropped}끊긴 조각 {tidy.pieces}줄을 문장 {len(tidy.segments)}줄로 이었습니다.")
        return _Prepared(None, extract_terms(info.title, info.description, info.chapters), transcript)

    @staticmethod
    def _set_terms(job: Job, user_terms: tuple[str, ...], settings: Settings, auto_terms: tuple[str, ...]) -> None:
        """용어 힌트를 모은다: 직접 입력 → 교정 사전의 바른 표기 → 내 용어집 → 유튜브 정보."""
        dictionary = tuple(rule.right for rule in settings.corrections)
        merged = merge_terms(user_terms, dictionary, settings.glossary, auto_terms)
        job.terms = merged.terms
        if not merged.terms:
            return
        labels = ("직접 입력", "교정 사전", "내 용어집", "유튜브 정보")
        parts = ", ".join(f"{label} {n}개" for label, n in zip(labels, merged.counts) if n)
        dropped = f" 상한을 넘은 {merged.dropped}개는 뺐습니다." if merged.dropped else ""
        target = "표기 확인에 씁니다" if job.from_captions else "받아쓰기에 넣었습니다"
        job.note(f"용어 힌트 {len(merged.terms)}개를 {target}({parts}).{dropped}")

    def _run_whisper(self, job: Job, audio: Path, settings: Settings) -> None:
        job.advance(JobStatus.TRANSCRIBING, "받아쓰는 중")
        options = TranscribeOptions(
            model=settings.whisper.preset.model_name,
            device=settings.whisper.device,
            language=settings.whisper.fixed_language,
            speed=settings.whisper.speed,
            hotwords=job.terms,
        )
        result = self._transcriber.transcribe(audio, options, self._progress(job))
        job.engine = result.engine
        for warning in result.warnings:
            job.warn(warning)
        transcript = result.transcript
        if transcript.duration:
            job.media_seconds = transcript.duration
        if transcript.is_empty:
            raise TranscribeError("받아쓴 내용이 0건입니다. 무음이거나 말소리가 없는 파일일 수 있습니다.")

        if job.diarize:
            job.advance(JobStatus.DIARIZING, "화자를 구분하는 중")
            turns = self._diarizer.diarize(audio, settings.diarization.hf_token, job.num_speakers)
            if turns:
                transcript = replace(transcript, segments=assign_speakers(transcript.segments, turns))
            else:
                job.warn("화자 구분 결과가 0건이라 화자 표시 없이 진행했습니다.")
        self._release_transcriber(job)  # 용어 찾기·요약 LLM 이 GPU 를 쓰기 전에 내린다
        transcript = self._correct(job, transcript, settings)
        job.attach_transcript(transcript)
        self._summarize(job, transcript, settings)

    def _run_captions(self, job: Job, transcript: Transcript, settings: Settings) -> None:
        if job.diarize:
            job.note("자막: 자막에는 화자 정보가 없어 화자 구분은 하지 않았습니다.")
        transcript = self._correct(job, transcript, settings)
        job.attach_transcript(transcript)
        self._summarize(job, transcript, settings)

    def _run_direct(self, job: Job, audio: Path, settings: Settings) -> None:
        job.advance(JobStatus.TRANSCRIBING, "AI 가 음성을 받아쓰는 중")
        llm = self._llm_factory.audio_llm(settings.llm)
        job.engine = f"{llm.provider.label} {llm.model} (AI 직접 분석)"
        raw = llm.analyze_audio(audio, DIRECT_SYSTEM_PROMPT, direct_audio_prompt(job.diarize, job.num_speakers, job.terms))
        text, warnings = parse_direct_transcript(raw)
        for warning in warnings:
            job.warn(warning)
        transcript = Transcript.from_text(text)
        if transcript.is_empty:
            raise LlmError("AI 응답에 받아쓴 원문이 없습니다.")
        transcript = self._correct(job, transcript, settings)
        job.attach_transcript(transcript)
        # 요약은 받아쓰기 흐름과 같은 구간 요약으로 만든다(같은 목차·같은 검사).
        self._summarize(job, transcript, settings)

    def _correct(self, job: Job, transcript: Transcript, settings: Settings) -> Transcript:
        """교정 사전 → 발음 맞추기(용어집) → 용어 찾기(LLM)를 적용하고 원문 결함(환각 문구·반복·빈틈)을 경고로 남긴다."""
        job.advance(JobStatus.CORRECTING, "표기를 바로잡는 중")
        original = transcript
        transcript = self._apply_dictionary(job, transcript, settings)
        if job.caption_source is CaptionSource.UPLOADER:
            # 올린 사람 자막은 사람이 쓴 글이다. 발음 맞추기·용어 찾기는 받아쓰기 오류를 고치는 것이라 바른 표기를 건드릴 수 있다.
            # 자동 생성 자막은 유튜브의 음성 인식 결과라 받아쓰기와 같이 모두 적용한다.
            job.note("올린 사람이 쓴 자막이라 교정 사전만 적용했습니다(발음 맞추기·용어 찾기는 건너뜀).")
        else:
            transcript = self._apply_glossary(job, transcript, settings)
            transcript = self._discover_terms(job, transcript, settings)
            if job.caption_source is CaptionSource.AUTO:
                transcript = self._fix_in_context(job, transcript, settings)
        if transcript is not original:
            job.raw_transcript = original
        for warning in check_transcript(transcript):
            job.warn(warning)
        job.candidates = find_variants(transcript.plain_text(), job.terms)
        return transcript

    @staticmethod
    def _apply_dictionary(job: Job, transcript: Transcript, settings: Settings) -> Transcript:
        """교정 사전을 원문에 적용한다. 바뀐 것이 있으면 교정 전 원문도 남긴다."""
        if not settings.corrections:
            return transcript
        result = apply_corrections(transcript, settings.corrections)
        if not result.total:
            job.note(f"교정 사전: 규칙 {len(settings.corrections)}개 중 원문에 맞는 표기가 0건이었습니다.")
            return transcript
        job.note(f"교정 사전으로 {result.total}건을 바꿨습니다({describe_counts(result.counts)}). 교정 전 원문도 저장합니다.")
        return result.transcript

    @staticmethod
    def _apply_glossary(job: Job, transcript: Transcript, settings: Settings) -> Transcript:
        """용어집(작업 용어 + 내 용어집 + 기본 용어집)과 읽기가 비슷한 틀린 표기를 바른 표기로 맞춘다."""
        result = auto_correct(transcript, glossary_for((*job.terms, *settings.glossary)))
        if not result.total:
            return transcript
        shown = ", ".join(f"{c.wrong} → {c.right} {c.count}곳" for c in result.corrections[:MAX_NOTED_CORRECTIONS])
        rest = len(result.corrections) - MAX_NOTED_CORRECTIONS
        more = f" 외 {rest}가지" if rest > 0 else ""
        job.note(
            f"발음이 비슷한 표기 {result.total}곳을 용어집 표기로 바꿨습니다({shown}{more}). "
            "교정 전 원문도 저장합니다. 잘못 바뀐 것은 교정 전 원문에서 확인하세요."
        )
        return result.transcript

    def _discover_terms(self, job: Job, transcript: Transcript, settings: Settings) -> Transcript:
        """용어집에 없는 말이 여러 모양으로 틀리게 받아써진 묶음을 LLM 에 묻고, 발음이 맞는 표기만 바꾼다."""
        groups = find_suspect_groups(transcript, glossary_for((*job.terms, *settings.glossary)))
        if not groups:
            return transcript
        llm = self._llm_factory.text_llm(settings.llm)
        rules = []
        found: list[str] = []
        failed = rejected = 0
        for n, group in enumerate(groups, 1):
            job.report_stage_progress((n - 1) / len(groups), f"틀리게 받아써진 용어를 찾는 중 ({n}/{len(groups)})")
            spellings = [(s.text, s.count, s.context) for s in group.spellings]
            try:
                raw = llm.complete_json(TERM_SYSTEM_PROMPT, term_prompt(spellings), TERM_SCHEMA)
            except LlmError as exc:
                failed += 1
                log.warning("용어 찾기 LLM 호출 실패: %s", exc)
                continue
            term = parse_term(raw, group)
            if term is None:
                continue
            accepted, dropped = verified_rules(group, term)
            rejected += dropped
            if accepted:
                rules.extend(accepted)
                found.append(f"{term}({', '.join(r.wrong for r in accepted)})")
        if failed:
            job.warn(f"용어 찾기: 묶음 {len(groups)}개 중 {failed}개는 LLM 응답을 받지 못해 건너뛰었습니다.")
        result = apply_corrections(transcript, tuple(rules))
        if not result.total:
            job.note(f"용어 찾기: 비슷한 표기 묶음 {len(groups)}개를 LLM 에 물었지만 바꾼 곳은 0곳입니다.")
            return transcript
        skipped = f" 발음이 멀어 받아들이지 않은 표기 {rejected}개는 그대로 뒀습니다." if rejected else ""
        job.note(
            f"용어 찾기: LLM 이 찾은 용어로 {result.total}곳을 바꿨습니다 — {'; '.join(found)}.{skipped} "
            "맞으면 내 용어집에 넣어 두세요. 잘못 바뀐 것은 교정 전 원문에서 확인하세요."
        )
        return result.transcript

    def _fix_in_context(self, job: Job, transcript: Transcript, settings: Settings) -> Transcript:
        """자동 생성 자막의 한두 번 나온 오인식을 문맥으로 찾는다. 모델은 후보만, 확정은 발음 검증(domain.context_fix)."""
        parts = chunks(transcript)
        if not parts:
            return transcript
        whole = transcript.plain_text()
        known = (*job.terms, *settings.glossary)
        llm = self._llm_factory.text_llm(settings.llm)
        counts: dict[str, int] = {}
        rights: dict[str, str] = {}
        failed = rejected = 0
        for n, chunk in enumerate(parts, 1):
            job.report_stage_progress((n - 1) / len(parts), f"문맥으로 오인식을 찾는 중 ({n}/{len(parts)})")
            try:
                raw = llm.complete_json(CONTEXT_FIX_SYSTEM_PROMPT, context_fix_prompt(chunk.text, job.terms), FIX_SCHEMA)
            except LlmError as exc:
                failed += 1
                log.warning("문맥 교정 LLM 호출 실패: %s", exc)
                continue
            fixes = parse_fixes(raw)
            accepted = tuple(f for f in fixes if rejection(f, chunk.text, whole, known) is None)
            rejected += len(fixes) - len(accepted)
            transcript, changed = apply_in_chunk(transcript, chunk, accepted)
            for fix in accepted:
                if fix.wrong in changed:
                    counts[fix.wrong] = counts.get(fix.wrong, 0) + changed.pop(fix.wrong)
                    rights[fix.wrong] = fix.right
        if failed:
            job.warn(f"문맥 교정: 원문 묶음 {len(parts)}개 중 {failed}개는 LLM 응답을 받지 못해 건너뛰었습니다.")
        skipped = (
            f" 발음이 멀거나, 바른 표기가 원문·용어집에 없거나, 자주 나오는 표기라 받아들이지 않은 후보 {rejected}개는 그대로 뒀습니다."
            if rejected
            else ""
        )
        if not counts:
            job.note(f"문맥 교정: 원문 묶음 {len(parts)}개를 LLM 에 물었지만 바꾼 곳은 0곳입니다.{skipped}")
            return transcript
        top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        shown = ", ".join(f"{w} → {rights[w]} {c}곳" for w, c in top[:MAX_NOTED_CORRECTIONS])
        more = f" 외 {len(top) - MAX_NOTED_CORRECTIONS}가지" if len(top) > MAX_NOTED_CORRECTIONS else ""
        job.note(
            f"문맥 교정: 자동 생성 자막의 오인식 {sum(counts.values())}곳을 바꿨습니다({shown}{more}).{skipped} "
            "발음이 가까운 것만 그 부분에서 바꿨습니다. 잘못 바뀐 것은 교정 전 원문에서 확인하세요."
        )
        return transcript

    def _summarize(self, job: Job, transcript: Transcript, settings: Settings) -> None:
        if job.status is not JobStatus.SUMMARIZING:
            job.advance(JobStatus.SUMMARIZING, "요약 중")
        llm = self._llm_factory.text_llm(settings.llm)
        num_ctx = settings.llm.ollama_num_ctx if llm.provider is ProviderKind.OLLAMA else None
        budget = section_budget(settings.llm.effective_chunk_chars(), num_ctx)
        summarizer = DocumentSummarizer(
            llm,
            language=settings.llm.summary_language,
            doc_type=job.doc_type,
            budget=budget,
            embedder=self._embedder(job, settings),
            from_captions=job.from_captions,
        )
        outcome = summarizer.summarize(transcript, job.title, self._progress(job))
        for warning in outcome.warnings:
            job.warn(warning)
        job.complete(transcript, Summary(outcome.text, llm.provider.value, llm.model, outcome.stats.as_dict()))

    def _embedder(self, job: Job, settings: Settings):
        if self._embedders is None or not settings.embedding.enabled:
            return None
        try:
            return self._embedders.embedder(settings)
        except Exception as exc:  # noqa: BLE001 — 임베딩은 선택 기능이라 요약을 멈추지 않는다
            job.warn(f"임베딩 모델을 준비하지 못해 쉼·문장 경계로만 구간을 나눕니다: {type(exc).__name__}: {exc}")
            return None

    def _release_transcriber(self, job: Job) -> None:
        """요약 모델(Ollama)이 GPU 를 온전히 쓰도록 받아쓰기 모델을 내린다."""
        try:
            self._transcriber.release()
        except Exception as exc:  # noqa: BLE001
            job.warn(f"받아쓰기 모델을 메모리에서 내리지 못했습니다: {type(exc).__name__}: {exc}")

    def _record_speed(self, job: Job) -> None:
        """끝난 작업의 단계별 속도를 남긴다. 기록이 실패해도 작업 결과는 그대로 둔다."""
        if self._history is None:
            return
        samples = stage_samples(job, now_utc())
        if not samples:
            return
        try:
            self._history.add(samples)
        except OSError as exc:
            log.warning("속도 기록을 저장하지 못했습니다: %s", exc)

    def _save_outputs(self, job: Job) -> None:
        if job.transcript is None:
            return
        try:
            self._store.save_outputs(job)
        except OSError as exc:
            job.warn(f"결과 파일을 저장하지 못했습니다: {exc}")

    @staticmethod
    def _progress(job: Job) -> ProgressCallback:
        def report(fraction: float, message: str | None = None) -> None:
            job.report_stage_progress(fraction, message)

        return report
