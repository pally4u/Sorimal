from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum

from .document import DEFAULT_DOCUMENT_TYPE, DocumentType
from .errors import DomainError
from .variants import Variant


class SourceType(str, Enum):
    YOUTUBE = "youtube"
    AUDIO_FILE = "audio_file"


class CaptionSource(str, Enum):
    """받아쓰기 대신 쓴 유튜브 자막의 출처."""

    UPLOADER = "uploader"  # 올린 사람이 만든 자막 — 사람이 쓴 글
    AUTO = "auto"  # 유튜브 자동 생성 자막(원래 언어) — 유튜브의 음성 인식 결과


class ProcessingMode(str, Enum):
    WHISPER = "whisper"  # 로컬 Whisper 로 받아쓴 뒤 텍스트를 요약
    AI_DIRECT = "ai_direct"  # 음성을 AI 에 직접 보내 받아쓰기·요약을 한 번에


class JobStatus(str, Enum):
    QUEUED = "queued"
    PREPARING = "preparing"  # 유튜브 오디오 받기 / 업로드 파일 준비
    TRANSCRIBING = "transcribing"
    DIARIZING = "diarizing"
    CORRECTING = "correcting"  # 교정 사전·발음 맞추기·용어 찾기
    SUMMARIZING = "summarizing"
    DONE = "done"
    FAILED = "failed"

    @property
    def is_terminal(self) -> bool:
        return self in (JobStatus.DONE, JobStatus.FAILED)


# 정상 흐름에서 허용하는 전이. 실패(FAILED)는 끝나지 않은 어느 상태에서든 갈 수 있다.
_TRANSITIONS: dict[JobStatus, frozenset[JobStatus]] = {
    JobStatus.QUEUED: frozenset({JobStatus.PREPARING}),
    JobStatus.PREPARING: frozenset({JobStatus.TRANSCRIBING, JobStatus.CORRECTING, JobStatus.SUMMARIZING}),
    JobStatus.TRANSCRIBING: frozenset({JobStatus.DIARIZING, JobStatus.CORRECTING, JobStatus.SUMMARIZING}),
    JobStatus.DIARIZING: frozenset({JobStatus.CORRECTING, JobStatus.SUMMARIZING}),
    JobStatus.CORRECTING: frozenset({JobStatus.SUMMARIZING}),
    JobStatus.SUMMARIZING: frozenset({JobStatus.DONE}),
}

# 단계별로 전체 진행률에서 차지하는 구간 (시작, 끝)
_STAGE_RANGES: dict[JobStatus, tuple[float, float]] = {
    JobStatus.QUEUED: (0.0, 0.0),
    JobStatus.PREPARING: (0.0, 0.1),
    JobStatus.TRANSCRIBING: (0.1, 0.65),
    JobStatus.DIARIZING: (0.65, 0.75),
    JobStatus.CORRECTING: (0.75, 0.8),
    JobStatus.SUMMARIZING: (0.8, 1.0),
    JobStatus.DONE: (1.0, 1.0),
}


@dataclass
class StageRecord:
    """한 단계가 언제 시작해 언제 끝났는지. 끝나지 않았으면 ended_at 이 None."""

    status: JobStatus
    started_at: datetime
    ended_at: datetime | None = None
    failed: bool = False

    def seconds(self, now: datetime) -> float:
        return max(((self.ended_at or now) - self.started_at).total_seconds(), 0.0)


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    text: str
    speaker: str | None = None


@dataclass(frozen=True)
class SpeakerTurn:
    start: float
    end: float
    speaker: str


@dataclass(frozen=True)
class Transcript:
    segments: tuple[Segment, ...]
    language: str | None = None
    duration: float | None = None

    @classmethod
    def from_text(cls, text: str, language: str | None = None) -> "Transcript":
        """AI 직접 분석처럼 구간 정보 없이 받은 원문을 담는다."""
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        return cls(segments=tuple(Segment(0.0, 0.0, line) for line in lines), language=language)

    @property
    def has_speakers(self) -> bool:
        return any(s.speaker for s in self.segments)

    @property
    def is_empty(self) -> bool:
        return not any(s.text.strip() for s in self.segments)

    def plain_text(self) -> str:
        """타임스탬프 없는 원문. 화자가 있으면 같은 화자의 연속 구간을 한 문단으로 묶는다."""
        texts = [s for s in self.segments if s.text.strip()]
        if not self.has_speakers:
            return "\n".join(s.text.strip() for s in texts)

        paragraphs: list[str] = []
        current_speaker: str | None = None
        buffer: list[str] = []
        for seg in texts:
            speaker = seg.speaker or "화자 미상"
            if speaker != current_speaker and buffer:
                paragraphs.append(f"[{current_speaker}] {' '.join(buffer)}")
                buffer = []
            current_speaker = speaker
            buffer.append(seg.text.strip())
        if buffer:
            paragraphs.append(f"[{current_speaker}] {' '.join(buffer)}")
        return "\n\n".join(paragraphs)


@dataclass(frozen=True)
class Summary:
    text: str
    provider: str
    model: str
    stats: dict = field(default_factory=dict)  # 구간 수·호출 수·분량 비율 등 실측 지표


def _now() -> datetime:
    return datetime.now(timezone.utc)


def now_utc() -> datetime:
    return _now()


@dataclass
class Job:
    id: str
    source_type: SourceType
    source_label: str  # 유튜브 URL 또는 원래 파일 이름
    mode: ProcessingMode
    diarize: bool
    num_speakers: int | None = None
    doc_type: DocumentType = DEFAULT_DOCUMENT_TYPE
    title: str | None = None
    status: JobStatus = JobStatus.QUEUED
    progress: float = 0.0
    message: str = "대기 중"
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)  # 경고가 아닌 처리 기록(교정 사전 적용 건수 등)
    error: str | None = None
    transcript: Transcript | None = None  # 요약에 쓴 원문(교정 사전을 적용한 뒤)
    raw_transcript: Transcript | None = None  # 교정 전 원문. 교정으로 바뀐 것이 없으면 None
    terms: tuple[str, ...] = ()  # 받아쓰기에 준 용어 힌트
    candidates: tuple[Variant, ...] = ()  # 교정 후보(같은 말을 다르게 적은 것으로 보이는 표기 쌍)
    based_on: str | None = None  # 다시 요약한 작업이면 원래 작업 ID
    summary: Summary | None = None
    engine: str | None = None  # 받아쓰기에 실제로 쓴 엔진·장치 (예: "faster-whisper large-v3-turbo / cuda")
    caption_source: CaptionSource | None = None  # 받아쓰기 대신 유튜브 자막을 원문으로 썼으면 그 출처
    media_seconds: float | None = None  # 원본 음성 길이. 유튜브 정보나 받아쓰기 결과에서 알게 된다
    stages: list[StageRecord] = field(default_factory=list)  # 지나간 단계와 걸린 시간
    stage_fraction: float = 0.0  # 지금 단계 안에서의 진행률(0~1)
    created_at: datetime = field(default_factory=_now)
    updated_at: datetime = field(default_factory=_now)

    @classmethod
    def new(
        cls,
        source_type: SourceType,
        source_label: str,
        mode: ProcessingMode,
        diarize: bool,
        num_speakers: int | None = None,
        doc_type: DocumentType = DEFAULT_DOCUMENT_TYPE,
    ) -> "Job":
        if num_speakers is not None and not (1 <= num_speakers <= 20):
            raise DomainError("화자 수는 1~20 사이로 입력하세요.")
        if not source_label.strip():
            raise DomainError("입력 대상(URL 또는 파일)이 비어 있습니다.")
        return cls(
            id=uuid.uuid4().hex,
            source_type=source_type,
            source_label=source_label.strip(),
            mode=mode,
            diarize=diarize,
            num_speakers=num_speakers,
            doc_type=doc_type,
        )

    @property
    def from_captions(self) -> bool:
        return self.caption_source is not None

    # ---- 상태 전이 ----
    def advance(self, status: JobStatus, message: str) -> None:
        allowed = _TRANSITIONS.get(self.status, frozenset())
        if status not in allowed:
            raise DomainError(f"작업 상태를 {self.status.value} → {status.value} 로 바꿀 수 없습니다.")
        now = _now()
        self._close_stage(now)
        self.stages.append(StageRecord(status, now))
        self.status = status
        self.stage_fraction = 0.0
        self.progress = max(self.progress, _STAGE_RANGES[status][0])
        self.message = message
        self._touch()

    def report_stage_progress(self, fraction: float, message: str | None = None) -> None:
        """현재 단계 안에서의 진행률(0~1)을 전체 진행률로 환산한다."""
        if self.status.is_terminal:
            return
        start, end = _STAGE_RANGES[self.status]
        fraction = min(max(fraction, 0.0), 1.0)
        self.stage_fraction = max(self.stage_fraction, fraction)
        self.progress = max(self.progress, start + (end - start) * fraction)
        if message:
            self.message = message
        self._touch()

    def attach_transcript(self, transcript: Transcript) -> None:
        """요약 전에 원문을 붙여 둔다. 요약이 실패해도 받아쓴 원문은 남는다."""
        if transcript.is_empty:
            raise DomainError("받아쓴 원문이 비어 있습니다.")
        self.transcript = transcript
        self._touch()

    def complete(self, transcript: Transcript, summary: Summary) -> None:
        if self.status is not JobStatus.SUMMARIZING:
            raise DomainError("요약 단계가 끝나기 전에는 완료할 수 없습니다.")
        if transcript.is_empty:
            raise DomainError("받아쓴 원문이 비어 있어 완료할 수 없습니다.")
        if not summary.text.strip():
            raise DomainError("요약이 비어 있어 완료할 수 없습니다.")
        self.transcript = transcript
        self.summary = summary
        self._close_stage(_now())
        self.status = JobStatus.DONE
        self.progress = 1.0
        self.message = "완료"
        self._touch()

    def fail(self, error: str) -> None:
        if self.status.is_terminal:
            return
        self._close_stage(_now(), failed=True)
        self.status = JobStatus.FAILED
        self.error = error or "알 수 없는 오류"
        self.message = "실패"
        self._touch()

    def warn(self, warning: str) -> None:
        self.warnings.append(warning)
        self._touch()

    def note(self, note: str) -> None:
        self.notes.append(note)
        self._touch()

    def _close_stage(self, now: datetime, failed: bool = False) -> None:
        if self.stages and self.stages[-1].ended_at is None:
            self.stages[-1].ended_at = now
            self.stages[-1].failed = failed

    def _touch(self) -> None:
        self.updated_at = _now()
