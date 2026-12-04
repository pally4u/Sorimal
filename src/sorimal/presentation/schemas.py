"""HTTP 요청·응답 DTO. 도메인 객체를 그대로 내보내지 않는다."""
from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field

from ..application.ports import EmbeddingStatus
from ..application.settings_service import (
    EnvironmentInfo,
    ProviderUpdate,
    SettingsUpdate,
    SettingsView,
)
from ..domain.eta import Estimate, timeline
from ..domain.models import Job, now_utc
from ..domain.providers import ProviderKind
from ..domain.settings import WhisperDevice, WhisperPreset, WhisperSpeed


class ProviderOut(BaseModel):
    kind: ProviderKind
    label: str
    accepts_audio: bool
    requires_api_key: bool
    uses_base_url: bool
    model: str
    base_url: str
    audio_model: str
    api_key_set: bool
    api_key_hint: str


class SettingsOut(BaseModel):
    provider: ProviderKind
    providers: list[ProviderOut]
    chunk_chars: int | None
    effective_chunk_chars: int
    summary_language: str
    ollama_num_ctx: int
    ollama_think: bool
    whisper_device: WhisperDevice
    whisper_preset: WhisperPreset
    whisper_model: str
    whisper_language: str
    whisper_speed: WhisperSpeed
    hf_token_set: bool
    hf_token_hint: str
    embedding_enabled: bool
    embedding_model: str
    corrections_text: str
    corrections_count: int
    glossary_text: str
    glossary_count: int
    base_glossary: list[str]
    cuda_available: bool
    diarization_available: bool

    @classmethod
    def build(cls, view: SettingsView, env: EnvironmentInfo) -> "SettingsOut":
        data = {k: v for k, v in view.__dict__.items() if k != "providers"}
        return cls(
            **data,
            providers=[ProviderOut(**p.__dict__) for p in view.providers],
            cuda_available=env.cuda_available,
            diarization_available=env.diarization_available,
        )


class ProviderIn(BaseModel):
    model: str | None = None
    base_url: str | None = None
    audio_model: str | None = None
    api_key: str | None = Field(default=None, description="None=유지, 빈 문자열=삭제")


class SettingsIn(BaseModel):
    provider: ProviderKind | None = None
    providers: dict[ProviderKind, ProviderIn] = Field(default_factory=dict)
    chunk_chars: int | None = Field(default=None, ge=0, description="0=공급자 기본값")
    summary_language: str | None = Field(default=None, max_length=10)
    ollama_num_ctx: int | None = Field(default=None, ge=0)
    ollama_think: bool | None = None
    whisper_device: WhisperDevice | None = None
    whisper_preset: WhisperPreset | None = None
    whisper_language: str | None = Field(default=None, max_length=10)
    whisper_speed: WhisperSpeed | None = None
    hf_token: str | None = None
    embedding_enabled: bool | None = None
    embedding_model: str | None = Field(default=None, max_length=200)
    corrections_text: str | None = Field(default=None, max_length=60000)
    glossary_text: str | None = Field(default=None, max_length=20000)

    def to_update(self) -> SettingsUpdate:
        return SettingsUpdate(
            provider=self.provider,
            providers={k: ProviderUpdate(**v.model_dump()) for k, v in self.providers.items()},
            chunk_chars=self.chunk_chars,
            summary_language=self.summary_language,
            ollama_num_ctx=self.ollama_num_ctx,
            ollama_think=self.ollama_think,
            whisper_device=self.whisper_device,
            whisper_preset=self.whisper_preset,
            whisper_language=self.whisper_language,
            whisper_speed=self.whisper_speed,
            hf_token=self.hf_token,
            embedding_enabled=self.embedding_enabled,
            embedding_model=self.embedding_model,
            corrections_text=self.corrections_text,
            glossary_text=self.glossary_text,
        )


class CorrectionIn(BaseModel):
    wrong: str = Field(min_length=1, max_length=200)
    right: str = Field(min_length=1, max_length=200)


class TermsIn(BaseModel):
    url: str = Field(default="", max_length=2000)  # 빈 주소는 도메인 검사가 한국어로 안내한다
    rights_confirmed: bool = False


class TermsOut(BaseModel):
    terms: list[str]


class StageOut(BaseModel):
    status: str
    state: str
    seconds: float | None


class JobSummaryOut(BaseModel):
    id: str
    title: str | None
    source_type: str
    source: str
    mode: str
    doc_type: str
    doc_type_label: str
    diarize: bool
    status: str
    progress: float
    message: str
    error: str | None
    warnings: list[str]
    notes: list[str]
    engine: str | None
    from_captions: bool
    caption_source: str | None
    based_on: str | None
    created_at: datetime
    updated_at: datetime
    media_seconds: float | None
    eta_seconds: float | None  # None = 예상할 근거가 없음
    eta_partial: bool  # True = 일부 단계는 근거가 없어 뺀 값
    candidate_count: int
    stage_fraction: float  # 지금 단계 안에서의 진행률(0~1)
    stages: list[StageOut]

    @classmethod
    def build(cls, job: Job, estimate: Estimate) -> "JobSummaryOut":
        now = now_utc()
        return cls(
            id=job.id,
            title=job.title,
            source_type=job.source_type.value,
            source=job.source_label,
            mode=job.mode.value,
            doc_type=job.doc_type.value,
            doc_type_label=job.doc_type.label,
            diarize=job.diarize,
            status=job.status.value,
            progress=round(job.progress, 4),
            message=job.message,
            error=job.error,
            warnings=list(job.warnings),
            notes=list(job.notes),
            engine=job.engine,
            from_captions=job.from_captions,
            caption_source=job.caption_source.value if job.caption_source else None,
            based_on=job.based_on,
            created_at=job.created_at,
            updated_at=job.updated_at,
            media_seconds=job.media_seconds,
            eta_seconds=None if estimate.remaining is None else round(estimate.remaining, 1),
            eta_partial=estimate.partial,
            candidate_count=len(job.candidates),
            stage_fraction=round(job.stage_fraction, 4),
            stages=[
                StageOut(status=v.status.value, state=v.state, seconds=None if v.seconds is None else round(v.seconds, 1))
                for v in timeline(job, now)
            ],
        )


class CandidateOut(BaseModel):
    wrong: str
    wrong_count: int
    right: str
    right_count: int
    from_hint: bool


class JobDetailOut(JobSummaryOut):
    transcript: str | None
    summary: str | None
    summary_provider: str | None
    summary_model: str | None
    summary_stats: dict | None
    language: str | None
    raw_transcript_available: bool
    raw_transcript: str | None  # 교정 전 원문(바뀐 것이 있을 때만)
    terms: list[str]
    candidates: list[CandidateOut]

    @classmethod
    def build(cls, job: Job, estimate: Estimate) -> "JobDetailOut":
        base = JobSummaryOut.build(job, estimate).model_dump()
        return cls(
            **base,
            transcript=job.transcript.plain_text() if job.transcript else None,
            summary=job.summary.text if job.summary else None,
            summary_provider=job.summary.provider if job.summary else None,
            summary_model=job.summary.model if job.summary else None,
            summary_stats=job.summary.stats if job.summary else None,
            language=job.transcript.language if job.transcript else None,
            raw_transcript_available=job.raw_transcript is not None,
            raw_transcript=job.raw_transcript.plain_text() if job.raw_transcript else None,
            terms=list(job.terms),
            candidates=[
                CandidateOut(
                    wrong=v.wrong, wrong_count=v.wrong_count, right=v.right, right_count=v.right_count, from_hint=v.from_hint
                )
                for v in job.candidates
            ],
        )


class EstimateOut(BaseModel):
    media_seconds: float
    seconds: float | None  # None = 이 PC 에서 끝낸 작업 기록이 아직 없음


class ModelsOut(BaseModel):
    models: list[str]


class TestOut(BaseModel):
    reply: str


class EmbeddingStatusOut(BaseModel):
    model: str
    enabled: bool
    installed: bool | None
    message: str
    install_command: str

    @classmethod
    def build(cls, status: EmbeddingStatus) -> "EmbeddingStatusOut":
        return cls(**status.__dict__)
