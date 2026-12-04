"""남은 처리 시간 예상.

지금 단계는 그 단계의 진행률로 늘여 잡고(걸린 시간 × 남은 비율 / 지난 비율), 아직 시작하지 않은 단계는
이 PC 에서 끝낸 이전 작업의 "원본 1초당 걸린 초" × 원본 길이로 잡는다. 속도는 최근 기록을 원본 길이로
가중해 합친 값(걸린 초 합 / 원본 초 합)이고, 너무 짧은 원본은 모델 적재 같은 고정 시간이 커서 뺀다.
어느 쪽도 모르면 지어내지 않고 모른다고 돌려준다(remaining=None, 또는 partial=True).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Iterable, Sequence

from .models import Job, JobStatus, ProcessingMode

MIN_FRACTION = 0.05  # 진행률이 이보다 작으면 늘여 잡지 않는다(처음 몇 초는 속도가 흔들린다)
MIN_ELAPSED = 5.0  # 단계가 이 초보다 덜 지났으면 늘여 잡지 않는다
HISTORY_PER_STAGE = 10  # 단계마다 최근 기록 몇 개로 속도를 잡을지
MIN_SAMPLE_MEDIA = 120.0  # 이보다 짧은 원본의 기록은 속도 계산에서 뺀다(고정 시간이 커서 늘이면 부풀려진다)
MIN_MEDIA_FOR_PROFILE = 600.0  # "1시간 분량 약 N분" 같은 안내는 이 길이 이상 기록이 있을 때만
MAX_SAMPLES = 200  # 저장할 기록 상한


@dataclass(frozen=True)
class StageSample:
    """끝난 작업의 한 단계: 원본 길이와 걸린 시간."""

    key: str
    media_seconds: float
    seconds: float


@dataclass(frozen=True)
class Estimate:
    remaining: float | None  # None = 예상할 근거가 없음
    partial: bool = False  # True = 일부 단계는 근거가 없어 뺀 값(실제로는 이보다 더 걸린다)


def planned_stages(job: Job) -> tuple[JobStatus, ...]:
    """이 작업이 지나갈 단계(순서대로)."""
    if job.based_on is not None or job.from_captions:  # 다시 요약·유튜브 자막: 받아쓰기 없이 원문 준비 → 교정 → 요약
        return (JobStatus.PREPARING, JobStatus.CORRECTING, JobStatus.SUMMARIZING)
    stages = [JobStatus.PREPARING, JobStatus.TRANSCRIBING]
    if job.diarize and job.mode is ProcessingMode.WHISPER:
        stages.append(JobStatus.DIARIZING)
    stages += [JobStatus.CORRECTING, JobStatus.SUMMARIZING]
    return tuple(stages)


@dataclass(frozen=True)
class StageView:
    status: JobStatus
    state: str  # "done" | "now" | "failed" | "wait"
    seconds: float | None  # 걸린(또는 지금까지 걸린) 초. 시작하지 않았으면 None


def timeline(job: Job, now: datetime) -> list[StageView]:
    """지나갈 단계 전체와 각 단계의 상태·걸린 시간."""
    records = {record.status: record for record in job.stages}
    views = []
    for status in planned_stages(job):
        record = records.get(status)
        if record is None:
            views.append(StageView(status, "wait", None))
        elif record.failed:
            views.append(StageView(status, "failed", record.seconds(now)))
        elif record.ended_at is None:
            views.append(StageView(status, "now", record.seconds(now)))
        else:
            views.append(StageView(status, "done", record.seconds(now)))
    return views


def stage_key(job: Job, status: JobStatus) -> str:
    """속도 기록을 묶는 이름. 준비는 유튜브/파일, 받아쓰기는 Whisper/AI 직접이 속도가 크게 달라 나눈다."""
    if status is JobStatus.PREPARING:
        if job.based_on:
            return "preparing:resummary"
        return f"preparing:{job.source_type.value}{'_captions' if job.from_captions else ''}"  # 자막은 오디오보다 훨씬 빠르다
    if status is JobStatus.TRANSCRIBING:
        return f"transcribing:{job.mode.value}"
    return status.value


def stage_samples(job: Job, now: datetime) -> list[StageSample]:
    """끝난 작업에서 속도 기록을 뽑는다. 원본 길이를 모르거나 실패한 작업은 0건."""
    if job.status is not JobStatus.DONE or not job.media_seconds or job.media_seconds <= 0:
        return []
    return [
        StageSample(stage_key(job, record.status), job.media_seconds, record.seconds(now))
        for record in job.stages
        if record.ended_at is not None and not record.failed
    ]


def stage_rates(samples: Iterable[StageSample], min_media: float = MIN_SAMPLE_MEDIA) -> dict[str, float]:
    """단계별 '원본 1초당 걸린 초'. 최근 기록을 원본 길이로 가중해 합친다(걸린 초 합 / 원본 초 합)."""
    grouped: dict[str, list[StageSample]] = {}
    for sample in samples:
        if sample.media_seconds >= min_media and sample.seconds >= 0:
            grouped.setdefault(sample.key, []).append(sample)
    rates = {}
    for key, values in grouped.items():
        recent = values[-HISTORY_PER_STAGE:]
        rates[key] = sum(s.seconds for s in recent) / sum(s.media_seconds for s in recent)
    return rates


def estimate_remaining(job: Job, samples: Sequence[StageSample], now: datetime) -> Estimate:
    if job.status is JobStatus.DONE:
        return Estimate(0.0)
    if job.status is JobStatus.FAILED:
        return Estimate(None)
    rates = stage_rates(samples)
    planned = planned_stages(job)
    total = 0.0
    unknown = False
    if job.status in planned and job.stages:
        elapsed = job.stages[-1].seconds(now)
        current = _current_remaining(elapsed, job.stage_fraction, rates.get(stage_key(job, job.status)), job.media_seconds)
        if current is None:
            unknown = True
        else:
            total += current
        future = planned[planned.index(job.status) + 1 :]
    else:
        future = planned
    for status in future:
        rate = rates.get(stage_key(job, status))
        if rate is None or not job.media_seconds:
            unknown = True
            continue
        total += rate * job.media_seconds
    if unknown and total == 0:
        return Estimate(None, partial=True)
    return Estimate(total, partial=unknown)


def estimate_for_media(samples: Sequence[StageSample], media_seconds: float, keys: Sequence[str]) -> float | None:
    """원본 길이만 알 때 정해진 단계들을 합친 예상 시간. 한 단계라도 충분히 긴 기록이 없으면 None."""
    rates = stage_rates(samples, MIN_MEDIA_FOR_PROFILE)
    if any(key not in rates for key in keys):
        return None
    return sum(rates[key] for key in keys) * media_seconds


def _current_remaining(elapsed: float, fraction: float, rate: float | None, media_seconds: float | None) -> float | None:
    if fraction >= 1.0:
        return 0.0
    if fraction >= MIN_FRACTION and elapsed >= MIN_ELAPSED:
        return elapsed * (1.0 - fraction) / fraction
    if rate is not None and media_seconds:
        return max(rate * media_seconds - elapsed, 0.0)
    return None
