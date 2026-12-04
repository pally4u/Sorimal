"""설정·작업·결과 파일 저장."""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import tempfile
import threading
import uuid
from dataclasses import asdict
from pathlib import Path

from ..application.errors import SettingsError
from ..domain.corrections import add_rule, make_rule
from ..domain.glossary import parse_user_glossary
from ..domain.errors import DomainError
from ..domain.eta import MAX_SAMPLES, StageSample
from ..domain.models import Job
from ..domain.providers import ProviderKind
from ..domain.settings import (
    DiarizationSettings,
    EmbeddingSettings,
    LlmSettings,
    ProviderConfig,
    Settings,
    WhisperDevice,
    WhisperPreset,
    WhisperSettings,
    normalize_language,
    WhisperSpeed,
    default_provider_config,
    default_settings,
)

log = logging.getLogger(__name__)

_JOB_ID = re.compile(r"^[0-9a-f]{32}$")
OUTPUT_FILES = {
    "transcript": "transcript.txt",
    "transcript_raw": "transcript.raw.txt",  # 교정 사전을 적용하기 전 원문(바뀐 것이 있을 때만)
    "summary": "summary.md",
    "meta": "meta.json",
}


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


class JsonSettingsRepository:
    """설정을 JSON 한 파일에 저장한다. 파일이 깨져 있으면 조용히 기본값으로 덮지 않고 오류를 낸다."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        return self._path

    def load(self) -> Settings:
        with self._lock:
            if not self._path.exists():
                return default_settings()
            try:
                data = json.loads(self._path.read_text(encoding="utf-8"))
                return settings_from_dict(data)
            except (ValueError, TypeError, KeyError, DomainError) as exc:
                raise SettingsError(
                    f"설정 파일을 읽지 못했습니다({self._path}): {exc}. 파일을 고치거나 지운 뒤 다시 실행하세요."
                ) from exc

    def save(self, settings: Settings) -> None:
        with self._lock:
            _atomic_write(self._path, json.dumps(settings_to_dict(settings), ensure_ascii=False, indent=2))
            try:
                os.chmod(self._path, 0o600)  # 키가 들어 있으므로 본인만 읽게 (Windows 에서는 효과 제한적)
            except OSError:
                pass


def settings_to_dict(settings: Settings) -> dict:
    llm = settings.llm
    return {
        "llm": {
            "provider": llm.provider.value,
            "providers": {kind.value: asdict(cfg) for kind, cfg in llm.providers.items()},
            "chunk_chars": llm.chunk_chars,
            "summary_language": llm.summary_language,
            "ollama_num_ctx": llm.ollama_num_ctx,
            "ollama_think": llm.ollama_think,
        },
        "whisper": {
            "device": settings.whisper.device.value,
            "preset": settings.whisper.preset.value,
            "language": settings.whisper.language,
            "speed": settings.whisper.speed.value,
        },
        "diarization": {"hf_token": settings.diarization.hf_token},
        "embedding": {"enabled": settings.embedding.enabled, "model": settings.embedding.model},
        "corrections": [{"wrong": r.wrong, "right": r.right} for r in settings.corrections],
        "glossary": list(settings.glossary),
    }


def settings_from_dict(data: dict) -> Settings:
    if not isinstance(data, dict):
        raise ValueError("최상위가 객체(JSON object)가 아닙니다")
    llm_d = data.get("llm", {})
    providers: dict[ProviderKind, ProviderConfig] = {}
    for kind in ProviderKind:
        raw = llm_d.get("providers", {}).get(kind.value)
        base = default_provider_config(kind)
        if isinstance(raw, dict):
            for key in ("model", "api_key", "base_url", "audio_model"):
                if isinstance(raw.get(key), str):
                    setattr(base, key, raw[key])
        providers[kind] = base
    chunk_chars = llm_d.get("chunk_chars")
    if chunk_chars is not None and not isinstance(chunk_chars, int):
        raise ValueError("llm.chunk_chars 는 정수이거나 null 이어야 합니다")
    llm = LlmSettings(
        provider=ProviderKind(llm_d.get("provider", ProviderKind.OLLAMA.value)),
        providers=providers,
        chunk_chars=chunk_chars,
        summary_language=llm_d.get("summary_language", "ko"),
        ollama_num_ctx=int(llm_d.get("ollama_num_ctx", 16384)),
        ollama_think=bool(llm_d.get("ollama_think", False)),
    )
    w = data.get("whisper", {})
    whisper = WhisperSettings(
        device=WhisperDevice(w.get("device", WhisperDevice.AUTO.value)),
        preset=WhisperPreset(w.get("preset", WhisperPreset.BALANCED.value)),
        # 예전 파일의 빈 값은 "자동 감지"를 고른 것이 아니라 그때 기본값이었다 — 지금 기본값(ko)으로 읽는다
        language=normalize_language(w.get("language")),
        speed=WhisperSpeed(w.get("speed", WhisperSpeed.FAST.value)),
    )
    diarization = DiarizationSettings(hf_token=data.get("diarization", {}).get("hf_token", ""))
    e = data.get("embedding", {})
    embedding = EmbeddingSettings(
        enabled=bool(e.get("enabled", True)), model=str(e.get("model") or EmbeddingSettings().model)
    )
    corrections: tuple = ()
    for raw in data.get("corrections", []):
        if not isinstance(raw, dict):
            raise ValueError("corrections 항목은 {wrong, right} 객체여야 합니다")
        corrections = add_rule(corrections, make_rule(str(raw.get("wrong", "")), str(raw.get("right", ""))))
    glossary = data.get("glossary", [])
    if not isinstance(glossary, list):
        raise ValueError("glossary 는 문자열 목록이어야 합니다")
    settings = Settings(
        llm=llm,
        whisper=whisper,
        diarization=diarization,
        embedding=embedding,
        corrections=corrections,
        glossary=parse_user_glossary("\n".join(str(t) for t in glossary)),
    )
    settings.validate()
    return settings


class JsonSpeedHistory:
    """끝난 작업의 단계별 속도(원본 길이·걸린 초)를 JSON 파일에 남긴다. 원문·제목은 넣지 않는다."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()

    def load(self) -> list[StageSample]:
        with self._lock:
            return self._read()

    def add(self, samples: list[StageSample]) -> None:
        with self._lock:
            kept = (self._read() + list(samples))[-MAX_SAMPLES:]
            _atomic_write(self._path, json.dumps([asdict(s) for s in kept], ensure_ascii=False, indent=1))

    def _read(self) -> list[StageSample]:
        if not self._path.is_file():
            return []
        try:
            rows = json.loads(self._path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            # 깨진 기록은 버리고 새로 쌓는다(예상 시간만 잠시 '계산 중'이 된다)
            log.warning("속도 기록 파일을 읽지 못해 비우고 다시 쌓습니다: %s", exc)
            return []
        samples = []
        skipped = 0
        for row in rows if isinstance(rows, list) else []:
            try:
                samples.append(StageSample(str(row["key"]), float(row["media_seconds"]), float(row["seconds"])))
            except (KeyError, TypeError, ValueError):
                skipped += 1
        if skipped:
            log.warning("속도 기록 %d건 중 %d건은 형식이 맞지 않아 뺐습니다.", len(samples) + skipped, skipped)
        return samples


class InMemoryJobRepository:
    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def add(self, job: Job) -> None:
        with self._lock:
            self._jobs[job.id] = job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list(self) -> list[Job]:
        with self._lock:
            return list(self._jobs.values())


class FileResultStore:
    """작업 임시 폴더(work/)와 결과 폴더(outputs/)를 관리한다."""

    def __init__(self, root: Path) -> None:
        self._root = root

    def new_upload_path(self, suffix: str) -> Path:
        incoming = self._root / "incoming"
        incoming.mkdir(parents=True, exist_ok=True)
        return incoming / f"{uuid.uuid4().hex}{suffix}"

    def workdir(self, job_id: str) -> Path:
        path = self._root / "work" / _check_id(job_id)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def outputs_dir(self, job_id: str) -> Path:
        return self._root / "outputs" / _check_id(job_id)

    def save_outputs(self, job: Job) -> None:
        out = self.outputs_dir(job.id)
        if job.transcript is not None:
            _atomic_write(out / OUTPUT_FILES["transcript"], job.transcript.plain_text() + "\n")
        if job.raw_transcript is not None:
            _atomic_write(out / OUTPUT_FILES["transcript_raw"], job.raw_transcript.plain_text() + "\n")
        if job.summary is not None:
            _atomic_write(out / OUTPUT_FILES["summary"], job.summary.text + "\n")
        meta = {
            "id": job.id,
            "title": job.title,
            "source_type": job.source_type.value,
            "source": job.source_label,
            "mode": job.mode.value,
            "doc_type": job.doc_type.value,
            "status": job.status.value,
            "engine": job.engine,
            "summary_provider": job.summary.provider if job.summary else None,
            "summary_model": job.summary.model if job.summary else None,
            "summary_stats": job.summary.stats if job.summary else None,
            "warnings": job.warnings,
            "notes": job.notes,
            "terms": list(job.terms),
            "candidates": [asdict(v) for v in job.candidates],
            "based_on": job.based_on,
            "error": job.error,
            "created_at": job.created_at.isoformat(),
        }
        _atomic_write(out / OUTPUT_FILES["meta"], json.dumps(meta, ensure_ascii=False, indent=2))

    def output_path(self, job_id: str, kind: str) -> Path | None:
        if kind not in OUTPUT_FILES or not _JOB_ID.match(job_id):
            return None
        return self.outputs_dir(job_id) / OUTPUT_FILES[kind]

    def cleanup_workdir(self, job_id: str) -> None:
        workdir = self._root / "work" / _check_id(job_id)
        if workdir.exists():
            shutil.rmtree(workdir)


def _check_id(job_id: str) -> str:
    if not _JOB_ID.match(job_id):
        raise ValueError(f"잘못된 작업 ID: {job_id!r}")
    return job_id
