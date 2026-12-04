"""실제 모델·외부 프로그램으로 확인하는 느린 검증. 기본 실행에서는 빠지고 `-m smoke` 로만 돈다.

필요한 환경 변수 (없으면 건너뛰지 않고 실패한다):
  SORIMAL_SMOKE_AUDIO        말소리가 든 음성 파일 경로
  SORIMAL_SMOKE_KEYWORDS     받아쓴 원문에 있어야 할 낱말들(쉼표 구분)
  SORIMAL_SMOKE_OLLAMA_MODEL 요약에 쓸 Ollama 모델 (기본 gemma4:e2b-it-qat)
"""
import os
import time
from pathlib import Path

import pytest

from sorimal.application.jobs import CreateJobCommand
from sorimal.application.ports import TranscribeOptions
from sorimal.domain.models import JobStatus, SourceType
from sorimal.domain.settings import WhisperDevice, WhisperPreset
from sorimal.infrastructure.llm.ollama_llm import OllamaLlm
from sorimal.infrastructure.whisper import FasterWhisperTranscriber, cuda_device_count

pytestmark = pytest.mark.smoke


def _env(name: str, default: str | None = None) -> str:
    value = os.environ.get(name, default)
    if not value:
        pytest.fail(f"환경 변수 {name} 가 필요합니다 (smoke 테스트는 조용히 건너뛰지 않습니다).")
    return value


def _audio() -> Path:
    path = Path(_env("SORIMAL_SMOKE_AUDIO"))
    assert path.is_file(), f"음성 파일이 없습니다: {path}"
    return path


def _keywords() -> list[str]:
    return [k.strip() for k in _env("SORIMAL_SMOKE_KEYWORDS").split(",") if k.strip()]


def _progress(fraction, message=None):
    pass


@pytest.mark.parametrize(
    "device,preset",
    [(WhisperDevice.CPU, WhisperPreset.FAST), (WhisperDevice.AUTO, WhisperPreset.BALANCED)],
)
def test_실제_받아쓰기(device, preset):
    started = time.perf_counter()
    result = FasterWhisperTranscriber().transcribe(
        _audio(), TranscribeOptions(model=preset.model_name, device=device, language="ko"), _progress
    )
    elapsed = time.perf_counter() - started
    text = result.transcript.plain_text()
    print(f"\n[{result.engine}] {elapsed:.1f}s, 경고 {len(result.warnings)}건 {result.warnings}\n{text}")
    assert not result.transcript.is_empty
    missing = [k for k in _keywords() if k not in text]
    assert not missing, f"원문에 없는 낱말: {missing}"
    if device is WhisperDevice.AUTO and cuda_device_count() > 0:
        assert "cuda" in result.engine or result.warnings, "GPU 가 있는데 GPU 도 아니고 경고도 없다"


def test_실제_Ollama_요약():
    model = _env("SORIMAL_SMOKE_OLLAMA_MODEL", "gemma4:e2b-it-qat")
    llm = OllamaLlm(model, "http://localhost:11434", 16384)
    from sorimal.application.document_summarizer import DocumentSummarizer
    from sorimal.domain.document import DocumentType
    from sorimal.domain.language import check_language
    from sorimal.domain.models import Segment, Transcript
    from sorimal.domain.segmentation import section_budget

    lines = ["개발팀은 다음 달 15일까지 베타 버전을 완성한다.", "디자인팀은 금요일까지 시안을 공유한다.", "예산은 3천만 원이다."]
    transcript = Transcript(tuple(Segment(i * 3.0, i * 3.0 + 2, t) for i, t in enumerate(lines)), duration=9.0)
    summarizer = DocumentSummarizer(llm, language="ko", doc_type=DocumentType.MEETING, budget=section_budget(4000, 16384))
    outcome = summarizer.summarize(transcript, "출시 회의", _progress)
    summary = outcome.text
    print(f"\n[{model}] 경고: {outcome.warnings}\n{summary}")
    assert check_language(summary, "ko").ok, check_language(summary, "ko").reason
    assert "## 한 줄 요약" in summary and "## 안건별 논의" in summary


def test_실제_전체_흐름(tmp_path):
    """bootstrap 으로 조립한 실제 구성요소로 음성 파일 작업을 끝까지 돌린다."""
    from sorimal.bootstrap import build_container
    from sorimal.domain.providers import ProviderKind

    container = build_container(home=tmp_path)
    repo = container.jobs._settings  # noqa: SLF001 — smoke 에서만 설정을 직접 바꾼다
    settings = repo.load()
    settings.llm.provider = ProviderKind.OLLAMA
    settings.llm.config().model = _env("SORIMAL_SMOKE_OLLAMA_MODEL", "gemma4:e2b-it-qat")
    settings.whisper.preset = WhisperPreset.FAST
    settings.whisper.language = "ko"
    repo.save(settings)

    upload = container.store.new_upload_path(".wav")
    upload.write_bytes(_audio().read_bytes())
    job = container.jobs.create(CreateJobCommand(SourceType.AUDIO_FILE, upload_path=upload, upload_name="회의.wav"))
    deadline = time.monotonic() + 600
    while not job.status.is_terminal and time.monotonic() < deadline:
        time.sleep(1)
    print(f"\n상태={job.status.value} 엔진={job.engine} 경고={job.warnings}\n--- 요약 ---\n{job.summary and job.summary.text}")
    assert job.status is JobStatus.DONE, job.error
    out = tmp_path / "outputs" / job.id
    assert (out / "transcript.txt").read_text(encoding="utf-8").strip()
    assert (out / "summary.md").read_text(encoding="utf-8").strip()
    assert not (tmp_path / "work" / job.id).exists()
