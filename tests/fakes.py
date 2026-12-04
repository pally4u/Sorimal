"""테스트용 가짜 구현 — 외부 프로그램·네트워크 없이 응용 계층을 검증한다."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from sorimal.application.ports import CaptionLookup, DownloadedAudio, EmbeddingStatus, TranscribeOptions, TranscriptionResult, VideoInfo
from sorimal.domain.models import Job, Segment, SpeakerTurn, Transcript
from sorimal.domain.providers import ProviderKind
from sorimal.domain.settings import LlmSettings, Settings, default_settings


class MemorySettingsRepo:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or default_settings()
        self.saved = 0

    def load(self) -> Settings:
        return self.settings

    def save(self, settings: Settings) -> None:
        self.settings = settings
        self.saved += 1


class MemoryJobs:
    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}

    def add(self, job: Job) -> None:
        self._jobs[job.id] = job

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def list(self) -> list[Job]:
        return list(self._jobs.values())


class ImmediateRunner:
    def submit(self, fn, /, *args):
        return fn(*args)


class FakeDownloader:
    """기본은 올린 사람 자막이 없는 영상. captions 를 주면 그 자막이 있는 영상."""

    def __init__(
        self,
        title: str = "테스트 영상",
        description: str | None = None,
        chapters: tuple[str, ...] = (),
        captions: CaptionLookup | None = None,
        caption_error: Exception | None = None,
    ) -> None:
        self.calls: list[str] = []
        self.info_calls: list[str] = []
        self.caption_calls: list[tuple[str, str | None]] = []
        self.title = title
        self.description = description
        self.chapters = chapters
        self.caption_lookup = captions
        self.caption_error = caption_error

    def download(self, url, workdir: Path, progress) -> DownloadedAudio:
        self.calls.append(url)
        path = workdir / "source.webm"
        path.write_bytes(b"audio")
        progress(1.0, "다운로드 완료")
        return DownloadedAudio(path=path, title=self.title, description=self.description, chapters=self.chapters)

    def info(self, url) -> VideoInfo:
        self.info_calls.append(url)
        return VideoInfo(self.title, self.description, self.chapters)

    def captions(self, url, language) -> CaptionLookup:
        self.caption_calls.append((url, language))
        if self.caption_error is not None:
            raise self.caption_error
        return self.caption_lookup or CaptionLookup(info=VideoInfo(self.title, self.description, self.chapters))


class FakeTranscriber:
    def __init__(self, segments: list[Segment] | None = None, warnings: list[str] | None = None, cuda: bool = False):
        self.segments = segments if segments is not None else [
            Segment(0.0, 2.0, "안녕하세요."),
            Segment(2.0, 4.0, "오늘은 소리말 테스트입니다."),
        ]
        self.warnings = warnings or []
        self.calls: list[TranscribeOptions] = []
        self.cuda = cuda
        self.released = 0

    def release(self) -> None:
        self.released += 1

    def transcribe(self, audio: Path, options: TranscribeOptions, progress) -> TranscriptionResult:
        assert audio.is_file(), "받아쓰기 입력 파일이 있어야 한다"
        self.calls.append(options)
        progress(1.0)
        return TranscriptionResult(
            transcript=Transcript(tuple(self.segments), language="ko", duration=4.0),
            engine=f"fake {options.model} / cpu",
            warnings=list(self.warnings),
        )

    def cuda_available(self) -> bool:
        return self.cuda


class FakeDiarizer:
    def __init__(self, turns: list[SpeakerTurn] | None = None, installed: bool = True) -> None:
        self.turns = turns if turns is not None else [SpeakerTurn(0.0, 2.0, "SPK_A"), SpeakerTurn(2.0, 4.0, "SPK_B")]
        self.installed = installed
        self.calls: list[tuple[str, int | None]] = []

    def available(self) -> bool:
        return self.installed

    def diarize(self, audio: Path, hf_token: str, num_speakers: int | None) -> list[SpeakerTurn]:
        self.calls.append((hf_token, num_speakers))
        return list(self.turns)


def verify_ok_answer(prompt: str) -> str:
    """사실 확인 요청에 모든 항목을 ok 로, 근거는 원문 앞부분 그대로 답한다."""
    source = prompt.split("<원문>\n", 1)[1].split("\n</원문>", 1)[0]
    items = prompt.split("<정리 항목>\n", 1)[1].split("\n</정리 항목>", 1)[0].splitlines()
    evidence = source.strip()[:30]
    checks = [{"n": n, "verdict": "ok", "evidence": evidence, "reason": ""} for n in range(1, len(items) + 1)]
    return json.dumps({"checks": checks}, ensure_ascii=False)


def special_answer(schema: dict, prompt: str) -> str | None:
    """사실 확인·문맥 교정처럼 순서와 상관없는 보조 호출의 기본 응답. 해당 없으면 None."""
    props = schema.get("properties", {})
    if "checks" in props:
        return verify_ok_answer(prompt)
    if "fixes" in props:
        return json.dumps({"fixes": []})
    return None


def default_json_answer(schema: dict) -> str:
    """스키마에 맞는 최소 응답. 개요 스키마면 개요, 아니면 구간 정리."""
    props = schema.get("properties", {})
    if "one_line" in props:
        data = {"one_line": "테스트 요약", "key_points": [{"text": "소리말 테스트를 했다", "sections": [1]}]}
        if "purpose" in props:
            data["purpose"] = ""
        return json.dumps(data, ensure_ascii=False)
    data = {name: [] for name in props}
    data.update(title="인사", points=["소리말 테스트를 소개했다"])
    return json.dumps(data, ensure_ascii=False)


@dataclass
class FakeLlm:
    provider: ProviderKind = ProviderKind.OLLAMA
    model: str = "fake-model"
    answer: str = "OK"
    audio_answer: str = "=====원문=====\n[화자 1] 안녕하세요"
    json_answer: str | None = None  # None 이면 스키마에 맞는 기본 응답
    error: Exception | None = None
    prompts: list[str] = field(default_factory=list)
    schemas: list[dict] = field(default_factory=list)

    def complete(self, system: str, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.answer

    def complete_json(self, system: str, prompt: str, schema: dict) -> str:
        self.prompts.append(prompt)
        self.schemas.append(schema)
        if self.error is not None:
            raise self.error
        special = special_answer(schema, prompt)
        if special is not None:
            return special
        return self.json_answer if self.json_answer is not None else default_json_answer(schema)

    def analyze_audio(self, audio: Path, system: str, prompt: str) -> str:
        assert audio.is_file()
        self.prompts.append(prompt)
        return self.audio_answer


class FakeLlmFactory:
    def __init__(self, llm: FakeLlm | None = None, models: list[str] | None = None) -> None:
        self.llm = llm or FakeLlm()
        self.models = models if models is not None else ["m1", "m2"]
        self.text_calls: list[ProviderKind] = []

    def text_llm(self, settings: LlmSettings) -> FakeLlm:
        self.text_calls.append(settings.provider)
        self.llm.provider = settings.provider
        return self.llm

    def audio_llm(self, settings: LlmSettings) -> FakeLlm:
        self.llm.provider = settings.provider
        return self.llm

    def list_models(self, settings: LlmSettings, provider: ProviderKind) -> list[str]:
        return list(self.models)


class TmpStore:
    """FileResultStore 와 같은 계약을 tmp 디렉터리에서 흉내 낸다."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.saved: list[str] = []
        self.cleaned: list[str] = []

    def new_upload_path(self, suffix: str) -> Path:
        (self.root / "incoming").mkdir(parents=True, exist_ok=True)
        return self.root / "incoming" / f"upload{suffix}"

    def workdir(self, job_id: str) -> Path:
        path = self.root / "work" / job_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def save_outputs(self, job: Job) -> None:
        self.saved.append(job.id)

    def output_path(self, job_id: str, kind: str) -> Path | None:
        return None

    def cleanup_workdir(self, job_id: str) -> None:
        self.cleaned.append(job_id)


class FakeEmbedder:
    model = "fake-embed"

    def __init__(self, vectors=None, error: Exception | None = None) -> None:
        self.vectors = vectors  # callable(texts) -> vectors
        self.error = error
        self.calls: list[int] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(len(texts))
        if self.error is not None:
            raise self.error
        if self.vectors is not None:
            return self.vectors(texts)
        return [[1.0, float(i % 2)] for i, _ in enumerate(texts)]


class FakeEmbedderFactory:
    def __init__(self, embedder: FakeEmbedder | None = None, installed: bool | None = True) -> None:
        self.embedder_obj = embedder or FakeEmbedder()
        self.installed = installed

    def embedder(self, settings: Settings):
        return self.embedder_obj if settings.embedding.enabled else None

    def status(self, settings: Settings) -> EmbeddingStatus:
        model = settings.embedding.model
        return EmbeddingStatus(model, settings.embedding.enabled, self.installed, "가짜 상태", f"ollama pull {model}")
