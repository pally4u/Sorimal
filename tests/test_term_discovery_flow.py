"""용어 찾기가 작업 흐름(받아쓰기 → 교정 → 요약)에 이어지는지."""
import json
from dataclasses import dataclass

from fakes import (
    FakeDiarizer,
    FakeDownloader,
    FakeLlm,
    FakeLlmFactory,
    FakeTranscriber,
    ImmediateRunner,
    MemoryJobs,
    MemorySettingsRepo,
    TmpStore,
)
from sorimal.application.errors import LlmError
from sorimal.application.jobs import CreateJobCommand, JobService
from sorimal.domain.models import JobStatus, Segment, SourceType
from sorimal.domain.settings import default_settings

# 가상의 제품 DataHub(데이터허브)가 여러 모양으로 틀리게 받아써진 원문
SEGMENTS = [
    Segment(0.0, 2.0, "오늘은 데이타 hub 를 소개합니다."),
    Segment(2.0, 4.0, "데이터허부 에 자료를 올립니다."),
    Segment(4.0, 6.0, "데이타 hub 는 무료입니다."),
]


@dataclass
class TermLlm(FakeLlm):
    term_answer: str = '{"term": "DataHub"}'
    term_error: Exception | None = None

    def complete_json(self, system: str, prompt: str, schema: dict) -> str:
        if "term" in schema.get("properties", {}):
            self.prompts.append(prompt)
            if self.term_error is not None:
                raise self.term_error
            return self.term_answer
        return super().complete_json(system, prompt, schema)


def _run(tmp_path, llm, segments=SEGMENTS):
    transcriber = FakeTranscriber(segments)
    service = JobService(
        jobs=MemoryJobs(),
        settings=MemorySettingsRepo(default_settings()),
        downloader=FakeDownloader(),
        transcriber=transcriber,
        diarizer=FakeDiarizer(),
        llm_factory=FakeLlmFactory(llm),
        store=TmpStore(tmp_path),
        runner=ImmediateRunner(),
    )
    upload = tmp_path / "incoming-upload"
    upload.write_bytes(b"ID3fake")
    job = service.create(CreateJobCommand(SourceType.AUDIO_FILE, upload_path=upload, upload_name="talk.mp3"))
    return job, transcriber


def test_LLM이_찾은_용어로_발음이_맞는_표기를_바꾸고_교정_전_원문을_남긴다(tmp_path):
    llm = TermLlm()
    job, transcriber = _run(tmp_path, llm)
    assert job.status is JobStatus.DONE
    assert [s.text for s in job.transcript.segments] == [
        "오늘은 DataHub 를 소개합니다.",
        "DataHub 에 자료를 올립니다.",
        "DataHub 는 무료입니다.",
    ]
    assert job.raw_transcript.segments[0].text == "오늘은 데이타 hub 를 소개합니다."
    assert any("용어 찾기: LLM 이 찾은 용어로 3곳을 바꿨습니다 — DataHub(데이타 hub, 데이터허부)" in n for n in job.notes)
    term_prompt = next(p for p in llm.prompts if "발음이 비슷한 표기들" in p)
    assert "데이타 hub (2회)" in term_prompt and "데이터허부 (1회)" in term_prompt
    assert transcriber.released == 1  # 용어 찾기 전에 받아쓰기 모델을 내렸다


def test_LLM이_오류가_아니라고_하면_그대로(tmp_path):
    job, _ = _run(tmp_path, TermLlm(term_answer='{"term": ""}'))
    assert job.transcript.segments[0].text == "오늘은 데이타 hub 를 소개합니다."
    assert job.raw_transcript is None
    assert any("묶음 1개를 LLM 에 물었지만 바꾼 곳은 0곳" in n for n in job.notes)


def test_발음이_먼_답은_받아들이지_않는다(tmp_path):
    job, _ = _run(tmp_path, TermLlm(term_answer=json.dumps({"term": "Notion"})))
    assert job.transcript.segments[0].text == "오늘은 데이타 hub 를 소개합니다."


def test_LLM_호출이_실패해도_작업은_끝나고_경고를_남긴다(tmp_path):
    job, _ = _run(tmp_path, TermLlm(term_error=LlmError("연결 실패")))
    assert job.status is JobStatus.DONE
    assert job.transcript.segments[0].text == "오늘은 데이타 hub 를 소개합니다."
    assert any("묶음 1개 중 1개는 LLM 응답을 받지 못해" in w for w in job.warnings)


def test_묶음이_없으면_LLM에_묻지_않는다(tmp_path):
    llm = TermLlm()
    job, _ = _run(tmp_path, llm, [Segment(0.0, 2.0, "오늘은 데이터 이야기를 합니다.")])
    assert job.status is JobStatus.DONE
    assert not any("발음이 비슷한 표기들" in p for p in llm.prompts)
    assert not any("용어 찾기" in n for n in job.notes)
