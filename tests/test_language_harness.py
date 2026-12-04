"""요약 언어 하네스: 어떤 모델이든 응답(JSON 값) 언어를 검사하고 고쳐 쓰게 한다."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from sorimal.application.prompts import VERIFY_SYSTEM_PROMPT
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
    default_json_answer,
    special_answer,
)
from sorimal.application.document_summarizer import LANGUAGE_FIX_STEPS, DocumentSummarizer
from sorimal.application.jobs import CreateJobCommand, JobService
from sorimal.application.prompts import direct_audio_prompt, section_prompt, system_prompt
from sorimal.domain.document import DocumentType
from sorimal.domain.models import JobStatus, ProcessingMode, Segment, SourceType, Transcript
from sorimal.domain.providers import ProviderKind
from sorimal.domain.segmentation import SectionBudget


def _section(title: str, *points: str) -> str:
    return json.dumps({"title": title, "points": list(points), "facts": []}, ensure_ascii=False)


CHINESE = _section("数据周", "釜山数据周2026是第五届，于12月7日和8日举行，重点讨论数据和人工智能。")
MIXED = _section("부산 데이터 위크", "부산 데이터 위크 2026은 5회째로 진행되며, 인공지能的发展和其对未来竞争能力的影响进行了阐述。")
GOOD = _section("부산 데이터 위크", "부산 데이터 위크 2026은 12월 7~8일 열리는 다섯 번째 행사다.")
TRANSCRIPT = Transcript((Segment(0, 3, "부산 데이터 위크 2026 은 12월 7일과 8일에 열립니다."),), duration=3.0)


@dataclass
class ScriptedLlm:
    """구간 정리 응답은 정해 둔 순서로, 개요는 정상 한국어로 답한다."""

    answers: list[str]
    overview: str | None = None
    provider: ProviderKind = ProviderKind.OLLAMA
    model: str = "scripted"
    prompts: list[str] = field(default_factory=list)
    systems: list[str] = field(default_factory=list)

    def complete_json(self, system: str, prompt: str, schema: dict) -> str:
        self.systems.append(system)
        self.prompts.append(prompt)
        special = special_answer(schema, prompt)
        if special is not None:
            return special
        if "one_line" in schema["properties"]:
            return self.overview or default_json_answer(schema)
        return self.answers.pop(0)


def _noop(fraction, message=None):
    pass


def _run(llm, language="ko"):
    budget = SectionBudget(4000, 800)
    return DocumentSummarizer(llm, language=language, doc_type=DocumentType.GENERAL, budget=budget).summarize(
        TRANSCRIPT, None, _noop
    )


def test_좋은_응답은_추가_호출이_없다():
    llm = ScriptedLlm([GOOD])
    out = _run(llm)
    assert len(llm.prompts) == 4 and out.warnings == []  # 구간·개요와 각각의 사실 확인


def test_샌_응답은_고쳐_쓰게_하고_드러낸다():
    llm = ScriptedLlm([MIXED, GOOD])
    out = _run(llm)
    assert "고쳐 써라" in llm.prompts[1] and "인공지能" in llm.prompts[1]
    assert "다섯 번째 행사다" in out.text and "人工" not in out.text
    assert "요약 언어 교정: 응답 2건 중 1건이 한국어가 아닌 글을 섞어 고쳐 쓰게 했습니다(추가 호출 1건)." in out.warnings


def test_두_번째_단계는_원래_지시를_다시_보낸다():
    llm = ScriptedLlm([CHINESE, CHINESE, GOOD])
    out = _run(llm)
    assert "<구간 원문>" in llm.prompts[2] and "[다시 작성] 직전 답변은 출력 언어 규칙을 어겼다" in llm.prompts[2]
    assert any("추가 호출 2건" in w for w in out.warnings)


def test_끝내_못_고치면_가장_나은_결과를_쓰고_경고():
    llm = ScriptedLlm([CHINESE, MIXED, CHINESE, CHINESE])
    out = _run(llm)
    assert len(llm.prompts) == 1 + len(LANGUAGE_FIX_STEPS) + 1 + 2  # 구간 + 교정 3 + 개요 + 사실 확인 2
    assert "인공지能" in out.text  # 한글이 조금이라도 있는 쪽이 낫다
    assert any(w.startswith("요약 언어 교정 실패 1건") and "한자(중국어)" in w for w in out.warnings)


def test_고쳐_쓴_결과가_형식을_어기면_다음_단계로():
    llm = ScriptedLlm([CHINESE, "JSON 아님", GOOD])
    out = _run(llm)
    assert "다섯 번째 행사다" in out.text and any("추가 호출 2건" in w for w in out.warnings)


def test_모르는_언어는_확인_불가로_남긴다():
    llm = ScriptedLlm([_section("résumé", "résumé du texte")])
    out = _run(llm, language="fr")
    assert any("확인 불가" in w for w in out.warnings)


def test_지시문은_목표_언어로_언어_규칙을_싣는다():
    assert "출력 언어: 한국어" in system_prompt("ko")
    en = section_prompt(
        text="원문", context="", index=1, total=1, fields=("title", "points", "facts"),
        type_label="일반 영상", title=None, language="en", speakers=False,
    )
    assert en.rstrip().endswith("(proper nouns excepted).")
    assert "들린 언어 그대로" in direct_audio_prompt(False, None)


def test_모든_호출에_시스템_지시를_보낸다():
    overview = json.dumps(
        {"one_line": "釜山データウィークの紹介です。", "key_points": [{"text": "第5回のイベントです。", "sections": [1]}]},
        ensure_ascii=False,
    )
    llm = ScriptedLlm([_section("釜山データウィーク", "釜山データウィークは第5回のイベントです。")], overview=overview)
    out = DocumentSummarizer(llm, language="ja", doc_type=DocumentType.GENERAL, budget=SectionBudget(4000, 800)).summarize(
        TRANSCRIPT, None, _noop
    )
    main = [s for s in llm.systems if s != VERIFY_SYSTEM_PROMPT]  # 사실 확인은 판정만 하므로 출력 언어 규칙이 없다
    assert len(main) == 2 and all("出力言語：日本語" in s for s in main)
    assert "## 一行要約" in out.text and "## 流れ別の詳細" in out.text


# ---------- 작업 흐름 ----------
def _service(tmp_path: Path, llm: FakeLlm, mode_provider: ProviderKind = ProviderKind.OLLAMA):
    settings = MemorySettingsRepo()
    settings.settings.llm.provider = mode_provider
    settings.settings.llm.config().api_key = "k"
    return JobService(
        settings=settings,
        jobs=MemoryJobs(),
        store=TmpStore(tmp_path),
        runner=ImmediateRunner(),
        downloader=FakeDownloader(),
        transcriber=FakeTranscriber(),
        diarizer=FakeDiarizer(),
        llm_factory=FakeLlmFactory(llm),
    )


def _upload(tmp_path: Path) -> Path:
    path = tmp_path / "up.mp3"
    path.write_bytes(b"x")
    return path


def test_작업은_언어_교정_실패를_경고로_드러낸다(tmp_path):
    llm = FakeLlm(json_answer=CHINESE)  # 몇 번을 다시 물어도 중국어
    service = _service(tmp_path, llm)
    job = service.create(CreateJobCommand(SourceType.AUDIO_FILE, upload_path=_upload(tmp_path), upload_name="a.mp3"))
    job = service.get(job.id)
    assert job.status is JobStatus.DONE
    assert any("교정 실패" in w for w in job.warnings)


def test_직접_분석도_같은_언어_검사를_거친다(tmp_path):
    llm = FakeLlm(json_answer=CHINESE, audio_answer="=====원문=====\n안녕하세요")
    service = _service(tmp_path, llm, ProviderKind.GEMINI)
    job = service.create(
        CreateJobCommand(
            SourceType.AUDIO_FILE, mode=ProcessingMode.AI_DIRECT, upload_path=_upload(tmp_path), upload_name="a.mp3"
        )
    )
    job = service.get(job.id)
    assert job.status is JobStatus.DONE, job.error
    assert job.transcript.plain_text() == "안녕하세요"
    assert any("요약 언어 교정" in w for w in job.warnings)
