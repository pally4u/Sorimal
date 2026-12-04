"""구간 요약 파이프라인: 나누기 → 구간 JSON → 개요 → 검사 → 조립."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import pytest

from fakes import FakeEmbedder, default_json_answer, special_answer
from sorimal.application.document_summarizer import DocumentSummarizer, extract_json
from sorimal.application.errors import EmbeddingError, LlmError
from sorimal.domain.document import DocumentType
from sorimal.domain.models import Segment, Transcript
from sorimal.domain.providers import ProviderKind
from sorimal.domain.segmentation import SectionBudget
from sorimal.domain.summary_doc import SchemaError

SMALL = SectionBudget(max_chars=1000, min_chars=300)


def _noop(fraction, message=None):
    pass


@dataclass
class RouterLlm:
    """스키마 종류(구간/개요)에 따라 정해 둔 함수로 답한다."""

    section: object = None  # callable(prompt) -> str
    overview: object = None
    provider: ProviderKind = ProviderKind.OLLAMA
    model: str = "router"
    prompts: list[str] = field(default_factory=list)

    def complete_json(self, system: str, prompt: str, schema: dict) -> str:
        self.prompts.append(prompt)
        special = special_answer(schema, prompt)
        if special is not None:
            return special
        fn = self.overview if "one_line" in schema["properties"] else self.section
        return fn(prompt) if fn else default_json_answer(schema)

    def complete(self, system: str, prompt: str) -> str:  # 쓰지 않는다
        raise AssertionError("구간 요약은 complete_json 만 쓴다")


def _long_transcript(count: int = 18, speakers: bool = False) -> Transcript:
    segs = [
        Segment(i * 20.0, i * 20.0 + 15, f"{i}번째 이야기입니다. " + "내용" * 115 + ".", f"화자 {i % 2 + 1}" if speakers else None)
        for i in range(count)
    ]
    return Transcript(tuple(segs), language="ko", duration=count * 20.0)


def _short() -> Transcript:
    return Transcript((Segment(0, 2, "매출은 1,200억 원입니다."), Segment(3, 5, "내년에도 성장합니다.")), duration=5.0)


def _summarizer(llm, budget=SMALL, doc_type=DocumentType.GENERAL, embedder=None, language="ko"):
    return DocumentSummarizer(llm, language=language, doc_type=doc_type, budget=budget, embedder=embedder)


def _overview_all(prompt: str) -> str:
    n = prompt.count("[구간 ")
    return json.dumps(
        {"one_line": "전체 요약", "key_points": [{"text": f"핵심 {i}", "sections": [i]} for i in range(1, n + 1)]},
        ensure_ascii=False,
    )


class TestPipeline:
    def test_짧은_원문은_구간_하나와_개요에_사실_확인까지_4번_호출(self):
        llm = RouterLlm()
        out = _summarizer(llm).summarize(_short(), "실적 발표", _noop)
        # 구간 정리 → 구간 사실 확인 → 개요 → 개요 사실 확인
        assert len(llm.prompts) == 4 and out.stats.calls == 4 and out.stats.sections == 1
        assert "<정리 항목>" in llm.prompts[1] and "<정리 항목>" in llm.prompts[3]
        assert out.stats.boundary == "한 구간"
        assert out.text.startswith("# 실적 발표\n\n> 문서 유형 일반 영상 · 원본 길이 0:05")
        assert "## 한 줄 요약\n테스트 요약" in out.text and "### 1. 인사" in out.text
        assert out.warnings == []
        assert out.stats.summary_chars == len(out.text) and 0 < out.stats.ratio

    def test_긴_원문은_여러_구간으로_나누고_앞_맥락을_붙인다(self):
        llm = RouterLlm(overview=_overview_all)
        out = _summarizer(llm).summarize(_long_transcript(), None, _noop)
        section_prompts = [p for p in llm.prompts if "<구간 원문>" in p and "[재확인]" not in p]
        assert out.stats.sections == len(section_prompts) >= 3
        assert "<앞 맥락(참고용)>" not in section_prompts[0] and "<앞 맥락(참고용)>" in section_prompts[1]
        assert f"{len(section_prompts)}개 구간 중 2번째" in section_prompts[1]
        assert out.stats.boundary == "쉼·문장 경계"
        for p in section_prompts:  # 문장을 중간에서 자르지 않는다
            body = p.split("<구간 원문>\n")[1].split("\n</구간 원문>")[0]
            assert body.endswith(".")

    def test_임베딩을_쓰면_경계_방식을_남긴다(self):
        embedder = FakeEmbedder()
        out = _summarizer(RouterLlm(overview=_overview_all), embedder=embedder).summarize(_long_transcript(), None, _noop)
        assert embedder.calls and out.stats.boundary == "임베딩(fake-embed)+쉼"

    def test_임베딩이_실패하면_쉼으로_나누고_경고(self):
        embedder = FakeEmbedder(error=EmbeddingError("임베딩 모델 'bge-m3' 이 설치되어 있지 않습니다. `ollama pull bge-m3` 로 받으세요."))
        out = _summarizer(RouterLlm(overview=_overview_all), embedder=embedder).summarize(_long_transcript(), None, _noop)
        assert out.stats.boundary == "쉼·문장 경계" and out.stats.sections >= 3
        assert any(w.startswith("구간 경계:") and "ollama pull bge-m3" in w for w in out.warnings)

    def test_짧은_원문은_임베딩을_부르지_않는다(self):
        embedder = FakeEmbedder()
        _summarizer(RouterLlm(), embedder=embedder).summarize(_short(), None, _noop)
        assert embedder.calls == []

    def test_형식이_어긋나면_한_번_다시_요청(self):
        answers = ["요약입니다(JSON 아님)", '```json\n{"title": "실적", "points": ["매출 1,200억 원"], "facts": []}\n```']
        llm = RouterLlm(section=lambda p: answers.pop(0))
        out = _summarizer(llm).summarize(_short(), None, _noop)
        assert "[다시 작성] 직전 답변은 형식이 맞지 않았다" in llm.prompts[1]
        assert "### 1. 실적" in out.text
        assert "구조화 출력 형식이 어긋나 다시 요청한 응답 1건." in out.warnings

    def test_두_번_다_어긋나면_비워_두고_경고(self):
        out = _summarizer(RouterLlm(section=lambda p: "{}")).summarize(_short(), None, _noop)
        assert any(w.startswith("정리 실패 1건(구간 1)") for w in out.warnings)
        assert "### 1. 제목 없음" in out.text

    def test_빈약한_긴_구간은_한_번_재확인(self):
        answers = [
            '{"title": "t", "points": ["하나"], "facts": []}',
            '{"title": "t", "points": ["하나", "둘", "셋"], "facts": []}',
        ]
        llm = RouterLlm(section=lambda p: answers.pop(0) if answers else default_json_answer({"properties": {"title": 1}}))
        budget = SectionBudget(max_chars=600, min_chars=200)
        transcript = Transcript((Segment(0, 9, "가" * 400 + "."),))
        out = _summarizer(llm, budget=budget).summarize(transcript, None, _noop)
        recheck = llm.prompts[1]
        assert "[재확인]" in recheck and "원문에 없는 내용은 쓰지 말고, 더 없으면 그대로 두라" in recheck
        assert "- 셋" in out.text
        assert "요점이 적은 긴 구간 재확인 1건(요점이 늘어난 구간 1건)." in out.warnings

    def test_핵심_내용이_뒤를_빠뜨리면_다시_요청(self):
        answers = [
            '{"one_line": "요약", "key_points": [{"text": "앞", "sections": [1]}]}',
            '{"one_line": "요약", "key_points": [{"text": "앞", "sections": [1]}]}',
        ]
        llm = RouterLlm(overview=lambda p: answers.pop(0))
        out = _summarizer(llm).summarize(_long_transcript(), None, _noop)
        assert any("[다시 작성] 직전 답변의 key_points 가 원문의 중간, 뒷부분" in p for p in llm.prompts)
        assert "핵심 내용이 원문의 중간, 뒷부분 구간을 다루지 않습니다(다시 요청한 뒤에도)." in out.warnings

    def test_다시_요청해서_고루_다루면_경고_없음(self):
        answers = ['{"one_line": "요약", "key_points": [{"text": "앞", "sections": [1]}]}']
        llm = RouterLlm(overview=lambda p: answers.pop(0) if answers else _overview_all(p))
        out = _summarizer(llm).summarize(_long_transcript(), None, _noop)
        assert not any("다루지 않습니다" in w for w in out.warnings)

    def test_원문에_없는_수치와_영문은_경고(self):
        section = '{"title": "실적", "points": ["매출 1,200억 원", "점유율 35%", "Gemini 도입"], "facts": []}'
        out = _summarizer(RouterLlm(section=lambda p: section)).summarize(_short(), None, _noop)
        warning = next(w for w in out.warnings if w.startswith("원문에서 확인 안 된"))
        assert "2건: 35, Gemini" in warning

    def test_근거_없는_질의응답과_수치_항목은_빼고_건수를_알린다(self):
        source = Transcript(
            (Segment(0, 2, "매출은 1,200억 원입니다. 직원은 300명입니다."), Segment(3, 5, "질문: 내년 전망은 어떤가요? 답: 성장합니다.")),
            duration=5.0,
        )
        section = json.dumps(
            {
                "title": "실적",
                "points": ["매출 1,200억 원"],
                "facts": ["직원 300명", "매출 1,200억 원", "점유율 35%", "실적 발표"],
                "qa": [{"q": "내년 전망은 어떤가요?", "a": "성장합니다."}, {"q": "매출은 얼마인가요?", "a": "1,200억 원입니다."}],
                "conclusions": [],
            },
            ensure_ascii=False,
        )
        llm = RouterLlm(section=lambda p: section)
        out = _summarizer(llm, doc_type=DocumentType.LECTURE).summarize(source, None, _noop)
        assert "**주요 수치**: 직원 300명" in out.text and "35%" not in out.text
        assert "내년 전망" in out.text and "매출은 얼마" not in out.text
        assert "원문 대조로 질의응답 1건, 수치 항목 3건을 뺐습니다" in "\n".join(out.warnings)
        assert "실제로 묻고 답한 것만" in llm.prompts[0]

    def test_화자가_있을_때만_화자_규칙(self):
        llm = RouterLlm(overview=_overview_all)
        _summarizer(llm).summarize(_long_transcript(speakers=True), None, _noop)
        assert "누가 어떤 주장" in llm.prompts[0] and "[화자 1]" in llm.prompts[0]
        llm2 = RouterLlm()
        _summarizer(llm2).summarize(_short(), None, _noop)
        assert "만들어 쓰지 않는다" in llm2.prompts[0]

    def test_유형별_필드를_요청한다(self):
        llm = RouterLlm()
        out = _summarizer(llm, doc_type=DocumentType.INTERVIEW).summarize(_short(), None, _noop)
        assert '"follow_ups": []' in llm.prompts[0] and "purpose:" in llm.prompts[2]  # [1] 은 구간 사실 확인
        assert "문서 유형 인터뷰·통화" in out.text

    def test_빈_원문은_실패(self):
        with pytest.raises(LlmError, match="비어"):
            _summarizer(RouterLlm()).summarize(Transcript((Segment(0, 1, "  "),)), None, _noop)

    def test_공급자_오류는_그대로_올린다(self):
        def boom(prompt):
            raise LlmError("호출 실패")

        with pytest.raises(LlmError, match="호출 실패"):
            _summarizer(RouterLlm(section=boom)).summarize(_short(), None, _noop)


class TestExtractJson:
    @pytest.mark.parametrize(
        "raw",
        ['{"a": 1}', '```json\n{"a": 1}\n```', '설명입니다.\n{"a": 1}\n끝', '<think>x</think>{"a": 1}'],
    )
    def test_흔한_감싸기를_벗긴다(self, raw):
        assert extract_json(raw) == {"a": 1}

    @pytest.mark.parametrize("raw", ["", "JSON 없음", '{"a": '])
    def test_못_읽으면_SchemaError(self, raw):
        with pytest.raises(SchemaError):
            extract_json(raw)
