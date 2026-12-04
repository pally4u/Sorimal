"""v0.2 요약 문서 규칙: 문서 유형·구간 분할·구조 해석·검사·조립."""
from __future__ import annotations

import pytest

from sorimal.domain.document import DEFAULT_DOCUMENT_TYPE, OUTLINES, DocumentType, heading
from sorimal.domain.errors import DomainError
from sorimal.domain.models import Segment, Transcript
from sorimal.domain.segmentation import (
    Block,
    Sentence,
    boundary_scores,
    build_blocks,
    section_budget,
    sentences_from_transcript,
    split_sections,
)
from sorimal.domain.summary_doc import (
    ActionItem,
    DocumentMeta,
    KeyPoint,
    Overview,
    QaPair,
    SchemaError,
    SectionNotes,
    coverage_gaps,
    is_thin,
    key_point_target,
    overview_schema,
    parse_overview,
    parse_section,
    render_document,
    section_schema,
    unverified_terms,
)


# ---------- 문서 유형 ----------
class TestDocumentType:
    def test_기본값은_일반_영상(self):
        assert DEFAULT_DOCUMENT_TYPE is DocumentType.GENERAL
        assert DocumentType.parse(None) is DocumentType.GENERAL
        assert DocumentType.parse("") is DocumentType.GENERAL

    def test_모르는_유형은_거부(self):
        with pytest.raises(DomainError):
            DocumentType.parse("podcast")

    def test_유형마다_목차가_다르다(self):
        assert "decisions" in OUTLINES[DocumentType.MEETING]
        assert "conclusions" in OUTLINES[DocumentType.LECTURE]
        assert "purpose" in OUTLINES[DocumentType.INTERVIEW]
        assert OUTLINES[DocumentType.GENERAL] == ("one_line", "key_points", "sections")

    def test_제목은_요약_언어로(self):
        assert heading("sections", "ko", DocumentType.MEETING) == "안건별 논의"
        assert heading("sections", "en", DocumentType.MEETING) == "Discussion by agenda"
        assert heading("one_line", "fr") == "한 줄 요약"  # 모르는 언어는 한국어 제목


# ---------- 구간 분할 ----------
def _blocks(texts: list[str], pauses: list[float | None] | None = None) -> list[Block]:
    pauses = pauses or [None] * len(texts)
    return [Block((t,), p) for t, p in zip(texts, pauses)]


class TestSegmentation:
    def test_구간_길이는_품질_상한과_모델_입력_한도_중_작은_쪽(self):
        assert section_budget(4000, 16384).max_chars == 4000
        small = section_budget(16000, 8192)
        assert small.max_chars == int((8192 - 2048 - 800) * 1.2)
        assert section_budget(4000, None).max_chars == 4000
        assert section_budget(4000, 2048).max_chars == 1000  # 너무 작으면 바닥값
        assert section_budget(4000).min_chars == 800

    def test_긴_조각은_문장으로_나누고_화자가_바뀌면_표시한다(self):
        long = "가" * 200 + ". " + "나" * 200 + "."
        t = Transcript((Segment(0, 5, "안녕하세요.", "화자 1"), Segment(8, 20, long, "화자 2")))
        sentences = sentences_from_transcript(t)
        assert sentences[0].text == "[화자 1] 안녕하세요." and sentences[0].pause_before is None
        assert sentences[1].text.startswith("[화자 2] 가") and sentences[1].pause_before == 3.0
        assert len(sentences) == 3 and sentences[2].text.startswith("나")

    def test_시간_정보가_없으면_쉼은_None(self):
        sentences = sentences_from_transcript(Transcript.from_text("첫 줄\n둘째 줄"))
        assert [s.pause_before for s in sentences] == [None, None]

    def test_묶음은_목표_크기와_긴_쉼에서_나뉜다(self):
        sentences = [Sentence("가" * 120, None) for _ in range(5)] + [Sentence("나" * 150, 5.0)]
        blocks = build_blocks(sentences, target_chars=300)
        assert [len(b.sentences) for b in blocks] == [3, 2, 1]
        assert blocks[2].pause_before == 5.0

    def test_임베딩_유사도가_떨어지는_곳의_점수가_가장_높다(self):
        a, b = [1.0, 0.0], [0.0, 1.0]
        embeddings = [a, a, a, a, b, b, b, b]
        scores = boundary_scores(_blocks(["x"] * 8), embeddings)
        assert max(range(1, 8), key=lambda i: scores[i]) == 4

    def test_임베딩이_없으면_쉼만_본다(self):
        scores = boundary_scores(_blocks(["x"] * 4, [None, 1.0, 20.0, 0.0]), None)
        assert scores == [0.0, 0.05, 0.5, 0.0]

    def test_임베딩_수가_다르면_오류(self):
        with pytest.raises(ValueError):
            boundary_scores(_blocks(["x"] * 3), [[1.0], [1.0]])

    def test_상한을_넘으면_주제_경계에서_나누고_내용을_잃지_않는다(self):
        texts = [f"{i}번 묶음 " + "말" * 290 for i in range(12)]
        blocks = _blocks(texts)
        scores = [0.0] * 12
        scores[5] = 1.0  # 5번 묶음 앞이 주제 경계
        budget = section_budget(2000)
        sections = split_sections(blocks, scores, budget)
        assert all(s.chars <= budget.max_chars for s in sections)
        assert sections[0].text.endswith(texts[4])  # 경계에서 나뉨
        assert "\n".join(s.text for s in sections) == "\n".join(texts)
        assert [s.index for s in sections] == list(range(1, len(sections) + 1))

    def test_앞_맥락은_앞_구간_끝_문장(self):
        body = "말" * 290
        blocks = [Block((body, "첫째 끝.", "둘째 끝."), None)] * 4 + [Block((body, "셋째 끝."), None)] * 4
        sections = split_sections(blocks, [0.0] * 4 + [1.0] + [0.0] * 3, section_budget(1300))
        assert len(sections) >= 2
        assert sections[0].context == ""
        assert sections[1].context == "첫째 끝. 둘째 끝."

    def test_짧은_원문은_한_구간(self):
        sections = split_sections(_blocks(["짧은 글"]), [0.0], section_budget(4000))
        assert len(sections) == 1 and sections[0].text == "짧은 글"

    def test_하한보다_짧은_구간은_이웃과_합친다(self):
        texts = ["가" * 950, "나" * 100, "다" * 950]
        sections = split_sections(_blocks(texts), [0.0, 0.0, 1.0], section_budget(1100))
        assert all(s.chars >= 300 for s in sections)
        assert "".join(s.text.replace("\n", "") for s in sections) == "".join(texts)

    def test_빈_입력은_0구간(self):
        assert split_sections([], [], section_budget(4000)) == []


# ---------- 구조 해석 ----------
class TestParse:
    def test_유형별_스키마_필드(self):
        assert set(section_schema(DocumentType.MEETING)["required"]) == {
            "title", "points", "facts", "decisions", "actions", "open_issues"
        }
        assert "purpose" in overview_schema(DocumentType.INTERVIEW)["properties"]
        assert "purpose" not in overview_schema(DocumentType.GENERAL)["properties"]

    def test_작은_모델의_흔한_어긋남은_너그럽게(self):
        notes = parse_section(
            {
                "title": " 예산 ",
                "points": "한 줄짜리 문자열",
                "facts": ["3억 원", "", "3억 원"],
                "decisions": ["승인"],
                "actions": ["보고서 작성", {"task": "검토", "owner": "김 팀장", "due": ""}],
            },
            DocumentType.MEETING,
        )
        assert notes.title == "예산" and notes.points == ("한 줄짜리 문자열",)
        assert notes.facts == ("3억 원",)
        assert notes.actions == (ActionItem("보고서 작성"), ActionItem("검토", "김 팀장", ""))

    def test_유형에_없는_필드는_버린다(self):
        notes = parse_section({"title": "t", "points": ["p"], "decisions": ["d"]}, DocumentType.GENERAL)
        assert notes.decisions == ()

    @pytest.mark.parametrize("data", [[], "문자열", {"title": "", "points": []}])
    def test_쓸_수_없는_구조는_SchemaError(self, data):
        with pytest.raises(SchemaError):
            parse_section(data, DocumentType.GENERAL)

    def test_개요의_구간_번호는_범위_안만(self):
        ov = parse_overview(
            {"one_line": "요약", "key_points": [{"text": "a", "sections": [1, "2", 9, True]}, "b"]},
            DocumentType.GENERAL,
            3,
        )
        assert ov.key_points == (KeyPoint("a", (1, 2)), KeyPoint("b", ()))

    @pytest.mark.parametrize("data", [{"one_line": "", "key_points": ["a"]}, {"one_line": "x", "key_points": []}])
    def test_개요가_비면_SchemaError(self, data):
        with pytest.raises(SchemaError):
            parse_overview(data, DocumentType.GENERAL, 3)


# ---------- 검사 ----------
class TestChecks:
    def test_핵심_내용이_뒷부분을_빠뜨리면_드러낸다(self):
        ov = Overview("x", (KeyPoint("a", (1,)), KeyPoint("b", (2, 3))))
        assert coverage_gaps(ov, 9) == ["중간", "뒷부분"]
        assert coverage_gaps(ov, 2) == []  # 구간이 적으면 검사하지 않는다

    def test_핵심_내용_개수_목표(self):
        assert key_point_target(1) == 3 and key_point_target(16) == 8 and key_point_target(40) == 10

    def test_원문에_없는_수치와_영문을_찾는다(self):
        source = "매출은 1,200억 원이고 ChatGPT 를 썼다. 1등이다."
        found = unverified_terms(["매출 1200억", "점유율 35%", "Gemini 사용", "ChatGPT", "1위"], source, "ko")
        assert found == ["35", "Gemini"]

    def test_영어_요약은_숫자만_본다(self):
        assert unverified_terms(["Revenue grew 35%"], "매출 성장", "en") == ["35"]

    def test_빈약_구간(self):
        assert is_thin(SectionNotes("t", ("하나",)), 3000, 4000)
        assert not is_thin(SectionNotes("t", ("하나",)), 1000, 4000)
        assert not is_thin(SectionNotes("t", ("하나", "둘")), 3000, 4000)


# ---------- 조립 ----------
META = DocumentMeta(title="주간 회의", duration_seconds=3725, transcript_chars=12345, model="gemma4:e2b-it-qat")


class TestRender:
    def test_회의_문서는_정해진_목차와_순서(self):
        sections = [
            SectionNotes("예산", ("예산을 검토했다",), decisions=("예산 승인",), actions=(ActionItem("보고서", "김", "금요일"),)),
            SectionNotes("일정", ("일정을 논의했다",), open_issues=("출시일",)),
        ]
        ov = Overview("예산 승인과 일정 논의", (KeyPoint("예산 승인", (1,)),))
        doc = render_document(DocumentType.MEETING, "ko", META, ov, sections)
        order = ["# 주간 회의", "## 한 줄 요약", "## 핵심 내용", "## 안건별 논의", "## 결정 사항", "## 할 일", "## 미결·추후 논의"]
        positions = [doc.index(h) for h in order]
        assert positions == sorted(positions)
        assert "> 문서 유형 회의 · 원본 길이 1:02:05 · 받아쓴 글자 12,345 · 구간 2 · 요약 모델 gemma4:e2b-it-qat" in doc
        assert "- 예산 승인 (구간 1)" in doc
        assert "- [ ] 보고서 (담당: 김, 기한: 금요일)" in doc
        assert "### 1. 예산" in doc and "### 2. 일정" in doc

    def test_원문에_없는_항목은_빼고_지어내지_않는다(self):
        doc = render_document(DocumentType.MEETING, "ko", META, Overview("x", (KeyPoint("a"),)), [SectionNotes("t", ("p",))])
        assert "## 결정 사항" not in doc and "## 할 일" not in doc and "## 미결" not in doc

    def test_인터뷰는_목적과_질문_답변을_앞에(self):
        sections = [SectionNotes("t", ("p",), qa=(QaPair("왜 왔나요?", "협업 때문에"),), follow_ups=("계약서 송부",))]
        doc = render_document(DocumentType.INTERVIEW, "ko", META, Overview("x", (KeyPoint("a"),), "협업 논의"), sections)
        assert doc.index("## 대화 목적·배경") < doc.index("## 질문-답변 요지") < doc.index("## 대화 흐름")
        assert "- **Q.** 왜 왔나요?\n  **A.** 협업 때문에" in doc and "- 계약서 송부" in doc

    def test_수치는_구간마다_그_아래에_붙인다(self):
        sections = [SectionNotes("a", ("p",), facts=("3억",)), SectionNotes("b", ("q",)), SectionNotes("c", ("r",), facts=("3억", "5명"))]
        doc = render_document(DocumentType.GENERAL, "ko", META, Overview("x", (KeyPoint("a"),)), sections)
        assert "## 주요 수치" not in doc  # 한곳에 모으지 않는다
        assert "### 1. a\n- p\n\n**주요 수치**: 3억\n\n### 2. b\n- q\n\n### 3. c" in doc
        assert "**주요 수치**: 3억 · 5명" in doc
        lecture = render_document(DocumentType.LECTURE, "en", META, None, sections)
        assert "**Key figures**: 3억" in lecture

    def test_개요가_없으면_구간_제목을_핵심_내용으로(self):
        doc = render_document(DocumentType.GENERAL, "en", META, None, [SectionNotes("Budget", ("p",))])
        assert "## One-line summary" not in doc and "## Key points\n- Budget" in doc
