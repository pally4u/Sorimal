"""행사 녹음의 발표 단위: 소개·끝 인사 찾기, 발표 경계로 구간 나누기, 빈 발표 경고, 요약 제목."""
from fakes import default_json_answer
from sorimal.application.document_summarizer import DocumentSummarizer
from sorimal.domain.document import DocumentType
from sorimal.domain.models import Segment, Transcript
from sorimal.domain.providers import ProviderKind
from sorimal.domain.segmentation import (
    SectionBudget,
    build_blocks,
    sentences_from_transcript,
    split_sections,
)
from sorimal.domain.talks import Talk, find_talks
from sorimal.domain.transcript_check import check_transcript

BODY_A = "뇌과학은 기억이 어떻게 만들어지는지 연구합니다. " * 40  # 약 1,100자씩
BODY_B = "지방정부는 데이터를 모아 행정을 바꿀 수 있습니다. " * 40

# 가상의 행사 진행 멘트(실제 행사 원문을 옮기지 않는다)
SENTENCES = [
    "오늘 함께해 주신 손님들을 차례로 소개하겠습니다.",
    "가람시 신예린 데이터 담당관님을 앞으로 모시겠습니다.",  # 퍼포먼스: 발표 아님
    "기억의 과학이라는 주제로 강연해 주실 한빛대학교 한도윤 교수님을 앞으로 모시겠습니다.",
    "뜨거운 박수 부탁드립니다.",
    BODY_A,
    "한도윤 교수님께 마이크 좀 건네주시면 감사하겠습니다.",  # 발표 중 진행 멘트: 끝 아님
    BODY_A,
    "한도윤 교수님, 흥미로운 강연 다시 한번 감사드립니다.",
    "십 분 쉬고 이어 가겠습니다.",
    "이제 두 번째 발표 순서입니다.",
    "도시 데이터를 주제로 가람시청 문지호 서기관님께서 발표를 진행해 주시겠습니다.",
    "박수로 맞이해 주세요.",
    BODY_B,
    "앞서 발표해 주셨던 한도윤 교수님 말씀처럼 데이터가 중요합니다.",  # 인용: 새 발표 아님
    BODY_B,
    "이제 오늘의 마지막 발표입니다.",
    "가온테크 박서준 이사님을 앞으로 모시겠습니다.",
    "박서준 이사님께 다시 한번 큰 박수 보내 주십시오.",  # 본문 없이 바로 끝
    "경품 추첨을 맡아 주실 오하린 단장님을 앞으로 모시겠습니다.",  # 경품 추첨: 발표 아님
]


class TestFindTalks:
    def test_소개와_끝_인사로_발표를_찾는다(self):
        assert find_talks(SENTENCES) == [
            Talk(2, 8, "한도윤 교수", True),
            Talk(9, 15, "문지호 서기관", False),  # 끝 인사가 없으면 다음 발표 앞까지
            Talk(15, 18, "박서준 이사", True),
        ]

    def test_발표가_없으면_빈_목록(self):
        assert find_talks(["안녕하세요.", "오늘은 데이터 이야기를 하겠습니다."]) == []


def _transcript(sentences):
    return Transcript(tuple(Segment(i * 10.0, i * 10.0 + 9, s) for i, s in enumerate(sentences)))


class TestSegmentation:
    def test_발표_경계에서_반드시_나누고_발표자를_붙인다(self):
        sentences = sentences_from_transcript(_transcript(SENTENCES))
        talks = find_talks([s.text for s in sentences])
        blocks = build_blocks(sentences, talks=talks)
        sections = split_sections(blocks, [0.0] * len(blocks), SectionBudget(max_chars=20000, min_chars=800))
        assert [s.speaker for s in sections] == [None, "한도윤 교수", None, "문지호 서기관", "박서준 이사", None]
        assert sections[1].text.startswith("기억의 과학이라는 주제로") and sections[1].text.endswith("다시 한번 감사드립니다.")
        assert sections[3].text.startswith("이제 두 번째 발표 순서입니다.")

    def test_짧은_받아쓰기_조각이라도_소개_문장이_있으면_문장으로_나눈다(self):
        joined = "오늘 강연 잘 들었습니다. 지역 혁신을 주제로 문지호 서기관님께서 발표를 진행해 주시겠습니다. 시작하겠습니다."
        assert len(joined) < 300
        sentences = sentences_from_transcript(Transcript((Segment(0, 30, joined),)))
        assert [s.text for s in sentences][1] == "지역 혁신을 주제로 문지호 서기관님께서 발표를 진행해 주시겠습니다."

    def test_발표가_없으면_예전과_같다(self):
        sentences = sentences_from_transcript(_transcript(["안녕하세요.", BODY_A]))
        assert build_blocks(sentences) == build_blocks(sentences, talks=[])


def test_본문이_거의_없는_발표를_경고한다():
    warnings = check_transcript(_transcript(SENTENCES))
    assert [w for w in warnings if w.startswith("발표 본문")] == [
        "발표 본문이 거의 없는 곳 1곳: 박서준 이사(70자) — 사회자 소개 뒤 발표 내용이 받아써지지 않았습니다. "
        "발표 음성이 녹음되지 않았거나 받아쓰기가 놓친 것일 수 있으니 원본을 확인하세요. 요약에는 이 발표 내용이 빠집니다."
    ]


class _Llm:
    provider = ProviderKind.OLLAMA
    model = "fake"

    def __init__(self):
        self.prompts = []

    def complete_json(self, system, prompt, schema):
        self.prompts.append(prompt)
        return default_json_answer(schema)


def test_요약_구간_제목에_발표자를_붙이고_프롬프트에_알린다():
    llm = _Llm()
    summarizer = DocumentSummarizer(
        llm, language="ko", doc_type=DocumentType.LECTURE, budget=SectionBudget(max_chars=20000, min_chars=800)
    )
    out = summarizer.summarize(_transcript(SENTENCES), "행사", lambda f, m=None: None)
    assert out.stats.boundary == "발표 경계 3개" and out.stats.sections == 6
    assert "— 한도윤 교수" in out.text and "— 문지호 서기관" in out.text
    assert sum("'한도윤 교수' 발표의 일부다" in p for p in llm.prompts) == 1
