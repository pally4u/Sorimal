"""구간 정리의 질의응답·수치 항목을 원문과 대조해 거르는 규칙."""
from sorimal.domain.screening import question_sentences, screen_section
from sorimal.domain.summary_doc import QaPair, SectionNotes

SOURCE = (
    "여러분 생성형 AI 를 업무에 쓰고 계신가요? 오늘은 그 이야기를 하겠습니다. "
    "저희 회사는 상담 시간을 30% 줄였습니다. 고객 문의는 하루 1,200건입니다. "
    "사회자: 데이터 보안은 어떻게 지키십니까? 발표자: 내부 서버에만 두고 외부로 보내지 않습니다. "
    "그러니까요. 2026년 8월에 시작했습니다."
)


def _notes(**kw):
    return SectionNotes(title="생성형 AI 도입", **kw)


class TestQuestionSentences:
    def test_물음표와_의문_어미를_질문으로_본다(self):
        found = question_sentences(SOURCE)
        assert found == ["여러분 생성형 AI 를 업무에 쓰고 계신가요?", "사회자: 데이터 보안은 어떻게 지키십니까?"]

    def test_물음표_없는_의문_어미도_잡는다(self):
        assert question_sentences("이게 맞을까. 그렇습니다. 왜 그런가요.") == ["이게 맞을까.", "왜 그런가요."]

    def test_그러니까요는_질문이_아니다(self):
        assert question_sentences("그러니까요. 맞습니다.") == []


class TestQa:
    def test_원문에_있는_질문은_남긴다(self):
        pair = QaPair("데이터 보안은 어떻게 지키나요?", "내부 서버에만 두고 외부로 보내지 않습니다.")
        result = screen_section(_notes(qa=(pair,)), SOURCE)
        assert result.notes.qa == (pair,) and result.dropped_qa == 0

    def test_발표_문장을_질문으로_바꾼_것은_뺀다(self):
        pair = QaPair("상담 시간은 얼마나 줄었나요?", "30% 줄였습니다.")
        result = screen_section(_notes(qa=(pair,)), SOURCE)
        assert result.notes.qa == () and result.dropped_qa == 1

    def test_자리표시와_빈_답은_뺀다(self):
        pairs = (QaPair("...", "..."), QaPair("데이터 보안은 어떻게 지키나요?", ""), QaPair("…", "답"))
        assert screen_section(_notes(qa=pairs), SOURCE).dropped_qa == 3

    def test_답이_질문을_되풀이하면_뺀다(self):
        pair = QaPair("데이터 보안은 어떻게 지키나요?", "데이터 보안을 지킵니다.")
        assert screen_section(_notes(qa=(pair,)), SOURCE).dropped_qa == 1

    def test_요약_언어가_달라_대조할_수_없으면_남긴다(self):
        pair = QaPair("How is data security handled?", "Kept on internal servers only.")
        assert screen_section(_notes(qa=(pair,)), SOURCE).dropped_qa == 0

    def test_원문에_질문이_없으면_모두_뺀다(self):
        pair = QaPair("데이터 보안은 어떻게 지키나요?", "내부 서버에 둡니다.")
        assert screen_section(_notes(qa=(pair,)), "데이터 보안은 내부 서버에 둡니다.").dropped_qa == 1


class TestFacts:
    def test_원문에_있는_새_수치는_남긴다(self):
        notes = _notes(points=("상담 시간을 30% 줄였다",), facts=("고객 문의 하루 1200건",))
        result = screen_section(notes, SOURCE)
        assert result.notes.facts == ("고객 문의 하루 1200건",) and result.dropped_facts == 0

    def test_원문에_없는_수치는_뺀다(self):
        assert screen_section(_notes(facts=("상담 시간 40% 감소",)), SOURCE).dropped_facts == 1

    def test_숫자_없는_낱말과_자리표시는_뺀다(self):
        notes = _notes(facts=("생성형 AI", "...", "고객 상담"))
        assert screen_section(notes, SOURCE).dropped_facts == 3

    def test_날짜만_있는_항목은_뺀다(self):
        assert screen_section(_notes(facts=("2026년 8월",)), SOURCE).dropped_facts == 1

    def test_제목에_있는_숫자만_있으면_뺀다(self):
        notes = _notes(facts=("2026 행사 개최",))
        assert screen_section(notes, SOURCE + " 2026 행사", title="2026 부산 행사").dropped_facts == 1

    def test_요점과_같은_수치는_뺀다(self):
        notes = _notes(points=("상담 시간을 30% 줄였다",), facts=("상담 시간 30% 감소",))
        assert screen_section(notes, SOURCE).dropped_facts == 1

    def test_숫자가_너무_많은_나열은_뺀다(self):
        source = "당첨 번호 1 2 3 4 5 6 7 번입니다."
        assert screen_section(_notes(facts=("당첨 번호 1, 2, 3, 4, 5, 6, 7",)), source).dropped_facts == 1

    def test_한글_수량은_남기고_낱말_속_글자는_수량으로_보지_않는다(self):
        notes = _notes(facts=("매출이 세 배로 늘었다", "두 가지", "조건 검토"))
        result = screen_section(notes, "매출이 세 배로 늘었다. 조건 검토.")
        assert result.notes.facts == ("매출이 세 배로 늘었다",) and result.dropped_facts == 2

    def test_다른_필드는_건드리지_않는다(self):
        notes = _notes(points=("요점",), conclusions=("결론",), facts=("없는 1999건",))
        result = screen_section(notes, SOURCE)
        assert result.notes.points == ("요점",) and result.notes.conclusions == ("결론",)
