"""용어 찾기: 같은 말의 여러 틀린 표기를 묶고, LLM 이 낸 답은 발음이 맞을 때만 받아들인다."""
import json

from sorimal.domain.glossary import BASE_GLOSSARY, glossary_for
from sorimal.domain.models import Segment, Transcript
from sorimal.domain.term_discovery import SuspectGroup, Spelling, find_suspect_groups, parse_term, verified_rules

NO_CHATGPT = tuple(t for t in BASE_GLOSSARY if t.term != "ChatGPT")


def _t(*lines):
    return Transcript(tuple(Segment(i, i + 1, line) for i, line in enumerate(lines)))


def _group(*pairs):
    return SuspectGroup(tuple(Spelling(text, n, "") for text, n in pairs))


class TestFindGroups:
    def test_같은_말의_여러_틀린_표기를_한_묶음으로(self):
        t = _t("어제 최치 pt 로 보고서를 만들었다.", "채치피티가 표를 정리해 줬다.", "최치 pt 는 요약도 한다.", "오늘 회의는 짧았다.")
        groups = find_suspect_groups(t, NO_CHATGPT)
        assert [[(s.text, s.count) for s in g.spellings] for g in groups] == [[("최치 pt", 2), ("채치피티", 1)]]
        assert "보고서를" in groups[0].spellings[0].context

    def test_표기가_한_가지뿐이면_묶지_않는다(self):
        t = _t("최치 pt 로 만들었다.", "최치 pt 는 빠르다.", "최치 pt 를 쓴다.")
        assert find_suspect_groups(t, NO_CHATGPT) == ()

    def test_바른_용어와_보통_낱말은_묶지_않는다(self):
        t = _t("생성형 AI 시대입니다.", "피지컬 AI 도 있고 교육에 AI 를 씁니다.", "ChatGPT 와 GPT 이야기, 전문성과 AI 입니다.")
        assert find_suspect_groups(t, BASE_GLOSSARY) == ()

    def test_첫소리가_다른_표기는_묶지_않는다(self):
        t = _t("최치 pt 로 만들었다.", "해치피티 라는 가게", "최치 pt 는 빠르다.")
        assert find_suspect_groups(t, NO_CHATGPT) == ()


class TestParseTerm:
    group = _group(("최치 pt", 2), ("채치피티", 1))

    def test_term_형식(self):
        assert parse_term('{"term": " ChatGPT "}', self.group) == "ChatGPT"

    def test_빈_문자열이나_null은_오류_아님(self):
        assert parse_term('{"term": ""}', self.group) is None
        assert parse_term('{"term": null}', self.group) is None

    def test_표기별_대응_형식은_가장_많은_답(self):
        raw = json.dumps({"최치 pt": "ChatGPT", "채치피티": "ChatGPT"}, ensure_ascii=False)
        assert parse_term(raw, self.group) == "ChatGPT"

    def test_알아볼_수_없는_응답은_None(self):
        assert parse_term("not json", self.group) is None
        assert parse_term('{"title": "인사", "points": []}', self.group) is None
        assert parse_term('{"term": []}', self.group) is None


class TestVerify:
    def test_발음이_가까운_표기만_받아들인다(self):
        rules, rejected = verified_rules(_group(("최치 pt", 2), ("채치피티", 1)), "ChatGPT")
        assert [(r.wrong, r.right) for r in rules] == [("최치 pt", "ChatGPT"), ("채치피티", "ChatGPT")]
        assert rejected == 0

    def test_LLM이_엉뚱한_말을_내면_바꾸지_않는다(self):
        rules, rejected = verified_rules(_group(("최치 pt", 2), ("채치피티", 1)), "Claude")
        assert rules == () and rejected == 2

    def test_조금_더_먼_틀린_표기도_같은_말이면_받아들인다(self):
        rules, rejected = verified_rules(_group(("최치PD", 6), ("최치 bt", 3), ("최치피트", 1)), "ChatGPT")
        assert [r.wrong for r in rules] == ["최치PD", "최치 bt", "최치피트"] and rejected == 0

    def test_덜_나온_표기를_답으로_고르면_묶음_전체를_버린다(self):
        group = _group(("누리 K", 2), ("누리K", 1), ("누리케이션", 1))
        assert verified_rules(group, "누리케이션") == ((), 3)
        rules, _ = verified_rules(group, "누리K")  # 가장 많이 나온 표기(띄어쓰기 무시 3회)를 고르면 나머지를 맞춘다
        assert [r.wrong for r in rules] == ["누리케이션"]

    def test_일부만_가까우면_그것만(self):
        rules, rejected = verified_rules(_group(("최치 pt", 2), ("최소 단위", 1)), "ChatGPT")
        assert [r.wrong for r in rules] == ["최치 pt"] and rejected == 1


def test_기본_용어집이_있으면_ChatGPT_표기는_발음_맞추기가_먼저_고쳐_묶음이_없다():
    from sorimal.domain.autocorrect import auto_correct

    t = _t("어제 최치 pt 로 보고서를 만들었다.", "채치피티가 표를 정리해 줬다.", "최치 pt 는 요약도 한다.")
    fixed = auto_correct(t, glossary_for(())).transcript
    assert find_suspect_groups(fixed, glossary_for(())) == ()
