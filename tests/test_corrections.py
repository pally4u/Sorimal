import pytest

from sorimal.domain.corrections import (
    CorrectionRule,
    add_rule,
    apply_corrections,
    correct_text,
    describe_counts,
    format_rules,
    make_rule,
    parse_rules,
)
from sorimal.domain.errors import DomainError
from sorimal.domain.models import Segment, Transcript


def rules(text: str):
    return parse_rules(text)


class TestParse:
    def test_화살표_세_가지와_주석_빈줄(self):
        parsed = rules("# 행사 용어\n채치 GPT => ChatGPT\n\n엔트로픽 → Anthropic\n핑 공장 -> 핀 공장\n")
        assert parsed == (
            CorrectionRule("채치 GPT", "ChatGPT"),
            CorrectionRule("엔트로픽", "Anthropic"),
            CorrectionRule("핑 공장", "핀 공장"),
        )

    def test_여러_칸_띄어쓰기는_한_칸으로(self):
        assert rules("채치   GPT  =>  Chat GPT") == (CorrectionRule("채치 GPT", "Chat GPT"),)

    @pytest.mark.parametrize(
        "line, message",
        [
            ("채치 GPT ChatGPT", "형식"),
            ("=> ChatGPT", "모두"),
            ("채치 =>", "모두"),
            ("가 => 나", "두 글자"),
            ("ChatGPT => chatgpt", "같습니다"),
            ("채치GPT => 채치 GPT", "같습니다"),
            ("가" * 61 + " => 나나", "60자"),
        ],
    )
    def test_잘못된_줄은_줄_번호와_함께(self, line, message):
        with pytest.raises(DomainError) as err:
            rules(f"엔트로픽 => Anthropic\n{line}")
        assert "2번째 줄" in str(err.value) and message in str(err.value)

    def test_같은_틀린_표기가_두_번이면_거절(self):
        with pytest.raises(DomainError, match="1번째 줄과 겹칩니다"):
            rules("채치 GPT => ChatGPT\n채치GPT => 챗GPT")

    def test_규칙_수_상한(self):
        text = "\n".join(f"오류{i:03d} => 바름{i:03d}" for i in range(501))
        with pytest.raises(DomainError, match="500개"):
            rules(text)

    def test_format과_parse는_되돌릴_수_있다(self):
        parsed = rules("채치 GPT => ChatGPT\n엔트로픽 => Anthropic")
        assert rules(format_rules(parsed)) == parsed


class TestApply:
    def test_띄어쓰기와_대소문자를_무시하고_센다(self):
        text, counts = correct_text("채치 GPT 와 채치GPT, 채치 gpt 모두", rules("채치 GPT => ChatGPT"))
        assert text == "ChatGPT 와 ChatGPT, ChatGPT 모두"
        assert counts == {"채치 GPT": 3}

    def test_한_번에_훑어_연쇄_치환이_없다(self):
        text, counts = correct_text("가나 다라", rules("가나 => 다라\n다라 => 마바"))
        assert text == "다라 마바"
        assert counts == {"가나": 1, "다라": 1}

    def test_긴_표기를_먼저_맞춘다(self):
        text, _ = correct_text("한국능력협회 컨설팅", rules("능력 => 능률\n한국능력협회 => 한국능률협회"))
        assert text == "한국능률협회 컨설팅"

    def test_바른_표기가_틀린_표기를_품으면_이미_바른_곳은_두다(self):
        text, counts = correct_text("ChatGPT 와 GPT", rules("GPT => ChatGPT"))
        assert text == "ChatGPT 와 ChatGPT"
        assert counts == {"GPT": 1}

    def test_정규식_특수문자도_글자_그대로(self):
        text, counts = correct_text("C++ 와 C+", rules("C+ => C#"))
        assert counts == {"C+": 2} and text == "C#+ 와 C#"

    def test_0건이면_원문_그대로(self):
        assert correct_text("안녕하세요", rules("엔트로픽 => Anthropic")) == ("안녕하세요", {})
        assert correct_text("안녕하세요", ()) == ("안녕하세요", {})

    def test_원문_조각별로_적용하고_합계를_낸다(self):
        transcript = Transcript(
            (Segment(0, 1, "엔트로픽의 클로우드"), Segment(1, 2, "무관한 문장"), Segment(2, 3, "엔트로픽")), "ko", 3.0
        )
        result = apply_corrections(transcript, rules("엔트로픽 => Anthropic\n클로우드 => Claude"))
        assert [s.text for s in result.transcript.segments] == ["Anthropic의 Claude", "무관한 문장", "Anthropic"]
        assert result.counts == {"엔트로픽": 2, "클로우드": 1} and result.total == 3
        assert result.transcript.segments[1] is transcript.segments[1]
        assert result.transcript.duration == 3.0


class TestHelpers:
    def test_add_rule은_같은_표기를_갈아끼운다(self):
        base = rules("엔트로픽 => 앤트로픽\n핑 공장 => 핀 공장")
        out = add_rule(base, make_rule(" 엔트로픽 ", "Anthropic"))
        assert out == (CorrectionRule("핑 공장", "핀 공장"), CorrectionRule("엔트로픽", "Anthropic"))

    def test_make_rule도_검증한다(self):
        with pytest.raises(DomainError):
            make_rule("ab", "AB")

    def test_describe_counts는_많은_순서(self):
        counts = {"a1": 1, "b2": 5, "c3": 3, "d4": 2, "e5": 2, "f6": 1}
        assert describe_counts(counts, limit=3) == "b2 5건, c3 3건, d4 2건 외 3개 규칙"
