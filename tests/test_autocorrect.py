"""발음 맞추기: 바른 표기만 담은 용어집으로 틀린 표기를 자동으로 바로잡는다."""
from sorimal.domain.autocorrect import auto_correct
from sorimal.domain.glossary import BASE_GLOSSARY, auto_readings, glossary_for, read_text
from sorimal.domain.models import Segment, Transcript


def _fix(text, terms=()):
    result = auto_correct(Transcript((Segment(0, 5, text),)), glossary_for(tuple(terms)))
    return result.transcript.segments[0].text, {(c.wrong, c.right): c.count for c in result.corrections}


class TestReading:
    def test_영문_약어와_아는_낱말을_한글로_읽는다(self):
        assert read_text("ChatGPT") == "챗지피티"
        assert read_text("채치 EPT") == "채치이피티"
        assert read_text("최치 pt") == "최치피티"
        assert read_text("오픈AI") == "오픈에이아이"

    def test_모르는_영문_낱말은_바른_표기의_읽기를_지어내지_않는다(self):
        assert auto_readings("Gemini") == ()
        assert auto_readings("KBS") == ("케이비에스",)
        assert auto_readings("벡스코") == ("벡스코",)

    def test_기본_용어집에_ChatGPT가_있다(self):
        assert any(t.term == "ChatGPT" and "챗지피티" in t.readings for t in BASE_GLOSSARY)


class TestAutoCorrect:
    def test_한글_영문이_섞인_틀린_표기를_바른_표기로_조사는_살린다(self):
        text, applied = _fix("요즘 채치 EPT 이야기가 많습니다. 최치 pt는 대화를 잘합니다. 채취PT가 보여 줬죠.")
        assert text == "요즘 ChatGPT 이야기가 많습니다. ChatGPT는 대화를 잘합니다. ChatGPT가 보여 줬죠."
        assert applied == {("채치 EPT", "ChatGPT"): 1, ("최치 pt", "ChatGPT"): 1, ("채취PT", "ChatGPT"): 1}

    def test_맞는_한국어_표기는_건드리지_않는다(self):
        text = "챗GPT와 오픈AI, 엔비디아 이야기입니다. ChatGPT 도 나옵니다."
        assert _fix(text) == (text, {})

    def test_영문만인_표기와_다른_약어는_바꾸지_않는다(self):
        text = "CPU 와 TPU, GPT 모델, 이미 GPT의 성능, 에서 GPT가"
        assert _fix(text) == (text, {})

    def test_지시어나_이미_있는_용어가_섞이면_바꾸지_않는다(self):
        text = "이 AI 가 그 API 를 부릅니다. 또 LLM 입니다."
        assert _fix(text) == (text, {})

    def test_숫자가_든_표기는_맞추지_않는다(self):
        text = "A4 용지에 인쇄한 GPT-5 자료"
        assert _fix(text) == (text, {})

    def test_한글_용어는_한_음절에서_자모_하나만_다를_때_맞춘다(self):
        text, applied = _fix("백스코에서 열린 부산 데이터 위커 행사, 마이크 점검", ["벡스코", "부산데이터위크"])
        assert text == "벡스코에서 열린 부산데이터위크 행사, 마이크 점검"
        assert applied == {("백스코", "벡스코"): 1, ("부산 데이터 위커", "부산데이터위크"): 1}

    def test_자모가_둘_이상_다르면_한글_표기는_그대로(self):
        text = "인간지능과 인공지능"
        assert _fix(text, ["인공지능"]) == (text, {})

    def test_4음절_이상은_두_음절이_자모_하나씩_달라도_맞춘다(self):
        text, applied = _fix("채치피티가 답했고 제기적 자기개선 이야기가 나왔다.", ["재귀적 자기개선"])
        assert text == "ChatGPT가 답했고 재귀적 자기개선 이야기가 나왔다."
        assert applied == {("채치피티", "ChatGPT"): 1, ("제기적 자기개선", "재귀적 자기개선"): 1}

    def test_두_음절이_다를_때_첫소리가_다르면_그대로(self):
        text = "잿치피티 라는 가게"
        assert _fix(text) == (text, {})

    def test_세_음절이_다르거나_3음절_용어면_두_음절_차이는_그대로(self):
        text = "채치피치 그리고 보스턱"
        assert _fix(text, ["포스텍"]) == (text, {})

    def test_바뀐_것이_없으면_같은_원문을_돌려준다(self):
        transcript = Transcript((Segment(0, 1, "오늘 날씨가 좋습니다."),))
        result = auto_correct(transcript, glossary_for(()))
        assert result.transcript is transcript and result.total == 0


class TestKnownLatinTail:
    """영문 부분이 이미 바른 용어(GPT·AI)인 표기: 앞 한글이 용어 읽기 앞부분과 비슷하고, 원문에서 따로 쓰이지 않는 말일 때만."""

    def test_채치_GPT는_ChatGPT로(self):
        text, applied = _fix("채치 GPT 와 채치GPT 는 같은 말입니다.")
        assert text == "ChatGPT 와 ChatGPT 는 같은 말입니다."
        assert applied == {("채치 GPT", "ChatGPT"): 1, ("채치GPT", "ChatGPT"): 1}

    def test_보통_낱말_뒤의_AI는_그대로(self):
        text = "같은 AI 라도 오늘 AI 소식과 앞으로 AI 이야기, 요즘 AI 와 일단 AI 를 봅니다. 오늘 날씨, 같은 날."
        assert _fix(text) == (text, {})

    def test_바른_용어_뒤에_한글이_붙으면_그대로(self):
        text = "AI계 소식과 LLM만 쓰는 곳, 오픈 AI들"
        assert _fix(text) == (text, {})

    def test_맞는_표기_앞의_낱말과_묶지_않는다(self):
        text = "회의록을 정리할 때 챗GPT와 함께 봤습니다."
        assert _fix(text) == (text, {})
