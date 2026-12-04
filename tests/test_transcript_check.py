"""받아쓴 원문의 결함(환각 문구·반복·되풀이·빈틈) 경고."""
from sorimal.domain.models import Segment, Transcript
from sorimal.domain.transcript_check import check_transcript

BODY = "오늘은 부산의 데이터 산업 현황과 앞으로의 과제를 말씀드리겠습니다."


def _t(*segs):
    return Transcript(tuple(segs))


class TestHallucination:
    def test_짧은_구간의_흔한_환각_문구를_시각과_함께_알린다(self):
        t = _t(Segment(0, 10, BODY), Segment(70, 72, "다음 영상에서 만나요."), Segment(80, 90, "이어서 두 번째 주제입니다."))
        warnings = check_transcript(t)
        assert warnings == [
            "받아쓰기 환각으로 흔한 문구 1건: '다음 영상에서 만나요.'(1:10) — 음악·박수·무음 구간에서 생기는 경우가 많습니다. "
            "실제 발언이 아니면 원문에서 지우세요."
        ]

    def test_긴_구간에_섞인_문구는_실제_발언으로_본다(self):
        t = _t(Segment(0, 10, "제 채널 이야기를 하자면 시청해 주셔서 감사합니다라는 말로 늘 끝을 맺는데요, 오늘은 다릅니다."))
        assert check_transcript(t) == []

    def test_시각이_없으면_줄_번호로_알린다(self):
        t = Transcript.from_text(f"{BODY}\nThanks for watching!")
        assert "'Thanks for watching!'(2번째 줄)" in check_transcript(t)[0]


class TestRepeats:
    def test_같은_문장이_두_번_나오면_알린다(self):
        t = _t(Segment(0, 10, BODY), Segment(10, 20, "다른 이야기입니다."), Segment(20, 30, "  " + BODY.replace(" ", "  ")))
        warnings = check_transcript(t)
        assert len(warnings) == 1 and warnings[0].startswith("같은 문장이 되풀이된 곳 1건: '오늘은 부산의 데이터 산업 현황과 앞…' 2회")

    def test_구간_경계가_달라도_같은_영상이_두_번_들어간_것을_잡는다(self):
        a = "늘푸른정보기술은 조선해양산업 현장의 문제를 분석합니다. 제조 데이터를 수집, 표준화하여"
        b = "실시간으로 공정 상태를 추론합니다. 다른 회사 소개입니다."
        again = "늘푸른정보기술은 조선해양산업 현장의 문제를 분석합니다. 제조 데이터를 수집 표준화하여 실시간으로 공정 상태를 추론합니다."
        t = _t(Segment(0, 30, a), Segment(30, 60, b), Segment(60, 90, again))
        warning = check_transcript(t)[0]
        assert warning.startswith("같은 문장이 되풀이된 곳 2건:")

    def test_짧은_문장_반복은_보지_않는다(self):
        t = _t(Segment(0, 1, "감사합니다."), Segment(2, 3, "감사합니다."))
        assert check_transcript(t) == []

    def test_한_구간_안의_말_되풀이를_알린다(self):
        t = _t(Segment(5, 15, "그래서 데이터를 모아서 데이터를 모아서 데이터를 모아서 데이터를 모아서"))
        warnings = check_transcript(t)
        assert len(warnings) == 1 and "'데이터를 모아서'(0:05)" in warnings[0]


class TestGaps:
    def test_3분_넘는_빈틈을_알린다(self):
        t = _t(Segment(0, 10, BODY), Segment(200, 210, "다시 시작합니다."), Segment(3700, 3710, "끝으로 정리합니다."))
        warnings = check_transcript(t)
        assert warnings == [
            "받아쓴 내용이 3분 넘게 없는 곳 2곳: 0:10~3:20, 3:30~1:01:40 — 음악·영상이거나 말소리를 놓친 것일 수 있으니 "
            "원본에서 확인하세요."
        ]

    def test_3분_미만은_알리지_않는다(self):
        assert check_transcript(_t(Segment(0, 10, BODY), Segment(189, 200, "이어서 말씀드립니다."))) == []


def test_목록이_길면_앞의_세_곳만_적는다():
    segs = [Segment(i * 100.0, i * 100.0 + 1, "구독과 좋아요 부탁드립니다") for i in range(5)]
    warning = check_transcript(_t(*segs))[0]
    assert "5건" in warning and "외 2곳" in warning and "(4:00)" not in warning


def test_깨끗한_원문은_경고가_없다():
    assert check_transcript(_t(Segment(0, 10, BODY), Segment(10, 20, "감사합니다."))) == []
