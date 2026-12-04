"""자막 원문 정리(조각 잇기·소리 표시·잡음)와 자동 생성 자막의 문맥 교정, 요약 머리말 표시."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from fakes import FakeDownloader, FakeLlm, FakeLlmFactory
from sorimal.domain.captions import MAX_MERGED_CHARS, tidy_caption_segments
from sorimal.domain.context_fix import Chunk, Fix, apply_in_chunk, chunks, parse_fixes, rejection
from sorimal.domain.document import DocumentType
from sorimal.domain.models import CaptionSource, JobStatus as S, Segment, Transcript
from sorimal.domain.summary_doc import DocumentMeta, render_document
from test_captions import _captions, _service, _youtube

# 가상 강의 자막(유튜브 자동 생성 자막처럼 2~3초 조각, 소리 표시, 다른 문자 잡음)
PIECES = (
    Segment(0.0, 2.0, "[음악]"),
    Segment(0.5, 2.5, "เฮ [음악]"),
    Segment(3.0, 5.0, "안녕하세요 오늘은 가상"),
    Segment(5.0, 7.0, "도서관의 캐신 기능을 [웃음]"),
    Segment(7.0, 9.0, "소개합니다."),
    Segment(9.0, 11.0, "질문 있으신가요?"),
    Segment(15.0, 17.0, "다음은 동치성"),  # 4초 쉼 뒤 — 앞 문장과 잇지 않는다
    Segment(17.0, 19.0, "점검입니다"),
)


# ---- 원문 정리 (도메인) ----
def test_조각을_문장으로_잇고_소리_표시와_잡음을_뺀다():
    result = tidy_caption_segments(PIECES)
    assert [s.text for s in result.segments] == [
        "안녕하세요 오늘은 가상 도서관의 캐신 기능을 소개합니다.",
        "질문 있으신가요?",
        "다음은 동치성 점검입니다",
    ]
    assert result.sound_tags == 3 and result.noise_tokens == 1 and result.pieces == 8
    first = result.segments[0]
    assert (first.start, first.end) == (3.0, 9.0)
    assert (result.segments[2].start, result.segments[2].end) == (15.0, 19.0)


def test_문장_끝_없이_길게_이어지면_상한에서_끊고_화자가_바뀌면_끊는다():
    long = tuple(Segment(i, i + 1, "가나다라마바사 아자차카타") for i in range(60))
    out = tidy_caption_segments(long).segments
    assert len(out) > 1 and all(len(s.text) <= MAX_MERGED_CHARS + 20 for s in out)
    spoken = (Segment(0, 1, "첫 말", "화자 1"), Segment(1, 2, "이어서", "화자 1"), Segment(2, 3, "다른 사람", "화자 2"))
    assert [s.text for s in tidy_caption_segments(spoken).segments] == ["첫 말 이어서", "다른 사람"]


def test_말이_하나도_없으면_빈_결과다():
    assert tidy_caption_segments((Segment(0, 1, "[음악]"), Segment(1, 2, "เฮ"))).segments == ()


def test_자막_작업은_정리한_원문을_쓰고_정리_기록을_남긴다(tmp_path):
    jobs, _, _ = _service(tmp_path, FakeDownloader(captions=_captions(segments=PIECES)))
    job = _youtube(jobs)
    assert job.status is S.DONE
    assert job.transcript.plain_text().splitlines()[0] == "안녕하세요 오늘은 가상 도서관의 캐신 기능을 소개합니다."
    assert "[음악]" not in job.transcript.plain_text() and "เฮ" not in job.transcript.plain_text()
    assert "자막: 소리 표시([음악]·[웃음] 등) 3개·다른 문자 잡음 1개를 빼고 끊긴 조각 8줄을 문장 3줄로 이었습니다." in job.notes


# ---- 문맥 교정 (도메인) ----
TEXT = "오늘은 가상 도서관의 캐신 기능을 소개합니다. 다음은 동치성 점검입니다. 정지 버튼을 누릅니다."
# 원문 전체: 바른 표기(캐싱·동시성)가 다른 곳에 있고, '정지'는 여러 번 나온다
WHOLE = TEXT + " 캐싱 기능은 빠릅니다. 동시성 문제는 다음에. 정지 정지 정지."
TERMS = ("설정", "데이터센터")


def test_문맥_교정_후보는_원문에_있고_발음이_가까운_것만_받는다():
    assert rejection(Fix("캐신", "캐싱"), TEXT, WHOLE) is None
    assert rejection(Fix("동치성", "동시성"), TEXT, WHOLE) is None
    assert rejection(Fix("캐신 기능", "캐싱 기능"), TEXT, WHOLE) is None
    assert rejection(Fix("점검", "정검"), TEXT, WHOLE, ("정검",)) is None  # 바른 표기가 용어 목록에 있으면 받는다
    assert rejection(Fix("도서관", "데이터센터"), TEXT, WHOLE, TERMS) == "발음이 멂"
    assert rejection(Fix("시설", "시스템"), TEXT) == "원문에 없는 표기"
    assert rejection(Fix("캐신", "캐신"), TEXT) == "같은 표기"
    assert rejection(Fix("캐", "캐시"), TEXT) == "한 글자"
    assert rejection(Fix("", "캐싱"), TEXT) == "빈 표기"


def test_바른_표기의_근거가_없거나_자주_나오거나_조사만_다르면_받지_않는다():
    # 실측에서 틀렸던 모양: 모델이 지어낸 바른 표기, 자주 나오는 맞는 말, 조사만 뗀 것
    assert rejection(Fix("캐신", "캐싱"), TEXT) == "바른 표기의 근거 없음"
    assert rejection(Fix("동치성", "동시성"), TEXT, TEXT, ("동시성",)) is None
    assert rejection(Fix("정지", "정리"), TEXT, WHOLE, ("정리",)) == "자주 나오는 표기"
    assert rejection(Fix("도서관의", "도서관"), TEXT, WHOLE) == "조사·글자만 다름"
    assert rejection(Fix("가상", "가상현실"), TEXT, WHOLE, ("가상현실",)) == "조사·글자만 다름"
    assert rejection(Fix("도서관의", "도서관에"), TEXT, WHOLE, ("도서관에",)) == "조사·글자만 다름"
    # 주소는 고치지 않고, 용어집에 바른 표기로 있는 말은 틀린 표기로 보지 않는다
    site = "안내는 ai.ga.go.kr 에서 봅니다. 에이전틱 AI 가 유행입니다. 에이전트 이야기."
    assert rejection(Fix("ai.ga.go.kr", "ai.g.go.kr"), site, site, ("ai.g.go.kr",)) == "주소·파일 이름"
    assert rejection(Fix("에이전틱", "에이전트"), site, site, ("에이전틱",)) == "용어집에 있는 표기"
    assert rejection(Fix("정지", "설정"), TEXT, TEXT, TERMS) == "첫소리가 다름"


def test_문맥_교정_응답을_읽는다():
    raw = json.dumps({"fixes": [{"wrong": " 캐신 ", "right": "캐싱"}, {"wrong": 3, "right": "x"}, "x"]}, ensure_ascii=False)
    assert parse_fixes(raw) == (Fix("캐신", "캐싱"),)
    assert parse_fixes("not json") == () and parse_fixes('{"fixes": "x"}') == ()


def test_원문을_묶음으로_나누고_그_묶음에서만_고친다():
    transcript = Transcript(tuple(Segment(i, i + 1, f"{i}번 캐신 이야기입니다.") for i in range(10)))
    parts = chunks(transcript, max_chars=40)
    assert parts[0].start == 0 and all(a.end == b.start for a, b in zip(parts, parts[1:])) and parts[-1].end == 10
    fixed, counts = apply_in_chunk(transcript, parts[0], (Fix("캐신", "캐싱"),))
    assert counts == {"캐신": parts[0].end - parts[0].start}
    assert all("캐싱" in s.text for s in fixed.segments[: parts[0].end])
    assert all("캐신" in s.text for s in fixed.segments[parts[0].end :])  # 다른 묶음은 그대로


# ---- 문맥 교정 흐름 (응용) ----
@dataclass
class FixingLlm(FakeLlm):
    fixes: list[dict] = field(default_factory=list)

    def complete_json(self, system, prompt, schema):
        if "fixes" in schema["properties"]:
            self.prompts.append(prompt)
            return json.dumps({"fixes": self.fixes}, ensure_ascii=False)
        return super().complete_json(system, prompt, schema)


def _auto(segments):
    return _captions(segments=segments, languages=(), source=CaptionSource.AUTO, auto_languages=("ko",))


def test_자동_생성_자막은_문맥_교정을_하고_받아들인_것만_반영한다(tmp_path):
    llm = FixingLlm(fixes=[{"wrong": "캐신", "right": "캐싱"}, {"wrong": "도서관", "right": "데이터센터"}])
    later = (Segment(30.0, 32.0, "캐싱은 읽은 것을 잠시 두는 방법입니다."),)  # 바른 표기가 원문 다른 곳에 있다
    jobs, _, factory = _service(tmp_path, FakeDownloader(captions=_auto(PIECES + later)))
    factory.llm = llm
    job = _youtube(jobs)
    assert job.status is S.DONE
    assert "캐싱 기능" in job.transcript.plain_text() and "도서관" in job.transcript.plain_text()
    assert "캐신" in job.raw_transcript.plain_text()  # 교정 전 원문도 남긴다
    note = next(n for n in job.notes if n.startswith("문맥 교정:"))
    assert "캐신 → 캐싱 1곳" in note and "받아들이지 않은 후보 1개" in note


def test_올린_사람_자막과_받아쓰기에는_문맥_교정을_하지_않는다(tmp_path):
    llm = FixingLlm(fixes=[{"wrong": "캐신", "right": "캐싱"}])
    jobs, _, factory = _service(tmp_path, FakeDownloader(captions=_captions(segments=PIECES)))
    factory.llm = llm
    job = _youtube(jobs)
    assert "캐신" in job.transcript.plain_text() and not any(n.startswith("문맥 교정:") for n in job.notes)
    assert not any("<원문>" in p and "오인식" in p for p in llm.prompts)


# ---- 요약 머리말 ----
def test_자막으로_요약하면_머리말에_자막_글자로_적는다():
    meta = DocumentMeta("가상", 60.0, 1234, "m", from_captions=True)
    assert "자막 글자 1,234" in render_document(DocumentType.GENERAL, "ko", meta, None, [])
    assert "받아쓴 글자 1,234" in render_document(DocumentType.GENERAL, "ko", DocumentMeta("가상", 60.0, 1234, "m"), None, [])
