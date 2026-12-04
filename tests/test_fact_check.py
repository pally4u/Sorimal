"""요약 사실 확인: 모델 판정 + 코드 대조(근거 인용·숫자) → 걸린 항목에 '원문 확인' 표시. 빼지 않는다."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from fakes import default_json_answer
from sorimal.application.document_summarizer import DocumentSummarizer
from sorimal.application.errors import LlmError
from sorimal.domain.document import DocumentType
from sorimal.domain.fact_check import (
    Claim,
    evidence_found,
    judge,
    mark_overview,
    mark_section,
    propagated,
    section_claims,
)
from sorimal.domain.models import Segment, Transcript
from sorimal.domain.providers import ProviderKind
from sorimal.domain.segmentation import SectionBudget
from sorimal.domain.summary_doc import KeyPoint, Overview, SectionNotes

MARK = "(⚠ 원문 확인)"
# 가상 대담: 진행자가 자기 채널 구독자 이야기를 하고, 출연자가 서비스 사용자 수를 말한다.
SOURCE = (
    "가상 서비스는 출시한 지 40일이 됐고 지금 30만 명이 쓰고 있습니다. "
    "저희 채널도 구독자 80만 명 할 때 하루에 5만 명씩 늘기도 했어요. "
    "보안 때문에 사용자마다 따로 떨어진 컴퓨터를 둡니다."
)


def _check(n, verdict, evidence="", reason=""):
    return {"n": n, "verdict": verdict, "evidence": evidence, "reason": reason}


# ---- 근거 인용 대조 (도메인) ----
def test_근거_인용은_띄어쓰기와_문장부호를_무시하고_원문에서_찾는다():
    assert evidence_found("지금 30만 명이 쓰고 있습니다", SOURCE)
    assert evidence_found("지금30만명이 쓰고있습니다.", SOURCE)
    assert evidence_found("사용자마다 따로 떨어진 컴퓨터를 둔다", SOURCE)  # 끝 어미만 다르면 인정(80% 이상 겹침)
    assert not evidence_found("사용자 수가 하루 5만 명씩 늘었다", SOURCE)  # 지어낸 인용
    assert not evidence_found("30만", SOURCE)  # 너무 짧은 인용은 근거가 아니다
    assert not evidence_found("", SOURCE)


# ---- 판정 (도메인) ----
def test_모델이_틀렸다고_한_항목과_근거_없는_항목과_지어낸_인용을_건다():
    claims = (
        Claim("points", 0, "출시 40일 만에 30만 명이 쓴다."),
        Claim("points", 1, "가상 서비스 사용자가 하루 5만 명씩 늘었다."),
        Claim("points", 2, "사용자 데이터는 암호화해 보관한다."),
        Claim("points", 3, "가상 서비스는 해외 서버에 기록을 보관한다."),
        Claim("points", 4, "사용자마다 따로 떨어진 컴퓨터를 둔다."),
    )
    data = {"checks": [
        _check(1, "ok", "출시한 지 40일이 됐고 지금 30만 명이 쓰고"),
        _check(2, "wrong", "하루에 5만 명씩 늘기도", "5만 명은 진행자 채널 구독자 이야기다"),
        _check(3, "unsupported"),
        _check(4, "ok", "해외 서버에 보관합니다"),  # 원문에 없는 인용, 항목 낱말도 원문에 없음
        _check(5, "ok", "사용자별로 컴퓨터를 따로 둡니다"),  # 인용은 고쳐 적었지만 항목 낱말은 원문에 있음
    ]}
    result = judge(claims, data, SOURCE)
    reasons = {f.claim.index: f.reason for f in result.flags}
    assert set(reasons) == {1, 2, 3}
    assert reasons[1] == "5만 명은 진행자 채널 구독자 이야기다"
    assert reasons[2] == "원문에서 근거를 찾지 못함"
    assert reasons[3] == "근거로 낸 인용과 항목의 낱말이 원문에 없음"
    assert result.checked == 5 and result.unchecked == 0


def test_원문에_없는_숫자는_모델이_ok_라고_해도_건다():
    claims = (Claim("facts", 0, "사용자 50만 명"),)
    result = judge(claims, {"checks": [_check(1, "ok", "지금 30만 명이 쓰고 있습니다")]}, SOURCE)
    assert [f.reason for f in result.flags] == ["원문에 없는 숫자 50만"]


def test_주요_수치는_숫자와_낱말이_원문에_있으면_모델의_근거_없음_판정으로_걸지_않는다():
    source = SOURCE + " 장비는 2억 3, 400만 원에 샀습니다."
    claims = (Claim("facts", 0, "40일"), Claim("facts", 1, "2억 3,400만 원"), Claim("facts", 2, "해외 지사 12곳"), Claim("points", 3, "출시한 지 40일이 됐다."))
    data = {"checks": [_check(1, "unsupported"), _check(2, "unsupported"), _check(3, "unsupported"), _check(4, "unsupported")]}
    reasons = {f.claim.index: f.reason for f in judge(claims, data, source).flags}
    # 40일·2억 3,400만(자막이 쉼표 뒤를 띄움)은 원문에 있다. 12곳은 숫자부터 원문에 없다. 요점의 근거 없음 판정은 그대로 건다.
    assert reasons == {2: "원문에 없는 숫자 12", 3: "원문에서 근거를 찾지 못함"}


def test_숫자는_단위까지_대조한다():
    # 원문: '30만 명'과 '40일'. '40만 명'은 40 이 원문에 있어도 단위가 달라 걸린다.
    claims = (Claim("facts", 0, "40만 명"), Claim("facts", 1, "30만 명"), Claim("facts", 2, "40일"))
    data = {"checks": [_check(1, "ok", "지금 30만 명이 쓰고 있습니다"), _check(2, "ok", "지금 30만 명이 쓰고 있습니다"), _check(3, "ok", "출시한 지 40일이 됐고")]}
    assert [(f.claim.index, f.reason) for f in judge(claims, data, SOURCE).flags] == [(0, "원문에 없는 숫자 40만")]


def test_판정을_못_받은_항목은_확인_불가로_세고_숫자만_코드로_본다():
    claims = (Claim("points", 0, "30만 명이 쓴다."), Claim("points", 1, "70만 명이 쓴다."))
    result = judge(claims, None, SOURCE)
    assert result.checked == 0 and result.unchecked == 2
    assert [(f.claim.index, f.reason) for f in result.flags] == [(1, "원문에 없는 숫자 70만")]
    # 번호가 틀리거나 판정 값이 엉뚱하면 받지 않은 것으로 본다
    bad = judge(claims, {"checks": [_check(3, "ok", "x" * 10), {"n": 1, "verdict": "maybe", "evidence": ""}]}, SOURCE)
    assert bad.unchecked == 2


def test_걸린_항목에는_표시만_붙이고_빼지_않는다():
    notes = SectionNotes("출시", points=("가", "나"), facts=("30만 명",))
    claims = section_claims(notes)
    assert [(c.field, c.index) for c in claims] == [("points", 0), ("points", 1), ("facts", 0)]
    flags = judge(claims, {"checks": [_check(1, "ok", "출시한 지 40일이 됐고"), _check(2, "unsupported"), _check(3, "ok", "지금 30만 명이 쓰고 있습니다")]}, SOURCE).flags
    marked = mark_section(notes, flags, MARK)
    assert marked.points == ("가", f"나 {MARK}") and marked.facts == ("30만 명",)
    assert mark_section(marked, flags, MARK).points[1] == f"나 {MARK}"  # 두 번 붙이지 않는다


def test_개요가_걸린_항목을_옮겨_적으면_개요에도_표시한다():
    overview = Overview("가상 서비스 소개", (KeyPoint("가상 서비스 사용자가 하루 5만 명씩 늘었다", (1,)), KeyPoint("보안 구조를 설명했다", (1,))))
    from sorimal.domain.fact_check import overview_claims

    flags = propagated(overview_claims(overview), ["가상 서비스 사용자가 하루 5만 명씩 늘었다."])
    # 한 줄 요약('가상 서비스 소개')은 주제어 두 개만 겹쳐 표시하지 않는다
    assert [(f.claim.field, f.claim.index) for f in flags] == [("key_points", 0)]
    marked = mark_overview(overview, flags, MARK)
    assert marked.key_points[0].text.endswith(MARK) and not marked.key_points[1].text.endswith(MARK)
    assert marked.key_points[0].sections == (1,)


# ---- 요약 흐름 (응용) ----
@dataclass
class VerifyingLlm:
    """구간 정리는 정해 둔 답, 사실 확인은 정해 둔 판정을 돌려준다."""

    section: dict
    verdicts: list[dict] | None = None  # None 이면 사실 확인 호출에서 실패
    provider: ProviderKind = ProviderKind.OLLAMA
    model: str = "fake"
    prompts: list[str] = field(default_factory=list)

    def complete_json(self, system: str, prompt: str, schema: dict) -> str:
        self.prompts.append(prompt)
        props = schema["properties"]
        if "checks" in props:
            if self.verdicts is None:
                raise LlmError("연결 끊김")
            if "<구간 정리>" in prompt or "[구간 1]" in prompt:  # 개요 사실 확인
                return json.dumps({"checks": [_check(1, "ok", "가상 서비스 출시")]}, ensure_ascii=False)
            return json.dumps({"checks": self.verdicts}, ensure_ascii=False)
        if "one_line" in props:
            return json.dumps({"one_line": "가상 서비스 출시", "key_points": [{"text": "출시 40일 만에 30만 명이 쓴다", "sections": [1]}]}, ensure_ascii=False)
        data = json.loads(default_json_answer(schema))
        data.update(self.section)
        return json.dumps(data, ensure_ascii=False)

    def complete(self, system, prompt):
        raise AssertionError


def _summarize(llm):
    transcript = Transcript((Segment(0, 10, SOURCE),))
    return DocumentSummarizer(llm, language="ko", doc_type=DocumentType.GENERAL, budget=SectionBudget(4000, 800)).summarize(
        transcript, "가상 대담", lambda f, m=None: None
    )


SECTION = {"title": "가상 서비스 출시", "points": ["출시 40일 만에 30만 명이 쓴다.", "가상 서비스 사용자가 하루 5만 명씩 늘었다."]}


def test_요약에서_틀린_항목에_표시가_붙고_경고에_이유가_남는다():
    llm = VerifyingLlm(SECTION, [_check(1, "ok", "출시한 지 40일이 됐고 지금 30만 명이 쓰고"), _check(2, "wrong", "하루에 5만 명씩", "진행자 채널 구독자 이야기")])
    out = _summarize(llm)
    assert f"- 가상 서비스 사용자가 하루 5만 명씩 늘었다. {MARK}" in out.text
    assert "- 출시 40일 만에 30만 명이 쓴다." in out.text and f"30만 명이 쓴다. {MARK}" not in out.text
    warning = next(w for w in out.warnings if w.startswith("사실 확인:"))
    assert "1개가" in warning and "진행자 채널 구독자 이야기" in warning
    assert any("출처를 밝혀" in p or "<정리 항목>" in p for p in llm.prompts)
    assert "질문자의 말이나 경험을 답한 사람" in next(p for p in llm.prompts if "<정리 항목>" in p)


def test_사실_확인_호출이_실패해도_요약은_끝나고_확인_불가로_남는다():
    out = _summarize(VerifyingLlm(SECTION, None))
    assert "출시 40일 만에 30만 명이 쓴다." in out.text and MARK not in out.text
    assert any(w.startswith("사실 확인 불가:") and "호출 실패·형식 오류 2건" in w for w in out.warnings)
