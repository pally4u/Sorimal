"""구간 요약 파이프라인: 구간 나누기 → 구간별 JSON 정리 → 개요 → 검사 → 코드로 문서 조립.

어떤 모델을 쓰든 같은 목차가 나오고, 문제는 경고로 드러낸다(조용히 통과시키지 않는다).
- 형식: JSON 해석·구조 검증. 어긋나면 한 번 다시 요청
- 언어: 응답 값마다 요약 언어 검사. 새면 고쳐 쓰기 → 다시 요청 → 고쳐 쓰기
- 빈약 구간: 긴 구간인데 요점이 1개 이하면 "원문에 없는 내용은 쓰지 말라"는 조건으로 한 번 재확인
- 커버리지: 핵심 내용이 앞·중간·뒤를 고루 다루지 않으면 한 번 다시 요청
- 수치·영문 대조: 원문에 없는 숫자·영문 낱말을 경고로 보여 준다
- 질의응답·수치 거르기: 원문에 없는 질문, 근거 없는 수치 항목을 빼고 건수를 경고로 남긴다(domain.screening)
- 사실 확인: 구간마다 요점·수치·결론을 원문과 대조시키고(근거 인용 포함), 코드가 인용·숫자를 원문에서 다시 찾는다.
  걸린 항목은 빼지 않고 '원문 확인' 표시를 붙이고 목록을 경고로 남긴다(domain.fact_check). 개요도 같은 방식으로 본다
분량 목표는 두지 않는다(채우려고 지어내게 하지 않는다). 분량 비율은 지표로만 남긴다.
"""
from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import TypeVar

from ..domain.document import DocumentType, heading, type_label
from ..domain.fact_check import (
    VERIFY_SCHEMA,
    Flag,
    judge,
    mark_overview,
    mark_section,
    merge_flags,
    overview_claims,
    propagated,
    section_claims,
)
from ..domain.language import LanguageCheck, check_language
from ..domain.models import Transcript
from ..domain.screening import screen_section
from ..domain.talks import find_talks
from ..domain.segmentation import (
    Section,
    SectionBudget,
    boundary_scores,
    build_blocks,
    sentences_from_transcript,
    split_sections,
)
from ..domain.summary_doc import (
    DocumentMeta,
    Overview,
    SchemaError,
    SectionNotes,
    SummaryStats,
    coverage_gaps,
    is_thin,
    key_point_target,
    overview_schema,
    parse_overview,
    parse_section,
    render_document,
    section_fields,
    section_schema,
    unverified_terms,
)
from .errors import EmbeddingError, LlmError
from .ports import Embedder, ProgressCallback, TextLlm
from .prompts import (
    coverage_retry_prompt,
    language_name,
    language_retry_prompt,
    language_rewrite_prompt,
    overview_prompt,
    schema_retry_prompt,
    section_prompt,
    system_prompt,
    thin_recheck_prompt,
    VERIFY_SYSTEM_PROMPT,
    verify_prompt,
)

# 응답이 지정 언어가 아니면 최대 이만큼 더 호출한다: 고쳐 쓰기 → 같은 지시로 다시 요청 → 고쳐 쓰기.
LANGUAGE_FIX_STEPS = ("rewrite", "retry", "rewrite")
MAX_LISTED_TERMS = 8
MAX_LISTED_FLAGS = 5
FLAG_EXCERPT_CHARS = 40
DIGEST_POINTS_WHEN_LONG = 2  # 개요 입력이 길면 구간마다 요점을 이만큼만 넣는다

T = TypeVar("T", SectionNotes, Overview)

_FENCE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$")


def extract_json(text: str) -> object:
    """응답에서 JSON 을 꺼낸다. 코드 펜스나 앞뒤 설명이 붙어도 가장 바깥 {...} 를 읽는다."""
    raw = _FENCE.sub("", (text or "").strip())
    try:
        return json.loads(raw)
    except ValueError:
        pass
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end <= start:
        raise SchemaError("JSON 객체를 찾지 못했습니다.")
    try:
        return json.loads(raw[start : end + 1])
    except ValueError as exc:
        raise SchemaError(f"JSON 을 해석하지 못했습니다({exc}).") from exc


@dataclass
class SummaryOutcome:
    text: str
    warnings: list[str]
    stats: SummaryStats


@dataclass
class _Counters:
    calls: int = 0
    answers: int = 0  # 언어를 검사한 응답 수(교정 호출 제외)
    drifted: int = 0
    language_extra: int = 0
    language_unresolved: list[str] = field(default_factory=list)
    language_unchecked: bool = False
    schema_retries: int = 0
    schema_failed: list[str] = field(default_factory=list)
    thin_rechecked: int = 0
    thin_improved: int = 0
    dropped_qa: int = 0
    dropped_facts: int = 0
    verify_checked: int = 0
    verify_unchecked: int = 0
    verify_failed: int = 0  # 사실 확인 호출이 실패하거나 형식을 못 맞춘 묶음 수
    flags: list[Flag] = field(default_factory=list)


class DocumentSummarizer:
    def __init__(
        self,
        llm: TextLlm,
        *,
        language: str,
        doc_type: DocumentType,
        budget: SectionBudget,
        embedder: Embedder | None = None,
        from_captions: bool = False,
    ) -> None:
        self._llm = llm
        self._language = language
        self._doc_type = doc_type
        self._budget = budget
        self._embedder = embedder
        self._from_captions = from_captions
        self._c = _Counters()

    def summarize(self, transcript: Transcript, title: str | None, progress: ProgressCallback) -> SummaryOutcome:
        source = transcript.plain_text()
        if not source.strip():
            raise LlmError("요약할 원문이 비어 있습니다.")
        self._c = _Counters()
        warnings: list[str] = []

        progress(0.0, "구간을 나누는 중")
        sections, boundary, boundary_warning = self._segment(transcript)
        if boundary_warning:
            warnings.append(boundary_warning)
        total = len(sections)

        notes: list[SectionNotes] = []
        for section in sections:
            progress(0.05 + 0.8 * (section.index - 1) / total, f"구간 정리 {section.index}/{total}")
            notes.append(self._summarize_section(section, total, title, transcript.has_speakers))

        progress(0.88, "개요를 만드는 중")
        overview, coverage_warning = self._overview(notes, title)
        if overview is not None:
            progress(0.95, "개요 사실 확인 중")
            overview = self._verify_overview(overview, notes)

        meta = DocumentMeta(title, transcript.duration, len(source), self._llm.model, self._from_captions)
        text = render_document(self._doc_type, self._language, meta, overview, notes)

        warnings += self._warnings()
        if overview is None:
            warnings.append("개요(한 줄 요약·핵심 내용)를 만들지 못해 핵심 내용을 구간 제목으로 대신했습니다.")
        if coverage_warning:
            warnings.append(coverage_warning)
        unverified = self._unverified(sections, notes, overview, source)
        if unverified:
            listed = ", ".join(unverified[:MAX_LISTED_TERMS]) + (" …" if len(unverified) > MAX_LISTED_TERMS else "")
            warnings.append(
                f"원문에서 확인 안 된 수치·영문 {len(unverified)}건: {listed} — 받아쓰기 오인식을 바로잡은 것이거나 "
                "모델이 지어낸 것일 수 있으니 원문과 대조하세요."
            )
        stats = SummaryStats(
            sections=total, calls=self._c.calls, boundary=boundary, transcript_chars=len(source), summary_chars=len(text)
        )
        progress(1.0, "요약 완료")
        return SummaryOutcome(text, warnings, stats)

    # ---------- 구간 나누기 ----------

    def _segment(self, transcript: Transcript) -> tuple[list[Section], str, str]:
        sentences = sentences_from_transcript(transcript)
        talks = find_talks([s.text for s in sentences])
        blocks = build_blocks(sentences, talks=talks)
        talk_label = f" · 발표 경계 {len(talks)}개" if talks else ""
        total_chars = sum(b.chars + 1 for b in blocks)
        if total_chars <= self._budget.max_chars or len(blocks) < 2:
            label = f"발표 경계 {len(talks)}개" if talks else "한 구간"
            return split_sections(blocks, [0.0] * len(blocks), self._budget), label, ""
        embeddings = None
        warning = ""
        boundary = "쉼·문장 경계"
        if self._embedder is not None:
            try:
                embeddings = self._embedder.embed([b.text for b in blocks])
                boundary = f"임베딩({self._embedder.model})+쉼"
            except EmbeddingError as exc:
                warning = f"구간 경계: {exc} 쉼·문장 경계로만 나눴습니다. 설정 → 임베딩에서 상태를 확인하세요."
        scores = boundary_scores(blocks, embeddings)
        return split_sections(blocks, scores, self._budget), boundary + talk_label, warning

    # ---------- 구간 정리 ----------

    def _summarize_section(self, section: Section, total: int, title: str | None, speakers: bool) -> SectionNotes:
        prompt = section_prompt(
            text=section.text,
            context=section.context,
            index=section.index,
            total=total,
            fields=section_fields(self._doc_type),
            type_label=type_label(self._doc_type, "ko"),
            title=title,
            language=self._language,
            speakers=speakers,
            talk_speaker=section.speaker,
        )
        schema = section_schema(self._doc_type)
        parse = lambda data: parse_section(data, self._doc_type)  # noqa: E731
        notes = self._ask(prompt, schema, parse, f"구간 {section.index}")
        if notes is None:
            return SectionNotes(title="")
        if is_thin(notes, section.chars, self._budget.max_chars):
            self._c.thin_rechecked += 1
            again = self._ask(thin_recheck_prompt(prompt, len(notes.points)), schema, parse, None)
            if again is not None and len(again.points) > len(notes.points):
                self._c.thin_improved += 1
                notes = again
        source = f"{section.context}\n{section.text}"
        screened = screen_section(notes, source, title)
        self._c.dropped_qa += screened.dropped_qa
        self._c.dropped_facts += screened.dropped_facts
        checked = self._verify_section(screened.notes, source, speakers)
        return replace(checked, speaker=section.speaker or "")

    # ---------- 사실 확인 ----------

    def _verify_section(self, notes: SectionNotes, source: str, speakers: bool) -> SectionNotes:
        claims = section_claims(notes)
        if not claims:
            return notes
        flags = self._verify(claims, source, speakers)
        return mark_section(notes, flags, self._mark) if flags else notes

    def _verify_overview(self, overview: Overview, notes: list[SectionNotes]) -> Overview:
        claims = overview_claims(overview)
        if not claims:
            return overview
        section_flags = [f.claim.text for f in self._c.flags]
        flags = merge_flags(propagated(claims, section_flags), self._verify(claims, _digest(notes, None), False))
        return mark_overview(overview, flags, self._mark) if flags else overview

    def _verify(self, claims, source: str, speakers: bool) -> tuple[Flag, ...]:
        """모델에게 대조시키고 코드가 판정한다. 호출이 실패해도 요약은 계속한다(그 항목은 확인 불가로 센다)."""
        prompt = verify_prompt(source=source, claims=[c.text for c in claims], speakers=speakers)
        self._c.calls += 1
        try:
            data = extract_json(self._llm.complete_json(VERIFY_SYSTEM_PROMPT, prompt, VERIFY_SCHEMA) or "")
        except (LlmError, SchemaError):
            self._c.verify_failed += 1
            data = None
        result = judge(claims, data, source)
        self._c.verify_checked += result.checked
        self._c.verify_unchecked += result.unchecked
        self._c.flags.extend(result.flags)
        return result.flags

    @property
    def _mark(self) -> str:
        return heading("check.mark", self._language)

    # ---------- 개요 ----------

    def _overview(self, notes: list[SectionNotes], title: str | None) -> tuple[Overview | None, str]:
        total = len(notes)
        digest = _digest(notes, None)
        if len(digest) > self._budget.max_chars * 2:
            digest = _digest(notes, DIGEST_POINTS_WHEN_LONG)
        prompt = overview_prompt(
            digest=digest,
            section_count=total,
            key_points=key_point_target(total),
            type_label=type_label(self._doc_type, "ko"),
            title=title,
            language=self._language,
            with_purpose=self._doc_type is DocumentType.INTERVIEW,
        )
        schema = overview_schema(self._doc_type)
        parse = lambda data: parse_overview(data, self._doc_type, total)  # noqa: E731
        overview = self._ask(prompt, schema, parse, "개요")
        if overview is None:
            return None, ""
        gaps = coverage_gaps(overview, total)
        if gaps:
            again = self._ask(coverage_retry_prompt(prompt, gaps), schema, parse, None)
            if again is not None and len(coverage_gaps(again, total)) < len(gaps):
                overview, gaps = again, coverage_gaps(again, total)
        warning = f"핵심 내용이 원문의 {', '.join(gaps)} 구간을 다루지 않습니다(다시 요청한 뒤에도)." if gaps else ""
        return overview, warning

    # ---------- 호출·형식·언어 ----------

    def _ask(self, prompt: str, schema: dict, parse: Callable[[object], T], label: str | None) -> T | None:
        """JSON 을 받아 해석한다. 형식이 어긋나면 한 번 다시 요청하고, 언어가 새면 교정한다.

        label 이 있으면 끝내 형식을 맞추지 못했을 때 실패 목록에 남긴다(재확인 호출은 원래 결과를 쓰므로 남기지 않는다).
        """
        answer = self._call(prompt, schema)
        self._c.answers += 1
        try:
            data = extract_json(answer)
            result = parse(data)
        except SchemaError as exc:
            self._c.schema_retries += 1
            try:
                data = extract_json(self._call(schema_retry_prompt(prompt, str(exc)), schema))
                result = parse(data)
            except SchemaError:
                if label:
                    self._c.schema_failed.append(label)
                return None
        return self._fix_language(prompt, schema, parse, result, data)

    def _fix_language(self, prompt: str, schema: dict, parse: Callable[[object], T], result: T, data: object) -> T:
        check = self._check(result)
        if not check.checked:
            self._c.language_unchecked = True
            return result
        if check.ok:
            return result
        self._c.drifted += 1
        best, best_data, best_check = result, data, check
        for step in LANGUAGE_FIX_STEPS:
            if step == "retry":
                raw = self._call(language_retry_prompt(prompt, self._language, best_check.reason), schema)
            else:
                raw = self._call(language_rewrite_prompt(json.dumps(best_data, ensure_ascii=False), self._language), schema)
            self._c.language_extra += 1
            try:
                candidate_data = extract_json(raw)
                candidate = parse(candidate_data)
            except SchemaError:
                continue
            candidate_check = self._check(candidate)
            if candidate_check.ok:
                return candidate
            if _score(candidate_check) < _score(best_check):
                best, best_data, best_check = candidate, candidate_data, candidate_check
        self._c.language_unresolved.append(best_check.reason)
        return best

    def _check(self, result: SectionNotes | Overview) -> LanguageCheck:
        return check_language("\n".join(result.strings()), self._language)

    def _call(self, prompt: str, schema: dict) -> str:
        self._c.calls += 1
        return self._llm.complete_json(system_prompt(self._language), prompt, schema) or ""

    # ---------- 경고 ----------

    def _unverified(
        self, sections: list[Section], notes: list[SectionNotes], overview: Overview | None, source: str
    ) -> list[str]:
        found: list[str] = []
        for section, note in zip(sections, notes):
            for term in unverified_terms(note.strings(), f"{section.context}\n{section.text}", self._language):
                if term not in found:
                    found.append(term)
        if overview is not None:
            for term in unverified_terms(overview.strings(), source, self._language):
                if term not in found:
                    found.append(term)
        return found

    def _warnings(self) -> list[str]:
        c, name = self._c, language_name(self._language)
        out: list[str] = []
        if c.schema_retries:
            out.append(f"구조화 출력 형식이 어긋나 다시 요청한 응답 {c.schema_retries}건.")
        if c.schema_failed:
            out.append(
                f"정리 실패 {len(c.schema_failed)}건({', '.join(c.schema_failed)}): 다시 요청해도 형식을 맞추지 못해 비워 두었습니다. "
                "다른 모델로 다시 요약해 보세요."
            )
        if c.language_unchecked:
            out.append(f"요약 언어 '{self._language}' 는 판정 규칙이 없어 언어 검사를 하지 못했습니다(확인 불가).")
        if c.drifted:
            out.append(
                f"요약 언어 교정: 응답 {c.answers}건 중 {c.drifted}건이 {name}가 아닌 글을 섞어 "
                f"고쳐 쓰게 했습니다(추가 호출 {c.language_extra}건)."
            )
        if c.language_unresolved:
            out.append(
                f"요약 언어 교정 실패 {len(c.language_unresolved)}건: {c.language_unresolved[-1]} "
                "다른 모델을 쓰거나 다시 요약해 보세요."
            )
        if c.thin_rechecked:
            out.append(f"요점이 적은 긴 구간 재확인 {c.thin_rechecked}건(요점이 늘어난 구간 {c.thin_improved}건).")
        total = c.verify_checked + c.verify_unchecked
        if c.flags:
            listed = "; ".join(f"'{_excerpt(f.claim.text)}' — {f.reason}" for f in c.flags[:MAX_LISTED_FLAGS])
            more = f" 외 {len(c.flags) - MAX_LISTED_FLAGS}건" if len(c.flags) > MAX_LISTED_FLAGS else ""
            out.append(
                f"사실 확인: 항목 {total}개 중 {len(c.flags)}개가 원문과 다르거나 근거를 찾지 못해 "
                f"'{heading('check.mark', self._language)}' 표시를 붙였습니다 — {listed}{more}. 원문과 대조하세요."
            )
        if c.verify_unchecked:
            out.append(
                f"사실 확인 불가: 항목 {c.verify_unchecked}개는 대조 결과를 받지 못했습니다"
                f"(호출 실패·형식 오류 {c.verify_failed}건). 숫자만 코드로 대조했습니다."
            )
        if c.dropped_qa or c.dropped_facts:
            out.append(
                f"원문 대조로 질의응답 {c.dropped_qa}건, 수치 항목 {c.dropped_facts}건을 뺐습니다"
                "(원문에 없는 질문·숫자, 숫자 없는 항목, 날짜만·요점과 같은 수치)."
            )
        return out


def _digest(notes: list[SectionNotes], points_limit: int | None) -> str:
    lines: list[str] = []
    for i, note in enumerate(notes, start=1):
        lines.append(f"[구간 {i}] {note.title or '(정리 실패)'}")
        points = note.points if points_limit is None else note.points[:points_limit]
        lines += [f"- {p}" for p in points]
    return "\n".join(lines)


def _excerpt(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= FLAG_EXCERPT_CHARS else text[:FLAG_EXCERPT_CHARS] + "…"


def _score(check: LanguageCheck) -> tuple[float, float]:
    """낮을수록 좋다: 다른 언어 비율이 낮고, 주 문자 비율이 높은 쪽."""
    return (check.foreign_ratio, -check.main_ratio)
