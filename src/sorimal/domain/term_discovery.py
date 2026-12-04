"""용어 찾기: 용어집에 없는 말이 여러 모양으로 틀리게 받아써진 곳을 찾아 묶고, LLM 이 낸 답을 발음으로 검증한다.

받아쓰기는 모르는 고유명사·외래어("ChatGPT")를 들을 때마다 다르게 적는다("최치 pt", "채치 EPT", "채치피티").
낱말 하나씩 LLM 에 물으면 잘 못 맞히고 엉뚱하게 고치지만(실측 6곳 중 1곳), 같은 말의 여러 표기를 한데 묶어
물으면 맞힌다(실측 6곳 모두). 그래서 이 모듈은 아래만 한다. LLM 호출은 응용 계층이 한다.

1. 의심 표기(씨앗)를 찾는다: 한글 조각 + 영문 조각("최치 pt", "채취PT"). 한글 조각은 원문에서 늘 영문 앞에만
   나오고 조사가 붙지 않은 낱말이며, 영문 조각은 용어집에 있는 바른 용어("AI")가 아니다.
2. 씨앗과 발음(자모)이 아주 가까운 한글 표기("채치피티")를 같은 묶음에 넣는다.
   첫소리는 같아야 한다.
3. 서로 다른 표기가 MIN_SPELLINGS 개 이상인 묶음만 남긴다(한 번만 나온 낯선 표기는 오류인지 알 수 없다).
4. LLM 이 낸 원래 말은 각 표기와 첫소리가 같고 발음이 가까울 때만 받아들인다(LLM 은 후보만 내고, 확정은 규칙이 한다).
"""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass

from .autocorrect import _STOP_WORDS, _WORD, _jamo_seq, _levenshtein, _lone_words, _split_word, _strip_particle
from .corrections import CorrectionRule, make_rule
from .errors import DomainError
from .glossary import GlossaryTerm, read_text
from .models import Transcript

LINK_MAX_RATIO = 0.25  # 같은 묶음으로 볼 표기끼리의 자모 거리 비율
VERIFY_MAX_RATIO = 0.45  # LLM 이 낸 말과 표기의 자모 거리 비율 상한("최치PD"↔ChatGPT 0.44)
MIN_SPELLINGS = 2
MIN_SYLLABLES = 3  # 읽기가 이보다 짧은 표기는 다른 말과 쉽게 겹친다
MAX_GROUPS = 6  # 묶음마다 LLM 을 한 번 부르므로 상한을 둔다
MAX_SPELLINGS = 8
MAX_TERM_CHARS = 40
CONTEXT_CHARS = 60

# LLM 응답 형식: 원래 말, 받아쓰기 오류가 아니면 빈 문자열
TERM_SCHEMA = {"type": "object", "properties": {"term": {"type": "string"}}, "required": ["term"]}

_HANGUL_WORD = re.compile(r"[가-힣]+")
_LATIN_WORD = re.compile(r"[A-Za-z]+")
_GLUED = re.compile(r"([가-힣]+)([A-Za-z]+)")


@dataclass(frozen=True)
class Spelling:
    text: str
    count: int
    context: str  # 처음 나온 곳의 앞뒤 글


@dataclass(frozen=True)
class SuspectGroup:
    spellings: tuple[Spelling, ...]

    @property
    def total(self) -> int:
        return sum(s.count for s in self.spellings)


@dataclass
class _Found:
    count: int
    context: str
    seq: list[int | str]


def find_suspect_groups(transcript: Transcript, glossary: tuple[GlossaryTerm, ...]) -> tuple[SuspectGroup, ...]:
    known_latin = {t.term.replace(" ", "").casefold() for t in glossary if _LATIN_WORD.search(t.term)}
    known_readings = {r for t in glossary for r in t.readings}
    seeds, spans = _collect(transcript, known_latin, known_readings)
    if not seeds:
        return ()

    # 씨앗끼리 가까우면 한 묶음(합집합-찾기)
    keys = list(seeds)
    parent = {k: k for k in keys}

    def root(k: str) -> str:
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            if _close(seeds[a].seq, seeds[b].seq, LINK_MAX_RATIO):
                parent[root(a)] = root(b)
    members: dict[str, dict[str, _Found]] = {}
    for k in keys:
        members.setdefault(root(k), {})[k] = seeds[k]

    # 한글 표기는 가장 가까운 씨앗의 묶음에 넣는다
    for text, found in spans.items():
        best: tuple[float, str] | None = None
        for k in keys:
            if not _close(found.seq, seeds[k].seq, LINK_MAX_RATIO):
                continue
            ratio = _ratio(found.seq, seeds[k].seq)
            if best is None or ratio < best[0]:
                best = (ratio, k)
        if best:
            members[root(best[1])][text] = found

    groups = []
    for found_by_text in members.values():
        distinct = {_key(t) for t in found_by_text}
        if len(distinct) < MIN_SPELLINGS:
            continue
        ordered = sorted(found_by_text.items(), key=lambda kv: (-kv[1].count, kv[0]))[:MAX_SPELLINGS]
        groups.append(SuspectGroup(tuple(Spelling(t, f.count, f.context) for t, f in ordered)))
    groups.sort(key=lambda g: (-g.total, g.spellings[0].text))
    return tuple(groups[:MAX_GROUPS])


def parse_term(raw: str, group: SuspectGroup) -> str | None:
    """LLM 응답에서 원래 말을 꺼낸다. {"term": "..."} 또는 표기별 대응({"최치 pt": "ChatGPT", ...})을 받는다.
    맞는 표기라 답했거나(null) 알아볼 수 없으면 None."""
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    if "term" in data:
        value = data["term"]
    else:
        spellings = {s.text for s in group.spellings}
        if not data or not set(data) <= spellings:
            return None
        values = [v for v in data.values() if isinstance(v, str) and v.strip()]
        value = Counter(values).most_common(1)[0][0] if values else None
    if not isinstance(value, str):
        return None
    term = " ".join(value.split())
    if not term or len(term) > MAX_TERM_CHARS or term.lower() in {"null", "none"}:
        return None
    return term


def verified_rules(group: SuspectGroup, term: str) -> tuple[tuple[CorrectionRule, ...], int]:
    """(받아들인 표기의 교정 규칙, 받아들이지 않은 표기 수)."""
    reading = read_text(term)
    if not reading:
        return (), len(group.spellings)
    by_key: Counter[str] = Counter()
    for spelling in group.spellings:
        by_key[_key(spelling.text)] += spelling.count
    if _key(term) in by_key and by_key[_key(term)] < max(by_key.values()):
        # LLM 이 묶음 안의 덜 나온 표기를 답으로 골랐다: 더 많이 나온 표기를 그쪽으로 바꾸면 맞는 표기를 망칠 수 있다
        # (실측: "○○K" 2회, "○○케이션" 1회 묶음에 "○○케이션"이라 답함).
        return (), len(group.spellings)
    target = _jamo_seq(reading.replace(" ", ""))
    rules: list[CorrectionRule] = []
    rejected = 0
    for spelling in group.spellings:
        if _key(spelling.text) == _key(term):
            continue
        seq = _reading_seq(spelling.text)
        if seq is None or seq[0] != target[0] or _ratio(seq, target) > VERIFY_MAX_RATIO:
            rejected += 1
            continue
        try:
            rules.append(make_rule(spelling.text, term))
        except DomainError:
            rejected += 1
    return tuple(rules), rejected


# ---------- 내부 ----------


def _collect(transcript: Transcript, known_latin: set[str], known_readings: set[str]):
    lone = _lone_words(transcript)
    seeds: dict[str, _Found] = {}
    spans: dict[str, _Found] = {}

    def add(store: dict[str, _Found], text: str, segment_text: str, start: int, end: int) -> None:
        if text in store:
            store[text].count += 1
            return
        seq = _reading_seq(text)
        if seq is None:
            return
        context = segment_text[max(0, start - CONTEXT_CHARS) : end + CONTEXT_CHARS].strip()
        store[text] = _Found(1, context, seq)

    for segment in transcript.segments:
        words = [_split_word(m) for m in _WORD.finditer(segment.text)]
        for i, word in enumerate(words):
            core = word.core
            # 씨앗 1: "최치 pt"(늘 영문 앞에만 나오는 한글 낱말 + 모르는 영문)
            if (
                _HANGUL_WORD.fullmatch(core)
                and core in lone
                and core not in _STOP_WORDS
                and not _strip_particle(core)[1]
                and not word.trail
                and i + 1 < len(words)
                and not words[i + 1].lead
            ):
                latin, _ = _strip_particle(words[i + 1].core)
                if _LATIN_WORD.fullmatch(latin) and latin.casefold() not in known_latin:
                    text = f"{core} {latin}"
                    if _seed_ok(text, known_readings):
                        add(seeds, text, segment.text, word.start, words[i + 1].end)
            # 씨앗 2: "채취PT"(한글과 모르는 영문이 붙은 낱말)
            body, _ = _strip_particle(core)
            glued = _GLUED.fullmatch(body)
            if glued and glued.group(2).casefold() not in known_latin and _seed_ok(body, known_readings):
                add(seeds, body, segment.text, word.start, word.end)
            # 묶음 후보: 한글만인 1~2낱말 표기("채치피티", "채취 피트")
            for n in (1, 2):
                span = words[i : i + n]
                if len(span) < n or span[0].core in _STOP_WORDS:
                    continue
                if any(w.trail for w in span[:-1]) or any(w.lead for w in span[1:]):
                    continue
                last, _ = _strip_particle(span[-1].core)
                cores = [w.core for w in span[:-1]] + [last]
                if not all(_HANGUL_WORD.fullmatch(c) for c in cores):
                    continue
                if any(c in _STOP_WORDS for c in cores):
                    continue
                compact = "".join(cores)
                if len(compact) < MIN_SYLLABLES or compact in known_readings:
                    continue
                add(spans, " ".join(cores), segment.text, span[0].start, span[-1].end)
    return seeds, spans


def _seed_ok(text: str, known_readings: set[str]) -> bool:
    reading = read_text(text)
    if not reading:
        return False
    compact = reading.replace(" ", "")
    return len(compact) >= MIN_SYLLABLES and compact not in known_readings


def _reading_seq(text: str) -> list[int | str] | None:
    reading = read_text(text)
    if not reading:
        return None
    return _jamo_seq(reading.replace(" ", ""))


def _ratio(a: list, b: list) -> float:
    return _levenshtein(a, b) / max(len(a), len(b), 1)


def _close(a: list, b: list, limit: float) -> bool:
    """첫소리가 같고 자모 거리 비율이 limit 이하인가."""
    if a[:1] != b[:1] or abs(len(a) - len(b)) > limit * max(len(a), len(b)):
        return False  # 길이 차이만으로도 상한을 넘으면 계산하지 않는다
    return _ratio(a, b) <= limit


def _key(text: str) -> str:
    return re.sub(r"\s+", "", text).casefold()
