"""발음 맞추기: 받아쓴 원문에서 용어집 표기와 읽기가 비슷한 틀린 표기를 찾아 바른 표기로 바꾼다.

사람이 틀린 표기를 하나하나 적지 않아도 되게 하는 것이 목적이다("채치 EPT", "최치 pt는" → "ChatGPT", "ChatGPT는").
오탐을 줄이려고 아래 경우만 자동으로 바꾸고, 나머지는 교정 후보(사람이 고름)로 남긴다.

- 한글·영문이 섞인 표기: 읽기의 자모 거리 비율이 MIXED_MAX_RATIO 이하("채치 GPT", "최치 pt").
  지시어·부사("이 AI", "그 API", "또 LLM")가 섞이면 바꾸지 않는다.
- 한글만인 표기: 음절 수가 같고 한 음절에서 자모 하나만 다를 때("부산 데이터 위커" → "부산데이터위크").
  4음절 이상이면 두 음절까지 각각 자모 하나씩 달라도 맞춘다(첫소리는 같아야 한다, "채치피티" → "ChatGPT").
  영문 용어는 읽기가 4음절 이상일 때만 맞춘다("마이크"가 MICE(마이스)로 바뀌지 않게).
- 영문만인 표기는 바꾸지 않는다(받아쓰기는 들은 약어를 그대로 적는 일이 많아 "CPU"를 "GPU"로 바꿀 위험이 크다).
- 읽기가 용어집 읽기와 똑같은 표기("챗GPT", "오픈AI", "엔비디아")는 맞는 표기로 보고 그대로 둔다.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, replace

from .glossary import GlossaryTerm, read_text
from .models import Transcript

MIXED_MAX_RATIO = 0.34
PREFIX_MAX_RATIO = 0.5  # 영문이 이미 바른 용어일 때 앞 한글과 용어 읽기 앞부분의 자모 거리 비율
MAX_SPAN_WORDS = 3
MIN_READING_SYLLABLES = 3
MIN_LATIN_TERM_SYLLABLES_FOR_HANGUL = 4
MIN_SYLLABLES_FOR_TWO_DIFFS = 4  # 이 음절 수 이상이면 두 음절이 달라도 맞춘다

_HANGUL = re.compile(r"[가-힣]")
_LATIN = re.compile(r"[A-Za-z]")
_WORD = re.compile(r"\S+")
_EDGE = re.compile(r"^([^가-힣A-Za-z0-9]*)(.*?)([^가-힣A-Za-z0-9]*)$")
_INNER_PUNCT = re.compile(r"[^가-힣A-Za-z0-9]")
_DIGIT = re.compile(r"\d")
_LATIN_RUN = re.compile(r"[A-Za-z]+")
_HANGUL_ONLY = re.compile(r"[가-힣]+")
_HANGUL_THEN_LATIN = re.compile(r"([가-힣]+)([A-Za-z]+)")
PARTICLES = tuple(sorted((
    "은", "는", "이", "가", "을", "를", "의", "에", "로", "와", "과", "도", "만", "에서", "으로", "에게", "까지", "부터",
    "처럼", "보다", "이라는", "라는", "에서는", "으로는", "이나", "나", "께서", "이고", "이며", "에는", "에도", "이죠",
    "입니다", "이에요", "예요", "랑", "이랑", "하고",
), key=len, reverse=True))
_PARTICLE_SET = set(PARTICLES)
# 표기 앞에 붙어 다른 말처럼 읽힐 수 있는 지시어·부사·접속어(한글·영문 혼합 비교에서 이 낱말이 들어가면 바꾸지 않는다)
_STOP_WORDS = {
    "이", "그", "저", "이런", "그런", "저런", "이번", "및", "또", "더", "등", "그리고", "바로", "이제", "우리", "저희",
    "제", "내", "새", "한", "두", "세", "각", "총", "약", "전", "후", "그냥", "다", "좀", "잘", "왜", "뭐",
}


@dataclass(frozen=True)
class AutoCorrection:
    wrong: str
    right: str
    count: int


@dataclass(frozen=True)
class AutoCorrectResult:
    transcript: Transcript
    corrections: tuple[AutoCorrection, ...]

    @property
    def total(self) -> int:
        return sum(c.count for c in self.corrections)


@dataclass(frozen=True)
class _Word:
    start: int
    end: int
    lead: str
    core: str
    trail: str


class _Matcher:
    def __init__(self, glossary: tuple[GlossaryTerm, ...], lone_words: set[str] = frozenset()):
        # lone_words: 원문에서 늘 영문 낱말 바로 앞에만 나오는 한글 낱말("채치 GPT"의 채치). 따로 쓰이는 낱말("오늘")은
        # 실제 낱말이라 뒤 영문 용어와 묶어 바꾸지 않는다.
        self.lone_words = lone_words
        self.latin_forms = {t.term.replace(" ", "").casefold() for t in glossary if _LATIN.search(t.term)}
        self.all_readings: list[tuple[str, str]] = [(r, t.term) for t in glossary for r in t.readings]
        self.readings: set[str] = set()
        self.mixed: list[tuple[list[int | str], str]] = []
        self.hangul_by_len: dict[int, list[tuple[str, str]]] = {}
        for term in glossary:
            for reading in term.readings:
                if len(reading) < MIN_READING_SYLLABLES:
                    continue
                self.readings.add(reading)
                self.mixed.append((_jamo_seq(reading), term.term))
                if term.hangul_only or len(reading) >= MIN_LATIN_TERM_SYLLABLES_FOR_HANGUL:
                    self.hangul_by_len.setdefault(len(reading), []).append((reading, term.term))
            if term.hangul_only:
                self.readings.add(term.term.replace(" ", ""))

    def match(self, compact: str, words: list[str]) -> tuple[str | None, bool]:
        """(바꿀 표기, 이미 맞는 표기인가). 바꿀 것이 없으면 (None, False)."""
        has_latin = bool(_LATIN.search(compact))
        has_hangul = bool(_HANGUL.search(compact))
        if not has_hangul:
            return None, False  # 영문만인 표기는 바꾸지 않는다
        if any(w in _STOP_WORDS or w in _PARTICLE_SET for w in words):
            return None, False  # 지시어·부사·조사만인 낱말이 섞이면 다른 말과 붙여 읽힌다
        if not has_latin:
            if compact in self.readings:
                return None, True
            return self._match_hangul(compact), False
        reading = read_text(compact) or ""
        if reading in self.readings:
            return None, True
        glued = _HANGUL_THEN_LATIN.fullmatch(compact)
        if glued and glued.group(2).casefold() in self.latin_forms:
            # 영문 부분은 이미 바른 용어("채치 GPT"의 GPT): 앞 한글이 용어 읽기의 앞부분(챗)과 비슷할 때만 맞춘다
            prefix = glued.group(1)
            if len(words) > 1 and prefix not in self.lone_words:
                return None, False
            return self._match_prefix(prefix, read_text(glued.group(2)) or ""), False
        if any(run.casefold() in self.latin_forms for run in _LATIN_RUN.findall(compact)):
            return None, False  # 'AI계', '오픈 AI들'처럼 바른 용어 뒤에 한글이 붙은 표기
        return self._match_mixed(reading), False

    def _match_prefix(self, prefix: str, tail_reading: str) -> str | None:
        best: tuple[float, str] | None = None
        for reading, term in self.all_readings:
            if not tail_reading or not reading.endswith(tail_reading) or reading == tail_reading:
                continue
            head = reading[: -len(tail_reading)]
            if _jamo(prefix[0]) is None or _jamo(head[0]) is None or _jamo(prefix[0])[0] != _jamo(head[0])[0]:
                continue  # 첫소리가 다르면 다른 말
            a, b = _jamo_seq(prefix), _jamo_seq(head)
            ratio = _levenshtein(a, b) / max(len(a), len(b))
            if ratio <= PREFIX_MAX_RATIO and (best is None or ratio < best[0]):
                best = (ratio, term)
        return best[1] if best else None

    def _match_hangul(self, compact: str) -> str | None:
        for reading, term in self.hangul_by_len.get(len(compact), ()):
            diffs = [(a, b) for a, b in zip(compact, reading) if a != b]
            if not diffs or any(_syllable_distance(a, b) != 1 for a, b in diffs):
                continue
            if len(diffs) == 1:
                return term
            # 긴 용어는 두 음절까지(각 자모 하나) 달라도 맞춘다("채치피티" → ChatGPT). 첫소리는 같아야 한다.
            if (len(diffs) == 2 and len(compact) >= MIN_SYLLABLES_FOR_TWO_DIFFS
                    and _jamo(compact[0])[0] == _jamo(reading[0])[0]):
                return term
        return None

    def _match_mixed(self, reading: str) -> str | None:
        if len(reading) < MIN_READING_SYLLABLES:
            return None
        seq = _jamo_seq(reading)
        best: tuple[float, str] | None = None
        for target, term in self.mixed:
            if abs(len(seq) - len(target)) > len(target) * MIXED_MAX_RATIO:
                continue
            ratio = _levenshtein(seq, target) / max(len(seq), len(target))
            if 0 < ratio <= MIXED_MAX_RATIO and (best is None or ratio < best[0]):
                best = (ratio, term)
        return best[1] if best else None


def auto_correct(transcript: Transcript, glossary: tuple[GlossaryTerm, ...]) -> AutoCorrectResult:
    matcher = _Matcher(glossary, _lone_words(transcript))
    counts: Counter[tuple[str, str]] = Counter()
    segments = []
    for segment in transcript.segments:
        text = correct_text(segment.text, matcher, counts)
        segments.append(segment if text == segment.text else replace(segment, text=text))
    corrections = tuple(
        AutoCorrection(wrong, right, n) for (wrong, right), n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    )
    if not corrections:
        return AutoCorrectResult(transcript, ())
    return AutoCorrectResult(replace(transcript, segments=tuple(segments)), corrections)


def _lone_words(transcript: Transcript) -> set[str]:
    """원문에서 나올 때마다 바로 뒤에 영문 낱말이 오는 한글 낱말."""
    seen: Counter[str] = Counter()
    before_latin: Counter[str] = Counter()
    for segment in transcript.segments:
        words = [_split_word(m) for m in _WORD.finditer(segment.text)]
        for i, word in enumerate(words):
            if not _HANGUL_ONLY.fullmatch(word.core):
                continue
            seen[word.core] += 1
            nxt = words[i + 1] if i + 1 < len(words) else None
            if nxt and not word.trail and not nxt.lead and nxt.core[:1].isascii() and nxt.core[:1].isalpha():
                before_latin[word.core] += 1
    return {w for w, n in seen.items() if before_latin[w] == n}


def correct_text(text: str, matcher: _Matcher, counts: Counter[tuple[str, str]]) -> str:
    words = [_split_word(m) for m in _WORD.finditer(text)]
    out: list[str] = []
    cursor = 0
    i = 0
    while i < len(words):
        step, piece = 1, None
        for n in range(min(MAX_SPAN_WORDS, len(words) - i), 0, -1):
            span = words[i : i + n]
            if any(_INNER_PUNCT.search(w.core) or _DIGIT.search(w.core) for w in span):
                continue  # 숫자가 든 표기('A4 용지', 'GPT-5')는 읽기가 달라 맞추지 않는다
            if any(w.trail for w in span[:-1]) or any(w.lead for w in span[1:]):
                continue  # 문장부호를 사이에 둔 낱말은 이어 보지 않는다
            body, particle = _strip_particle(span[-1].core)
            cores = [w.core for w in span[:-1]] + [body]
            compact = "".join(cores)
            right, valid = matcher.match(compact, cores)
            if valid:
                step = n
                break
            if right:
                counts[(" ".join(cores), right)] += 1
                piece = (span[0].start, span[-1].end, f"{span[0].lead}{right}{particle}{span[-1].trail}")
                step = n
                break
        if piece:
            start, end, new = piece
            out.append(text[cursor:start])
            out.append(new)
            cursor = end
        i += step
    out.append(text[cursor:])
    return "".join(out)


def _split_word(m: re.Match[str]) -> _Word:
    lead, core, trail = _EDGE.match(m.group(0)).groups()
    return _Word(m.start(), m.end(), lead, core, trail)


def _strip_particle(core: str) -> tuple[str, str]:
    for particle in PARTICLES:
        if not core.endswith(particle) or len(core) == len(particle):
            continue
        body = core[: -len(particle)]
        if _LATIN.search(body[-1]) or len(body) >= 2:
            return body, particle
    return core, ""


# ---------- 자모 ----------


def _jamo(ch: str) -> tuple[int, int, int] | None:
    code = ord(ch) - 0xAC00
    if not 0 <= code < 11172:
        return None
    return (code // 588, (code % 588) // 28, code % 28)


def _jamo_seq(text: str) -> list[int | str]:
    out: list[int | str] = []
    for ch in text:
        j = _jamo(ch)
        if j is None:
            out.append(ch)
            continue
        out += [j[0], 100 + j[1]]
        if j[2]:
            out.append(200 + j[2])
    return out


def _syllable_distance(a: str, b: str) -> int:
    ja, jb = _jamo(a), _jamo(b)
    if ja is None or jb is None:
        return 3
    return sum(x != y for x, y in zip(ja, jb))


def _levenshtein(a: list, b: list) -> int:
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]
