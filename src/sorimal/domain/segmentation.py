"""받아쓴 원문을 주제 흐름에 맞춰 구간으로 나누는 규칙.

1. 받아쓰기 조각을 문장 단위로 모으고, 문장을 약 300자 묶음(block)으로 묶는다. 경계는 묶음 사이에만 생긴다.
   → 문장을 중간에서 자르지 않는다.
2. 묶음 사이마다 경계 점수를 매긴다.
   - 임베딩이 있으면 앞뒤 창(window)의 의미 유사도가 얼마나 깊게 떨어지는지(TextTiling 깊이 점수)
   - 받아쓰기 쉼(앞 문장 끝 ~ 다음 문장 시작)이 길수록 가산
3. 구간 길이가 상한을 넘으면 점수가 가장 높은 경계에서 재귀로 나눈다. 양쪽 모두 하한 이상이 되는 경계만 고른다.
4. 하한보다 짧은 구간은 이웃과 합친다. 각 구간에는 앞 구간 끝 문장 1~2개를 '앞 맥락'으로 붙인다.
5. 행사 녹음에서 발표(사회자 소개 ~ 감사 인사)를 찾으면 그 시작·끝은 반드시 구간 경계가 되고,
   나누기·합치기는 발표 안에서만 한다(두 발표가 한 구간에 섞이지 않게). → domain.talks
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .models import Transcript
from .talks import Talk, has_intro

BLOCK_TARGET_CHARS = 300  # 묶음 크기. 임베딩 호출 수와 경계 정밀도의 절충(약 1분 분량의 말)
LONG_PAUSE_SECONDS = 2.0  # 이만큼 쉬면 묶음을 새로 시작한다
SPLIT_SEGMENT_CHARS = 300  # 받아쓰기 조각이 이보다 길면 문장으로 나눈다
MAX_SENTENCE_CHARS = 600  # 문장 부호 없이 이어진 글은 이 길이로 끊는다
CONTEXT_MAX_CHARS = 300
PAUSE_WEIGHT = 0.5  # 10초 이상 쉬면 최대 0.5 가산 (임베딩 깊이 점수는 0~1 로 정규화)
PAUSE_FULL_SECONDS = 10.0
BALANCE_WEIGHT = 0.15  # 점수가 비슷하면 가운데에 가까운 경계를 고른다
EMBED_WINDOW = 3

# 모델 입력 한도에서 구간 길이를 계산할 때 쓰는 값
OUTPUT_RESERVE_TOKENS = 2048
PROMPT_RESERVE_TOKENS = 800
CHARS_PER_TOKEN = 1.2  # 보수적으로 잡은 값(한국어 실측 약 1.75자/토큰)
MIN_SECTION_LIMIT = 1000
DEFAULT_MIN_SECTION_CHARS = 800

_SENTENCE_END = re.compile(r"(?<=[.!?。？！])\s+")


@dataclass(frozen=True)
class Sentence:
    text: str
    pause_before: float | None  # 앞 문장과의 쉼(초). 시간 정보가 없으면 None


@dataclass(frozen=True)
class Block:
    sentences: tuple[str, ...]
    pause_before: float | None
    hard_start: bool = False  # 발표 시작·끝 경계: 여기서 반드시 구간이 나뉜다
    speaker: str | None = None  # 발표 안의 묶음이면 발표자('최민호 교수')

    @property
    def text(self) -> str:
        return " ".join(self.sentences)

    @property
    def chars(self) -> int:
        return len(self.text)


@dataclass(frozen=True)
class Section:
    index: int  # 1부터
    text: str
    context: str  # 앞 구간 끝 문장(참고용). 첫 구간은 빈 문자열
    speaker: str | None = None  # 발표 구간이면 발표자

    @property
    def chars(self) -> int:
        return len(self.text)


@dataclass(frozen=True)
class SectionBudget:
    max_chars: int
    min_chars: int


def section_budget(quality_chars: int, num_ctx: int | None = None) -> SectionBudget:
    """구간 길이 상한·하한. 품질 상한(설정)과 모델 입력 한도(num_ctx) 중 작은 쪽을 쓴다."""
    limit = quality_chars
    if num_ctx:
        limit = min(limit, int((num_ctx - OUTPUT_RESERVE_TOKENS - PROMPT_RESERVE_TOKENS) * CHARS_PER_TOKEN))
    limit = max(limit, MIN_SECTION_LIMIT)
    return SectionBudget(max_chars=limit, min_chars=min(DEFAULT_MIN_SECTION_CHARS, limit // 3))


# ---------- 1. 문장과 묶음 ----------


def sentences_from_transcript(transcript: Transcript) -> list[Sentence]:
    out: list[Sentence] = []
    prev_end: float | None = None
    prev_speaker: str | None = None
    timed = any(s.end > 0 for s in transcript.segments)
    for seg in transcript.segments:
        text = seg.text.strip()
        if not text:
            continue
        if seg.speaker and seg.speaker != prev_speaker:
            text = f"[{seg.speaker}] {text}"
        prev_speaker = seg.speaker or prev_speaker
        pause = max(0.0, seg.start - prev_end) if (timed and prev_end is not None) else None
        # 긴 조각과 발표자 소개가 든 조각은 문장으로 나눈다(소개 문장에서 발표 경계를 정확히 긋기 위해)
        pieces = _split_sentences(text) if len(text) > SPLIT_SEGMENT_CHARS or has_intro(text) else [text]
        for i, piece in enumerate(pieces):
            out.append(Sentence(piece, pause if i == 0 else (0.0 if timed else None)))
        prev_end = seg.end if timed else None
    return out


def _split_sentences(text: str) -> list[str]:
    out: list[str] = []
    for sentence in _SENTENCE_END.split(text):
        sentence = sentence.strip()
        while len(sentence) > MAX_SENTENCE_CHARS:
            out.append(sentence[:MAX_SENTENCE_CHARS])
            sentence = sentence[MAX_SENTENCE_CHARS:].strip()
        if sentence:
            out.append(sentence)
    return out


def build_blocks(
    sentences: list[Sentence], target_chars: int = BLOCK_TARGET_CHARS, talks: list[Talk] | tuple[Talk, ...] = ()
) -> list[Block]:
    speaker_at = _speakers(len(sentences), talks)
    hard = {t.start for t in talks} | {t.end for t in talks if t.end < len(sentences)}
    blocks: list[Block] = []
    current: list[str] = []
    size = 0
    pause_before: float | None = None
    starts_hard = False
    for i, sentence in enumerate(sentences):
        long_pause = sentence.pause_before is not None and sentence.pause_before >= LONG_PAUSE_SECONDS
        boundary = i in hard
        if current and (boundary or size >= target_chars or (long_pause and size >= target_chars // 3)):
            blocks.append(Block(tuple(current), pause_before, starts_hard, speaker_at[i - len(current)]))
            current, size = [], 0
        if not current:
            pause_before = sentence.pause_before
            starts_hard = boundary
        current.append(sentence.text)
        size += len(sentence.text) + 1
    if current:
        blocks.append(Block(tuple(current), pause_before, starts_hard, speaker_at[len(sentences) - len(current)]))
    return blocks


def _speakers(count: int, talks) -> list[str | None]:
    out: list[str | None] = [None] * count
    for talk in talks:
        for i in range(talk.start, min(talk.end, count)):
            out[i] = talk.speaker
    return out


# ---------- 2. 경계 점수 ----------


def boundary_scores(blocks: list[Block], embeddings: list[list[float]] | None) -> list[float]:
    """scores[i] = 묶음 i 앞(i-1 과 i 사이) 경계의 점수. scores[0] 은 쓰지 않는다(0)."""
    n = len(blocks)
    scores = [0.0] * n
    if n < 2:
        return scores
    if embeddings is not None:
        if len(embeddings) != n:
            raise ValueError(f"임베딩 수({len(embeddings)})가 묶음 수({n})와 다릅니다.")
        depth = _depth_scores(embeddings)
        top = max(depth[1:]) or 1.0
        for i in range(1, n):
            scores[i] = depth[i] / top
    for i in range(1, n):
        pause = blocks[i].pause_before
        if pause:
            scores[i] += min(pause / PAUSE_FULL_SECONDS, 1.0) * PAUSE_WEIGHT
    return scores


def _depth_scores(embeddings: list[list[float]]) -> list[float]:
    n = len(embeddings)
    sims = [0.0] * n
    for i in range(1, n):
        left = _mean(embeddings[max(0, i - EMBED_WINDOW) : i])
        right = _mean(embeddings[i : i + EMBED_WINDOW])
        sims[i] = _cosine(left, right)
    depth = [0.0] * n
    for i in range(1, n):
        left_peak = sims[i]
        j = i - 1
        while j >= 1 and sims[j] >= left_peak:
            left_peak = sims[j]
            j -= 1
        right_peak = sims[i]
        j = i + 1
        while j < n and sims[j] >= right_peak:
            right_peak = sims[j]
            j += 1
        depth[i] = (left_peak - sims[i]) + (right_peak - sims[i])
    return depth


def _mean(vectors: list[list[float]]) -> list[float]:
    size = len(vectors[0])
    return [sum(v[k] for v in vectors) / len(vectors) for k in range(size)]


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


# ---------- 3·4. 나누기 ----------


def split_sections(blocks: list[Block], scores: list[float], budget: SectionBudget) -> list[Section]:
    if not blocks:
        return []
    if len(scores) != len(blocks):
        raise ValueError("경계 점수 수가 묶음 수와 다릅니다.")
    prefix = [0]
    for block in blocks:
        prefix.append(prefix[-1] + block.chars + 1)
    ranges: list[tuple[int, int]] = []
    for lo, hi in _hard_parts(blocks):  # 발표 경계에서 먼저 나누고, 나누기·합치기는 그 안에서만 한다
        ranges += _merge_small(_split_range(lo, hi, prefix, scores, budget), prefix, budget)
    sections: list[Section] = []
    for k, (lo, hi) in enumerate(ranges, start=1):
        text = "\n".join(b.text for b in blocks[lo:hi])
        context = _context(blocks[ranges[k - 2][0] : ranges[k - 2][1]]) if k > 1 else ""
        sections.append(Section(index=k, text=text, context=context, speaker=blocks[lo].speaker))
    return sections


def _hard_parts(blocks: list[Block]) -> list[tuple[int, int]]:
    cuts = [0] + [i for i, b in enumerate(blocks) if b.hard_start and i > 0] + [len(blocks)]
    return [(lo, hi) for lo, hi in zip(cuts, cuts[1:]) if hi > lo]


def _size(lo: int, hi: int, prefix: list[int]) -> int:
    return prefix[hi] - prefix[lo]


def _split_range(lo: int, hi: int, prefix: list[int], scores: list[float], budget: SectionBudget) -> list[tuple[int, int]]:
    total = _size(lo, hi, prefix)
    if total <= budget.max_chars or hi - lo < 2:
        return [(lo, hi)]
    cut = _best_cut(lo, hi, prefix, scores, budget.min_chars)
    if cut is None:  # 하한을 지킬 수 있는 경계가 없으면 하한 없이 고른다
        cut = _best_cut(lo, hi, prefix, scores, 0)
    assert cut is not None
    return _split_range(lo, cut, prefix, scores, budget) + _split_range(cut, hi, prefix, scores, budget)


def _best_cut(lo: int, hi: int, prefix: list[int], scores: list[float], min_chars: int) -> int | None:
    best, best_value = None, -math.inf
    total = _size(lo, hi, prefix)
    for c in range(lo + 1, hi):
        left, right = _size(lo, c, prefix), _size(c, hi, prefix)
        if left < min_chars or right < min_chars:
            continue
        balance = 1.0 - abs(left - right) / total
        value = scores[c] + BALANCE_WEIGHT * balance
        if value > best_value:
            best, best_value = c, value
    return best


def _merge_small(ranges: list[tuple[int, int]], prefix: list[int], budget: SectionBudget) -> list[tuple[int, int]]:
    merged = list(ranges)
    changed = True
    while changed and len(merged) > 1:
        changed = False
        for i, (lo, hi) in enumerate(merged):
            if _size(lo, hi, prefix) >= budget.min_chars:
                continue
            candidates = []
            if i > 0:
                candidates.append((i - 1, _size(merged[i - 1][0], hi, prefix)))
            if i + 1 < len(merged):
                candidates.append((i + 1, _size(lo, merged[i + 1][1], prefix)))
            candidates = [c for c in candidates if c[1] <= budget.max_chars]
            if not candidates:
                continue
            j, _ = min(candidates, key=lambda c: c[1])
            a, b = sorted((i, j))
            merged[a : b + 1] = [(merged[a][0], merged[b][1])]
            changed = True
            break
    return merged


def _context(blocks: list[Block]) -> str:
    sentences = [s for b in blocks for s in b.sentences][-2:]
    text = " ".join(sentences)
    return text[-CONTEXT_MAX_CHARS:].lstrip()
