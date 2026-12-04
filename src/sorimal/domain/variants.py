"""교정 후보: 받아쓴 원문에서 같은 말을 다르게 적은 것으로 보이는 표기 쌍을 찾는다.

두 가지를 본다.
- 용어 힌트와 비슷한 표기: 힌트(바른 표기)와 글자 수가 같고 자모가 조금만 다른 표기('부산 데이터 위기' → '부산데이터위크').
  바른 쪽이 분명하다.
- 원문 안의 표기 변이: 세 글자 이상 명사형 낱말 가운데 한 글자만, 자모가 조금만 다른 두 표기('의사격정'·'의사결정').
  많이 나온 쪽을 바른 쪽으로 '추정'하지만 틀린 쪽이 더 많이 나오기도 해서('백스코' 4회 · '벡스코' 1회)
  사람이 방향을 골라 교정 사전에 넣는다.

실측(부산 데이터위크 원문 353줄): 원문 안 변이 후보 40건 중 실제 받아쓰기 오류는 약 10건이었다.
그래서 자동으로 바꾸지 않고 후보로만 보여 준다.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass

MAX_CANDIDATES = 30
MAX_JAMO_DISTANCE = 2
BOTH_COMMON = 5  # 두 표기가 모두 이만큼 나오면 서로 다른 낱말로 본다

_HANGUL_WORD = re.compile(r"[가-힣]+")
_PARTICLES = tuple(sorted((
    "은", "는", "이", "가", "을", "를", "의", "에", "로", "와", "과", "도", "만", "에서", "으로", "에게", "까지", "부터",
    "처럼", "보다", "이라는", "라는", "에서는", "으로는", "이나", "나", "께서", "께", "이고", "이며", "에는", "에도",
    "으로서", "로서", "이에요", "예요", "입니다", "이죠",
), key=len, reverse=True))
# 끝 글자가 이것이면 서술어·부사·관형형으로 보고 후보에서 뺀다(형태소 분석 없이 잡음을 줄인다)
_PREDICATE_ENDS = set("다요까고서며면지게니죠네데든야냐거해했돼됐한할히린릴신실진져질운울움기자어내낸록럼적들던된될른인일쁜")
_PREDICATE_PARTS = re.compile(r"하|되|했|있|없|겠|드리|습|시|었|았|였")


@dataclass(frozen=True)
class Variant:
    wrong: str
    wrong_count: int
    right: str
    right_count: int
    from_hint: bool  # 용어 힌트와 비슷한 표기(바른 쪽이 분명함)


def find_variants(text: str, hints: tuple[str, ...] = ()) -> tuple[Variant, ...]:
    raw = _HANGUL_WORD.findall(text)
    tokens = [_strip_particle(w) for w in raw]
    counts = Counter(tokens)
    with_particle = [t != w for t, w in zip(tokens, raw)]
    from_hints = _hint_variants(tokens, counts, hints, with_particle)
    taken = {v.wrong.replace(" ", "") for v in from_hints}
    internal = [v for v in _internal_variants(counts) if v.wrong not in taken and v.right not in taken]
    return tuple((from_hints + internal)[:MAX_CANDIDATES])


# ---------- 용어 힌트와 비슷한 표기 ----------


def _hint_variants(
    tokens: list[str], counts: Counter[str], hints: tuple[str, ...], with_particle: list[bool] | None = None
) -> list[Variant]:
    with_particle = with_particle or [False] * len(tokens)
    targets = {}
    for hint in hints:
        compact = hint.replace(" ", "")
        if len(compact) >= 3 and _HANGUL_WORD.fullmatch(compact):
            targets.setdefault(compact, hint)
    if not targets:
        return []
    found: Counter[tuple[str, str]] = Counter()
    for i in range(len(tokens)):
        for n in (1, 2, 3):
            if i + n > len(tokens) or any(with_particle[i : i + n - 1]):
                break  # 가운데 낱말에 조사가 붙은 것("인간의 지능")은 한 낱말을 잘못 받아쓴 것이 아니다
            surface = " ".join(tokens[i : i + n])
            compact = surface.replace(" ", "")
            for target, hint in targets.items():
                if compact == target or compact in targets or len(compact) != len(target):
                    continue
                if _close(compact, target, max_syllables=max(1, len(target) // 3)):
                    found[(surface, hint)] += 1
    # 여러 낱말을 이은 표기("인간 지능")는 낱말이 원문 다른 곳에서도 따로 쓰이면 제 뜻의 말로 본다
    # (자모 하나 차이는 그래도 후보로 둔다: "부산 데이터 위커")
    for surface, hint in list(found):
        words = surface.split()
        compact, target = surface.replace(" ", ""), hint.replace(" ", "")
        if len(words) == 1 or _close(compact, target, len(target), max_jamo=1):
            continue
        owners = [w for w in words for _ in w]  # 음절 위치 → 그 음절이 든 낱말
        differing = {owners[i] for i, (x, y) in enumerate(zip(compact, target)) if x != y}
        if any(counts[w] > found[(surface, hint)] for w in differing):
            del found[(surface, hint)]
    right_counts = {hint: _count_compact(tokens, t) for t, hint in targets.items()}
    out = [Variant(wrong, n, hint, right_counts[hint], True) for (wrong, hint), n in found.items()]
    return sorted(out, key=lambda v: -v.wrong_count)


def _count_compact(tokens: list[str], target: str) -> int:
    total = 0
    for i in range(len(tokens)):
        for n in (1, 2, 3):
            if i + n <= len(tokens) and "".join(tokens[i : i + n]) == target:
                total += 1
                break
    return total


# ---------- 원문 안의 표기 변이 ----------


def _internal_variants(counts: Counter[str]) -> list[Variant]:
    words = [w for w in counts if len(w) >= 3 and _noun_like(w)]
    buckets: dict[str, list[str]] = defaultdict(list)
    for word in words:
        for i in range(len(word)):
            buckets[f"{word[:i]}*{word[i + 1:]}"].append(word)
    seen: set[tuple[str, str]] = set()
    scored: list[tuple[int, int, Variant]] = []
    for key, group in buckets.items():
        pos = key.index("*")
        for a_i, a in enumerate(group):
            for b in group[a_i + 1 :]:
                pair = (min(a, b), max(a, b))
                if pair in seen:
                    continue
                seen.add(pair)
                distance = _jamo_distance(a[pos], b[pos])
                if distance > MAX_JAMO_DISTANCE:
                    continue
                if counts[a] >= BOTH_COMMON and counts[b] >= BOTH_COMMON:
                    continue
                hi, lo = (a, b) if (counts[a], a) >= (counts[b], b) else (b, a)
                if counts[hi] < 2:
                    continue
                scored.append((distance, -counts[hi], Variant(lo, counts[lo], hi, counts[hi], False)))
    scored.sort(key=lambda s: (s[0], s[1], s[2].wrong))
    return [v for _, _, v in scored]


def _noun_like(word: str) -> bool:
    return word[-1] not in _PREDICATE_ENDS and not _PREDICATE_PARTS.search(word)


def _strip_particle(word: str) -> str:
    for particle in _PARTICLES:
        if word.endswith(particle) and len(word) - len(particle) >= 2:
            return word[: -len(particle)]
    return word


# ---------- 자모 거리 ----------


def _close(a: str, b: str, max_syllables: int, max_jamo: int = MAX_JAMO_DISTANCE) -> bool:
    diffs = [(x, y) for x, y in zip(a, b) if x != y]
    if not diffs or len(diffs) > max_syllables:
        return False
    return sum(_jamo_distance(x, y) for x, y in diffs) <= max_jamo * len(diffs)


def _jamo(ch: str) -> tuple[int, int, int]:
    code = ord(ch) - 0xAC00
    if not 0 <= code < 11172:
        return (-1, -1, ord(ch))
    return (code // 588, (code % 588) // 28, code % 28)


def _jamo_distance(a: str, b: str) -> int:
    """음절 두 개의 초성·중성·종성 가운데 다른 것의 개수(0~3)."""
    return sum(x != y for x, y in zip(_jamo(a), _jamo(b)))
