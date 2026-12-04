"""요약 결과가 지정한 언어로 쓰였는지 글자 체계(문자 블록)로 판정하는 규칙.

모델 종류와 상관없이 같은 기준으로 본다. 형태소 분석 없이 유니코드 블록만 센다.
- 숫자·기호·공백·마크다운 기호는 세지 않는다.
- 라틴 문자(영문 용어·고유명사)는 어느 언어에서나 허용한다. 단 영어 요약에서는 주 문자다.
"""
from __future__ import annotations

from dataclasses import dataclass

SUPPORTED_LANGUAGES = ("ko", "en", "ja", "zh")

HANGUL, HAN, KANA, LATIN, OTHER = "hangul", "han", "kana", "latin", "other"

SCRIPT_NAMES = {HANGUL: "한글", HAN: "한자(중국어)", KANA: "가나(일본어)", LATIN: "라틴 문자", OTHER: "기타 문자"}

# 언어별 (주 문자, 허용 문자, 주 문자 최소 비율)
_RULES: dict[str, tuple[frozenset[str], frozenset[str], float]] = {
    "ko": (frozenset({HANGUL}), frozenset({HANGUL, LATIN}), 0.4),
    "en": (frozenset({LATIN}), frozenset({LATIN}), 0.5),
    "ja": (frozenset({KANA}), frozenset({KANA, HAN, LATIN}), 0.08),
    "zh": (frozenset({HAN}), frozenset({HAN, LATIN}), 0.5),
}

# 허용하지 않는 문자가 이 개수 이하이고 이 비율 이하면 고유명사 등으로 보고 통과시킨다.
FOREIGN_MAX_COUNT = 6
FOREIGN_MAX_RATIO = 0.01


def script_of(ch: str) -> str | None:
    """글자 하나의 문자 체계. 글자가 아니면(숫자·기호·공백) None."""
    code = ord(ch)
    if 0xAC00 <= code <= 0xD7A3 or 0x1100 <= code <= 0x11FF or 0x3130 <= code <= 0x318F:
        return HANGUL
    if 0x3040 <= code <= 0x30FF or 0x31F0 <= code <= 0x31FF or 0xFF66 <= code <= 0xFF9F:
        return KANA
    if (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0xF900 <= code <= 0xFAFF
        or 0x20000 <= code <= 0x2FA1F
    ):
        return HAN
    if not ch.isalpha():
        return None
    if code < 0x0250 or 0x1E00 <= code <= 0x1EFF or 0xFF21 <= code <= 0xFF5A:
        return LATIN
    return OTHER


def script_counts(text: str) -> dict[str, int]:
    counts = {HANGUL: 0, HAN: 0, KANA: 0, LATIN: 0, OTHER: 0}
    for ch in text:
        script = script_of(ch)
        if script is not None:
            counts[script] += 1
    return counts


@dataclass(frozen=True)
class LanguageCheck:
    language: str
    ok: bool
    checked: bool  # False = 판정 규칙이 없는 언어 코드(확인 불가)
    letters: int
    foreign: int  # 허용하지 않는 문자 수
    main_ratio: float  # 주 문자 비율
    foreign_scripts: tuple[str, ...]  # 섞인 문자 체계(많은 순)
    reason: str = ""

    @property
    def foreign_ratio(self) -> float:
        return self.foreign / self.letters if self.letters else 0.0

    def describe(self) -> str:
        if self.ok:
            return "지정 언어로 작성됨"
        return self.reason


def check_language(text: str, language: str) -> LanguageCheck:
    """text 가 language 로 쓰였는지 판정한다. 글자가 하나도 없으면 실패로 본다."""
    rule = _RULES.get(language)
    counts = script_counts(text or "")
    letters = sum(counts.values())
    if rule is None:
        return LanguageCheck(language, True, False, letters, 0, 0.0, (), f"'{language}' 는 판정 규칙이 없어 확인하지 못했습니다.")
    main, allowed, min_main = rule
    if letters == 0:
        return LanguageCheck(language, False, True, 0, 0, 0.0, (), "글자가 하나도 없습니다.")

    foreign_by_script = {s: n for s, n in counts.items() if s not in allowed and n > 0}
    foreign = sum(foreign_by_script.values())
    main_ratio = sum(counts[s] for s in main) / letters
    scripts = tuple(sorted(foreign_by_script, key=lambda s: -foreign_by_script[s]))

    too_foreign = foreign > FOREIGN_MAX_COUNT and foreign / letters > FOREIGN_MAX_RATIO
    too_little_main = main_ratio < min_main
    reasons = []
    if too_foreign:
        names = ", ".join(SCRIPT_NAMES[s] for s in scripts)
        reasons.append(f"지정 언어가 아닌 글자({names})가 {foreign}자({foreign * 100 / letters:.1f}%) 섞여 있습니다.")
    if too_little_main:
        main_names = ", ".join(SCRIPT_NAMES[s] for s in main)
        reasons.append(f"{main_names} 비율이 {main_ratio * 100:.0f}%로 기준({min_main * 100:.0f}%)보다 낮습니다.")
    ok = not (too_foreign or too_little_main)
    return LanguageCheck(language, ok, True, letters, foreign, main_ratio, scripts, " ".join(reasons))
