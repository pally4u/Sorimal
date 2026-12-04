"""요약 언어 판정 규칙(domain.language)."""
from __future__ import annotations

import pytest

from sorimal.domain.language import HAN, KANA, check_language, script_counts, script_of

# 실제로 qwen2.5:7b 가 한국어 지시에도 중국어로 바꿔 쓴 요약의 앞부분(형태 재현용)
MIXED_KO_ZH = (
    "## 한 줄 요약\n부산 데이터 위크 2026은 5회째로, 12월 7일부터 8일까지 데이터 활용 사례 공유와 혁신 성과를 "
    "목표로 진행되며, 인공지능의 발전과 그对未来竞争能力的影响进行了阐述。\n"
    "## 核心内容\n1. 数据和人工智能对未来竞争力的影响：数据和人工智能将成为未来竞争的关键。\n"
)

GOOD_KO = (
    "## 한 줄 요약\n부산 데이터 위크 2026은 12월 7~8일에 열리는 다섯 번째 행사다.\n\n"
    "## 핵심 내용\n- AI 와 데이터가 미래 경쟁력의 핵심이라는 발표가 이어졌다.\n"
    "- 부산은 컨테이너 물동량 세계 7위, 환적 2위 항만이다.\n"
)


def test_script_of_classifies_blocks():
    assert script_of("가") == "hangul" and script_of("ㄱ") == "hangul"
    assert script_of("中") == HAN and script_of("の") == KANA and script_of("カ") == KANA
    assert script_of("A") == "latin" and script_of("é") == "latin"
    assert script_of("Ж") == "other"
    for ch in "1 .#-*：。、\n":
        assert script_of(ch) is None


def test_script_counts_ignores_markdown_and_digits():
    assert script_counts("## 2026 AI 요약!") == {"hangul": 2, "han": 0, "kana": 0, "latin": 2, "other": 0}


def test_korean_summary_passes():
    result = check_language(GOOD_KO, "ko")
    assert result.ok and result.checked and result.foreign == 0


def test_korean_with_chinese_fails_and_names_script():
    result = check_language(MIXED_KO_ZH, "ko")
    assert not result.ok
    assert result.foreign_scripts[0] == HAN
    assert "한자(중국어)" in result.reason


def test_few_foreign_letters_are_tolerated_as_proper_nouns():
    text = GOOD_KO * 3 + "(釜山)"
    assert check_language(text, "ko").ok


def test_all_english_answer_fails_korean():
    result = check_language("## Summary\nThe Busan Data Week 2026 was held for the fifth time.", "ko")
    assert not result.ok and "한글 비율" in result.reason


def test_english_rules():
    assert check_language("## Summary\nBusan Data Week 2026 is the fifth event (AI, data).", "en").ok
    assert not check_language("## Summary\n부산 데이터 위크는 다섯 번째 행사로 열렸다고 발표했다.", "en").ok


def test_japanese_needs_kana_and_rejects_hangul():
    ja = "## 一行要約\n釜山データウィーク2026は12月7日から8日まで開催される第5回のイベントです。"
    assert check_language(ja, "ja").ok
    zh = "## 一句话摘要\n釜山数据周2026是第五届，于12月7日和8日举行，重点讨论人工智能。"
    assert not check_language(zh, "ja").ok
    assert not check_language(ja + "\n부산 데이터 위크는 다섯 번째 행사로 열렸다.", "ja").ok


def test_chinese_rules():
    assert check_language("## 一句话摘要\n釜山数据周2026是第五届，于12月7日和8日举行。", "zh").ok
    assert not check_language("## 요약\n부산 데이터 위크는 다섯 번째 행사다.", "zh").ok


@pytest.mark.parametrize("text", ["", "   ", "## 1. 2. 3.", "--- ***"])
def test_no_letters_is_failure(text):
    result = check_language(text, "ko")
    assert not result.ok and result.letters == 0


def test_unknown_language_is_unchecked_not_passed_silently():
    result = check_language("bonjour", "fr")
    assert result.checked is False and "확인하지 못했습니다" in result.reason
