"""받아쓰기 용어 힌트: 사용자 입력 읽기, 출처 합치기, 영상 정보에서 뽑기."""
import pytest

from sorimal.domain.errors import DomainError
from sorimal.domain.hints import MAX_TERMS, extract_terms, merge_terms, parse_terms


class TestParse:
    def test_줄바꿈과_쉼표로_나누고_중복은_한_번만(self):
        assert parse_terms("ChatGPT, Anthropic\n  최민호  교수 \n\nchatgpt;#부산데이터위크") == (
            "ChatGPT", "Anthropic", "최민호 교수", "부산데이터위크",
        )

    def test_빈_입력은_빈_목록(self):
        assert parse_terms("") == () and parse_terms(" \n , ") == ()

    def test_한_글자나_너무_긴_용어는_거절(self):
        with pytest.raises(DomainError, match="2~40자"):
            parse_terms("가")
        with pytest.raises(DomainError, match="2~40자"):
            parse_terms("가" * 41)

    def test_개수_상한(self):
        with pytest.raises(DomainError, match=f"{MAX_TERMS}개까지"):
            parse_terms("\n".join(f"용어{i}" for i in range(MAX_TERMS + 1)))


class TestMerge:
    def test_앞_출처가_먼저이고_겹친_것은_세지_않는다(self):
        merged = merge_terms(("ChatGPT", "최민호 교수"), ("chatgpt", "Anthropic"), ("Anthropic", "BIPA"))
        assert merged.terms == ("ChatGPT", "최민호 교수", "Anthropic", "BIPA")
        assert merged.counts == (2, 1, 1) and merged.dropped == 0

    def test_상한을_넘으면_뒤의_것을_빼고_센다(self):
        merged = merge_terms(tuple(f"용어{i}" for i in range(MAX_TERMS)), ("더하기", "하나더"))
        assert len(merged.terms) == MAX_TERMS and merged.counts == (MAX_TERMS, 0) and merged.dropped == 2


class TestExtract:
    def test_제목_챕터_설명에서_고유명사를_뽑는다(self):
        terms = extract_terms(
            "BUSAN DATA WEEK 2026 | 12.01 1일차",
            "부산정보산업진흥원이 주최합니다. 기조강연: 최민호 교수, 문지호 서기관님\n"
            "자세히: https://example.com/Event?id=1 #부산데이터위크 #AI\nwith ChatGPT and the Siemens Mendix team",
            ("00:00 개회", "12:30 - Anthropic Claude 소개"),
        )
        assert terms[:2] == ("BUSAN DATA WEEK 2026", "Anthropic Claude")
        for term in ("부산정보산업진흥원", "최민호 교수", "문지호 서기관", "부산데이터위크", "ChatGPT", "Siemens Mendix"):
            assert term in terms
        assert not any("example" in t or t in ("with", "and", "the", "AI") for t in terms)

    def test_정보가_없으면_빈_목록(self):
        assert extract_terms(None, None) == () and extract_terms("오늘의 강의", "설명 없음") == ()

    def test_낱말_가운데의_직함은_사람으로_보지_않는다(self):
        assert extract_terms("데이터 산업 교수법 이야기") == ()
