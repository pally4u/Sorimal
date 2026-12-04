"""교정 후보: 용어 힌트와 비슷한 표기, 원문 안의 표기 변이."""
from sorimal.domain.variants import MAX_CANDIDATES, Variant, find_variants

TEXT = (
    "의사결정을 빠르게 합니다. 의사결정 구조가 중요합니다. 데이터 기반 의사결정입니다. "
    "의사격정이 늦어지면 안 됩니다. 부산 데이터 위기 행사에 오신 것을 환영합니다. "
    "부산데이터위크는 올해 세 번째입니다. 오늘 말씀드릴 내용과 말씀드린 내용."
)


class TestInternal:
    def test_한_글자만_비슷하게_다른_드문_표기를_잦은_표기_쪽으로_묶는다(self):
        found = find_variants(TEXT)
        assert Variant("의사격정", 1, "의사결정", 3, False) in found

    def test_서술어_활용은_후보로_내지_않는다(self):
        assert not any("말씀" in v.wrong or "말씀" in v.right for v in find_variants(TEXT))

    def test_두_표기가_모두_흔하면_다른_낱말로_본다(self):
        text = " ".join(["마이스 산업"] * 5 + ["마이크 테스트"] * 5)
        assert find_variants(text) == ()

    def test_둘_다_한_번뿐이면_방향을_알_수_없어_내지_않는다(self):
        assert find_variants("엘고리즘 이야기. 알고리즘 이야기.") == ()

    def test_자모가_많이_다르면_내지_않는다(self):
        assert find_variants("프로젝트 프로젝트 프로덕트") == (Variant("프로덕트", 1, "프로젝트", 2, False),)
        assert find_variants("산업계 산업계 산업팀") == ()  # 계·팀은 초성·중성·종성이 모두 다르다


class TestHints:
    def test_용어_힌트와_비슷한_표기는_띄어쓰기가_달라도_찾고_바른_쪽이_분명하다(self):
        found = find_variants(TEXT, ("부산데이터위크", "ChatGPT"))
        assert found[0] == Variant("부산 데이터 위기", 1, "부산데이터위크", 1, True)

    def test_힌트와_똑같은_표기는_후보가_아니다(self):
        assert not any(v.from_hint for v in find_variants("부산데이터위크 행사", ("부산데이터위크",)))


def test_후보_수_상한():
    words = " ".join(f"가나다{chr(0xAC00 + i * 28)} 가나다{chr(0xAC00 + i * 28)} 가나다{chr(0xAC00 + i * 28 + 1)}" for i in range(40))
    assert len(find_variants(words)) == MAX_CANDIDATES


def test_여러_낱말을_이은_표기는_자모_하나_차이만_힌트_후보로():
    found = find_variants("인간의 지능과 인간 지능 과 인공지능, 부산 데이터 위커 와 부산데이터위크", ("인공지능", "부산데이터위크"))
    assert [(v.wrong, v.right) for v in found if v.from_hint] == [("부산 데이터 위커", "부산데이터위크")]
