"""LLM 에 보내는 지시문과 응답 해석."""
from __future__ import annotations

_LANGUAGE_NAMES = {"ko": "한국어", "en": "English", "ja": "日本語", "zh": "中文"}

# 출력 언어 지시는 그 언어 자체로 쓴다. 작은 다국어 모델(qwen 등)이 학습 비중이 큰 언어로 새는 것을 줄인다.
_LANGUAGE_RULES = {
    "ko": "출력 언어: 한국어. 처음부터 끝까지 한국어로만 쓴다. 중국어·한자 문장, 일본어, 영어 문장을 섞지 않는다(고유명사·전문용어만 예외).",
    "en": "Output language: English. Write everything in English only. Do not include Korean, Chinese or Japanese sentences (proper nouns excepted).",
    "ja": "出力言語：日本語。最初から最後まで日本語だけで書く。韓国語・中国語・英語の文を混ぜない（固有名詞は除く）。",
    "zh": "输出语言：简体中文。从头到尾只用简体中文书写，不要混入韩文、日文或英文句子（专有名词除外）。",
}

SYSTEM_PROMPT = (
    "너는 음성 받아쓰기 원문을 정리하는 편집자다. 원문에 없는 사실을 지어내지 않는다. "
    "받아쓰기 오류로 보이는 단어는 문맥상 명확할 때만 바로잡는다. 숫자·고유명사·인용은 원문을 따른다."
)


def language_name(code: str) -> str:
    return _LANGUAGE_NAMES.get(code, code or "한국어")


def language_rule(code: str) -> str:
    return _LANGUAGE_RULES.get(code, f"출력 언어: {language_name(code)}. 처음부터 끝까지 이 언어로만 쓴다.")


def system_prompt(language: str) -> str:
    return f"{SYSTEM_PROMPT}\n{language_rule(language)}"


def _speaker_rule(speakers: bool) -> str:
    # 화자 규칙은 원문에 화자 표시가 있을 때만 넣는다. 늘 넣으면 작은 모델이 없는 화자를 지어낸다.
    if speakers:
        return "원문의 화자 표시([화자 1] 등)를 따라 누가 어떤 주장을 했는지 구분해 적는다."
    return "원문에는 화자 구분이 없으므로 화자 이름이나 [화자 N] 표시를 만들어 쓰지 않는다."


def _talk_rule(talk_speaker: str | None) -> str:
    if not talk_speaker:
        return ""
    return (
        f"- 이 구간은 '{talk_speaker}' 발표의 일부다(앞뒤에 사회자 소개·인사가 섞일 수 있다). "
        "발표 내용을 정리하고, 사회자의 진행 멘트는 정리하지 않는다.\n"
    )


# 구간 정리 필드 설명. 원문에 해당 내용이 없으면 빈 배열로 두게 해 '목차를 채우려고 지어내기'를 막는다.
_FIELD_GUIDE = {
    "title": "이 구간의 주제를 나타내는 짧은 제목",
    "points": "이 구간의 주요 주장·설명·사건. 중요한 순서로 1~6개, 한 항목은 한두 문장",
    "facts": (
        "원문에 나온 숫자(수량·비율·금액·기간·순위 등)를 무엇의 숫자인지와 함께 원문 표기대로. "
        "points 에 이미 쓴 수치, 날짜만 있는 항목, 진행용 번호는 넣지 않는다 (없으면 [])"
    ),
    "qa": (
        '청중·사회자·다른 참석자가 실제로 묻고 답한 것만 [{"q": 질문, "a": 답변}]. '
        "발표자가 스스로 던진 질문이나 설명을 질문 형태로 바꾼 것은 넣지 않는다 (없으면 [])"
    ),
    "conclusions": "발표자가 직접 밝힌 결론·제언 (없으면 [])",
    "decisions": "이 구간에서 확정된 결정 (없으면 [])",
    "actions": '할 일 [{"task": 할 일, "owner": 담당, "due": 기한}]. 담당·기한은 원문에 있을 때만 쓰고 없으면 "" (할 일이 없으면 [])',
    "open_issues": "결론이 나지 않았거나 다음에 논의하기로 한 것 (없으면 [])",
    "agreements": "합의하거나 약속한 것 (없으면 [])",
    "follow_ups": "후속 조치 (없으면 [])",
}

_FIELD_EXAMPLE = {
    "title": '"..."',
    "points": '["...", "..."]',
    "facts": '["..."]',
    "qa": '[{"q": "...", "a": "..."}]',
    "actions": '[{"task": "...", "owner": "", "due": ""}]',
}


def _json_example(fields: tuple[str, ...]) -> str:
    return "{" + ", ".join(f'"{f}": {_FIELD_EXAMPLE.get(f, "[]")}' for f in fields) + "}"


def section_prompt(
    *,
    text: str,
    context: str,
    index: int,
    total: int,
    fields: tuple[str, ...],
    type_label: str,
    title: str | None,
    language: str,
    speakers: bool,
    talk_speaker: str | None = None,
) -> str:
    head = f"제목: {title}\n" if title else ""
    guide = "\n".join(f"- {f}: {_FIELD_GUIDE[f]}" for f in fields)
    context_block = f"<앞 맥락(참고용)>\n{context}\n</앞 맥락(참고용)>\n\n" if context else ""
    return (
        f"{head}문서 유형: {type_label}\n"
        f"다음은 받아쓰기 원문을 주제 흐름에 따라 나눈 {total}개 구간 중 {index}번째 구간이다. "
        f"이 구간만 읽고 아래 필드를 가진 JSON 하나로 정리하라. JSON 밖에는 아무것도 쓰지 않는다.\n{guide}\n\n"
        "규칙:\n"
        "- 원문에 없는 내용은 쓰지 않는다. 해당 내용이 없으면 빈 배열 [] 로 둔다.\n"
        "- '앞 맥락'은 앞 구간의 끝부분이다. 흐름을 이해하는 데만 쓰고 정리하지 않는다.\n"
        f"- {_speaker_rule(speakers)}\n"
        f"{_talk_rule(talk_speaker)}"
        f"형식 예: {_json_example(fields)}\n\n"
        f"{context_block}<구간 원문>\n{text}\n</구간 원문>\n\n{language_rule(language)}"
    )


def thin_recheck_prompt(original: str, points: int) -> str:
    """긴 구간인데 요점이 1개 이하일 때 한 번만 다시 묻는다. 없는 내용을 채우게 하지 않는다."""
    return (
        f"{original}\n\n[재확인] 직전 정리에는 요점이 {points}개뿐이었다. 원문을 다시 읽고 빠진 주장·설명이 있으면 더하라. "
        "원문에 없는 내용은 쓰지 말고, 더 없으면 그대로 두라."
    )


def schema_retry_prompt(original: str, problem: str) -> str:
    return f"{original}\n\n[다시 작성] 직전 답변은 형식이 맞지 않았다: {problem} 위 형식의 JSON 하나만 출력하라."


def overview_prompt(
    *,
    digest: str,
    section_count: int,
    key_points: int,
    type_label: str,
    title: str | None,
    language: str,
    with_purpose: bool,
) -> str:
    head = f"제목: {title}\n" if title else ""
    purpose = '- purpose: 대화의 목적·배경 (원문에 드러나지 않으면 "")\n' if with_purpose else ""
    example = '{"one_line": "...", "key_points": [{"text": "...", "sections": [1, 2]}]' + (
        ', "purpose": "..."}' if with_purpose else "}"
    )
    return (
        f"{head}문서 유형: {type_label}\n"
        f"다음은 받아쓰기 원문을 {section_count}개 구간으로 나눠 정리한 내용이다. 구간 번호 순서가 시간 순서다. "
        "전체를 아우르는 개요를 아래 필드를 가진 JSON 하나로 만들어라. JSON 밖에는 아무것도 쓰지 않는다.\n"
        "- one_line: 전체 내용을 한 문장으로\n"
        f"- key_points: 전체에서 가장 중요한 내용 {key_points}개 안팎. 각 항목은 "
        '{"text": 한두 문장, "sections": [근거 구간 번호]}. 앞·중간·뒤 구간을 고루 반영한다.\n'
        f"{purpose}"
        "규칙: 구간 정리에 없는 내용을 더하지 않는다.\n"
        f"형식 예: {example}\n\n"
        f"<구간 정리>\n{digest}\n</구간 정리>\n\n{language_rule(language)}"
    )


def coverage_retry_prompt(original: str, missing: list[str]) -> str:
    return (
        f"{original}\n\n[다시 작성] 직전 답변의 key_points 가 원문의 {', '.join(missing)} 구간을 다루지 않았다. "
        "앞·중간·뒤 구간을 고루 반영해 다시 작성하라. 구간 정리에 없는 내용은 쓰지 않는다."
    )


def language_retry_prompt(original: str, language: str, problem: str) -> str:
    """직전 응답이 다른 언어로 샜을 때 같은 일을 다시 시키는 지시."""
    return (
        f"{original}\n\n[다시 작성] 직전 답변은 출력 언어 규칙을 어겼다: {problem} "
        f"처음부터 끝까지 {language_name(language)}로만 다시 작성하라.\n{language_rule(language)}"
    )


def language_rewrite_prompt(text: str, language: str) -> str:
    """다른 언어가 섞인 JSON 을 지정 언어로 고쳐 쓰게 하는 지시. 원문 없이 결과만 보내 호출이 가볍다."""
    return (
        f"아래 JSON 의 값에는 {language_name(language)}가 아닌 문장이 섞여 있다. 키와 구조, 숫자·고유명사는 그대로 두고 "
        f"값만 {language_name(language)}로 고쳐 써라. 설명 없이 고친 JSON 만 출력한다.\n\n"
        f"<JSON>\n{text}\n</JSON>\n\n{language_rule(language)}"
    )


TERM_SYSTEM_PROMPT = (
    "너는 음성 인식 받아쓰기의 오류를 찾는 교정자다. 같은 말이 여러 모양으로 잘못 받아써진 표기들을 보고 원래 말을 알아낸다. "
    "확실하지 않으면 지어내지 않고 빈 문자열로 답한다."
)


def term_prompt(spellings: list[tuple[str, int, str]]) -> str:
    """spellings: (표기, 나온 횟수, 처음 나온 곳의 앞뒤 글)."""
    listed = "\n".join(f"- {text} ({count}회): …{context}…" for text, count, context in spellings)
    return (
        "다음은 한국어 음성을 받아쓴 글에서 발음이 비슷한 표기들을 모은 것이다. "
        "이 표기들이 모두 같은 말(고유명사·외래어·전문용어)을 잘못 받아쓴 것이라면 원래 말을 바른 표기로 답하라. "
        "영문 고유명사는 영문 공식 표기로 쓴다. 맞는 표기이거나 서로 다른 말이거나 확실하지 않으면 빈 문자열로 답하라.\n"
        '형식: {"term": "원래 말 또는 빈 문자열"}\n\n' + listed
    )


DIRECT_SYSTEM_PROMPT = "너는 음성을 들리는 그대로 받아쓰는 속기사다. 내용을 바꾸거나 요약하지 않는다."
TRANSCRIPT_MARKER = "=====원문====="
SUMMARY_MARKER = "=====요약====="


def direct_audio_prompt(diarize: bool, num_speakers: int | None, terms: tuple[str, ...] = ()) -> str:
    """AI 직접 분석은 원문만 받는다. 요약은 받아쓰기 흐름과 같은 구간 요약으로 만들어 목차를 통일한다."""
    speaker_rule = ""
    if diarize:
        count = f" 화자는 {num_speakers}명이다." if num_speakers else ""
        speaker_rule = f"\n- 말하는 사람이 바뀔 때마다 줄을 바꾸고 줄 앞에 [화자 1], [화자 2] 처럼 표시한다.{count}"
    term_rule = ""
    if terms:
        term_rule = (
            f"\n- 다음 용어가 들리면 이 표기로 쓴다(들리지 않은 용어는 쓰지 않는다): {', '.join(terms)}"
        )
    return (
        "첨부한 음성을 듣고 들리는 말을 빠짐없이 받아써라.\n"
        f"- 타임스탬프 없이, 들린 언어 그대로 쓴다. 요약하거나 고쳐 쓰지 않는다.{speaker_rule}{term_rule}\n"
        f"- 받아쓴 글 앞에 '{TRANSCRIPT_MARKER}' 한 줄을 쓰고, 그 밖의 설명은 붙이지 않는다."
    )


def parse_direct_transcript(raw: str) -> tuple[str, list[str]]:
    """AI 직접 분석 응답에서 원문을 꺼낸다. 표시 줄이 없으면 응답 전체를 원문으로 쓰고 경고한다."""
    text = (raw or "").strip()
    pos = text.find(TRANSCRIPT_MARKER)
    if pos != -1:
        body = text[pos + len(TRANSCRIPT_MARKER) :]
        cut = body.find(SUMMARY_MARKER)  # 예전 형식처럼 요약을 덧붙였으면 버린다
        return (body[:cut] if cut != -1 else body).strip(), []
    return text, ["AI 응답에서 원문 표시 줄을 찾지 못해 응답 전체를 원문으로 썼습니다."]


VERIFY_SYSTEM_PROMPT = (
    "너는 요약 검수자다. 정리 항목이 원문과 정확히 맞는지만 본다. 문장을 다시 쓰거나 내용을 보태지 않는다. "
    "근거는 원문에서 글자 그대로 복사한다."
)


def verify_prompt(*, source: str, claims: list[str], speakers: bool) -> str:
    """정리 항목을 원문과 하나씩 대조하게 한다. 근거 인용은 코드가 원문에서 다시 찾는다."""
    listed = "\n".join(f"{n}. {text}" for n, text in enumerate(claims, start=1))
    who = (
        "원문의 화자 표시를 보고 누가 한 말인지도 확인한다."
        if speakers
        else "원문에는 화자 표시가 없다. 묻는 사람(진행자·질문자)의 말과 답하는 사람의 말을 문맥으로 구분해, "
        "질문자의 말이나 경험을 답한 사람(출연자·발표자)의 것으로 옮겼으면 wrong 이다."
    )
    return (
        "아래 '정리 항목'을 '원문'과 하나씩 대조하라. 항목마다 다음을 JSON 으로 답한다.\n"
        "- n: 항목 번호\n"
        "- verdict: ok(원문이 그대로 뒷받침함) · wrong(원문과 다름 — 숫자·이름·누구의/무엇의 숫자인지·인과 관계·"
        "서로 다른 내용을 한 문장으로 뒤섞음 등) · unsupported(원문에서 근거를 찾을 수 없음)\n"
        "- evidence: 근거가 되는 원문 구절을 원문에서 글자 그대로 복사(20~80자). 근거가 없으면 \"\"\n"
        "- reason: wrong·unsupported 이면 원문과 무엇이 다른지 한 문장, ok 이면 \"\"\n"
        f"{who}\n"
        "받아쓰기 오타를 바로잡은 표기 차이는 wrong 이 아니다. 내용이 맞는지만 본다.\n"
        '형식: {"checks": [{"n": 1, "verdict": "ok", "evidence": "...", "reason": ""}]}\n\n'
        f"<원문>\n{source}\n</원문>\n\n<정리 항목>\n{listed}\n</정리 항목>"
    )


CONTEXT_FIX_SYSTEM_PROMPT = (
    "너는 음성 인식 원문의 오인식을 찾는 교정자다. 발음이 비슷해 다른 말로 잘못 적힌 낱말만 찾는다. "
    "확실하지 않으면 내지 않는다. 말버릇·띄어쓰기·문법·문체는 고치지 않는다."
)


def context_fix_prompt(text: str, terms: tuple[str, ...] = ()) -> str:
    known = f"이 영상에 나오는 용어(바른 표기): {', '.join(terms)}\n" if terms else ""
    return (
        "다음은 유튜브 자동 생성 자막(음성 인식) 원문의 일부다. 발음이 비슷해 잘못 인식된 낱말을 문맥으로 찾아라. "
        "주로 전문용어·외래어·제품명·기관명, 그리고 문맥에 맞지 않는 흔한 낱말이다"
        "(예: '캐신 기능' → '캐싱 기능', '동치성' → '동시성').\n"
        "- wrong: 원문에 나온 표기 그대로(조사는 빼고, 원문에서 찾을 수 있어야 한다)\n"
        "- right: 원래 말의 바른 표기(영문 제품명은 영문 공식 표기)\n"
        "- 문맥상 확실한 것만. 없으면 빈 배열.\n"
        f"{known}"
        '형식: {"fixes": [{"wrong": "...", "right": "..."}]}\n\n'
        f"<원문>\n{text}\n</원문>"
    )
