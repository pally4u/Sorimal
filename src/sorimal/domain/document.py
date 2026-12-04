"""요약 문서의 유형과 유형별 목차.

유형마다 목차가 다르다. 목차 항목은 원문에 내용이 있을 때만 문서에 나온다(빈 항목을 채우려고 지어내지 않는다).
"""
from __future__ import annotations

from enum import Enum

from .errors import DomainError


class DocumentType(str, Enum):
    LECTURE = "lecture"  # 강연·발표
    MEETING = "meeting"  # 회의
    INTERVIEW = "interview"  # 인터뷰·통화
    GENERAL = "general"  # 일반 영상

    @property
    def label(self) -> str:
        return _LABELS[self]

    @classmethod
    def parse(cls, value: str | None) -> "DocumentType":
        if not value:
            return DEFAULT_DOCUMENT_TYPE
        try:
            return cls(value)
        except ValueError as exc:
            raise DomainError(f"알 수 없는 문서 유형입니다: {value}") from exc


DEFAULT_DOCUMENT_TYPE = DocumentType.GENERAL

_LABELS = {
    DocumentType.LECTURE: "강연·발표",
    DocumentType.MEETING: "회의",
    DocumentType.INTERVIEW: "인터뷰·통화",
    DocumentType.GENERAL: "일반 영상",
}

# 구간 정리(JSON)에서 유형별로 더 받는 필드. 공통 필드(title, points, facts)는 모든 유형이 받는다.
EXTRA_FIELDS: dict[DocumentType, tuple[str, ...]] = {
    DocumentType.LECTURE: ("qa", "conclusions"),
    DocumentType.MEETING: ("decisions", "actions", "open_issues"),
    DocumentType.INTERVIEW: ("qa", "agreements", "follow_ups"),
    DocumentType.GENERAL: (),
}

# 문서 목차(렌더링 순서). "sections" 는 구간별 상세, 나머지는 구간 정리를 모은 항목이다.
# 주요 수치(facts)는 한곳에 모으면 수백 건으로 길어지고 맥락을 잃어 구간마다 그 아래에 붙인다.
OUTLINES: dict[DocumentType, tuple[str, ...]] = {
    DocumentType.GENERAL: ("one_line", "key_points", "sections"),
    DocumentType.LECTURE: ("one_line", "key_points", "sections", "qa", "conclusions"),
    DocumentType.MEETING: ("one_line", "key_points", "sections", "decisions", "actions", "open_issues"),
    DocumentType.INTERVIEW: ("one_line", "purpose", "key_points", "qa", "sections", "agreements", "follow_ups"),
}

# 목차 제목. 요약 언어로 쓴다(한국어 제목을 고정하면 다른 언어 요약에 한국어가 섞인다).
_HEADINGS: dict[str, dict[str, str]] = {
    "ko": {
        "one_line": "한 줄 요약",
        "key_points": "핵심 내용",
        "key_points.lecture": "핵심 메시지",
        "sections": "흐름별 상세",
        "sections.lecture": "세션·주제별 상세",
        "sections.meeting": "안건별 논의",
        "sections.interview": "대화 흐름",
        "facts": "주요 수치",
        "qa": "질의응답",
        "qa.interview": "질문-답변 요지",
        "conclusions": "발표자의 결론·제언",
        "decisions": "결정 사항",
        "actions": "할 일",
        "open_issues": "미결·추후 논의",
        "purpose": "대화 목적·배경",
        "agreements": "합의·약속",
        "follow_ups": "후속 조치",
        "part": "구간",
        "owner": "담당",
        "due": "기한",
        "meta.duration": "원본 길이",
        "meta.chars": "받아쓴 글자",
        "meta.chars.captions": "자막 글자",
        "check.mark": "(⚠ 원문 확인)",
        "meta.sections": "구간",
        "meta.model": "요약 모델",
        "meta.type": "문서 유형",
        "untitled": "제목 없음",
    },
    "en": {
        "one_line": "One-line summary",
        "key_points": "Key points",
        "key_points.lecture": "Key messages",
        "sections": "Details by flow",
        "sections.lecture": "Details by session and topic",
        "sections.meeting": "Discussion by agenda",
        "sections.interview": "Conversation flow",
        "facts": "Key figures",
        "qa": "Q&A",
        "qa.interview": "Questions and answers",
        "conclusions": "Speaker's conclusions and recommendations",
        "decisions": "Decisions",
        "actions": "Action items",
        "open_issues": "Open issues",
        "purpose": "Purpose and background",
        "agreements": "Agreements",
        "follow_ups": "Follow-ups",
        "part": "part",
        "owner": "owner",
        "due": "due",
        "meta.duration": "Length",
        "meta.chars": "Transcript",
        "meta.chars.captions": "Captions",
        "check.mark": "(⚠ check source)",
        "meta.sections": "Parts",
        "meta.model": "Model",
        "meta.type": "Type",
        "untitled": "Untitled",
    },
    "ja": {
        "one_line": "一行要約",
        "key_points": "要点",
        "key_points.lecture": "主なメッセージ",
        "sections": "流れ別の詳細",
        "sections.lecture": "セッション・テーマ別の詳細",
        "sections.meeting": "議題別の議論",
        "sections.interview": "会話の流れ",
        "facts": "主な数値",
        "qa": "質疑応答",
        "qa.interview": "質問と回答の要旨",
        "conclusions": "発表者の結論・提言",
        "decisions": "決定事項",
        "actions": "やること",
        "open_issues": "未決・今後の議論",
        "purpose": "会話の目的・背景",
        "agreements": "合意・約束",
        "follow_ups": "フォローアップ",
        "part": "区間",
        "owner": "担当",
        "due": "期限",
        "meta.duration": "元の長さ",
        "meta.chars": "文字起こし",
        "meta.chars.captions": "字幕",
        "check.mark": "(⚠ 原文確認)",
        "meta.sections": "区間",
        "meta.model": "要約モデル",
        "meta.type": "文書の種類",
        "untitled": "無題",
    },
    "zh": {
        "one_line": "一句话摘要",
        "key_points": "核心内容",
        "key_points.lecture": "核心信息",
        "sections": "按流程详述",
        "sections.lecture": "按环节与主题详述",
        "sections.meeting": "按议题讨论",
        "sections.interview": "对话流程",
        "facts": "主要数字",
        "qa": "问答",
        "qa.interview": "问答要点",
        "conclusions": "演讲者的结论与建议",
        "decisions": "决定事项",
        "actions": "待办事项",
        "open_issues": "未决与后续讨论",
        "purpose": "对话目的与背景",
        "agreements": "共识与约定",
        "follow_ups": "后续措施",
        "part": "部分",
        "owner": "负责人",
        "due": "期限",
        "meta.duration": "原始时长",
        "meta.chars": "转写字数",
        "meta.chars.captions": "字幕字数",
        "check.mark": "(⚠ 核对原文)",
        "meta.sections": "部分",
        "meta.model": "摘要模型",
        "meta.type": "文档类型",
        "untitled": "无标题",
    },
}

_TYPE_LABELS = {
    "en": {"lecture": "Lecture", "meeting": "Meeting", "interview": "Interview / call", "general": "General video"},
    "ja": {"lecture": "講演・発表", "meeting": "会議", "interview": "インタビュー・通話", "general": "一般動画"},
    "zh": {"lecture": "演讲·发布", "meeting": "会议", "interview": "访谈·通话", "general": "一般视频"},
}


def heading(key: str, language: str, doc_type: DocumentType | None = None) -> str:
    table = _HEADINGS.get(language, _HEADINGS["ko"])
    if doc_type is not None and f"{key}.{doc_type.value}" in table:
        return table[f"{key}.{doc_type.value}"]
    return table[key]


def type_label(doc_type: DocumentType, language: str) -> str:
    return _TYPE_LABELS.get(language, {}).get(doc_type.value, doc_type.label)
