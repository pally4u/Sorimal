from __future__ import annotations

import re
from collections.abc import Callable
from typing import TypeVar

from ...application.errors import LlmError
from ...domain.providers import ProviderKind

T = TypeVar("T")
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


# 공급자 오류 문구 → 사용자가 할 일. 원문 오류는 그대로 두고 안내를 덧붙인다.
_HINTS: tuple[tuple[tuple[str, ...], str], ...] = (
    (
        ("credit balance is too low", "insufficient_quota", "exceeded your current quota", "billing"),
        "API 사용 크레딧(잔액)이 없습니다. 공급자 콘솔의 결제(Billing) 화면에서 크레딧을 충전하거나 결제 수단을 등록하세요. "
        "Claude Pro·ChatGPT Plus 같은 채팅 구독은 API 크레딧과 별개입니다.",
    ),
    (
        ("invalid x-api-key", "incorrect api key", "api key not valid", "invalid_api_key", "authentication_error", "401"),
        "API 키가 올바르지 않습니다. 설정에서 키를 다시 넣으세요.",
    ),
    (
        ("resource_exhausted", "rate limit", "rate_limit", "429"),
        "요청 한도를 넘었습니다. 잠시 뒤 다시 시도하거나 공급자의 한도(무료 티어는 분당·일일 한도가 작음)를 확인하세요.",
    ),
    (
        ("not_found_error", "model_not_found", "does not exist", "is not found", "404"),
        "모델 이름을 찾지 못했습니다. 설정에서 '모델 불러오기'로 쓸 수 있는 모델을 고르세요.",
    ),
)


def error_hint(message: str) -> str:
    lowered = message.lower()
    for needles, hint in _HINTS:
        if any(needle in lowered for needle in needles):
            return hint
    return ""


def call_llm(provider: ProviderKind, model: str, fn: Callable[[], T]) -> T:
    """SDK 예외를 사용자에게 보여 줄 LlmError 로 바꾼다."""
    try:
        return fn()
    except LlmError:
        raise
    except Exception as exc:  # noqa: BLE001 — SDK 마다 예외 계층이 달라 한곳에서 감싼다
        detail = f"{type(exc).__name__}: {exc}"
        hint = error_hint(detail)
        message = f"{provider.label} ({model or '모델 미지정'}) 호출 실패: {detail}"
        raise LlmError(f"{message}\n→ {hint}" if hint else message) from exc


def strip_thinking(text: str | None) -> str:
    """일부 로컬 추론 모델이 응답 본문에 넣는 <think>…</think> 를 걷어 낸다."""
    return _THINK_BLOCK.sub("", text or "").strip()
