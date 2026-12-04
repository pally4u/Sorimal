class ApplicationError(RuntimeError):
    """사용자에게 보여 줄 수 있는 처리 실패. 메시지는 한국어로 원인과 조치를 담는다."""


class NotFoundError(ApplicationError):
    pass


class SettingsError(ApplicationError):
    pass


class DownloadError(ApplicationError):
    pass


class TranscribeError(ApplicationError):
    pass


class DiarizationError(ApplicationError):
    pass


class LlmError(ApplicationError):
    pass


class LlmConfigError(LlmError):
    pass


class EmbeddingError(ApplicationError):
    """임베딩 실패. 요약은 멈추지 않고 쉼·문장 경계로만 구간을 나눈다(경고로 드러낸다)."""
