"""오디오 형식 변환 — PyAV(faster-whisper 의존성)로 디코드하므로 ffmpeg 실행 파일이 필요 없다."""
from __future__ import annotations

import mimetypes
import wave
from pathlib import Path

SAMPLE_RATE = 16000

_MIME_OVERRIDES = {
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
    ".opus": "audio/ogg",
    ".oga": "audio/ogg",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".webm": "audio/webm",
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".amr": "audio/amr",
    ".wma": "audio/x-ms-wma",
}


def mime_type(path: Path) -> str:
    suffix = path.suffix.lower()
    return _MIME_OVERRIDES.get(suffix) or mimetypes.guess_type(path.name)[0] or "application/octet-stream"


def to_wav_16k_mono(src: Path, dst: Path) -> Path:
    """어떤 형식이든 16kHz 모노 16bit WAV 로 바꾼다."""
    import numpy as np
    from faster_whisper import decode_audio

    samples = decode_audio(str(src), sampling_rate=SAMPLE_RATE)
    if samples.size == 0:
        raise ValueError(f"오디오를 디코드한 결과가 0샘플입니다: {src.name}")
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(dst), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(SAMPLE_RATE)
        out.writeframes(pcm.tobytes())
    return dst
