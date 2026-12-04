"""pyannote.audio 화자 구분 (선택 설치: pip install "sorimal[diarization]").

모델 pyannote/speaker-diarization-community-1 은 Hugging Face 에서 사용 조건에 동의하고
읽기 토큰을 발급받아야 내려받을 수 있다.
"""
from __future__ import annotations

import importlib.util
import logging
import threading
from pathlib import Path

from ..application.errors import DiarizationError
from ..domain.models import SpeakerTurn

log = logging.getLogger(__name__)

MODEL_ID = "pyannote/speaker-diarization-community-1"
SAMPLE_RATE = 16000


class PyannoteDiarizer:
    def __init__(self, model_id: str = MODEL_ID) -> None:
        self._model_id = model_id
        self._pipelines: dict[str, object] = {}
        self._lock = threading.Lock()

    def available(self) -> bool:
        # 상위 패키지(pyannote)가 없으면 find_spec 이 None 대신 ModuleNotFoundError 를 던진다.
        try:
            return importlib.util.find_spec("pyannote.audio") is not None
        except ModuleNotFoundError:
            return False

    def diarize(self, audio: Path, hf_token: str, num_speakers: int | None) -> list[SpeakerTurn]:
        if not self.available():
            raise DiarizationError('화자 구분 기능이 설치되어 있지 않습니다. pip install "sorimal[diarization]"')
        try:
            import torch
            from faster_whisper import decode_audio

            pipeline = self._pipeline(hf_token)
            waveform = torch.from_numpy(decode_audio(str(audio), sampling_rate=SAMPLE_RATE)).unsqueeze(0)
            kwargs = {"num_speakers": num_speakers} if num_speakers else {}
            output = pipeline({"waveform": waveform, "sample_rate": SAMPLE_RATE}, **kwargs)  # type: ignore[operator]
        except DiarizationError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise DiarizationError(f"화자 구분에 실패했습니다: {type(exc).__name__}: {exc}") from exc
        return annotation_to_turns(output)

    def _pipeline(self, hf_token: str):
        with self._lock:
            if hf_token not in self._pipelines:
                from pyannote.audio import Pipeline

                try:  # pyannote.audio 4.x
                    pipeline = Pipeline.from_pretrained(self._model_id, token=hf_token)
                except TypeError:  # 3.x 는 use_auth_token
                    pipeline = Pipeline.from_pretrained(self._model_id, use_auth_token=hf_token)
                if pipeline is None:
                    raise DiarizationError(
                        f"{self._model_id} 모델을 불러오지 못했습니다. Hugging Face 에서 모델 사용 조건에 동의했는지, "
                        "토큰이 올바른지 확인하세요."
                    )
                import torch

                if torch.cuda.is_available():
                    pipeline.to(torch.device("cuda"))
                self._pipelines[hf_token] = pipeline
            return self._pipelines[hf_token]


def annotation_to_turns(output) -> list[SpeakerTurn]:
    """pyannote 결과(4.x 의 DiarizeOutput 또는 3.x 의 Annotation)를 SpeakerTurn 목록으로 바꾼다."""
    annotation = getattr(output, "speaker_diarization", output)
    return [
        SpeakerTurn(float(segment.start), float(segment.end), str(label))
        for segment, _track, label in annotation.itertracks(yield_label=True)
    ]
