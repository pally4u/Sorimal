"""faster-whisper 받아쓰기. GPU 가 있으면 GPU, 없거나 실패하면 CPU 로 실행한다(실패 사실은 경고로 남긴다)."""
from __future__ import annotations

import gc
import logging
import threading
from pathlib import Path

from ..application.errors import TranscribeError
from ..application.ports import ProgressCallback, TranscribeOptions, TranscriptionResult
from ..domain.models import Segment, Transcript
from ..domain.settings import WhisperDevice, WhisperSpeed

log = logging.getLogger(__name__)

# GPU: int8_float16 은 float16 보다 VRAM 을 절반 가까이 덜 써서 4GB 급 GPU 에서도 large 모델이 돈다.
_COMPUTE_TYPES = {"cuda": "int8_float16", "cpu": "int8"}
# 빠르게: 묶음 처리(BatchedInferencePipeline). 메모리가 모자라면 묶음 크기를 줄이고, 그래도 안 되면 순차 처리한다.
FAST_BATCH_SIZES = (8, 4)
ACCURATE_BEAM = 5
# 용어 힌트(hotwords) 토큰 한도. Whisper 는 프롬프트와 출력을 합쳐 448 토큰이다.
# 한국어 30초 창의 출력은 실측 최대 165 토큰이라 출력 몫을 180 토큰 넘게 남긴다.
# 순차 처리는 앞 문맥(최대 223 토큰)이 함께 들어가 힌트 몫이 작다.
HOTWORD_TOKENS_BATCHED = 120
HOTWORD_TOKENS_SEQUENTIAL = 40


def _is_out_of_memory(exc: Exception) -> bool:
    return "out of memory" in str(exc).lower()


def cuda_device_count() -> int:
    try:
        import ctranslate2

        return ctranslate2.get_cuda_device_count()
    except Exception:  # noqa: BLE001 — CUDA 런타임이 없거나 깨져 있으면 GPU 없음으로 본다
        log.warning("CUDA 장치 확인 실패", exc_info=True)
        return 0


def fit_hotwords(terms: tuple[str, ...], count_tokens, budget: int) -> tuple[str | None, int]:
    """앞에서부터 토큰 한도 안에 드는 용어만 ', ' 로 잇는다. (힌트 문자열, 넣은 용어 수)."""
    used: list[str] = []
    for term in terms:
        candidate = ", ".join([*used, term])
        if count_tokens(" " + candidate) > budget:
            break
        used.append(term)
    return (", ".join(used) or None), len(used)


def resolve_device(requested: WhisperDevice, cuda_count: int) -> str:
    if requested is WhisperDevice.CPU:
        return "cpu"
    if requested is WhisperDevice.CUDA:
        if cuda_count == 0:
            raise TranscribeError("GPU(CUDA)를 찾지 못했습니다. 설정에서 장치를 '자동' 또는 'CPU'로 바꾸세요.")
        return "cuda"
    return "cuda" if cuda_count > 0 else "cpu"


class FasterWhisperTranscriber:
    def __init__(self, download_root: Path | None = None) -> None:
        self._download_root = download_root
        self._models: dict[tuple[str, str], object] = {}
        self._lock = threading.Lock()

    def cuda_available(self) -> bool:
        return cuda_device_count() > 0

    def transcribe(self, audio: Path, options: TranscribeOptions, progress: ProgressCallback) -> TranscriptionResult:
        device = resolve_device(options.device, cuda_device_count())
        warnings: list[str] = []
        try:
            transcript, method = self._run(audio, options, device, progress, warnings)
        except TranscribeError:
            raise
        except Exception as exc:  # noqa: BLE001
            if device != "cuda" or options.device is WhisperDevice.CUDA:
                raise TranscribeError(f"받아쓰기에 실패했습니다: {type(exc).__name__}: {exc}") from exc
            # 자동 모드에서 GPU 실행이 실패하면(cuDNN·cuBLAS 누락, VRAM 부족 등) CPU 로 한 번 더 시도한다.
            warnings.append(f"GPU 받아쓰기 실패({type(exc).__name__}: {exc}) — CPU 로 다시 받아썼습니다.")
            log.warning("GPU 받아쓰기 실패, CPU 로 재시도", exc_info=True)
            device = "cpu"
            try:
                transcript, method = self._run(audio, options, device, progress, warnings)
            except Exception as cpu_exc:  # noqa: BLE001
                raise TranscribeError(f"받아쓰기에 실패했습니다: {type(cpu_exc).__name__}: {cpu_exc}") from cpu_exc
        engine = f"faster-whisper {options.model} / {device} {_COMPUTE_TYPES[device]} / {method}"
        return TranscriptionResult(transcript=transcript, engine=engine, warnings=warnings)

    def release(self) -> None:
        with self._lock:
            self._models.clear()
        gc.collect()

    def _run(
        self, audio: Path, options: TranscribeOptions, device: str, progress: ProgressCallback, warnings: list[str]
    ) -> tuple[Transcript, str]:
        progress(0.0, f"Whisper {options.model} 모델 준비 중 ({device})")
        model = self._model(options.model, device)
        if options.speed is WhisperSpeed.FAST:
            from faster_whisper import BatchedInferencePipeline

            pipeline = BatchedInferencePipeline(model=model)
            hotwords = self._hotwords(model, options, HOTWORD_TOKENS_BATCHED, warnings)
            for batch_size in FAST_BATCH_SIZES:
                try:
                    segments, info = pipeline.transcribe(
                        str(audio), language=options.language, batch_size=batch_size, beam_size=1, hotwords=hotwords
                    )
                    return self._collect(segments, info, progress), f"빠르게(묶음 {batch_size}, beam 1)"
                except Exception as exc:  # noqa: BLE001
                    if not _is_out_of_memory(exc):
                        raise
                    warnings.append(f"묶음 {batch_size}개 처리에 메모리가 부족해 줄여서 다시 받아썼습니다.")
                    log.warning("묶음 받아쓰기 메모리 부족(batch=%s)", batch_size, exc_info=True)
            warnings.append("묶음 처리에 쓸 메모리가 부족해 순차 처리(beam 1)로 받아썼습니다.")
            hotwords = self._hotwords(model, options, HOTWORD_TOKENS_SEQUENTIAL, warnings)
            segments, info = model.transcribe(  # type: ignore[attr-defined]
                str(audio), language=options.language, vad_filter=True, beam_size=1, hotwords=hotwords
            )
            return self._collect(segments, info, progress), "순차(beam 1)"
        hotwords = self._hotwords(model, options, HOTWORD_TOKENS_SEQUENTIAL, warnings)
        segments, info = model.transcribe(  # type: ignore[attr-defined]
            str(audio), language=options.language, vad_filter=True, beam_size=ACCURATE_BEAM, hotwords=hotwords
        )
        return self._collect(segments, info, progress), f"정확하게(순차, beam {ACCURATE_BEAM})"

    @staticmethod
    def _hotwords(model, options: TranscribeOptions, budget: int, warnings: list[str]) -> str | None:
        if not options.hotwords:
            return None
        tokenizer = model.hf_tokenizer
        text, used = fit_hotwords(options.hotwords, lambda s: len(tokenizer.encode(s, add_special_tokens=False).ids), budget)
        if used < len(options.hotwords):
            warning = (
                f"용어 힌트 {len(options.hotwords)}개 중 앞의 {used}개만 받아쓰기에 넣었습니다"
                f"(받아쓰기 모델의 프롬프트 한도 {budget} 토큰). 중요한 용어를 앞에 두세요."
            )
            if warning not in warnings:
                warnings.append(warning)
        return text

    @staticmethod
    def _collect(segments_iter, info, progress: ProgressCallback) -> Transcript:
        duration = float(getattr(info, "duration", 0.0) or 0.0)
        segments: list[Segment] = []
        for seg in segments_iter:  # 실제 계산은 순회할 때 일어난다
            text = seg.text.strip()
            if text:
                segments.append(Segment(float(seg.start), float(seg.end), text))
            if duration > 0:
                progress(min(seg.end / duration, 1.0), f"받아쓰는 중 ({int(seg.end)}초 / {int(duration)}초)")
        return Transcript(tuple(segments), language=getattr(info, "language", None), duration=duration or None)

    def _model(self, name: str, device: str):
        key = (name, device)
        with self._lock:
            if key not in self._models:
                from faster_whisper import WhisperModel

                self._models[key] = WhisperModel(
                    name,
                    device=device,
                    compute_type=_COMPUTE_TYPES[device],
                    download_root=str(self._download_root) if self._download_root else None,
                )
            return self._models[key]
