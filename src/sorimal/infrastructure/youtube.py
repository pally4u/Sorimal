"""yt-dlp 로 유튜브 영상의 오디오만 받는다 (ffmpeg 후처리 없이 원본 오디오 스트림 그대로)."""
from __future__ import annotations

from pathlib import Path

from ..application.errors import DownloadError
from ..application.ports import CaptionLookup, DownloadedAudio, ProgressCallback, VideoInfo
from ..domain.captions import ORIGINAL_SUFFIX, pick_auto_caption_language, pick_caption_language
from ..domain.models import CaptionSource
from .subtitles import parse_vtt

_JS_RUNTIME_HINT = (
    " 유튜브는 서명 해제에 JavaScript 런타임이 필요합니다. Deno(https://deno.com) 또는 Node.js 22 이상이 "
    "PATH 에 있는지, yt-dlp 가 최신인지(pip install -U \"yt-dlp[default]\") 확인하세요."
)

# yt-dlp 기본값은 deno 하나뿐이다. Node.js(22+)가 있는 PC 도 그대로 쓸 수 있게 함께 켠다.
JS_RUNTIMES = {"deno": {}, "node": {}}


class YtDlpDownloader:
    def download(self, url: str, workdir: Path, progress: ProgressCallback) -> DownloadedAudio:
        import yt_dlp

        def hook(event: dict) -> None:
            if event.get("status") == "downloading":
                total = event.get("total_bytes") or event.get("total_bytes_estimate")
                done = event.get("downloaded_bytes") or 0
                if total:
                    progress(done / total, f"유튜브 오디오를 받는 중 ({done * 100 // total}%)")

        options = {
            "format": "bestaudio/best",
            "outtmpl": str(workdir / "source.%(ext)s"),
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
            "noprogress": True,
            "progress_hooks": [hook],
            "js_runtimes": {name: dict(config) for name, config in JS_RUNTIMES.items()},
        }
        try:
            with yt_dlp.YoutubeDL(options) as ydl:
                info = ydl.extract_info(url, download=True)
                expected = Path(ydl.prepare_filename(info)) if info else None
        except yt_dlp.utils.DownloadError as exc:
            raise DownloadError(f"유튜브 오디오를 받지 못했습니다: {_clean(exc)}.{_JS_RUNTIME_HINT}") from exc

        if not info:
            raise DownloadError("유튜브 영상 정보를 가져오지 못했습니다(응답 0건)." + _JS_RUNTIME_HINT)
        path = expected if expected and expected.is_file() else _find_source(workdir)
        if path is None or path.stat().st_size == 0:
            raise DownloadError("다운로드가 끝났지만 오디오 파일이 없거나 0바이트입니다." + _JS_RUNTIME_HINT)
        meta = video_info(info)
        return DownloadedAudio(
            path=path, title=meta.title, description=meta.description, chapters=meta.chapters, duration=_duration(info)
        )

    def info(self, url: str) -> VideoInfo:
        import yt_dlp

        options = {
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
            "skip_download": True,
            "js_runtimes": {name: dict(config) for name, config in JS_RUNTIMES.items()},
        }
        try:
            with yt_dlp.YoutubeDL(options) as ydl:
                info = ydl.extract_info(url, download=False, process=False)
        except yt_dlp.utils.DownloadError as exc:
            raise DownloadError(f"유튜브 영상 정보를 가져오지 못했습니다: {_clean(exc)}.{_JS_RUNTIME_HINT}") from exc
        if not info:
            raise DownloadError("유튜브 영상 정보를 가져오지 못했습니다(응답 0건)." + _JS_RUNTIME_HINT)
        return video_info(info)


    def captions(self, url: str, language: str | None) -> CaptionLookup:
        """올린 사람이 만든 자막(info["subtitles"])을 먼저, 없으면 자동 생성 자막(automatic_captions)의
        원래 언어 트랙(-orig)을 본다. 번역 트랙은 쓰지 않는다."""
        import yt_dlp

        options = {
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
            "skip_download": True,
            "js_runtimes": {name: dict(config) for name, config in JS_RUNTIMES.items()},
        }
        try:
            with yt_dlp.YoutubeDL(options) as ydl:
                info = ydl.extract_info(url, download=False)
                if not info:
                    raise DownloadError("유튜브 영상 정보를 가져오지 못했습니다(응답 0건).")
                tracks = {
                    code: formats
                    for code, formats in (info.get("subtitles") or {}).items()
                    if code != "live_chat" and formats
                }
                originals = {
                    code[: -len(ORIGINAL_SUFFIX)]: formats
                    for code, formats in (info.get("automatic_captions") or {}).items()
                    if code.endswith(ORIGINAL_SUFFIX) and formats
                }
                chosen = pick_caption_language(tuple(tracks), (language, info.get("language")))
                source = CaptionSource.UPLOADER if chosen else None
                formats = tracks.get(chosen) if chosen else None
                if chosen is None:
                    chosen = pick_auto_caption_language(tuple(originals), language)
                    if chosen:
                        source, formats = CaptionSource.AUTO, originals[chosen]
                segments: tuple = ()
                if formats:
                    vtt = next((f for f in formats if f.get("ext") == "vtt" and f.get("url")), None)
                    if vtt is not None:
                        with ydl.urlopen(vtt["url"]) as response:
                            body = response.read().decode("utf-8", errors="replace")
                        segments = parse_vtt(body, rolling=source is CaptionSource.AUTO)
        except yt_dlp.utils.YoutubeDLError as exc:
            raise DownloadError(f"유튜브 자막을 확인하지 못했습니다: {_clean(exc)}") from exc
        except OSError as exc:
            raise DownloadError(f"유튜브 자막을 받지 못했습니다: {exc}") from exc
        return CaptionLookup(
            info=video_info(info),
            duration=_duration(info),
            language=chosen,
            source=source,
            segments=segments,
            languages=tuple(sorted(tracks)),
            auto_languages=tuple(sorted(originals)),
        )


def _duration(info: dict) -> float | None:
    try:
        seconds = float(info.get("duration") or 0)
    except (TypeError, ValueError):
        return None
    return seconds if seconds > 0 else None


def video_info(info: dict) -> VideoInfo:
    chapters = tuple(
        str(c.get("title")).strip() for c in (info.get("chapters") or []) if isinstance(c, dict) and c.get("title")
    )
    return VideoInfo(title=info.get("title"), description=info.get("description") or None, chapters=chapters)


def _find_source(workdir: Path) -> Path | None:
    candidates = [p for p in workdir.glob("source.*") if p.suffix not in (".part", ".ytdl")]
    return max(candidates, key=lambda p: p.stat().st_size) if candidates else None


def _clean(exc: Exception) -> str:
    return str(exc).replace("ERROR: ", "").strip()
