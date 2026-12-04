"""YtDlpDownloader — 실제 yt_dlp.YoutubeDL 을 가짜로 바꿔 옵션·결과 처리를 확인한다(네트워크 없음)."""
from __future__ import annotations

from pathlib import Path

import pytest
import yt_dlp

from sorimal.application.errors import DownloadError
from sorimal.infrastructure.youtube import YtDlpDownloader


class _FakeYdl:
    captured: dict = {}
    write_bytes: bytes = b"audio"
    fail: bool = False

    def __init__(self, options):
        type(self).captured = options
        self._options = options

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def extract_info(self, url, download):
        if type(self).fail:
            raise yt_dlp.utils.DownloadError("ERROR: Sign in to confirm")
        for hook in self._options["progress_hooks"]:
            hook({"status": "downloading", "total_bytes": 10, "downloaded_bytes": 5})
        self._path = Path(self._options["outtmpl"].replace("%(ext)s", "webm"))
        self._path.write_bytes(type(self).write_bytes)
        return {"title": "내 영상", "ext": "webm"}

    def prepare_filename(self, info):
        return str(self._path)


@pytest.fixture
def fake_ydl(monkeypatch):
    _FakeYdl.captured, _FakeYdl.write_bytes, _FakeYdl.fail = {}, b"audio", False
    monkeypatch.setattr(yt_dlp, "YoutubeDL", _FakeYdl)
    return _FakeYdl


def test_download_enables_deno_and_node_and_returns_audio(tmp_path, fake_ydl):
    events = []
    result = YtDlpDownloader().download("https://youtu.be/x", tmp_path, lambda r, m: events.append((r, m)))

    opts = fake_ydl.captured
    assert set(opts["js_runtimes"]) == {"deno", "node"}
    assert opts["format"] == "bestaudio/best" and opts["noplaylist"] is True
    assert result.path == tmp_path / "source.webm" and result.title == "내 영상"
    assert events == [(0.5, "유튜브 오디오를 받는 중 (50%)")]


def test_js_runtimes_option_accepted_by_real_yt_dlp():
    # 실제 yt-dlp 가 옵션을 받아들이는지(지원하지 않는 런타임 이름이면 ValueError).
    with yt_dlp.YoutubeDL({"quiet": True, "js_runtimes": {"deno": {}, "node": {}}}) as ydl:
        assert set(ydl.params["js_runtimes"]) == {"deno", "node"}


def test_download_error_mentions_runtime_hint(tmp_path, fake_ydl):
    fake_ydl.fail = True
    with pytest.raises(DownloadError, match="Node.js 22"):
        YtDlpDownloader().download("https://youtu.be/x", tmp_path, lambda r, m: None)


def test_zero_byte_download_is_failure(tmp_path, fake_ydl):
    fake_ydl.write_bytes = b""
    with pytest.raises(DownloadError, match="0바이트"):
        YtDlpDownloader().download("https://youtu.be/x", tmp_path, lambda r, m: None)
