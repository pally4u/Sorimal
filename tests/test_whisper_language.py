"""받아쓰기 언어: 기본 ko, 설정에서 바꾼다('auto' = 자동 감지). 받아쓰기와 유튜브 자막 고르기에 같이 쓴다."""
from __future__ import annotations

import json
from dataclasses import replace

import pytest

from fakes import FakeDiarizer, FakeDownloader, FakeEmbedderFactory, FakeLlmFactory, FakeTranscriber, MemorySettingsRepo
from sorimal.application.settings_service import SettingsService, SettingsUpdate
from sorimal.domain.errors import DomainError
from sorimal.domain.settings import WhisperSettings, default_settings, normalize_language
from sorimal.infrastructure.storage import JsonSettingsRepository
from test_captions import URL, _service, _youtube


def test_기본_받아쓰기_언어는_한국어다():
    whisper = default_settings().whisper
    assert whisper.language == "ko" and whisper.fixed_language == "ko"


@pytest.mark.parametrize(
    ("value", "stored", "fixed"),
    [("", "ko", "ko"), (None, "ko", "ko"), (" EN ", "en", "en"), ("auto", "auto", None), ("AUTO", "auto", None)],
)
def test_언어_값_정리(value, stored, fixed):
    assert normalize_language(value) == stored
    assert WhisperSettings(language=stored).fixed_language == fixed


def test_언어_코드가_아니면_거절한다():
    bad = replace(default_settings(), whisper=WhisperSettings(language="k1"))
    with pytest.raises(DomainError):
        bad.validate()


@pytest.mark.parametrize(("saved", "loaded"), [("", "ko"), (None, "ko"), ("auto", "auto"), ("ja", "ja")])
def test_저장_파일의_언어를_읽는다_예전_빈_값은_기본_ko(tmp_path, saved, loaded):
    path = tmp_path / "settings.json"
    whisper = {"device": "auto", "preset": "balanced", "speed": "fast"}
    if saved is not None:
        whisper["language"] = saved
    path.write_text(json.dumps({"whisper": whisper}), encoding="utf-8")
    repo = JsonSettingsRepository(path)
    assert repo.load().whisper.language == loaded
    repo.save(repo.load())  # 다시 써도 같은 값
    assert JsonSettingsRepository(path).load().whisper.language == loaded


def _svc(repo):
    return SettingsService(repo, FakeLlmFactory(), FakeTranscriber(), FakeDiarizer(), FakeEmbedderFactory())


def test_설정에서_자동_감지로_바꾸고_비우면_기본으로_돌아간다():
    repo = MemorySettingsRepo()
    assert _svc(repo).update(SettingsUpdate(whisper_language="auto")).whisper_language == "auto"
    assert repo.settings.whisper.fixed_language is None
    assert _svc(repo).update(SettingsUpdate(whisper_language="")).whisper_language == "ko"


def test_기본_설정이면_자막_고르기와_받아쓰기에_ko_를_넘긴다(tmp_path):
    downloader = FakeDownloader()  # 자막 없음 → 받아쓴다
    jobs, transcriber, _ = _service(tmp_path, downloader)
    _youtube(jobs)
    assert downloader.caption_calls == [(URL, "ko")]
    assert transcriber.calls[0].language == "ko"


def test_자동_감지면_언어를_넘기지_않는다(tmp_path):
    settings = replace(default_settings(), whisper=WhisperSettings(language="auto"))
    downloader = FakeDownloader()
    jobs, transcriber, _ = _service(tmp_path, downloader, settings)
    _youtube(jobs)
    assert downloader.caption_calls == [(URL, None)]
    assert transcriber.calls[0].language is None
