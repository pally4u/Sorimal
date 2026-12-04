"""계층을 조립한다 (의존성 주입)."""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .application.jobs import JobService
from .application.settings_service import SettingsService
from .infrastructure.diarization import PyannoteDiarizer
from .infrastructure.embedding import OllamaEmbedderFactory
from .infrastructure.llm.factory import SdkLlmFactory
from .infrastructure.storage import FileResultStore, InMemoryJobRepository, JsonSettingsRepository
from .infrastructure.whisper import FasterWhisperTranscriber
from .infrastructure.youtube import YtDlpDownloader
from .presentation.api import Container


def data_home() -> Path:
    """설정·결과를 두는 폴더. 저장소 밖(~/.sorimal)이 기본이라 키가 git 에 들어갈 일이 없다."""
    return Path(os.environ.get("SORIMAL_HOME") or Path.home() / ".sorimal").expanduser()


def build_container(home: Path | None = None, extra_hosts: set[str] | None = None) -> Container:
    home = home or data_home()
    home.mkdir(parents=True, exist_ok=True)
    settings_repo = JsonSettingsRepository(home / "settings.json")
    store = FileResultStore(home)
    transcriber = FasterWhisperTranscriber()
    diarizer = PyannoteDiarizer()
    llm_factory = SdkLlmFactory()
    embedders = OllamaEmbedderFactory()
    # 받아쓰기는 CPU·GPU 를 크게 쓰므로 한 번에 한 작업만 돌린다.
    runner = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sorimal-job")
    jobs = JobService(
        jobs=InMemoryJobRepository(),
        settings=settings_repo,
        downloader=YtDlpDownloader(),
        transcriber=transcriber,
        diarizer=diarizer,
        llm_factory=llm_factory,
        store=store,
        runner=runner,
        embedders=embedders,
    )
    settings = SettingsService(settings_repo, llm_factory, transcriber, diarizer, embedders)
    container = Container(jobs=jobs, settings=settings, store=store)
    if extra_hosts:
        container.allowed_hosts = container.allowed_hosts | frozenset(h.lower() for h in extra_hosts)
    return container
