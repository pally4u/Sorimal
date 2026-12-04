from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .. import __version__
from ..application.errors import ApplicationError, NotFoundError
from ..application.jobs import CreateJobCommand, JobService
from ..application.ports import ResultStore
from ..application.settings_service import SettingsService
from ..domain.document import DocumentType
from ..domain.errors import DomainError
from ..domain.models import ProcessingMode, SourceType
from ..domain.policy import ensure_audio_filename
from ..domain.providers import ProviderKind
from .schemas import (
    CorrectionIn,
    TermsIn,
    TermsOut,
    EmbeddingStatusOut,
    EstimateOut,
    JobDetailOut,
    JobSummaryOut,
    ModelsOut,
    SettingsIn,
    SettingsOut,
    TestOut,
)

log = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"
CSRF_HEADER = "x-sorimal"
LOCAL_HOSTS = {"127.0.0.1", "localhost", "[::1]", "testserver"}
_COPY_CHUNK = 1024 * 1024
DOWNLOAD_NAMES = {"transcript": "원문", "transcript_raw": "원문_교정전", "summary": "요약"}


@dataclass
class Container:
    jobs: JobService
    settings: SettingsService
    store: ResultStore
    max_upload_bytes: int = 2 * 1024**3
    allowed_hosts: frozenset[str] = frozenset(LOCAL_HOSTS)


def create_app(container: Container) -> FastAPI:
    app = FastAPI(title="Sorimal", version=__version__, docs_url=None, redoc_url=None)

    @app.middleware("http")
    async def guard(request: Request, call_next):
        # DNS 리바인딩 방지: 로컬 주소로 들어온 요청만 받는다.
        host = (request.headers.get("host") or "").rsplit(":", 1)[0].lower()
        if host not in container.allowed_hosts:
            return JSONResponse({"detail": "허용되지 않은 Host 입니다."}, status_code=403)
        # 다른 웹사이트가 브라우저를 통해 몰래 보내는 요청(CSRF) 방지: 변경 요청에는 전용 헤더를 요구한다.
        if request.method not in ("GET", "HEAD", "OPTIONS") and request.headers.get(CSRF_HEADER) != "1":
            return JSONResponse({"detail": "요청 헤더가 올바르지 않습니다."}, status_code=403)
        return await call_next(request)

    @app.exception_handler(NotFoundError)
    async def not_found(_: Request, exc: NotFoundError):
        return JSONResponse({"detail": str(exc)}, status_code=404)

    @app.exception_handler(DomainError)
    async def domain_error(_: Request, exc: DomainError):
        return JSONResponse({"detail": str(exc)}, status_code=400)

    @app.exception_handler(ApplicationError)
    async def app_error(_: Request, exc: ApplicationError):
        return JSONResponse({"detail": str(exc)}, status_code=400)

    # ---- 화면 ----
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    # ---- 설정 ----
    @app.get("/api/settings", response_model=SettingsOut)
    def get_settings() -> SettingsOut:
        return SettingsOut.build(container.settings.view(), container.settings.environment())

    @app.put("/api/settings", response_model=SettingsOut)
    def put_settings(body: SettingsIn) -> SettingsOut:
        view = container.settings.update(body.to_update())
        return SettingsOut.build(view, container.settings.environment())

    @app.get("/api/llm/{provider}/models", response_model=ModelsOut)
    def list_models(provider: ProviderKind) -> ModelsOut:
        return ModelsOut(models=container.settings.list_models(provider))

    @app.post("/api/llm/{provider}/test", response_model=TestOut)
    def test_llm(provider: ProviderKind) -> TestOut:
        return TestOut(reply=container.settings.test_llm(provider))

    @app.get("/api/embedding/status", response_model=EmbeddingStatusOut)
    def embedding_status() -> EmbeddingStatusOut:
        return EmbeddingStatusOut.build(container.settings.embedding_status())

    @app.post("/api/corrections", response_model=SettingsOut)
    def add_correction(body: CorrectionIn) -> SettingsOut:
        view = container.settings.add_correction(body.wrong, body.right)
        return SettingsOut.build(view, container.settings.environment())

    @app.post("/api/youtube/terms", response_model=TermsOut)
    def youtube_terms(body: TermsIn) -> TermsOut:
        return TermsOut(terms=list(container.jobs.suggest_terms(body.url.strip(), body.rights_confirmed)))

    # ---- 작업 ----
    @app.post("/api/jobs", response_model=JobSummaryOut, status_code=201)
    def create_job(
        source_type: SourceType = Form(...),
        mode: ProcessingMode = Form(ProcessingMode.WHISPER),
        url: str | None = Form(None),
        diarize: bool = Form(False),
        num_speakers: int | None = Form(None),
        rights_confirmed: bool = Form(False),
        doc_type: str | None = Form(None),
        terms: str = Form("", max_length=4000),
        use_captions: bool = Form(True),
        file: UploadFile | None = File(None),
    ) -> JobSummaryOut:
        document_type = DocumentType.parse(doc_type)  # 파일을 저장하기 전에 검사한다
        upload_path = None
        upload_name = None
        if source_type is SourceType.AUDIO_FILE:
            if file is None or not file.filename:
                raise DomainError("음성 파일을 올려 주세요.")
            upload_name = Path(file.filename).name
            upload_path = _save_upload(file, container, ensure_audio_filename(upload_name))
        command = CreateJobCommand(
            source_type=source_type,
            mode=mode,
            url=(url or "").strip() or None,
            upload_path=upload_path,
            upload_name=upload_name,
            diarize=diarize,
            num_speakers=num_speakers,
            rights_confirmed=rights_confirmed,
            doc_type=document_type,
            terms_text=terms,
            use_captions=use_captions,
        )
        return _summary(container, container.jobs.create(command))

    @app.get("/api/jobs", response_model=list[JobSummaryOut])
    def list_jobs() -> list[JobSummaryOut]:
        return [_summary(container, job) for job in container.jobs.list()]

    @app.get("/api/jobs/{job_id}", response_model=JobDetailOut)
    def get_job(job_id: str) -> JobDetailOut:
        job = container.jobs.get(job_id)
        return JobDetailOut.build(job, container.jobs.estimate(job))

    @app.post("/api/jobs/{job_id}/resummarize", response_model=JobSummaryOut, status_code=201)
    def resummarize(job_id: str) -> JobSummaryOut:
        return _summary(container, container.jobs.resummarize(job_id))

    @app.get("/api/estimate", response_model=EstimateOut)
    def estimate(media_seconds: float = Query(..., gt=0, le=24 * 3600)) -> EstimateOut:
        return EstimateOut(media_seconds=media_seconds, seconds=container.jobs.estimate_for_media(media_seconds))

    @app.get("/api/jobs/{job_id}/download/{kind}")
    def download(job_id: str, kind: str) -> FileResponse:
        if kind not in DOWNLOAD_NAMES:
            raise HTTPException(404, "알 수 없는 결과 종류입니다.")
        job = container.jobs.get(job_id)
        path = container.jobs.output_path(job_id, kind)
        stem = _safe_stem(job.title or job.id)
        filename = f"{stem}_{DOWNLOAD_NAMES[kind]}{path.suffix}"
        return FileResponse(path, filename=filename, media_type="text/plain; charset=utf-8")

    return app


def _summary(container: Container, job) -> JobSummaryOut:
    return JobSummaryOut.build(job, container.jobs.estimate(job))


def _save_upload(file: UploadFile, container: Container, suffix: str) -> Path:
    target = container.store.new_upload_path(suffix)
    written = 0
    try:
        with target.open("wb") as out:
            while chunk := file.file.read(_COPY_CHUNK):
                written += len(chunk)
                if written > container.max_upload_bytes:
                    raise DomainError(f"파일이 너무 큽니다(최대 {container.max_upload_bytes // 1024**2}MB).")
                out.write(chunk)
    except BaseException:
        target.unlink(missing_ok=True)
        raise
    return target


def _safe_stem(text: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in " -_" else "_" for ch in text).strip()
    return (cleaned or "sorimal")[:60]
