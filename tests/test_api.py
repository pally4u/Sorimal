import pytest
from fastapi.testclient import TestClient

from fakes import (
    FakeDiarizer,
    FakeDownloader,
    FakeEmbedderFactory,
    FakeLlmFactory,
    FakeTranscriber,
    ImmediateRunner,
    MemorySettingsRepo,
)
from sorimal.application.jobs import JobService
from sorimal.application.settings_service import SettingsService
from sorimal.infrastructure.storage import FileResultStore, InMemoryJobRepository
from sorimal.presentation.api import Container, create_app

H = {"x-sorimal": "1"}


@pytest.fixture
def setup(tmp_path):
    repo = MemorySettingsRepo()
    store = FileResultStore(tmp_path)
    factory = FakeLlmFactory()
    transcriber = FakeTranscriber()
    diarizer = FakeDiarizer()
    jobs = JobService(
        jobs=InMemoryJobRepository(),
        settings=repo,
        downloader=FakeDownloader(),
        transcriber=transcriber,
        diarizer=diarizer,
        llm_factory=factory,
        store=store,
        runner=ImmediateRunner(),
    )
    container = Container(
        jobs=jobs,
        settings=SettingsService(repo, factory, transcriber, diarizer, FakeEmbedderFactory(installed=False)),
        store=store,
        max_upload_bytes=1024,
    )
    return TestClient(create_app(container)), repo, tmp_path


def test_화면과_정적_파일(setup):
    client, _, _ = setup
    assert "소리말" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200


def test_설정_조회는_키를_가린다(setup):
    client, repo, _ = setup
    repo.settings.llm.config().api_key = "secret-key-abcd"
    body = client.get("/api/settings").json()
    assert "secret-key" not in str(body)
    ollama = next(p for p in body["providers"] if p["kind"] == "ollama")
    assert ollama["api_key_hint"] == "…abcd"
    assert body["diarization_available"] is True


def test_설정_변경(setup):
    client, repo, _ = setup
    r = client.put(
        "/api/settings",
        headers=H,
        json={"provider": "gemini", "providers": {"gemini": {"api_key": "AIza-test-9999", "model": "gemini-x"}}},
    )
    assert r.status_code == 200, r.text
    assert r.json()["provider"] == "gemini"
    assert repo.settings.llm.config().api_key == "AIza-test-9999"


def test_잘못된_설정은_400(setup):
    client, _, _ = setup
    r = client.put("/api/settings", headers=H, json={"providers": {"ollama": {"base_url": "nohttp"}}})
    assert r.status_code == 400 and "http" in r.json()["detail"]


def test_변경_요청에는_전용_헤더가_필요(setup):
    client, _, _ = setup
    assert client.put("/api/settings", json={}).status_code == 403
    assert client.post("/api/jobs", data={"source_type": "youtube"}).status_code == 403


def test_다른_Host_는_거부(setup):
    client, _, _ = setup
    assert client.get("/api/settings", headers={"host": "evil.example:8765"}).status_code == 403


def test_음성_파일_작업_생성부터_결과_내려받기까지(setup):
    client, _, tmp_path = setup
    r = client.post(
        "/api/jobs",
        headers=H,
        data={"source_type": "audio_file", "mode": "whisper"},
        files={"file": ("회의 녹음.mp3", b"ID3fake-audio", "audio/mpeg")},
    )
    assert r.status_code == 201, r.text
    job_id = r.json()["id"]

    detail = client.get(f"/api/jobs/{job_id}").json()
    assert detail["status"] == "done" and detail["progress"] == 1.0
    assert "소리말 테스트" in detail["transcript"] and detail["summary"].startswith("# 회의 녹음")
    assert "## 한 줄 요약" in detail["summary"] and detail["doc_type"] == "general"
    assert detail["doc_type_label"] == "일반 영상" and detail["summary_stats"]["sections"] == 1
    assert [j["id"] for j in client.get("/api/jobs").json()] == [job_id]

    summary = client.get(f"/api/jobs/{job_id}/download/summary")
    assert summary.status_code == 200 and "테스트 요약" in summary.text
    assert "attachment" in summary.headers["content-disposition"]
    transcript = client.get(f"/api/jobs/{job_id}/download/transcript")
    assert "안녕하세요." in transcript.text
    assert client.get(f"/api/jobs/{job_id}/download/meta").status_code == 404
    assert not list((tmp_path / "incoming").glob("*"))  # 업로드 임시 파일이 남지 않는다


def test_유튜브_작업은_이용_확인이_없으면_400(setup):
    client, _, _ = setup
    r = client.post("/api/jobs", headers=H, data={"source_type": "youtube", "url": "https://youtu.be/abc"})
    assert r.status_code == 400 and "이용약관" in r.json()["detail"]
    r = client.post(
        "/api/jobs",
        headers=H,
        data={"source_type": "youtube", "url": "https://youtu.be/abc", "rights_confirmed": "true"},
    )
    assert r.status_code == 201 and client.get(f"/api/jobs/{r.json()['id']}").json()["status"] == "done"


def test_허용하지_않는_파일_형식과_큰_파일은_400(setup):
    client, _, tmp_path = setup
    r = client.post("/api/jobs", headers=H, data={"source_type": "audio_file"}, files={"file": ("a.pdf", b"x")})
    assert r.status_code == 400 and "지원하지 않는" in r.json()["detail"]
    r = client.post("/api/jobs", headers=H, data={"source_type": "audio_file"}, files={"file": ("a.mp3", b"x" * 2048)})
    assert r.status_code == 400 and "너무 큽니다" in r.json()["detail"]
    assert not list((tmp_path / "incoming").glob("*"))


def test_파일_없이_음성_작업은_400(setup):
    client, _, _ = setup
    r = client.post("/api/jobs", headers=H, data={"source_type": "audio_file"})
    assert r.status_code == 400


def test_없는_작업은_404(setup):
    client, _, _ = setup
    assert client.get("/api/jobs/0123").status_code == 404
    assert client.get("/api/jobs/0123/download/summary").status_code == 404


def test_모델_목록과_연결_확인(setup):
    client, _, _ = setup
    assert client.get("/api/llm/ollama/models").json() == {"models": ["m1", "m2"]}
    r = client.post("/api/llm/ollama/test", headers=H)
    assert r.status_code == 200 and r.json()["reply"]
    assert client.get("/api/llm/unknown/models").status_code == 422


def test_문서_유형을_골라_작업을_만든다(setup):
    client, _, _ = setup
    r = client.post(
        "/api/jobs",
        headers=H,
        data={"source_type": "audio_file", "mode": "whisper", "doc_type": "meeting"},
        files={"file": ("a.mp3", b"ID3fake", "audio/mpeg")},
    )
    assert r.status_code == 201, r.text
    detail = client.get(f"/api/jobs/{r.json()['id']}").json()
    assert detail["doc_type"] == "meeting" and "## 안건별 논의" in detail["summary"]


def test_모르는_문서_유형은_400이고_업로드를_남기지_않는다(setup):
    client, _, tmp_path = setup
    r = client.post(
        "/api/jobs",
        headers=H,
        data={"source_type": "audio_file", "doc_type": "podcast"},
        files={"file": ("a.mp3", b"ID3fake", "audio/mpeg")},
    )
    assert r.status_code == 400 and "문서 유형" in r.json()["detail"]
    assert not list((tmp_path / "incoming").glob("*"))


def test_임베딩_상태와_새_설정(setup):
    client, repo, _ = setup
    status = client.get("/api/embedding/status").json()
    assert status == {
        "model": "bge-m3",
        "enabled": True,
        "installed": False,
        "message": "가짜 상태",
        "install_command": "ollama pull bge-m3",
    }
    body = {"whisper_speed": "accurate", "ollama_think": True, "embedding_enabled": False, "embedding_model": "bge-m3"}
    out = client.put("/api/settings", headers=H, json=body).json()
    assert out["whisper_speed"] == "accurate" and out["ollama_think"] is True and out["embedding_enabled"] is False
    assert repo.settings.whisper.speed.value == "accurate"
