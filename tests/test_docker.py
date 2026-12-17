"""Testes da #9: ingestão automática na subida e higiene dos arquivos Docker (sem Docker)."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rag_rh.api.main import create_app
from rag_rh.config import Settings
from rag_rh.providers import FakeEmbeddingProvider

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


def make_settings(tmp_path: Path, auto_ingest: bool) -> Settings:
    """Settings fake com Chroma temporário."""
    return Settings(
        _env_file=None,
        llm_provider="fake",
        chroma_dir=str(tmp_path / "chroma"),
        data_dir=str(DATA_DIR),
        auto_ingest=auto_ingest,
    )


def test_auto_ingest_fills_empty_index_on_startup(tmp_path: Path) -> None:
    """AUTO_INGEST=true e índice vazio → /health já mostra os 30 chunks."""
    with TestClient(create_app(make_settings(tmp_path, auto_ingest=True))) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["chunks"] == 30
        ask = client.post("/ask", json={"question": "Posso vender minhas férias?"})
        assert ask.status_code == 200


def test_auto_ingest_disabled_by_default(tmp_path: Path) -> None:
    """Sem AUTO_INGEST o índice continua vazio (comportamento de antes)."""
    assert Settings(_env_file=None).auto_ingest is False
    with TestClient(create_app(make_settings(tmp_path, auto_ingest=False))) as client:
        assert client.get("/health").json()["chunks"] == 0


def test_auto_ingest_skips_when_index_has_data(tmp_path: Path) -> None:
    """Índice já preenchido (volume do Docker) → não reindexa na subida."""
    settings = make_settings(tmp_path, auto_ingest=True)
    with TestClient(create_app(settings)):
        pass
    calls: list[int] = []
    original = FakeEmbeddingProvider.embed

    def counting(self: FakeEmbeddingProvider, texts: list[str]) -> list[list[float]]:
        calls.append(len(texts))
        return original(self, texts)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(FakeEmbeddingProvider, "embed", counting)
        with TestClient(create_app(settings)) as client:
            assert client.get("/health").json()["chunks"] == 30
    assert calls == []


def test_auto_ingest_failure_does_not_break_startup(tmp_path: Path) -> None:
    """Provedor fora do ar na subida: a API sobe com índice vazio e loga o erro."""

    def broken(self: FakeEmbeddingProvider, texts: list[str]) -> list[list[float]]:
        raise ConnectionError("ollama fora do ar")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(FakeEmbeddingProvider, "embed", broken)
        with TestClient(create_app(make_settings(tmp_path, auto_ingest=True))) as client:
            response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["chunks"] == 0


def test_dockerignore_keeps_secrets_out() -> None:
    """.env e estado local não entram no contexto de build."""
    lines = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    for entry in (".env", ".env.*", ".venv", "chroma_data", ".git"):
        assert entry in lines


def test_dockerfile_copies_only_needed_paths_and_runs_as_non_root() -> None:
    """Sem `COPY . .` (o .env não pode entrar) e com usuário não-root."""
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    copies = [line for line in dockerfile.splitlines() if line.startswith("COPY")]
    assert copies and not any(line.split()[1] == "." for line in copies)
    assert not any(".env" in line for line in copies)
    assert "\nUSER app" in dockerfile
    assert "python:3.12-slim" in dockerfile


def test_compose_points_to_ollama_on_host() -> None:
    """Compose: Ollama no host, volume do Chroma, env_file .env e ingestão automática."""
    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "http://host.docker.internal:11434/v1" in compose
    assert "host.docker.internal:host-gateway" in compose
    assert "chroma_data:/data/chroma" in compose
    assert "path: .env" in compose
    assert 'AUTO_INGEST: "true"' in compose
