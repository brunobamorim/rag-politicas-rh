"""Testes do endpoint /health e da config."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rag_rh.api.main import create_app
from rag_rh.config import Settings


def test_health_returns_ok(tmp_path: Path) -> None:
    """GET /health devolve 200, status ok e a contagem de chunks."""
    settings = Settings(_env_file=None, chroma_dir=str(tmp_path / "chroma"))
    with TestClient(create_app(settings)) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok", "chunks": 0, "ingest_enabled": True,
                "debug_enabled": False, "rag_mode": "v1", "tracing_active": False,
    }


def test_settings_defaults_to_fake_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sem variáveis definidas, o provedor padrão é o fake."""
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    settings = Settings(_env_file=None)
    assert settings.llm_provider == "fake"
    assert settings.top_k == 4
