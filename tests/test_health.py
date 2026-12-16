"""Testes do endpoint /health."""

import pytest
from fastapi.testclient import TestClient

from rag_rh.api.main import app
from rag_rh.config import Settings


def test_health_returns_ok() -> None:
    """GET /health devolve 200 e status ok."""
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_settings_defaults_to_fake_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sem variáveis definidas, o provedor padrão é o fake."""
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    settings = Settings(_env_file=None)
    assert settings.llm_provider == "fake"
    assert settings.top_k == 4
