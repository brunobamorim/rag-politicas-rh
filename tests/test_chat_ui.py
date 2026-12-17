"""Testes da tela de chat web (sem rede: LLM_PROVIDER=fake)."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rag_rh.api.main import create_app
from rag_rh.config import Settings


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    """Cliente da API com provedor fake e Chroma temporário."""
    settings = Settings(_env_file=None, llm_provider="fake", chroma_dir=str(tmp_path / "chroma"))
    with TestClient(create_app(settings)) as c:
        yield c


def test_root_serves_chat_page(client: TestClient) -> None:
    """GET / → 200 com o HTML da tela de chat."""
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "Reindexar políticas" in response.text
    assert "fetch(url" in response.text


def test_static_index_is_served(client: TestClient) -> None:
    """GET /static/index.html → 200 e mesmo conteúdo de GET /."""
    response = client.get("/static/index.html")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert response.text == client.get("/").text


def test_page_uses_api_endpoints_and_no_external_assets(client: TestClient) -> None:
    """A página chama /ask e /ingest, mostra recusa e não carrega nada de fora."""
    html = client.get("/").text
    for needle in ('"/ask"', '"/ingest"', "Não encontrei isso nas políticas", "latência:"):
        assert needle in html
    assert "http://" not in html and "https://" not in html


def test_root_not_in_openapi(client: TestClient) -> None:
    """A rota da página não polui o contrato da API."""
    assert "/" not in client.get("/openapi.json").json()["paths"]
