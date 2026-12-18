"""Testes da API com TestClient (lifespan ativo, FakeProvider, Chroma em tmp_path)."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rag_rh.api.main import create_app
from rag_rh.config import Settings

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def make_settings(tmp_path: Path, **overrides: object) -> Settings:
    """Config isolada do .env, com índice em diretório temporário."""
    return Settings(
        _env_file=None,
        llm_provider="fake",
        chroma_dir=str(tmp_path / "chroma"),
        data_dir=str(DATA_DIR),
        **overrides,
    )


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    """Cliente com lifespan e REFUSE_SCORE=MIN_SCORE=0 para não recusar no fake."""
    with TestClient(create_app(make_settings(tmp_path, refuse_score=0.0, min_score=0.0))) as c:
        yield c


def test_health_has_chunks(client: TestClient) -> None:
    """GET /health → 200 com campo chunks."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok", "chunks": 0, "ingest_enabled": True,
                "debug_enabled": False, "rag_mode": "v1", "tracing_active": False,
    }


def test_ingest_indexes_policies(client: TestClient) -> None:
    """POST /ingest → 200 com chunks > 0; /health reflete; reingestão não duplica."""
    response = client.post("/ingest")
    assert response.status_code == 200
    n = response.json()["chunks"]
    assert n > 0
    assert client.get("/health").json()["chunks"] == n

    assert client.post("/ingest").json() == {"chunks": n}
    assert client.get("/health").json()["chunks"] == n


def test_ask_after_ingest(client: TestClient) -> None:
    """POST /ask após ingest → 200 com o contrato do DATA_MODEL."""
    client.post("/ingest")
    response = client.post("/ask", json={"question": "Em quantas partes posso dividir as férias?"})

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"answer", "refused", "sources", "latency_ms", "tokens"}
    assert body["refused"] is False
    assert body["answer"]
    assert body["sources"]
    assert set(body["sources"][0]) == {"doc", "section", "excerpt", "score"}
    assert set(body["tokens"]) == {"prompt", "completion"}


def test_ask_refused_out_of_scope(tmp_path: Path) -> None:
    """Com REFUSE_SCORE=1.0 a pergunta é recusada (200, refused=True, sem fontes)."""
    with TestClient(create_app(make_settings(tmp_path, refuse_score=1.0))) as c:
        c.post("/ingest")
        body = c.post("/ask", json={"question": "Quem ganhou a Copa?"}).json()
    assert body["refused"] is True
    assert body["sources"] == []


def test_ask_without_ingest_returns_503(client: TestClient) -> None:
    """POST /ask com índice vazio → 503."""
    response = client.post("/ask", json={"question": "Quantos dias de férias?"})
    assert response.status_code == 503
    assert "ingest" in response.json()["detail"]


@pytest.mark.parametrize(
    "payload",
    [{"pergunta": "Quantos dias de férias?"}, {}, {"question": ""}, {"question": 123}],
)
def test_ask_invalid_body_returns_422(client: TestClient, payload: dict[str, object]) -> None:
    """Body inválido → 422 sem stack trace."""
    response = client.post("/ask", json=payload)
    assert response.status_code == 422
    body = response.json()
    assert body["detail"] == "Entrada inválida"
    assert "Traceback" not in response.text


def test_unexpected_error_returns_500_without_trace(tmp_path: Path) -> None:
    """Erro inesperado no pipeline → 500 genérico, sem stack trace nem mensagem interna."""
    app = create_app(make_settings(tmp_path, refuse_score=0.0, min_score=0.0))
    with TestClient(app, raise_server_exceptions=False) as c:
        c.post("/ingest")

        def boom(question: str) -> dict[str, object]:
            raise RuntimeError("segredo interno")

        app.state.pipeline.ask = boom
        response = c.post("/ask", json={"question": "Quantos dias de férias?"})

    assert response.status_code == 500
    assert response.json() == {"detail": "Erro interno"}
    assert "segredo" not in response.text and "Traceback" not in response.text
