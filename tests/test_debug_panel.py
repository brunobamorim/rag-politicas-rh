"""Testes do painel de debug "Como cheguei nesta resposta" (FakeProvider, sem rede)."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rag_rh.api.main import create_app
from rag_rh.config import Settings
from rag_rh.ingest import chunk_all
from rag_rh.providers import FakeEmbeddingProvider, FakeLLMProvider
from rag_rh.rag import SYSTEM_PROMPT, RAGPipeline
from rag_rh.store import ChromaStore

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
QUESTION = "Em quantas partes posso dividir minhas férias?"
DEBUG_KEYS = {"params", "all_chunks", "prompt", "timings_ms", "score_note"}


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory) -> ChromaStore:
    """Store temporário preenchido com chunk_all das 6 políticas."""
    store = ChromaStore(persist_dir=tmp_path_factory.mktemp("chroma"))
    store.index_chunks(chunk_all(DATA_DIR, 800, 100), FakeEmbeddingProvider())
    return store


def make_pipeline(store: ChromaStore, **overrides: object) -> RAGPipeline:
    """Pipeline fake com config isolada do .env."""
    config = Settings(_env_file=None, llm_provider="fake", **overrides)
    return RAGPipeline(
        store=store, llm=FakeLLMProvider(), embedder=FakeEmbeddingProvider(), config=config
    )


def test_ask_debug_has_all_fields(store: ChromaStore) -> None:
    """debug=True devolve params, all_chunks, prompt, timings_ms e score_note."""
    result = make_pipeline(store, refuse_score=0.0, min_score=0.0, top_k=4).ask(
        QUESTION, debug=True
    )
    debug = result["debug"]
    assert set(debug) == DEBUG_KEYS
    assert debug["params"]["top_k"] == 4 and debug["params"]["chunk_size"] == 800
    params = {"model", "embedding_model", "chunk_overlap", "refuse_score", "min_score"}
    assert params <= set(debug["params"])
    flags = [c["used_for_refuse_check"] for c in debug["all_chunks"]]
    assert flags == [True, False, False, False]
    assert len(debug["all_chunks"]) == 4
    assert debug["prompt"]["system"] == SYSTEM_PROMPT
    assert QUESTION in debug["prompt"]["user"]
    assert set(debug["timings_ms"]) == {"embedding", "search", "generation"}
    assert "cosseno" in debug["score_note"]


def test_all_chunks_marks_passed_and_discarded(store: ChromaStore) -> None:
    """all_chunks traz os descartados pelo min_score com passed=False."""
    scores = [
        c["score"]
        for c in make_pipeline(store, refuse_score=0.0, min_score=0.0).ask(QUESTION, debug=True)[
            "debug"
        ]["all_chunks"]
    ]
    threshold = (max(scores) + min(scores)) / 2
    result = make_pipeline(store, refuse_score=0.0, min_score=threshold).ask(QUESTION, debug=True)
    chunks = result["debug"]["all_chunks"]
    assert {c["passed"] for c in chunks} == {True, False}
    assert all(c["passed"] == (c["score"] >= threshold) for c in chunks)
    assert len(result["sources"]) == sum(c["passed"] for c in chunks)
    assert all(len(c["excerpt"]) <= 200 for c in chunks)


def test_refused_debug_has_empty_prompt_and_zero_generation(store: ChromaStore) -> None:
    """Recusa: prompt vazio, generation 0 e todos os trechos com passed=False."""
    debug = make_pipeline(store, refuse_score=1.0, min_score=1.0).ask(QUESTION, debug=True)["debug"]
    assert debug["prompt"] == {}
    assert debug["timings_ms"]["generation"] == 0
    assert debug["all_chunks"] and not any(c["passed"] for c in debug["all_chunks"])


def test_ask_without_debug_has_no_debug_key(store: ChromaStore) -> None:
    """Sem debug o retorno é o contrato de antes."""
    result = make_pipeline(store, refuse_score=0.0, min_score=0.0).ask(QUESTION)
    assert set(result) == {"answer", "refused", "sources", "latency_ms", "tokens"}


def make_client(tmp_path: Path, debug_enabled: bool) -> TestClient:
    """API fake (índice ainda vazio) com DEBUG_ENABLED configurável."""
    settings = Settings(
        _env_file=None,
        llm_provider="fake",
        chroma_dir=str(tmp_path / "chroma"),
        data_dir=str(DATA_DIR),
        refuse_score=0.0,
        min_score=0.0,
        debug_enabled=debug_enabled,
    )
    return TestClient(create_app(settings))


def test_settings_debug_disabled_by_default() -> None:
    """DEBUG_ENABLED é false por padrão."""
    assert Settings(_env_file=None).debug_enabled is False


def test_api_debug_enabled_and_requested(tmp_path: Path) -> None:
    """debug_enabled=True + debug=true → 200 com o objeto debug serializado."""
    with make_client(tmp_path, debug_enabled=True) as client:
        client.post("/ingest")
        response = client.post("/ask", json={"question": QUESTION, "debug": True})
    assert response.status_code == 200
    debug = response.json()["debug"]
    assert set(debug) == DEBUG_KEYS
    assert "temperature" in debug["params"]
    assert all(isinstance(c["passed"], bool) for c in debug["all_chunks"])


def test_api_refused_with_debug_shows_discarded_chunks(tmp_path: Path) -> None:
    """Recusa por REFUSE_SCORE + debug → params com os dois limiares e todos os trechos."""
    settings = Settings(
        _env_file=None,
        llm_provider="fake",
        chroma_dir=str(tmp_path / "chroma"),
        data_dir=str(DATA_DIR),
        refuse_score=1.0,
        min_score=0.0,
        debug_enabled=True,
    )
    with TestClient(create_app(settings)) as client:
        client.post("/ingest")
        response = client.post("/ask", json={"question": QUESTION, "debug": True})
    assert response.status_code == 200
    body = response.json()
    assert body["refused"] is True and body["sources"] == []
    debug = body["debug"]
    assert debug["params"]["refuse_score"] == 1.0
    assert debug["params"]["min_score"] == 0.0
    chunks = debug["all_chunks"]
    assert len(chunks) == settings.top_k
    assert all(c["passed"] is True and c["score"] < 1.0 for c in chunks)
    assert [c["used_for_refuse_check"] for c in chunks] == [True, False, False, False]
    assert chunks[0]["score"] == max(c["score"] for c in chunks)
    assert debug["prompt"] == {} and debug["timings_ms"]["generation"] == 0


def test_chat_page_renders_debug_on_refusal(tmp_path: Path) -> None:
    """A tela renderiza o painel também na recusa, explicando o refuse_score/min_score."""
    with make_client(tmp_path, debug_enabled=False) as client:
        html = client.get("/").text
    assert "renderDebug(data.debug, data.refused)" in html
    assert "ficou abaixo do refuse_score" in html
    assert "nenhum trecho atingiu o min_score" in html
    assert '["refuse_score", p.refuse_score]' in html


def test_api_debug_disabled_ignores_request(tmp_path: Path) -> None:
    """debug_enabled=False + debug=true → campo ignorado, sem debug na resposta."""
    with make_client(tmp_path, debug_enabled=False) as client:
        client.post("/ingest")
        response = client.post("/ask", json={"question": QUESTION, "debug": True})
    assert response.status_code == 200
    body = response.json()
    assert "debug" not in body
    assert set(body) == {"answer", "refused", "sources", "latency_ms", "tokens"}


def test_api_debug_enabled_but_not_requested(tmp_path: Path) -> None:
    """debug_enabled=True sem debug no body → resposta normal, sem o campo."""
    with make_client(tmp_path, debug_enabled=True) as client:
        client.post("/ingest")
        response = client.post("/ask", json={"question": QUESTION})
    assert response.status_code == 200
    assert "debug" not in response.json()


def test_chat_page_has_debug_checkbox_unchecked(tmp_path: Path) -> None:
    """A tela tem o checkbox de debug, desmarcado por padrão."""
    with make_client(tmp_path, debug_enabled=False) as client:
        html = client.get("/").text
    assert 'id="debug-toggle"' in html
    tag = html[html.index('<input type="checkbox" id="debug-toggle"') :].split(">", 1)[0]
    assert "checked" not in tag
