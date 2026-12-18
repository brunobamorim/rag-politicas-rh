"""Testes do grafo LangGraph v2 (RAG_MODE=v2).

Casos cobertos:
  1. test_v2_answer_verified          — resposta gerada e aprovada pelo verificador.
  2. test_v2_verifier_retries_once    — 1ª verificação falha; redator refaz; 2ª aprovada.
  3. test_v2_verifier_refuses_twice   — verificador reprova duas vezes → recusa "unverifiable".
  4. test_v2_router_refuses_low_score — top-1 < REFUSE_SCORE → recusado antes do LLM.
  5. test_v2_graph_path_in_debug      — debug=True popula graph_path com todos os nós.
  6. test_v2_path_recorded_on_refusal — recusa pelo roteador registra nó roteador no path.
  7. test_v2_draft_count_increments   — draft_count aumenta a cada passagem pelo redator.
  8. test_health_exposes_rag_mode     — GET /health expõe rag_mode.
  9. test_v2_via_api                  — POST /ask com RAG_MODE=v2 retorna 200.
 10. test_v1_unaffected_by_v2_import  — testes v1 continuam passando com o novo import.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from rag_rh.api.main import create_app
from rag_rh.config import Settings
from rag_rh.ingest import chunk_all
from rag_rh.providers.base import LLMProvider, Message, Usage
from rag_rh.providers.fake import FakeEmbeddingProvider, FakeLLMProvider
from rag_rh.rag.graph import RagGraphV2, _parse_verifier_output
from rag_rh.store import ChromaStore

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "_env_file": None,
        "llm_provider": "fake",
        "chroma_dir": str(tmp_path / "chroma"),
        "data_dir": str(DATA_DIR),
        "auto_ingest": True,
        "refuse_score": 0.0,  # aceitar tudo por padrão
        "min_score": 0.0,
        "rag_mode": "v2",
        "debug_enabled": True,
    }
    return Settings(**(base | overrides))


def build_store(tmp_path: Path, settings: Settings) -> ChromaStore:
    """Store com as políticas indexadas."""
    store = ChromaStore(persist_dir=settings.chroma_dir)
    embedder = FakeEmbeddingProvider()
    chunks = chunk_all(Path(settings.data_dir), settings.chunk_size, settings.chunk_overlap)
    store.index_chunks(chunks, embedder)
    return store


class SequenceLLMProvider(LLMProvider):
    """LLM que devolve respostas pré-definidas em ordem; útil para controlar redator+verificador."""

    def __init__(self, responses: list[str]) -> None:
        self._iter = iter(responses)

    def generate(
        self, messages: list[Message], temperature: float | None = None
    ) -> tuple[str, Usage]:
        text = next(self._iter, "[fim-da-sequência]")
        return text, {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10}


VERIF_OK = '{"supported": true, "unsupported_claims": []}'
VERIF_FAIL = '{"supported": false, "unsupported_claims": ["afirmação inventada"]}'


# ---------------------------------------------------------------------------
# 1. Resposta verificada com sucesso
# ---------------------------------------------------------------------------


def test_v2_answer_verified(tmp_path: Path) -> None:
    """Roteador in-scope → recuperador → redator → verificador ok → resposta."""
    settings = make_settings(tmp_path)
    store = build_store(tmp_path, settings)
    llm = SequenceLLMProvider(["Resposta válida [ferias.md § X].", VERIF_OK])
    graph = RagGraphV2(store=store, llm=llm, embedder=FakeEmbeddingProvider(), config=settings)

    result = graph.ask("Quantos dias de férias tenho por ano?")

    assert result["refused"] is False
    assert "ferias.md" in result["answer"] or "Resposta válida" in result["answer"]
    assert result["sources"]


# ---------------------------------------------------------------------------
# 2. Verificador reprova 1ª vez; redator refaz; 2ª aprovada
# ---------------------------------------------------------------------------


def test_v2_verifier_retries_once(tmp_path: Path) -> None:
    """draft_count=1 → verificador falha → redator roda de novo → verificador ok."""
    settings = make_settings(tmp_path)
    store = build_store(tmp_path, settings)
    # Respostas em ordem: redator1, verificador1 (falha), redator2, verificador2 (ok)
    llm = SequenceLLMProvider([
        "Primeira tentativa.",
        VERIF_FAIL,
        "Segunda tentativa correta [ferias.md § Férias].",
        VERIF_OK,
    ])
    graph = RagGraphV2(store=store, llm=llm, embedder=FakeEmbeddingProvider(), config=settings)

    result = graph.ask("Posso vender férias?", debug=True)

    assert result["refused"] is False
    assert "Segunda tentativa" in result["answer"]
    # path deve conter dois nós "redator"
    nodes = [e["node"] for e in result["debug"]["graph_path"]]
    assert nodes.count("redator") == 2
    assert nodes.count("verificador") == 2


# ---------------------------------------------------------------------------
# 3. Verificador reprova duas vezes → recusa "unverifiable"
# ---------------------------------------------------------------------------


def test_v2_verifier_refuses_twice(tmp_path: Path) -> None:
    """Duas falhas consecutivas do verificador → refused=True, reason=unverifiable."""
    settings = make_settings(tmp_path)
    store = build_store(tmp_path, settings)
    llm = SequenceLLMProvider([
        "Tentativa 1.", VERIF_FAIL,
        "Tentativa 2.", VERIF_FAIL,
    ])
    graph = RagGraphV2(store=store, llm=llm, embedder=FakeEmbeddingProvider(), config=settings)

    result = graph.ask("Qual o prazo de aviso prévio?", debug=True)

    assert result["refused"] is True
    assert result.get("reason") == "unverifiable"
    nodes = [e["node"] for e in result["debug"]["graph_path"]]
    assert nodes.count("redator") == 2
    assert "recusa_final" in nodes


# ---------------------------------------------------------------------------
# 4. Roteador recusa por score baixo (sem chamar LLM)
# ---------------------------------------------------------------------------


def test_v2_router_refuses_low_score(tmp_path: Path) -> None:
    """top-1 < REFUSE_SCORE → recusa antes de qualquer chamada LLM."""
    settings = make_settings(tmp_path, refuse_score=1.1)  # impossível de satisfazer
    store = build_store(tmp_path, settings)
    mock_llm = MagicMock()
    graph = RagGraphV2(
        store=store, llm=mock_llm, embedder=FakeEmbeddingProvider(), config=settings
    )

    result = graph.ask("Quem ganhou a Copa do Mundo?")

    assert result["refused"] is True
    assert result.get("reason") == "low_score"
    mock_llm.generate.assert_not_called()


# ---------------------------------------------------------------------------
# 5. debug=True popula graph_path com todos os nós esperados
# ---------------------------------------------------------------------------


def test_v2_graph_path_in_debug(tmp_path: Path) -> None:
    """graph_path deve conter roteador, recuperador, redator, verificador."""
    settings = make_settings(tmp_path)
    store = build_store(tmp_path, settings)
    llm = SequenceLLMProvider(["Resposta ok.", VERIF_OK])
    graph = RagGraphV2(store=store, llm=llm, embedder=FakeEmbeddingProvider(), config=settings)

    result = graph.ask("Quanto recebo de vale-refeição?", debug=True)

    assert "debug" in result
    path = result["debug"]["graph_path"]
    node_names = [e["node"] for e in path]
    for expected in ("roteador", "recuperador", "redator", "verificador"):
        assert expected in node_names, f"nó '{expected}' ausente no graph_path"
    # Cada entrada deve ter ms e result
    for entry in path:
        assert "ms" in entry
        assert "result" in entry


# ---------------------------------------------------------------------------
# 6. Recusa pelo roteador registra nó no path
# ---------------------------------------------------------------------------


def test_v2_path_recorded_on_refusal(tmp_path: Path) -> None:
    """Mesmo em recusa pelo roteador, path contém o nó roteador."""
    settings = make_settings(tmp_path, refuse_score=1.1, debug_enabled=True)
    store = build_store(tmp_path, settings)
    graph = RagGraphV2(
        store=store, llm=MagicMock(), embedder=FakeEmbeddingProvider(), config=settings
    )
    result = graph.ask("Copa do Mundo?", debug=True)

    assert result["refused"] is True
    path = result["debug"]["graph_path"]
    assert any(e["node"] == "roteador" for e in path)
    assert all(e["node"] != "redator" for e in path)


# ---------------------------------------------------------------------------
# 7. draft_count incrementa corretamente
# ---------------------------------------------------------------------------


def test_v2_draft_count_increments(tmp_path: Path) -> None:
    """Após 2 passagens pelo redator, draft_count deve ser 2."""
    settings = make_settings(tmp_path)
    store = build_store(tmp_path, settings)
    llm = SequenceLLMProvider(["T1.", VERIF_FAIL, "T2.", VERIF_OK])
    graph = RagGraphV2(store=store, llm=llm, embedder=FakeEmbeddingProvider(), config=settings)
    result = graph.ask("Qual é a política de home-office?", debug=True)

    drafts = [e for e in result["debug"]["graph_path"] if e["node"] == "redator"]
    assert len(drafts) == 2
    assert drafts[0]["result"] == "draft_1"
    assert drafts[1]["result"] == "draft_2"


# ---------------------------------------------------------------------------
# 8. GET /health expõe rag_mode
# ---------------------------------------------------------------------------


def test_health_exposes_rag_mode(tmp_path: Path) -> None:
    """GET /health inclui rag_mode para a UI/monitoramento."""
    settings_v1 = make_settings(tmp_path, rag_mode="v1", auto_ingest=False)
    settings_v2 = make_settings(tmp_path, rag_mode="v2", auto_ingest=False)
    with TestClient(create_app(settings_v1)) as c:
        assert c.get("/health").json()["rag_mode"] == "v1"
    with TestClient(create_app(settings_v2)) as c:
        assert c.get("/health").json()["rag_mode"] == "v2"


# ---------------------------------------------------------------------------
# 9. POST /ask com RAG_MODE=v2 via API retorna 200
# ---------------------------------------------------------------------------


def test_v2_via_api(tmp_path: Path) -> None:
    """POST /ask com RAG_MODE=v2 retorna 200 e contrato esperado."""
    settings = make_settings(tmp_path)
    with TestClient(create_app(settings)) as client:
        resp = client.post("/ask", json={"question": "Posso vender férias?"})
    assert resp.status_code == 200
    body = resp.json()
    assert "answer" in body
    assert "refused" in body
    assert "sources" in body


# ---------------------------------------------------------------------------
# 10. v1 não é afetada pelo novo import
# ---------------------------------------------------------------------------


def test_v1_unaffected_by_v2_import(tmp_path: Path) -> None:
    """RAG_MODE=v1 continua usando RAGPipeline clássico."""
    from rag_rh.rag import RAGPipeline

    settings = make_settings(tmp_path, rag_mode="v1", auto_ingest=False)
    with TestClient(create_app(settings)) as client:
        health = client.get("/health").json()
    assert health["rag_mode"] == "v1"
    # RAGPipeline ainda importável e instanciável
    store = ChromaStore(persist_dir=str(tmp_path / "c2"))
    pipeline = RAGPipeline(
        store=store, llm=FakeLLMProvider(), embedder=FakeEmbeddingProvider(), config=settings
    )
    assert hasattr(pipeline, "ask")


# ---------------------------------------------------------------------------
# Utilitário: _parse_verifier_output
# ---------------------------------------------------------------------------


def test_parse_verifier_ok() -> None:
    assert _parse_verifier_output('{"supported": true, "unsupported_claims": []}') == {
        "supported": True,
        "unsupported_claims": [],
    }


def test_parse_verifier_fail() -> None:
    r = _parse_verifier_output('{"supported": false, "unsupported_claims": ["x"]}')
    assert r["supported"] is False
    assert "x" in r["unsupported_claims"]


def test_parse_verifier_fallback_on_bad_json() -> None:
    """JSON inválido → fail-closed: supported=False, claims=['saída do verificador inválida']."""
    r = _parse_verifier_output("[fake] Não entendi o formato.")
    assert r["supported"] is False
    assert r["unsupported_claims"] == ["saída do verificador inválida"]
    assert r.get("_parse_error") is True


def test_parse_verifier_code_block() -> None:
    """Extrai JSON de bloco ```json ... ```."""
    text = '```json\n{"supported": false, "unsupported_claims": ["y"]}\n```'
    r = _parse_verifier_output(text)
    assert r["supported"] is False


# ---------------------------------------------------------------------------
# Ajustes pós-revisão do PR #37
# ---------------------------------------------------------------------------


def test_parse_error_triggers_retry(tmp_path: Path) -> None:
    """Fail-closed: JSON inválido do verificador → retry (1 vez) com a claims padrão."""
    settings = make_settings(tmp_path)
    store = build_store(tmp_path, settings)
    # verificador1: JSON inválido → fail-closed; verificador2: OK
    llm = SequenceLLMProvider([
        "Tentativa 1.",
        "[fake] saída inválida",   # não é JSON → fail-closed
        "Tentativa 2 correta.",
        VERIF_OK,
    ])
    graph = RagGraphV2(store=store, llm=llm, embedder=FakeEmbeddingProvider(), config=settings)

    result = graph.ask("Qual o prazo de aviso prévio?", debug=True)

    assert result["refused"] is False
    path = result["debug"]["graph_path"]
    verif_entries = [e for e in path if e["node"] == "verificador"]
    assert any(e.get("parse_error") is True for e in verif_entries)
    assert len([e for e in path if e["node"] == "redator"]) == 2


def test_parse_error_triggers_refusal_on_second_fail(tmp_path: Path) -> None:
    """Fail-closed duas vezes → recusa com reason=unverifiable."""
    settings = make_settings(tmp_path)
    store = build_store(tmp_path, settings)
    llm = SequenceLLMProvider([
        "T1.", "[fake] inválido 1",
        "T2.", "[fake] inválido 2",
    ])
    graph = RagGraphV2(store=store, llm=llm, embedder=FakeEmbeddingProvider(), config=settings)

    result = graph.ask("Quanto custa o plano de saúde?")

    assert result["refused"] is True
    assert result.get("reason") == "unverifiable"


def test_retry_prompt_contains_unsupported_claims(tmp_path: Path) -> None:
    """2ª execução do redator inclui as unsupported_claims no prompt enviado ao LLM."""
    settings = make_settings(tmp_path)
    store = build_store(tmp_path, settings)

    captured_messages: list[list] = []

    class CapturingLLM(LLMProvider):
        def generate(
            self, messages: list[Message], temperature: float | None = None
        ) -> tuple[str, Usage]:
            captured_messages.append(messages)
            if len(captured_messages) == 1:
                return "Primeira tentativa.", {"prompt_tokens": 1, "completion_tokens": 1}
            if len(captured_messages) == 2:
                return VERIF_FAIL, {"prompt_tokens": 1, "completion_tokens": 1}
            if len(captured_messages) == 3:
                return "Segunda tentativa.", {"prompt_tokens": 1, "completion_tokens": 1}
            return VERIF_OK, {"prompt_tokens": 1, "completion_tokens": 1}

    graph = RagGraphV2(
        store=store, llm=CapturingLLM(), embedder=FakeEmbeddingProvider(), config=settings
    )
    graph.ask("Posso vender férias?")

    # 4 chamadas: redator1, verificador1, redator2, verificador2
    assert len(captured_messages) == 4
    # O 3º prompt (redator2) deve conter "afirmação inventada" (vinda do VERIF_FAIL)
    retry_user = captured_messages[2][-1]["content"]
    assert "afirmação inventada" in retry_user
    assert "ATENÇÃO" in retry_user


def test_build_retry_messages_contains_feedback(tmp_path: Path) -> None:
    """_build_retry_messages injeta feedback das unsupported_claims na msg do usuário."""

    from rag_rh.ingest import chunk_all
    from rag_rh.providers.fake import FakeEmbeddingProvider as FakeEmb
    from rag_rh.rag.graph import _build_retry_messages
    from rag_rh.store import ChromaStore

    store = ChromaStore(persist_dir=str(tmp_path / "c"))
    emb = FakeEmb()
    chunks = chunk_all(Path(DATA_DIR), 800, 100)
    store.index_chunks(chunks, emb)
    hits = store.query(emb.embed(["férias"])[0], top_k=2)

    messages = _build_retry_messages("Posso vender férias?", hits, ["afirmação X sem apoio"])
    user_content = messages[-1]["content"]
    assert "afirmação X sem apoio" in user_content
    assert "ATENÇÃO" in user_content
    # Prompt base continua presente (trechos)
    assert "Trechos:" in user_content
