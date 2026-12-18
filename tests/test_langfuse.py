"""Testes do LangFuse tracer (issue #34).

Casos cobertos:
  1. test_tracer_noop_without_key     — sem chave: active=False, nenhuma chamada de rede.
  2. test_tracer_active_with_key      — com chave fake: active=True, _lf inicializado.
  3. test_trace_ask_noop              — trace_ask sem chave: nenhuma exceção, nenhuma chamada.
  4. test_trace_ask_calls_lf          — trace_ask com lf mockado: trace + spans + scores.
  5. test_trace_ask_v1_no_spans       — v1 sem graph_path: trace criado sem spans de nó.
  6. test_health_exposes_tracing      — GET /health expõe tracing_active.
  7. test_no_debug_leaked_to_client   — debug interno (tracing) não vaza ao cliente.
  8. test_cost_usd_free_model         — custo de openrouter/free é $0.
  9. test_cost_usd_unknown_model      — modelo desconhecido → custo $0 (padrão seguro).
 10. test_flush_noop_without_key      — flush() sem chave: sem exceção.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from rag_rh.api.main import create_app
from rag_rh.config import Settings
from rag_rh.providers.langfuse_tracer import LangFuseTracer, _cost_usd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


def make_settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "_env_file": None,
        "llm_provider": "fake",
        "chroma_dir": str(ROOT / "chroma_data_test_lf"),
        "data_dir": str(DATA_DIR),
    }
    return Settings(**(base | overrides))


# ---------------------------------------------------------------------------
# 1. Noop sem chave
# ---------------------------------------------------------------------------


def test_tracer_noop_without_key() -> None:
    """Sem LANGFUSE_PUBLIC_KEY: active=False e nenhuma importação do SDK."""
    settings = make_settings()
    tracer = LangFuseTracer(settings)
    assert tracer.active is False
    assert tracer._lf is None


# ---------------------------------------------------------------------------
# 2. Ativo com chave (mock do SDK)
# ---------------------------------------------------------------------------


def test_tracer_active_with_key() -> None:
    """Com chave configurada e SDK mockado: active=True."""
    mock_lf_cls = MagicMock()
    with patch.dict("sys.modules", {"langfuse": MagicMock(Langfuse=mock_lf_cls)}):
        settings = make_settings(
            langfuse_public_key="pk-lf-test",
            langfuse_secret_key="sk-lf-test",
        )
        tracer = LangFuseTracer(settings)

    assert tracer.active is True
    mock_lf_cls.assert_called_once_with(
        public_key="pk-lf-test",
        secret_key="sk-lf-test",
        host="https://cloud.langfuse.com",
    )


# ---------------------------------------------------------------------------
# 3. trace_ask noop sem chave — sem exceção
# ---------------------------------------------------------------------------


def test_trace_ask_noop() -> None:
    """trace_ask sem chave: retorna sem erro e sem chamada de rede."""
    tracer = LangFuseTracer(make_settings())
    # Deve retornar silenciosamente
    tracer.trace_ask(
        question="Posso vender férias?",
        result={"refused": False, "latency_ms": 500, "tokens": {"prompt": 10, "completion": 5}},
        graph_path=None,
        rag_mode="v1",
    )


# ---------------------------------------------------------------------------
# 4. trace_ask com LF mockado — verifica chamadas
# ---------------------------------------------------------------------------


def test_trace_ask_calls_lf() -> None:
    """trace_ask com tracer ativo: cria trace, spans e scores corretos."""
    mock_trace = MagicMock()
    mock_lf = MagicMock()
    mock_lf.trace.return_value = mock_trace

    make_settings(langfuse_public_key="pk", langfuse_secret_key="sk")
    tracer = LangFuseTracer.__new__(LangFuseTracer)
    tracer._active = True
    tracer._lf = mock_lf
    tracer._model = "openrouter/free"

    graph_path = [
        {"node": "roteador", "ms": 10, "result": "in_scope(top=0.75)"},
        {"node": "recuperador", "ms": 5, "result": "hits=3"},
        {"node": "redator", "ms": 800, "result": "draft_1"},
        {"node": "verificador", "ms": 300, "result": "ok"},
    ]
    tracer.trace_ask(
        question="Quantas férias tenho?",
        result={"refused": False, "latency_ms": 1200, "tokens": {"prompt": 50, "completion": 30}},
        graph_path=graph_path,
        rag_mode="v2",
    )

    mock_lf.trace.assert_called_once()
    # 4 spans: um por nó
    assert mock_trace.span.call_count == 4
    span_names = [c.kwargs["name"] for c in mock_trace.span.call_args_list]
    assert span_names == ["roteador", "recuperador", "redator", "verificador"]
    # Scores: refused, tokens_total, cost_usd, latency_ms
    assert mock_trace.score.call_count == 4


# ---------------------------------------------------------------------------
# 5. trace_ask v1 sem graph_path — sem spans de nó
# ---------------------------------------------------------------------------


def test_trace_ask_v1_no_spans() -> None:
    """RAG_MODE=v1 sem graph_path: cria trace mas sem spans de nó."""
    mock_trace = MagicMock()
    mock_lf = MagicMock()
    mock_lf.trace.return_value = mock_trace

    make_settings(langfuse_public_key="pk", langfuse_secret_key="sk")
    tracer = LangFuseTracer.__new__(LangFuseTracer)
    tracer._active = True
    tracer._lf = mock_lf
    tracer._model = "qwen2.5:3b"

    tracer.trace_ask(
        question="Qual o benefício de alimentação?",
        result={"refused": False, "latency_ms": 3000, "tokens": {"prompt": 100, "completion": 50}},
        graph_path=None,
        rag_mode="v1",
    )

    mock_lf.trace.assert_called_once()
    mock_trace.span.assert_not_called()  # sem spans para v1 sem graph_path
    assert mock_trace.score.call_count == 4


# ---------------------------------------------------------------------------
# 6. GET /health expõe tracing_active
# ---------------------------------------------------------------------------


def test_health_exposes_tracing(tmp_path: Any) -> None:
    """GET /health inclui tracing_active=False quando sem chave."""
    settings = Settings(
        _env_file=None,
        llm_provider="fake",
        chroma_dir=str(tmp_path / "c"),
        data_dir=str(DATA_DIR),
        auto_ingest=False,
    )
    with TestClient(create_app(settings)) as client:
        data = client.get("/health").json()
    assert "tracing_active" in data
    assert data["tracing_active"] is False


# ---------------------------------------------------------------------------
# 7. Debug interno não vaza ao cliente
# ---------------------------------------------------------------------------


def test_no_debug_leaked_to_client(tmp_path: Any) -> None:
    """Se tracer ativo e debug=False no body, o cliente não recebe debug."""
    mock_trace = MagicMock()
    mock_lf_instance = MagicMock()
    mock_lf_instance.trace.return_value = mock_trace

    settings = Settings(
        _env_file=None,
        llm_provider="fake",
        chroma_dir=str(tmp_path / "c"),
        data_dir=str(DATA_DIR),
        auto_ingest=True,
        rag_mode="v2",
        langfuse_public_key="pk-lf-fake",
        langfuse_secret_key="sk-lf-fake",
        debug_enabled=False,
    )
    mock_lf_cls = MagicMock(return_value=mock_lf_instance)
    with patch.dict("sys.modules", {"langfuse": MagicMock(Langfuse=mock_lf_cls)}):
        with TestClient(create_app(settings)) as client:
            resp = client.post("/ask", json={"question": "Posso vender férias?", "debug": False})

    assert resp.status_code == 200
    body = resp.json()
    assert "debug" not in body  # não vazou ao cliente


# ---------------------------------------------------------------------------
# 8 & 9. Custo estimado
# ---------------------------------------------------------------------------


def test_cost_usd_free_model() -> None:
    """openrouter/free custa $0."""
    assert _cost_usd("openrouter/free", 1000, 500) == 0.0


def test_cost_usd_unknown_model() -> None:
    """Modelo desconhecido → $0 (padrão seguro, não bloqueia)."""
    assert _cost_usd("algum/modelo-desconhecido", 999, 999) == 0.0


# ---------------------------------------------------------------------------
# 10. flush noop
# ---------------------------------------------------------------------------


def test_flush_noop_without_key() -> None:
    """flush() sem chave não lança exceção."""
    tracer = LangFuseTracer(make_settings())
    tracer.flush()  # deve silenciar sem erro
