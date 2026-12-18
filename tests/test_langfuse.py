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
    """trace_ask (v1) com tracer ativo: chama start_as_current_observation."""
    mock_lf = MagicMock()
    # start_as_current_observation deve ser um context manager
    mock_obs = MagicMock()
    mock_lf.start_as_current_observation.return_value.__enter__ = MagicMock(return_value=mock_obs)
    mock_lf.start_as_current_observation.return_value.__exit__ = MagicMock(return_value=False)

    tracer = LangFuseTracer.__new__(LangFuseTracer)
    tracer._active = True
    tracer._lf = mock_lf
    tracer._model = "openrouter/free"

    tracer.trace_ask(
        question="Quantas férias tenho?",
        result={"refused": False, "latency_ms": 1200, "tokens": {"prompt": 50, "completion": 30}},
        graph_path=None,
        rag_mode="v1",
    )

    # start_as_current_observation chamado uma vez com as_type="span"
    mock_lf.start_as_current_observation.assert_called_once()
    call_kwargs = mock_lf.start_as_current_observation.call_args.kwargs
    assert call_kwargs.get("as_type") == "span"
    assert call_kwargs.get("name") == "rag-ask"
    # update_current_trace e score_current_trace chamados
    mock_lf.update_current_trace.assert_called_once()
    mock_lf.score_current_trace.assert_called_once()


# ---------------------------------------------------------------------------
# 5. trace_ask v1 sem graph_path — sem spans de nó
# ---------------------------------------------------------------------------


def test_trace_ask_v1_no_spans() -> None:
    """RAG_MODE=v1: trace_ask cria um span raiz sem spans de nó filhos."""
    mock_lf = MagicMock()
    mock_obs2 = MagicMock()
    mock_lf.start_as_current_observation.return_value.__enter__ = MagicMock(return_value=mock_obs2)
    mock_lf.start_as_current_observation.return_value.__exit__ = MagicMock(return_value=False)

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

    # Apenas 1 chamada (raiz); v1 não cria spans de nó
    assert mock_lf.start_as_current_observation.call_count == 1
    # Scores e output do trace
    mock_lf.update_current_trace.assert_called_once()
    mock_lf.score_current_trace.assert_called_once()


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


# ---------------------------------------------------------------------------
# Novos testes — SDK v3 e timestamps no graph_path
# ---------------------------------------------------------------------------


def test_sdk_version_is_v3() -> None:
    """LangFuse SDK instalado deve ser v3.x (não v2 deprecado nem v5+)."""
    import importlib.metadata
    ver = importlib.metadata.version("langfuse")
    major = int(ver.split(".")[0])
    assert major == 3, (
        f"langfuse=={ver}: esperado v3. "
        "v2 é depreciado (sem start_as_current_observation); "
        "v5 removeu start_time/end_time do nível Python — requer OTel nativo."
    )


def test_graph_path_has_timestamps(tmp_path: Any) -> None:
    """Cada nó do graph_path deve ter start_time e end_time ISO válidos."""
    from datetime import datetime

    settings = Settings(
        _env_file=None,
        llm_provider="fake",
        chroma_dir=str(tmp_path / "c"),
        data_dir=str(DATA_DIR),
        auto_ingest=True,
        rag_mode="v2",
        debug_enabled=True,
        refuse_score=0.0,
        min_score=0.0,
    )
    with TestClient(create_app(settings)) as client:
        resp = client.post("/ask", json={"question": "Posso vender férias?", "debug": True})

    assert resp.status_code == 200
    path = resp.json()["debug"]["graph_path"]
    for entry in path:
        assert "start_time" in entry, f"nó '{entry['node']}' sem start_time"
        assert "end_time" in entry, f"nó '{entry['node']}' sem end_time"
        st = datetime.fromisoformat(entry["start_time"])
        et = datetime.fromisoformat(entry["end_time"])
        assert et >= st, f"end_time < start_time no nó '{entry['node']}'"


def test_tracer_v2_uses_start_as_current_observation(tmp_path: Any) -> None:
    """Com tracer ativo no modo v2, start_as_current_observation é chamado pelo grafo."""
    mock_obs = MagicMock()
    mock_obs.__enter__ = MagicMock(return_value=mock_obs)
    mock_obs.__exit__ = MagicMock(return_value=False)
    mock_lf_instance = MagicMock()
    mock_lf_instance.start_as_current_observation.return_value = mock_obs
    mock_lf_instance.update_current_trace = MagicMock()
    mock_lf_instance.score_current_trace = MagicMock()

    settings = Settings(
        _env_file=None,
        llm_provider="fake",
        chroma_dir=str(tmp_path / "c"),
        data_dir=str(DATA_DIR),
        auto_ingest=True,
        rag_mode="v2",
        debug_enabled=False,
        refuse_score=0.0,
        min_score=0.0,
        langfuse_public_key="pk-lf-test",
        langfuse_secret_key="sk-lf-test",
    )
    mock_lf_cls = MagicMock(return_value=mock_lf_instance)
    with patch.dict("sys.modules", {"langfuse": MagicMock(Langfuse=mock_lf_cls)}):
        with TestClient(create_app(settings)) as client:
            resp = client.post("/ask", json={"question": "Posso vender férias?"})

    assert resp.status_code == 200
    # start_as_current_observation chamado >= 1 vez (trace raiz + nós)
    assert mock_lf_instance.start_as_current_observation.call_count >= 1
    # Pelo menos um call com as_type="generation" (redator ou verificador)
    calls_kwargs = [
        c.kwargs for c in mock_lf_instance.start_as_current_observation.call_args_list
    ]
    has_generation = any(kw.get("as_type") == "generation" for kw in calls_kwargs)
    assert has_generation, (
        "Nenhuma geração LangFuse — redator/verificador não instrumentados"
    )
