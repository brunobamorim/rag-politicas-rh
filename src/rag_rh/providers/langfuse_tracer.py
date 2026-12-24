"""Tracer LangFuse — observabilidade do pipeline RAG v2.

Versão do SDK: langfuse>=3,<4 (API v3, OpenTelemetry).

Por que v3 e não v5?
--------------------
O SDK v5 (OTel puro) removeu o suporte a start_time/end_time explícitos no
nível Python. O LangFuse v3 ainda expõe os context managers
``start_as_current_observation(as_type="span"|"generation")`` que gravam os
timestamps automaticamente quando a execução do nó está envolvida no bloco
``with``. Isso satisfaz o requisito de timeline correta no painel.

Caminho de migração para v5 (future work):
  1. Substituir ``start_as_current_observation()`` por ``start_as_current_span()``
     e ``start_as_current_generation()`` do SDK v4+/v5.
  2. Usar ``update_current_trace()`` em vez de ``root.update_trace()`` (já
     disponível na v3).
  3. Remover ``trace_context`` dos nodes (OTel v5 propaga contexto
     automaticamente via AsyncIO/thread-local).

Arquitetura de tracing
-----------------------
O tracer é injetado no grafo via closure. Cada nó envolve sua execução num
context manager ``with tracer.generation()/span()`` para capturar timestamps
reais. O trace raiz é criado em ``RagGraphV2.ask()`` antes de ``graph.invoke()``.

LangFuse calcula custo automaticamente quando o model_name bate com o catálogo.
Para modelos custom (openrouter/free, qwen2.5:3b) o custo aparece como 0 no
painel — mantemos ``cost_usd_estimated`` como metadata para referência.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from rag_rh.config import Settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Custo estimado (metadata de apoio)
# ---------------------------------------------------------------------------

COST_PER_1K_TOKENS: dict[str, float] = {
    "openrouter/free": 0.0,
}
_DEFAULT_COST_PER_1K = 0.0


def _cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Custo estimado em USD (metadata; LangFuse calcula o oficial pela usage)."""
    per_1k = COST_PER_1K_TOKENS.get(model, _DEFAULT_COST_PER_1K)
    return round((prompt_tokens + completion_tokens) / 1000 * per_1k, 8)


# ---------------------------------------------------------------------------
# Objetos noop (retornados quando tracer inativo)
# ---------------------------------------------------------------------------


class _NoopObs:
    """Observação noop — suporta a mesma interface que LangfuseObservationWrapper."""

    def update(self, **_: Any) -> None:
        pass

    def update_trace(self, **_: Any) -> None:
        pass

    def score(self, **_: Any) -> None:
        pass


@contextmanager
def _noop_ctx() -> Iterator[_NoopObs]:
    yield _NoopObs()


# ---------------------------------------------------------------------------
# Tracer
# ---------------------------------------------------------------------------


class LangFuseTracer:
    """Integração LangFuse para o pipeline RAG.

    Noop quando ``LANGFUSE_PUBLIC_KEY`` não está configurado.
    Thread-safe — o SDK v3 usa fila interna com flush automático.
    """

    def __init__(self, settings: Settings) -> None:
        self._active = bool(settings.langfuse_public_key and settings.langfuse_secret_key)
        self._model = settings.llm_model or "unknown"
        self._lf: Any = None
        if self._active:
            try:
                from langfuse import Langfuse  # type: ignore[import-untyped]

                self._lf = Langfuse(
                    public_key=settings.langfuse_public_key,
                    secret_key=settings.langfuse_secret_key,
                    host=settings.langfuse_host or "https://cloud.langfuse.com",
                )
                logger.info("langfuse: tracer ativo (host=%s)", settings.langfuse_host)
            except Exception as exc:  # noqa: BLE001
                logger.warning("langfuse: falha ao inicializar (%s) — desativado", exc)
                self._active = False

    @property
    def active(self) -> bool:
        """True se o tracer está conectado ao LangFuse."""
        return self._active

    # --- Context managers para nós ---

    def start_trace(
        self,
        name: str,
        input: dict[str, Any] | None = None,  # noqa: A002
    ) -> Any:  # _AgnosticContextManager | _NoopCtx
        """Context manager para o trace raiz (wrapper de ``start_as_current_observation``)."""
        if not self._active or self._lf is None:
            return _noop_ctx()
        return self._lf.start_as_current_observation(
            as_type="span",
            name=name,
            input=input,
        )

    def start_span(
        self,
        name: str,
        input: dict[str, Any] | None = None,  # noqa: A002
    ) -> Any:
        """Context manager para um span genérico (roteador, recuperador)."""
        if not self._active or self._lf is None:
            return _noop_ctx()
        return self._lf.start_as_current_observation(
            as_type="span",
            name=name,
            input=input,
        )

    def start_generation(
        self,
        name: str,
        model: str,
        input: list[dict[str, str]] | None = None,  # noqa: A002
    ) -> Any:
        """Context manager para uma geração LLM (redator, verificador).

        LangFuse usa ``model`` + ``usage_details`` para calcular o custo
        automaticamente se o modelo estiver no catálogo interno.
        """
        if not self._active or self._lf is None:
            return _noop_ctx()
        return self._lf.start_as_current_observation(
            as_type="generation",
            name=name,
            model=model,
            input=input,
        )

    def score_trace(self, name: str, value: float) -> None:
        """Adiciona um score ao trace atual (noop se inativo)."""
        if not self._active or self._lf is None:
            return
        try:
            self._lf.score_current_trace(name=name, value=value)
        except Exception as exc:  # noqa: BLE001
            logger.warning("langfuse: score_trace falhou (%s)", exc)

    def update_trace_output(self, output: dict[str, Any]) -> None:
        """Atualiza o output do trace raiz atual (noop se inativo)."""
        if not self._active or self._lf is None:
            return
        try:
            self._lf.update_current_trace(output=output)
        except Exception as exc:  # noqa: BLE001
            logger.warning("langfuse: update_trace_output falhou (%s)", exc)

    def trace_ask(
        self,
        question: str,
        result: dict[str, Any],
        graph_path: list[dict[str, Any]] | None,
        rag_mode: str,
    ) -> None:
        """Trace pós-hoc para RAG_MODE=v1 (v2 traça inline via graph.py)."""
        if not self._active or self._lf is None:
            return
        try:
            with self._lf.start_as_current_observation(
                as_type="span",
                name="rag-ask",
                input={"question": question},
                metadata={"rag_mode": rag_mode},
            ):
                result.get("tokens", {})
                self._lf.update_current_trace(
                    output={
                        "answer": result.get("answer", ""),
                        "refused": result.get("refused", False),
                        "latency_ms": result.get("latency_ms", 0),
                    }
                )
                self._lf.score_current_trace(
                    name="refused", value=1.0 if result.get("refused") else 0.0
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning("langfuse: trace_ask (v1) falhou (%s)", exc)

    def flush(self) -> None:
        """Força flush da fila (útil no shutdown da API)."""
        if self._active and self._lf is not None:
            try:
                self._lf.flush()
            except Exception as exc:  # noqa: BLE001
                logger.warning("langfuse: flush falhou (%s)", exc)
