"""Tracer LangFuse — observabilidade do pipeline RAG.

Comportamento:
  - Com LANGFUSE_PUBLIC_KEY configurado: envia trace por pergunta com span
    por nó do grafo (roteador, recuperador, redator, verificador), tokens,
    custo estimado e latência.
  - Sem chave: todas as operações são noop — a API sobe e responde normalmente
    sem nenhuma chamada de rede para o LangFuse.

Integração com v1 e v2:
  - RAG_MODE=v2: trace rico com um span por nó + scores por pergunta.
  - RAG_MODE=v1: trace simples (sem spans por nó, só latência e tokens totais).

Custo estimado:
  - Calculado a partir de tokens × preço por modelo (tabela COST_PER_1K_TOKENS).
  - openrouter/free: $0 por definição.
  - Outros modelos: adicione à tabela conforme necessário.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from rag_rh.config import Settings

if TYPE_CHECKING:
    pass  # evita import circular em type stubs

logger = logging.getLogger(__name__)

# Tabela de custo por 1 000 tokens de prompt (USD).
# Completion tokens tipicamente custam o dobro; usamos a mesma tabela por simplificação.
COST_PER_1K_TOKENS: dict[str, float] = {
    # openrouter/free é gratuito por definição
    "openrouter/free": 0.0,
    # Adicione outros modelos conforme necessário
}
_DEFAULT_COST_PER_1K = 0.0  # desconhecido → assume gratuito


def _cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Custo estimado em USD para a chamada."""
    per_1k = COST_PER_1K_TOKENS.get(model, _DEFAULT_COST_PER_1K)
    return round((prompt_tokens + completion_tokens) / 1000 * per_1k, 8)


def _now() -> datetime:
    return datetime.now(tz=UTC)


class LangFuseTracer:
    """Envia traces e spans ao LangFuse; noop quando não há chave.

    Instanciar uma vez por processo (lifespan da API). Thread-safe — o SDK
    do LangFuse usa uma fila interna com flush automático.
    """

    def __init__(self, settings: Settings) -> None:
        self._active = bool(settings.langfuse_public_key and settings.langfuse_secret_key)
        self._model = settings.llm_model or "unknown"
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
                self._lf = None
        else:
            self._lf = None
            logger.debug("langfuse: sem chave — tracing desativado")

    @property
    def active(self) -> bool:
        """True se o tracer está conectado ao LangFuse."""
        return self._active

    def trace_ask(
        self,
        question: str,
        result: dict[str, Any],
        graph_path: list[dict[str, Any]] | None,
        rag_mode: str,
    ) -> None:
        """Envia um trace por pergunta ao LangFuse.

        Args:
            question: pergunta do usuário (mascarada de PII antes de chamar).
            result: dict retornado por pipeline.ask() ou RagGraphV2.ask().
            graph_path: lista de nós percorridos (apenas RAG_MODE=v2; None para v1).
            rag_mode: "v1" ou "v2".
        """
        if not self._active or self._lf is None:
            return
        try:
            self._send(question, result, graph_path, rag_mode)
        except Exception as exc:  # noqa: BLE001 — tracing nunca deve quebrar a API
            logger.warning("langfuse: erro ao enviar trace (%s)", exc)

    def _send(
        self,
        question: str,
        result: dict[str, Any],
        graph_path: list[dict[str, Any]] | None,
        rag_mode: str,
    ) -> None:
        tokens = result.get("tokens", {})
        prompt_tok = int(tokens.get("prompt", 0))
        completion_tok = int(tokens.get("completion", 0))
        cost = _cost_usd(self._model, prompt_tok, completion_tok)

        trace = self._lf.trace(
            name="rag-ask",
            input={"question": question},
            metadata={
                "rag_mode": rag_mode,
                "refused": result.get("refused", False),
                "reason": result.get("reason", ""),
                "latency_ms": result.get("latency_ms", 0),
                "cost_usd": cost,
            },
            tags=[rag_mode, "refused" if result.get("refused") else "answered"],
        )

        # Spans por nó (somente v2 com graph_path disponível)
        if graph_path:
            for entry in graph_path:
                node = entry.get("node", "unknown")
                ms = entry.get("ms", 0)
                # Aproximação: tokens de spans de LLM são anotados no span
                span_meta: dict[str, Any] = {
                    k: v for k, v in entry.items() if k not in ("node", "ms")
                }
                trace.span(
                    name=node,
                    metadata={**span_meta, "latency_ms": ms},
                )

        # Scores por pergunta
        trace.score(name="refused", value=1.0 if result.get("refused") else 0.0)
        trace.score(name="tokens_total", value=float(prompt_tok + completion_tok))
        trace.score(name="cost_usd", value=cost)
        trace.score(name="latency_ms", value=float(result.get("latency_ms", 0)))

    def flush(self) -> None:
        """Força flush da fila (útil em testes e no shutdown da API)."""
        if self._active and self._lf is not None:
            try:
                self._lf.flush()
            except Exception as exc:  # noqa: BLE001
                logger.warning("langfuse: flush falhou (%s)", exc)
