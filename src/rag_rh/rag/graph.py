"""Grafo LangGraph para o pipeline RAG v2.

4 nós:
  roteador    — busca vetorial; recusa sem LLM quando top-1 < REFUSE_SCORE.
  recuperador — filtra os trechos por MIN_SCORE.
  redator     — gera a resposta com citação [arquivo § seção].
  verificador — saída estruturada JSON {supported, unsupported_claims};
                refaz o redator até 1 vez em caso de falha;
                recusa com reason="unverifiable" na 2ª falha.

Decisão sobre LLM no roteador
------------------------------
O roteador NÃO usa LLM. Justificativa:

1. O score de similaridade vetorial já é uma medida semântica calibrada nos
   evals (gap de 5,7 % entre max_refuse=0,6435 e min_answer=0,7009). Não há
   "zona cinzenta" donde um classificador LLM acrescentaria informação que
   o threshold não captura.

2. Adicionar um LLM no roteador exigiria uma chamada extra para *toda*
   pergunta — in-scope ou não — aumentando custo e latência sem ganho claro
   de qualidade.

3. O verificador cobre o caso onde uma pergunta borderline passa pelo
   roteador e o redator produz resposta sem suporte: a qualidade final é
   preservada pelo nó downstream.

4. Com openrouter/free, minimizar chamadas LLM reduz o risco de 429 em
   cascata que forçaria fallback para modelos piores.

ATENÇÃO — calibração por modelo de embedding
--------------------------------------------
Os valores (max_refuse=0,6435, min_answer=0,7009) foram medidos com
**nomic-embed-text** via Ollama local. Com outro modelo de embedding os scores
mudam de faixa, e REFUSE_SCORE deve ser recalibrado antes de usar RAG_MODE=v2
em produção.

Exemplo: com **nvidia/nemotron-3.5-embed-1b:free** (OpenRouter/Render) os
scores ficam em faixa diferente — válidas: 0,47–0,64; fora do escopo: ≤ 0,18;
REFUSE_SCORE calibrado = 0,32, MIN_SCORE = 0,25 (ver docs/DEPLOY_RENDER.md).

Procedimento de recalibração:
  1. Rode `python -m rag_rh.evals.run --provider real --model <model>` com
     REFUSE_SCORE=0.0 (sem recusa por score) para coletar os scores brutos.
  2. Calcule max_refuse e min_answer a partir das linhas do JSON de resultado.
  3. Defina REFUSE_SCORE = midpoint do gap; verifique gap > 0,05.
  4. Rode de novo e confirme refuse_ok=1.0 antes de mergear."""

from __future__ import annotations

import json
import operator
import re
import time
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from rag_rh.config import Settings
from rag_rh.guardrails import mask_pii
from rag_rh.ingest.chunker import Chunk
from rag_rh.providers.base import EmbeddingProvider, LLMProvider
from rag_rh.rag.pipeline import (
    GENERATION_TEMPERATURE,
    SCORE_NOTE,
    build_messages,
    fix_citation_placeholder,
)
from rag_rh.store.base import VectorStore

if TYPE_CHECKING:
    from rag_rh.providers.langfuse_tracer import LangFuseTracer

# ---------------------------------------------------------------------------
# Noop de tracing (usado quando LangFuseTracer não está configurado)
# ---------------------------------------------------------------------------
from contextlib import contextmanager  # noqa: E402


class _NoopObs:
    """Observação noop — suporta a interface de update/score do tracer."""

    def update(self, **_: Any) -> None:
        pass


@contextmanager  # type: ignore[misc]
def _noop_span() -> Any:  # type: ignore[misc]
    yield _NoopObs()

# ---------------------------------------------------------------------------
# Estado do grafo
# ---------------------------------------------------------------------------

DEBUG_EXCERPT_CHARS = 200


class GraphState(TypedDict):
    """Estado completo do grafo — cada nó devolve apenas os campos alterados."""

    # Entrada
    question: str
    debug: bool

    # Retrieval
    all_hits: list  # list[tuple[Chunk, float]] — raw do store
    hits: list      # list[tuple[Chunk, float]] — filtrados por MIN_SCORE

    # Geração
    answer: str
    messages: list  # prompt enviado ao LLM
    draft_count: int  # nº de vezes que o redator rodou (máx 2)

    # Verificação (resultado do último verificador)
    verifier_ok: bool
    verifier_unsupported: list  # list[str] — afirmações sem suporte

    # Saída
    refused: bool
    reason: str
    tokens: dict  # {prompt: int, completion: int}

    # Debug — Annotated com operator.add: cada nó faz append retornando lista de 1 item
    path: Annotated[list, operator.add]

    # Tempo de início (perf_counter) — para latência total
    t0: float


# ---------------------------------------------------------------------------
# Utilitários
# ---------------------------------------------------------------------------

_MS_FACTOR = 1000.0


def _ms(since: float) -> int:
    """Milissegundos desde `since`."""
    return round((time.perf_counter() - since) * _MS_FACTOR)


def _build_retry_messages(
    question: str,
    hits: list[tuple[Chunk, float]],
    unsupported_claims: list[str],
) -> list:
    """Prompt da 2ª tentativa do redator com feedback do verificador.

    Inclui as afirmações rejeitadas para que o redator evite repeti-las.
    """
    from rag_rh.rag.pipeline import build_messages  # import local evita ciclo

    base_messages = build_messages(question, hits)
    claims_text = "\n".join(f"- {c}" for c in unsupported_claims)
    feedback = (
        "\n\n---\n"
        "ATENÇÃO: a resposta anterior continha afirmações sem suporte nos trechos. "
        "Remova ou corrija estas afirmações; use APENAS o que está nos trechos acima:\n"
        f"{claims_text}"
    )
    # Anexa o feedback à mensagem do usuário
    user_msg = base_messages[-1]
    return [
        *base_messages[:-1],
        {**user_msg, "content": user_msg["content"] + feedback},
    ]


VERIFIER_SYSTEM_PROMPT = (
    "Você é um verificador de respostas sobre políticas de RH. "
    "Dada uma resposta e os trechos originais de onde ela deve ter vindo, "
    "verifique se cada afirmação factual está apoiada nos trechos. "
    "Responda SOMENTE com JSON válido, sem texto extra:\n"
    '{"supported": true, "unsupported_claims": []}\n'
    "ou\n"
    '{"supported": false, "unsupported_claims": ["afirmação sem suporte", ...]}'
)


def _parse_verifier_output(text: str) -> dict[str, Any]:
    """Extrai o JSON do output do verificador.

    Estratégias em ordem: JSON direto, bloco ```json```, regex no texto.

    **Fail-closed**: se nenhuma estratégia funcionar, retorna
    ``{"supported": False, "unsupported_claims": ["saída do verificador inválida"],
    "_parse_error": True}`` — a falha de parse é tratada como afirmação sem suporte,
    acionando a mesma regra de retry/recusa que uma verificação reprovada.
    """
    text = text.strip()
    # Estratégia 1: JSON direto
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        pass
    # Estratégia 2: bloco ```json ... ```
    m = re.search(r"```json\s*(\{.*?\})\s*```", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except (json.JSONDecodeError, ValueError):
            pass
    # Estratégia 3: primeiro objeto JSON no texto
    m = re.search(r'\{[^{}]*"supported"[^{}]*\}', text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except (json.JSONDecodeError, ValueError):
            pass
    # Fail-closed: parse impossível → trata como reprovado (1 retry, depois recusa)
    return {
        "supported": False,
        "unsupported_claims": ["saída do verificador inválida"],
        "_parse_error": True,
    }


# ---------------------------------------------------------------------------
# Fábrica do grafo — captura store / llm / embedder / config por closure
# ---------------------------------------------------------------------------


def _make_graph(
    store: VectorStore,
    llm: LLMProvider,
    embedder: EmbeddingProvider,
    config: Settings,
    tracer: LangFuseTracer | None = None,
) -> Any:  # CompiledGraph
    """Constrói e compila o grafo com os provedores injetados por closure."""

    _tr = tracer  # capturado na closure; None → noop via métodos do tracer

    def _span(name: str, input: dict | None = None) -> Any:  # noqa: A002
        return _tr.start_span(name, input) if _tr else _noop_span()

    def _gen(name: str, model: str, input: list | None = None) -> Any:  # noqa: A002
        return _tr.start_generation(name, model, input) if _tr else _noop_span()

    # --- Nó 1: roteador ---------------------------------------------------

    def roteador(state: GraphState) -> dict:
        """Busca vetorial + decisão por threshold (sem LLM)."""
        t = time.perf_counter()
        t_start = datetime.now(UTC)
        with _span("roteador", input={"question": mask_pii(state["question"])}) as obs:
            vector = embedder.embed([state["question"]])[0]
            all_hits: list[tuple[Chunk, float]] = store.query(
                vector, top_k=config.top_k
            )
            top_score = all_hits[0][1] if all_hits else 0.0
            refused = top_score < config.refuse_score
            result_str = (
                f"refused(top={top_score:.3f}<{config.refuse_score})"
                if refused
                else f"in_scope(top={top_score:.3f})"
            )
            obs.update(output={"result": result_str, "top_score": top_score})
        t_end = datetime.now(UTC)
        entry = {
            "node": "roteador",
            "ms": _ms(t),
            "result": result_str,
            "start_time": t_start.isoformat(),
            "end_time": t_end.isoformat(),
        }
        return {
            "all_hits": all_hits,
            "refused": refused,
            "reason": "low_score" if refused else "",
            "path": [entry],
        }

    # --- Nó 2: recuperador ------------------------------------------------

    def recuperador(state: GraphState) -> dict:
        """Filtra trechos por MIN_SCORE."""
        t = time.perf_counter()
        t_start = datetime.now(UTC)
        with _span("recuperador") as obs:
            hits = [
                (c, s) for c, s in state["all_hits"] if s >= config.min_score
            ]
            refused = not hits
            result_str = "refused(no_context)" if refused else f"hits={len(hits)}"
            obs.update(output={"result": result_str})
        t_end = datetime.now(UTC)
        entry = {
            "node": "recuperador",
            "ms": _ms(t),
            "result": result_str,
            "start_time": t_start.isoformat(),
            "end_time": t_end.isoformat(),
        }
        return {
            "hits": hits,
            "refused": refused,
            "reason": "no_context" if refused else "",
            "path": [entry],
        }

    # --- Nó 3: redator ----------------------------------------------------

    def redator(state: GraphState) -> dict:
        """Gera a resposta com citação; corrige placeholder genérico.

        Na 2ª execução (draft_count >= 1), usa prompt com feedback das
        unsupported_claims do verificador anterior.
        Envolto em ``generation`` LangFuse para capturar timestamps reais,
        model, mensagens mascaradas (mask_pii), output e usage.
        """
        t = time.perf_counter()
        t_start = datetime.now(UTC)
        is_retry = state["draft_count"] >= 1
        if is_retry and state.get("verifier_unsupported"):
            messages = _build_retry_messages(
                state["question"], state["hits"], state["verifier_unsupported"]
            )
        else:
            messages = build_messages(state["question"], state["hits"])
        # Máscaramos PII antes de enviar ao LangFuse
        masked_input = [
            {"role": m["role"], "content": mask_pii(str(m.get("content", "")))}
            for m in messages
        ]
        draft = state["draft_count"] + 1
        with _gen("redator", model=config.llm_model or "unknown", input=masked_input) as obs:
            answer, usage = llm.generate(messages, temperature=GENERATION_TEMPERATURE)
            if state["hits"]:
                answer = fix_citation_placeholder(answer, state["hits"][0][0].doc)
            p_tok = int(usage.get("prompt_tokens", 0))
            c_tok = int(usage.get("completion_tokens", 0))
            obs.update(
                output=mask_pii(answer),
                usage_details={"input": p_tok, "output": c_tok, "total": p_tok + c_tok},
                metadata={
                    "draft": draft,
                    "retry_feedback": is_retry,
                    "cost_usd_estimated": 0.0,
                },
            )
        t_end = datetime.now(UTC)
        new_tokens = {
            "prompt": state["tokens"]["prompt"] + p_tok,
            "completion": state["tokens"]["completion"] + c_tok,
        }
        entry = {
            "node": "redator",
            "ms": _ms(t),
            "result": f"draft_{draft}",
            "start_time": t_start.isoformat(),
            "end_time": t_end.isoformat(),
            **({"retry_feedback": True} if is_retry else {}),
        }
        return {
            "answer": answer,
            "messages": messages,
            "draft_count": draft,
            "tokens": new_tokens,
            "path": [entry],
        }

    # --- Nó 4: verificador ------------------------------------------------

    def verificador(state: GraphState) -> dict:
        """Verifica afirmações; saída estruturada JSON.

        Envolto em ``generation`` LangFuse para capturar timestamps reais,
        model, mensagens mascaradas, output e usage.
        """
        t = time.perf_counter()
        t_start = datetime.now(UTC)
        trechos = "\n\n".join(
            f"[{c.doc} § {c.section}]\n{c.text}" for c, _ in state["hits"]
        )
        verif_messages = [
            {"role": "system", "content": VERIFIER_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Resposta a verificar:\n{state['answer']}\n\n"
                    f"Trechos originais:\n{trechos}"
                ),
            },
        ]
        masked_verif_input = [
            {"role": m["role"], "content": mask_pii(str(m.get("content", "")))}
            for m in verif_messages
        ]
        with _gen("verificador", model=config.llm_model or "unknown",
                  input=masked_verif_input) as obs:
            verif_text, usage = llm.generate(verif_messages, temperature=0.0)
            parsed = _parse_verifier_output(verif_text)
            ok = bool(parsed.get("supported", True))
            unsupported: list[str] = parsed.get("unsupported_claims", [])
            p_tok = int(usage.get("prompt_tokens", 0))
            c_tok = int(usage.get("completion_tokens", 0))
            obs.update(
                output=mask_pii(verif_text),
                usage_details={"input": p_tok, "output": c_tok, "total": p_tok + c_tok},
                metadata={
                    "supported": ok,
                    "unsupported_count": len(unsupported),
                    "parse_error": bool(parsed.get("_parse_error")),
                    "cost_usd_estimated": 0.0,
                },
            )
        t_end = datetime.now(UTC)
        new_tokens = {
            "prompt": state["tokens"]["prompt"] + p_tok,
            "completion": state["tokens"]["completion"] + c_tok,
        }
        entry: dict[str, Any] = {
            "node": "verificador",
            "ms": _ms(t),
            "result": "ok" if ok else f"unsupported({len(unsupported)})",
            "start_time": t_start.isoformat(),
            "end_time": t_end.isoformat(),
        }
        if not ok:
            entry["unsupported_claims"] = unsupported
        if parsed.get("_parse_error"):
            entry["parse_error"] = True
            entry["result"] = "parse_error→unsupported"
        return {
            "verifier_ok": ok,
            "verifier_unsupported": unsupported,
            "tokens": new_tokens,
            "path": [entry],
        }

    # --- Arestas condicionais ---------------------------------------------

    def _after_roteador(state: GraphState) -> str:
        return "end" if state["refused"] else "recuperador"

    def _after_recuperador(state: GraphState) -> str:
        return "end" if state["refused"] else "redator"

    def _after_verificador(state: GraphState) -> str:
        if state["verifier_ok"]:
            return "end"
        if state["draft_count"] < 2:
            return "redator"  # 1ª falha: tenta novamente
        return "refuse"       # 2ª falha: recusa definitiva

    # Nó terminal que seta refused=True após 2ª falha do verificador
    def recusa_final(state: GraphState) -> dict:
        t_now = datetime.now(UTC).isoformat()
        return {
            "refused": True,
            "reason": "unverifiable",
            "path": [{
                "node": "recusa_final",
                "ms": 0,
                "result": "unverifiable",
                "start_time": t_now,
                "end_time": t_now,
            }],
        }

    # --- Montagem do grafo ------------------------------------------------

    g = StateGraph(GraphState)
    g.add_node("roteador", roteador)
    g.add_node("recuperador", recuperador)
    g.add_node("redator", redator)
    g.add_node("verificador", verificador)
    g.add_node("recusa_final", recusa_final)

    g.add_edge(START, "roteador")
    g.add_conditional_edges(
        "roteador",
        _after_roteador,
        {"recuperador": "recuperador", "end": END},
    )
    g.add_conditional_edges(
        "recuperador",
        _after_recuperador,
        {"redator": "redator", "end": END},
    )
    g.add_edge("redator", "verificador")
    g.add_conditional_edges(
        "verificador",
        _after_verificador,
        {"end": END, "redator": "redator", "refuse": "recusa_final"},
    )
    g.add_edge("recusa_final", END)

    return g.compile()


# ---------------------------------------------------------------------------
# Fachada pública
# ---------------------------------------------------------------------------


class RagGraphV2:
    """Wrapper do grafo compilado com interface compatível com RAGPipeline."""

    def __init__(
        self,
        store: VectorStore,
        llm: LLMProvider,
        embedder: EmbeddingProvider,
        config: Settings,
        tracer: LangFuseTracer | None = None,
    ) -> None:
        self._graph = _make_graph(store, llm, embedder, config, tracer)
        self._config = config
        self._tracer = tracer

    def ask(self, question: str, debug: bool = False) -> dict[str, Any]:
        """Executa o grafo e devolve o contrato de `docs/DATA_MODEL.md`."""
        t0 = time.perf_counter()
        initial: GraphState = {
            "question": question,
            "debug": debug,
            "all_hits": [],
            "hits": [],
            "answer": "",
            "messages": [],
            "draft_count": 0,
            "verifier_ok": True,
            "verifier_unsupported": [],
            "refused": False,
            "reason": "",
            "tokens": {"prompt": 0, "completion": 0},
            "path": [],
            "t0": t0,
        }
        # Trace raiz: iniciado ANTES de graph.invoke() para que os spans dos
        # nós sejam filhos deste trace no contexto OTel do LangFuse.
        tr = self._tracer
        trace_ctx = (
            tr.start_trace("rag-ask", input={"question": mask_pii(question)})
            if tr
            else _noop_span()
        )
        with trace_ctx:
            final: GraphState = self._graph.invoke(initial)
            # Output mascarado no trace raiz
            if tr and tr.active:
                tr.update_trace_output({
                    "answer": mask_pii(final["answer"]) if final.get("answer") else "",
                    "refused": final["refused"],
                    "reason": final.get("reason", ""),
                    "latency_ms": _ms(t0),
                })
                # Scores no trace
                tr.score_trace("refused", 1.0 if final["refused"] else 0.0)
                tr.score_trace("latency_ms", float(_ms(t0)))
                tok = final["tokens"]
                tr.score_trace("tokens_total", float(tok["prompt"] + tok["completion"]))

        # Verifier stats derivados do graph_path (disponíveis sem debug=True)
        path = final.get("path", [])
        _verifier_entries = [e for e in path if e.get("node") == "verificador"]
        _verifier_rejected = [
            e for e in _verifier_entries
            if "unsupported" in e.get("result", "") or e.get("parse_error")
        ]
        verifier_triggered = len(_verifier_rejected) > 0
        # saved = verifier rejeitou o 1º rascunho MAS a resposta final não é recusa
        verifier_saved = verifier_triggered and not final["refused"]

        result: dict[str, Any] = {
            "answer": final["answer"],
            "refused": final["refused"],
            "sources": [
                {
                    "doc": chunk.doc,
                    "section": chunk.section,
                    "excerpt": chunk.text,
                    "score": round(score, 4),
                }
                for chunk, score in final["hits"]
            ],
            "latency_ms": _ms(t0),
            "tokens": final["tokens"],
            "verifier_triggered": verifier_triggered,
            "verifier_saved": verifier_saved,
        }
        if final["refused"] and final.get("reason"):
            result["reason"] = final["reason"]

        if debug:
            cfg = self._config
            result["debug"] = {
                "params": {
                    "model": cfg.llm_model,
                    "embedding_model": cfg.embedding_model,
                    "chunk_size": cfg.chunk_size,
                    "chunk_overlap": cfg.chunk_overlap,
                    "top_k": cfg.top_k,
                    "refuse_score": cfg.refuse_score,
                    "min_score": cfg.min_score,
                    "temperature": GENERATION_TEMPERATURE,
                    "rag_mode": "v2",
                },
                "all_chunks": [
                    {
                        "doc": chunk.doc,
                        "section": chunk.section,
                        "excerpt": chunk.text[:DEBUG_EXCERPT_CHARS],
                        "score": round(score, 4),
                        "passed": score >= cfg.min_score,
                        "used_for_refuse_check": i == 0,
                    }
                    for i, (chunk, score) in enumerate(final["all_hits"])
                ],
                "prompt": (
                    {
                        "system": final["messages"][0]["content"],
                        "user": final["messages"][1]["content"],
                    }
                    if final.get("messages")
                    else {}
                ),
                "graph_path": final["path"],
                "score_note": SCORE_NOTE,
            }

        return result
