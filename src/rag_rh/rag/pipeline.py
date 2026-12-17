"""Pipeline RAG: pergunta → busca → prompt com fontes → resposta citada (ou recusa)."""

import time
from typing import Any

from rag_rh.config import Settings
from rag_rh.ingest.chunker import Chunk
from rag_rh.providers.base import EmbeddingProvider, LLMProvider, Message
from rag_rh.store.base import VectorStore

SYSTEM_PROMPT = (
    "Você é o assistente de políticas de RH da Nortec Serviços S.A. "
    "Responda SOMENTE com base nos trechos abaixo. "
    "Cite as fontes usando o nome exato do arquivo e seção, ex.: [ferias.md § Abono pecuniário]. "
    "Se a informação não constar nos trechos, diga que não consta nas políticas."
)


DEBUG_EXCERPT_CHARS = 200
GENERATION_TEMPERATURE = 0.0  # respostas reprodutíveis (evals comparáveis entre execuções)
SCORE_NOTE = "Score = similaridade de cosseno (0–1); não é probabilidade."
_DOC_PLACEHOLDER = "[doc §"


def fix_citation_placeholder(text: str, top_doc: str) -> str:
    """Substitui o placeholder genérico '[doc §' pelo nome real do arquivo top-1.

    Alguns modelos ignoram o exemplo do prompt e escrevem literalmente '[doc §
    seção]'. Esta função corrige para '[<top_doc> § seção]' de forma idempotente
    (não altera citações que já usam um nome de arquivo concreto).

    Args:
        text: texto gerado pelo LLM.
        top_doc: nome do arquivo do trecho com maior score (ex.: "ferias.md").

    Returns:
        Texto com o placeholder substituído.
    """
    return text.replace(_DOC_PLACEHOLDER, f"[{top_doc} §")


def _ms(since: float) -> int:
    """Milissegundos desde `since` (perf_counter)."""
    return round((time.perf_counter() - since) * 1000)


def format_citation(chunk: Chunk) -> str:
    """Rótulo de citação no formato [doc § seção]."""
    return f"[{chunk.doc} § {chunk.section}]"


def build_messages(question: str, hits: list[tuple[Chunk, float]]) -> list[Message]:
    """Monta as mensagens: instruções no system; trechos e pergunta no user."""
    excerpts = "\n\n".join(f"{format_citation(chunk)}\n{chunk.text}" for chunk, _ in hits)
    user = f"Trechos:\n{excerpts}\n\nPergunta: {question}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


class RAGPipeline:
    """Orquestra retriever, prompt e LLM."""

    def __init__(
        self,
        store: VectorStore,
        llm: LLMProvider,
        embedder: EmbeddingProvider,
        config: Settings,
    ) -> None:
        self.store = store
        self.llm = llm
        self.embedder = embedder
        self.config = config

    def select(self, all_hits: list[tuple[Chunk, float]]) -> tuple[list[tuple[Chunk, float]], bool]:
        """Aplica os dois limiares: (trechos de contexto, recusado).

        Recusa se o top-1 ficar abaixo de REFUSE_SCORE (ou se nenhum trecho passar do
        MIN_SCORE); senão o contexto são todos os trechos com score >= MIN_SCORE.
        """
        top_score = all_hits[0][1] if all_hits else 0.0
        if top_score < self.config.refuse_score:
            return [], True
        context = [(chunk, score) for chunk, score in all_hits if score >= self.config.min_score]
        return context, not context

    def retrieve(self, question: str) -> tuple[list[tuple[Chunk, float]], bool]:
        """Busca os TOP_K trechos e devolve (trechos de contexto, recusado)."""
        vector = self.embedder.embed([question])[0]
        return self.select(self.store.query(vector, top_k=self.config.top_k))

    def params(self) -> dict[str, Any]:
        """Parâmetros da consulta exibidos no painel de debug."""
        c = self.config
        return {
            "model": c.llm_model,
            "embedding_model": c.embedding_model,
            "chunk_size": c.chunk_size,
            "chunk_overlap": c.chunk_overlap,
            "top_k": c.top_k,
            "refuse_score": c.refuse_score,
            "min_score": c.min_score,
            "temperature": GENERATION_TEMPERATURE,
        }

    def ask(self, question: str, debug: bool = False) -> dict[str, Any]:
        """Responde no contrato de `docs/DATA_MODEL.md`; se recusar, não chama o LLM.

        Com `debug=True` inclui a chave `debug` (parâmetros, todos os trechos buscados,
        prompt enviado e tempo de cada etapa); sem ela o retorno não muda.
        """
        start = time.perf_counter()
        vector = self.embedder.embed([question])[0]
        t_embed = time.perf_counter()
        all_hits = self.store.query(vector, top_k=self.config.top_k)
        t_search = time.perf_counter()
        hits, refused = self.select(all_hits)

        answer = ""
        tokens = {"prompt": 0, "completion": 0}
        messages: list[Message] = []
        generation_ms = 0
        if not refused:
            messages = build_messages(question, hits)
            t_gen = time.perf_counter()
            answer, usage = self.llm.generate(messages, temperature=GENERATION_TEMPERATURE)
            generation_ms = _ms(t_gen)
            tokens = {
                "prompt": int(usage.get("prompt_tokens", 0)),
                "completion": int(usage.get("completion_tokens", 0)),
            }
            # Corrige placeholder genérico "[doc §" que alguns modelos escrevem
            # literalmente mesmo com exemplo concreto no prompt.
            if hits:
                answer = fix_citation_placeholder(answer, hits[0][0].doc)

        result: dict[str, Any] = {
            "answer": answer,
            "refused": refused,
            "sources": [
                {
                    "doc": chunk.doc,
                    "section": chunk.section,
                    "excerpt": chunk.text,
                    "score": round(score, 4),
                }
                for chunk, score in hits
            ],
            "latency_ms": _ms(start),
            "tokens": tokens,
        }
        if debug:
            result["debug"] = {
                "params": self.params(),
                "all_chunks": [
                    {
                        "doc": chunk.doc,
                        "section": chunk.section,
                        "excerpt": chunk.text[:DEBUG_EXCERPT_CHARS],
                        "score": round(score, 4),
                        "passed": score >= self.config.min_score,
                        "used_for_refuse_check": i == 0,
                    }
                    for i, (chunk, score) in enumerate(all_hits)
                ],
                "prompt": {"system": messages[0]["content"], "user": messages[1]["content"]}
                if messages
                else {},
                "timings_ms": {
                    "embedding": round((t_embed - start) * 1000),
                    "search": round((t_search - t_embed) * 1000),
                    "generation": generation_ms,
                },
                "score_note": SCORE_NOTE,
            }
        return result
