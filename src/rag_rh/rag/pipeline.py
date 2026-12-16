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
    "Cite as fontes como [doc § seção]. "
    "Se a informação não constar nos trechos, diga que não consta nas políticas."
)


DEBUG_EXCERPT_CHARS = 200
SCORE_NOTE = "Score = similaridade de cosseno (0–1); não é probabilidade."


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

    def retrieve(self, question: str) -> list[tuple[Chunk, float]]:
        """Busca os TOP_K trechos e mantém só os com score >= MIN_SCORE."""
        vector = self.embedder.embed([question])[0]
        hits = self.store.query(vector, top_k=self.config.top_k)
        return [(chunk, score) for chunk, score in hits if score >= self.config.min_score]

    def params(self) -> dict[str, Any]:
        """Parâmetros da consulta exibidos no painel de debug."""
        c = self.config
        return {
            "model": c.llm_model,
            "embedding_model": c.embedding_model,
            "chunk_size": c.chunk_size,
            "chunk_overlap": c.chunk_overlap,
            "top_k": c.top_k,
            "min_score": c.min_score,
            "temperature": None,
        }

    def ask(self, question: str, debug: bool = False) -> dict[str, Any]:
        """Responde no contrato de `docs/DATA_MODEL.md`; sem fontes, recusa sem chamar o LLM.

        Com `debug=True` inclui a chave `debug` (parâmetros, todos os trechos buscados,
        prompt enviado e tempo de cada etapa); sem ela o retorno não muda.
        """
        start = time.perf_counter()
        vector = self.embedder.embed([question])[0]
        t_embed = time.perf_counter()
        all_hits = self.store.query(vector, top_k=self.config.top_k)
        t_search = time.perf_counter()
        hits = [(chunk, score) for chunk, score in all_hits if score >= self.config.min_score]

        answer = ""
        tokens = {"prompt": 0, "completion": 0}
        messages: list[Message] = []
        generation_ms = 0
        if hits:
            messages = build_messages(question, hits)
            t_gen = time.perf_counter()
            answer, usage = self.llm.generate(messages)
            generation_ms = _ms(t_gen)
            tokens = {
                "prompt": int(usage.get("prompt_tokens", 0)),
                "completion": int(usage.get("completion_tokens", 0)),
            }

        result: dict[str, Any] = {
            "answer": answer,
            "refused": not hits,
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
                    }
                    for chunk, score in all_hits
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
