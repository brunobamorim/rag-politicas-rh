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

    def ask(self, question: str) -> dict[str, Any]:
        """Responde no contrato de `docs/DATA_MODEL.md`; sem fontes, recusa sem chamar o LLM."""
        start = time.perf_counter()
        hits = self.retrieve(question)

        answer = ""
        tokens = {"prompt": 0, "completion": 0}
        if hits:
            answer, usage = self.llm.generate(build_messages(question, hits))
            tokens = {
                "prompt": int(usage.get("prompt_tokens", 0)),
                "completion": int(usage.get("completion_tokens", 0)),
            }

        return {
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
            "latency_ms": round((time.perf_counter() - start) * 1000),
            "tokens": tokens,
        }
