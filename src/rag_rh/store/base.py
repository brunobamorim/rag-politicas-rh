"""Interface do banco vetorial e utilitário de embeddings em lotes."""

from abc import ABC, abstractmethod

from rag_rh.ingest.chunker import Chunk
from rag_rh.providers.base import EmbeddingProvider

EMBED_BATCH_SIZE = 100


def embed_in_batches(
    embedder: EmbeddingProvider, texts: list[str], batch_size: int = EMBED_BATCH_SIZE
) -> list[list[float]]:
    """Chama `embedder.embed_passages()` em lotes de até `batch_size` textos.

    Usa `embed_passages()` em vez de `embed()` para que modelos com prefixos
    diferentes por modo (ex.: Nemotron Embed) indexem com o prefixo correto.
    """
    if batch_size <= 0:
        raise ValueError("batch_size deve ser positivo")
    vectors: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        vectors.extend(embedder.embed_passages(texts[start : start + batch_size]))
    return vectors


class VectorStore(ABC):
    """Armazena chunks com seus vetores e faz busca por similaridade."""

    @abstractmethod
    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        """Insere ou atualiza chunks pelo `id` (idempotente)."""

    @abstractmethod
    def query(self, vector: list[float], top_k: int) -> list[tuple[Chunk, float]]:
        """Devolve até `top_k` pares (chunk, score em 0–1, 1 = mais parecido), do melhor ao pior."""

    @abstractmethod
    def count(self) -> int:
        """Quantidade de chunks armazenados."""

    def index_chunks(
        self, chunks: list[Chunk], embedder: EmbeddingProvider, batch_size: int = EMBED_BATCH_SIZE
    ) -> None:
        """Gera os embeddings de `embed_text` em lotes de até `batch_size` e faz o upsert."""
        vectors = embed_in_batches(embedder, [c.embed_text for c in chunks], batch_size)
        self.upsert(chunks, vectors)
