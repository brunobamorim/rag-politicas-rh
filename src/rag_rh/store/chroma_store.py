"""VectorStore persistente com Chroma (distância cosseno)."""

from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings

from rag_rh.config import get_settings
from rag_rh.ingest.chunker import Chunk
from rag_rh.store.base import VectorStore

DEFAULT_COLLECTION = "politicas_rh"


def distance_to_score(distance: float) -> float:
    """Converte distância cosseno do Chroma (1 - cos, em 0–2) em score 0–1.

    score = cos limitado a [0, 1]: vetores sem relação ou opostos ficam com 0.
    """
    return max(0.0, min(1.0, 1.0 - distance))


class ChromaStore(VectorStore):
    """Chroma em disco; `persist_dir` padrão vem de `CHROMA_DIR`."""

    def __init__(
        self, persist_dir: str | Path | None = None, collection_name: str = DEFAULT_COLLECTION
    ) -> None:
        path = Path(persist_dir if persist_dir is not None else get_settings().chroma_dir)
        self.client = chromadb.PersistentClient(
            path=str(path), settings=ChromaSettings(anonymized_telemetry=False)
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name, metadata={"hnsw:space": "cosine"}, embedding_function=None
        )

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        """Insere ou atualiza pelo `id` do chunk (ids repetidos na mesma chamada: vale o último)."""
        if len(chunks) != len(vectors):
            raise ValueError("chunks e vectors devem ter o mesmo tamanho")
        unique = {c.id: (c, v) for c, v in zip(chunks, vectors, strict=True)}
        if not unique:
            return
        chunks = [c for c, _ in unique.values()]
        vectors = [v for _, v in unique.values()]
        self.collection.upsert(
            ids=[c.id for c in chunks],
            embeddings=vectors,
            documents=[c.text for c in chunks],
            metadatas=[
                {
                    "doc": c.doc,
                    "section": c.section,
                    "position": c.position,
                    "embed_text": c.embed_text,
                }
                for c in chunks
            ],
        )

    def query(self, vector: list[float], top_k: int) -> list[tuple[Chunk, float]]:
        """Busca os `top_k` chunks mais próximos do vetor."""
        total = self.count()
        if top_k <= 0 or total == 0:
            return []
        result = self.collection.query(
            query_embeddings=[vector],
            n_results=min(top_k, total),
            include=["documents", "metadatas", "distances"],
        )
        ids = result["ids"][0]
        documents = (result["documents"] or [[]])[0]
        metadatas = (result["metadatas"] or [[]])[0]
        distances = (result["distances"] or [[]])[0]

        hits: list[tuple[Chunk, float]] = []
        for chunk_id, text, meta, distance in zip(
            ids, documents, metadatas, distances, strict=True
        ):
            chunk = Chunk(
                id=chunk_id,
                doc=str(meta["doc"]),
                section=str(meta["section"]),
                position=int(meta["position"]),
                text=text,
                embed_text=str(meta.get("embed_text", text)),
            )
            hits.append((chunk, distance_to_score(distance)))
        return hits

    def count(self) -> int:
        """Quantidade de chunks na coleção."""
        return self.collection.count()
