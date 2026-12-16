"""Testes do VectorStore Chroma (FakeEmbeddingProvider, diretório temporário, sem rede)."""

from pathlib import Path

import pytest

from rag_rh.ingest import Chunk, chunk_all
from rag_rh.providers import EmbeddingProvider, FakeEmbeddingProvider
from rag_rh.store import ChromaStore, embed_in_batches
from rag_rh.store.chroma_store import distance_to_score

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


class CountingEmbedder(EmbeddingProvider):
    """Embedder fake que registra o tamanho de cada lote recebido."""

    def __init__(self) -> None:
        self.inner = FakeEmbeddingProvider()
        self.batch_sizes: list[int] = []
        self.received: list[str] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Registra o lote e delega ao fake."""
        self.batch_sizes.append(len(texts))
        self.received.extend(texts)
        return self.inner.embed(texts)


@pytest.fixture
def indexed_store(tmp_path: Path) -> ChromaStore:
    """Store em diretório temporário com as políticas reais indexadas."""
    store = ChromaStore(persist_dir=tmp_path / "chroma")
    store.index_chunks(chunk_all(DATA_DIR, 800, 100), FakeEmbeddingProvider())
    return store


def test_upsert_twice_does_not_duplicate(tmp_path: Path) -> None:
    """Dois upserts dos mesmos chunks mantêm o count()."""
    chunks = chunk_all(DATA_DIR, 800, 100)
    vectors = FakeEmbeddingProvider().embed([c.embed_text for c in chunks])
    store = ChromaStore(persist_dir=tmp_path / "chroma")

    store.upsert(chunks, vectors)
    first = store.count()
    store.upsert(chunks, vectors)

    assert first == len(chunks) > 0
    assert store.count() == first


def test_query_ferias_in_top3(indexed_store: ChromaStore) -> None:
    """A consulta 'dividir férias em períodos' traz ferias.md no top 3."""
    vector = FakeEmbeddingProvider().embed(["dividir férias em períodos"])[0]
    hits = indexed_store.query(vector, top_k=3)

    assert len(hits) == 3
    assert "ferias.md" in [chunk.doc for chunk, _ in hits]
    scores = [score for _, score in hits]
    assert all(0.0 <= s <= 1.0 for s in scores)
    assert scores == sorted(scores, reverse=True)


def test_query_returns_full_chunk_and_persists(tmp_path: Path) -> None:
    """Os metadados voltam completos e os dados persistem ao reabrir o diretório."""
    chunks = chunk_all(DATA_DIR, 800, 100)
    ChromaStore(persist_dir=tmp_path / "chroma").index_chunks(chunks, FakeEmbeddingProvider())

    reopened = ChromaStore(persist_dir=tmp_path / "chroma")
    vector = FakeEmbeddingProvider().embed([chunks[0].embed_text])[0]
    (best, score), *_ = reopened.query(vector, top_k=1)

    assert reopened.count() == len(chunks)
    assert best == chunks[0]
    assert score == pytest.approx(1.0, abs=1e-4)


def test_query_on_empty_store(tmp_path: Path) -> None:
    """Store vazio devolve lista vazia."""
    store = ChromaStore(persist_dir=tmp_path / "chroma")
    assert store.query([0.1] * 128, top_k=4) == []


def test_index_chunks_embeds_in_batches_of_100(tmp_path: Path) -> None:
    """index_chunks chama embed() em lotes de no máximo 100 textos."""
    chunks = [
        Chunk(
            id=f"id-{i}",
            doc="sintetico.md",
            section="s",
            position=i,
            text=f"texto {i}",
            embed_text=f"Sintetico — s\ntexto {i}",
        )
        for i in range(270)
    ]
    embedder = CountingEmbedder()
    store = ChromaStore(persist_dir=tmp_path / "chroma")

    store.index_chunks(chunks, embedder)

    assert embedder.batch_sizes == [100, 100, 70]
    assert embedder.received[0] == "Sintetico — s\ntexto 0"
    assert store.count() == 270


def test_upsert_with_repeated_ids_in_same_call(tmp_path: Path) -> None:
    """Ids repetidos numa mesma chamada não quebram o Chroma nem duplicam."""
    base = chunk_all(DATA_DIR, 800, 100)
    store = ChromaStore(persist_dir=tmp_path / "chroma")
    store.index_chunks(base + base, FakeEmbeddingProvider())
    assert store.count() == len(base)


def test_embed_in_batches_preserves_order() -> None:
    """Os vetores em lote são iguais aos de uma chamada única."""
    texts = [f"texto número {i}" for i in range(250)]
    fake = FakeEmbeddingProvider()
    assert embed_in_batches(fake, texts) == fake.embed(texts)


@pytest.mark.parametrize(("distance", "score"), [(0.0, 1.0), (0.25, 0.75), (1.0, 0.0), (2.0, 0.0)])
def test_distance_to_score(distance: float, score: float) -> None:
    """Distância cosseno vira score em 0–1."""
    assert distance_to_score(distance) == pytest.approx(score)
