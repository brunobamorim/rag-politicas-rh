"""Testes da ingestão e do chunking."""

from pathlib import Path

import pytest

from rag_rh.ingest import chunk_all, chunk_document
from rag_rh.ingest.chunker import make_chunk_id, split_by_size

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100


def test_all_six_policies_generate_filled_chunks() -> None:
    """As 6 políticas geram chunks com doc, section e texto preenchidos."""
    chunks = chunk_all(DATA_DIR, CHUNK_SIZE, CHUNK_OVERLAP)
    expected_docs = {p.stem for p in (DATA_DIR / "policies").glob("*.md")}
    assert len(expected_docs) == 6
    assert {c.doc for c in chunks} == expected_docs
    for c in chunks:
        assert c.doc and c.section and c.text.strip()
        assert not c.section.startswith("#")
        assert c.id == make_chunk_id(c.doc, c.section, c.text)


def test_positions_are_sequential_per_doc() -> None:
    """position é 0..n-1 dentro de cada documento."""
    path = DATA_DIR / "policies" / "ferias.md"
    chunks = chunk_document(path, CHUNK_SIZE, CHUNK_OVERLAP)
    assert [c.position for c in chunks] == list(range(len(chunks)))


def test_chunk_all_is_deterministic() -> None:
    """Rodar a ingestão duas vezes gera os mesmos ids."""
    first = [c.id for c in chunk_all(DATA_DIR, CHUNK_SIZE, CHUNK_OVERLAP)]
    second = [c.id for c in chunk_all(DATA_DIR, CHUNK_SIZE, CHUNK_OVERLAP)]
    assert first == second
    assert len(set(first)) == len(first)


def test_large_section_is_split_with_overlap(tmp_path: Path) -> None:
    """Seção maior que chunk_size vira vários chunks com sobreposição de chunk_overlap."""
    size, overlap = 100, 20
    body = "".join(f"{i:03d}-" for i in range(80))  # 320 caracteres, sem espaços
    policies = tmp_path / "policies"
    policies.mkdir()
    (policies / "grande.md").write_text(
        f"# Política grande\n\n## Seção longa\n{body}\n\n## Curta\nTexto curto.\n",
        encoding="utf-8",
    )

    chunks = chunk_all(tmp_path, size, overlap)
    long_chunks = [c for c in chunks if c.section == "Seção longa"]

    assert len(long_chunks) > 1
    assert all(len(c.text) <= size for c in long_chunks)
    for prev, nxt in zip(long_chunks, long_chunks[1:], strict=False):
        assert prev.text[-overlap:] == nxt.text[:overlap]
    assert long_chunks[0].text + "".join(
        c.text[overlap:] for c in long_chunks[1:]
    ) == body
    assert [c.section for c in chunks][-1] == "Curta"
    assert [c.position for c in chunks] == list(range(len(chunks)))


def test_split_by_size_rejects_invalid_overlap() -> None:
    """overlap >= chunk_size é inválido (laço infinito)."""
    with pytest.raises(ValueError):
        split_by_size("abc", 10, 10)
