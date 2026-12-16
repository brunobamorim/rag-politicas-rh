"""Divide as políticas em markdown em chunks com metadados."""

import hashlib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    """Trecho de uma política pronto para indexação."""

    id: str
    doc: str
    section: str
    position: int
    text: str
    embed_text: str


def make_embed_text(doc: str, section: str, text: str) -> str:
    """Texto usado no embedding: nome legível do doc, seção e trecho."""
    title = doc.replace(".md", "").replace("-", " ").title()
    return f"{title} — {section}\n{text}"


def make_chunk_id(doc: str, section: str, text: str) -> str:
    """Calcula o id determinístico: sha256(doc + section + text) em hex."""
    return hashlib.sha256((doc + section + text).encode("utf-8")).hexdigest()


def split_sections(markdown: str) -> list[tuple[str, str]]:
    """Separa o markdown em (título da seção `##`, corpo); ignora o título `#` e seções vazias."""
    sections: list[tuple[str, str]] = []
    title: str | None = None
    body: list[str] = []

    def flush() -> None:
        text = "\n".join(body).strip()
        if title is not None and text:
            sections.append((title, text))

    for line in markdown.splitlines():
        if line.startswith("## "):
            flush()
            title, body = line[3:].strip(), []
        elif title is not None:
            body.append(line)
    flush()
    return sections


def split_by_size(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Janela deslizante por caracteres: pedaços de até `chunk_size` com `chunk_overlap`."""
    if chunk_size <= 0:
        raise ValueError("chunk_size deve ser positivo")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap deve estar em [0, chunk_size)")
    if len(text) <= chunk_size:
        return [text]

    step = chunk_size - chunk_overlap
    pieces: list[str] = []
    start = 0
    while True:
        end = start + chunk_size
        pieces.append(text[start:end])
        if end >= len(text):
            break
        start += step
    return pieces


def chunk_document(path: Path, chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    """Gera os chunks de um arquivo `.md` (uma seção `##` por chunk, subdividida se grande)."""
    doc = path.name
    chunks: list[Chunk] = []
    for section, body in split_sections(path.read_text(encoding="utf-8")):
        for piece in split_by_size(body, chunk_size, chunk_overlap):
            text = piece.strip()
            if not text:
                continue
            chunks.append(
                Chunk(
                    id=make_chunk_id(doc, section, text),
                    doc=doc,
                    section=section,
                    position=len(chunks),
                    text=text,
                    embed_text=make_embed_text(doc, section, text),
                )
            )
    return chunks


def chunk_all(data_dir: Path, chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    """Gera os chunks de todos os `*.md` em `data_dir/policies/`, em ordem alfabética."""
    chunks: list[Chunk] = []
    for path in sorted((data_dir / "policies").glob("*.md")):
        chunks.extend(chunk_document(path, chunk_size, chunk_overlap))
    return chunks
