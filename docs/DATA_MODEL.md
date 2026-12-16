# Modelo de dados

**Chunk**: `id` (sha256 de doc+seção+texto), `doc` (nome do arquivo com extensão, ex.: `ferias.md`), `section` (título), `text` (trecho exibido nas fontes), `position`, `embed_text` (`"<Doc Legível> — <seção>\n<texto>"`, usado para gerar o embedding).

**Resposta de /ask**:
```json
{"answer": "...", "refused": false,
 "sources": [{"doc": "ferias.md", "section": "Fracionamento", "excerpt": "...", "score": 0.82}],
 "latency_ms": 840, "tokens": {"prompt": 912, "completion": 120}}
```

**Item de eval** (`data/evals/questions.jsonl`): `id`, `question`, `expected_doc`, `expected_section`, `reference_answer`, `should_refuse`.
