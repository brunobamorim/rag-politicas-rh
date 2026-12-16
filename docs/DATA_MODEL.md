# Modelo de dados

**Chunk**: `id` (sha256 de doc+seção+texto), `doc` (nome do arquivo com extensão, ex.: `ferias.md`), `section` (título), `text` (trecho exibido nas fontes), `position`, `embed_text` (`"<Doc Legível> — <seção>\n<texto>"`, usado para gerar o embedding).

**Resposta de /ask**:
```json
{"answer": "...", "refused": false,
 "sources": [{"doc": "ferias.md", "section": "Fracionamento", "excerpt": "...", "score": 0.82}],
 "latency_ms": 840, "tokens": {"prompt": 912, "completion": 120}}
```
Prompt injection detectada → HTTP 200 com `{"answer": "Pergunta não permitida.", "refused": true, "reason": "prompt_injection", "sources": [], "latency_ms": ..., "tokens": {"prompt": 0, "completion": 0}}` (o LLM não é chamado). Pergunta vazia ou com mais de 500 caracteres → 422.

**Item de eval** (`data/evals/questions.jsonl`): `id`, `question`, `expected_doc`, `expected_section`, `reference_answer`, `should_refuse`.
