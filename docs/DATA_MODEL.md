# Modelo de dados

**Chunk**: `id` (sha256 de doc+seção+texto), `doc` (nome do arquivo com extensão, ex.: `ferias.md`), `section` (título), `text` (trecho exibido nas fontes), `position`, `embed_text` (`"<Doc Legível> — <seção>\n<texto>"`, usado para gerar o embedding).

**Resposta de /ask**:
```json
{"answer": "...", "refused": false,
 "sources": [{"doc": "ferias.md", "section": "Fracionamento", "excerpt": "...", "score": 0.82}],
 "latency_ms": 840, "tokens": {"prompt": 912, "completion": 120}}
```
Prompt injection detectada → HTTP 200 com `{"answer": "Pergunta não permitida.", "refused": true, "reason": "prompt_injection", "sources": [], "latency_ms": ..., "tokens": {"prompt": 0, "completion": 0}}` (o LLM não é chamado). Pergunta vazia ou com mais de 500 caracteres → 422.

Com `DEBUG_ENABLED=true` no servidor e `{"question": "...", "debug": true}` no body, a resposta ganha `debug`: `params` (model, embedding_model, chunk_size, chunk_overlap, top_k, min_score, temperature), `all_chunks` (todos os trechos do top_k com `doc`, `section`, `excerpt` de até 200 caracteres, `score` e `passed = score >= min_score`), `prompt` (`system` e `user`; `{}` quando recusado antes do LLM), `timings_ms` (`embedding`, `search`, `generation`) e `score_note`. Sem `debug` no body, ou com `DEBUG_ENABLED=false` (padrão, o campo do body é ignorado), a resposta não tem o campo.

**Item de eval** (`data/evals/questions.jsonl`): `id`, `question`, `expected_doc`, `expected_section`, `reference_answer`, `should_refuse`.
