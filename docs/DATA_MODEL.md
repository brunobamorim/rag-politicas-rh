# Modelo de dados

**Chunk**: `id` (sha256 de doc+seção+texto), `doc` (nome do arquivo com extensão, ex.: `ferias.md`), `section` (título), `text` (trecho exibido nas fontes), `position`, `embed_text` (`"<Doc Legível> — <seção>\n<texto>"`, usado para gerar o embedding).

**Resposta de /ask**:
```json
{"answer": "...", "refused": false,
 "sources": [{"doc": "ferias.md", "section": "Fracionamento", "excerpt": "...", "score": 0.82}],
 "latency_ms": 840, "tokens": {"prompt": 912, "completion": 120}}
```
Prompt injection detectada → HTTP 200 com `{"answer": "Pergunta não permitida.", "refused": true, "reason": "prompt_injection", "sources": [], "latency_ms": ..., "tokens": {"prompt": 0, "completion": 0}}` (o LLM não é chamado). Pergunta vazia ou com mais de 500 caracteres → 422.

**Recusa por score** (dois limiares): se o melhor trecho do top_k tiver score < `REFUSE_SCORE` (0.68), a resposta é `refused: true`, `answer: ""`, `sources: []` e o LLM não é chamado. Caso contrário, todos os trechos com score >= `MIN_SCORE` (0.35) vão para o prompt e para `sources`.

Com `DEBUG_ENABLED=true` e `{"question": "...", "debug": true}`, a resposta ganha `debug`: `params` (model, embedding_model, chunk_size, chunk_overlap, top_k, refuse_score, min_score, temperature — sempre 0.0: geração determinística), `all_chunks` (todos os trechos do top_k com `doc`, `section`, `excerpt` de até 200 caracteres, `score`, `passed = score >= min_score` e `used_for_refuse_check = true` só no de maior score, o comparado com o `refuse_score`), `prompt` (`system` e `user`; `{}` na recusa), `timings_ms` (`embedding`, `search`, `generation`) e `score_note`. Sem `debug` no body, ou com `DEBUG_ENABLED=false`, o campo não aparece.

**Item de eval** (`data/evals/questions.jsonl`): `id`, `question`, `expected_doc`, `expected_section`, `reference_answer`, `should_refuse`.
