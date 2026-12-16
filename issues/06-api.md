# 6 · API: /ingest e /ask

**Objetivo:** expor o pipeline.

**Tarefas**
- `POST /ingest` → `{chunks: n}`.
- `POST /ask` `{question}` → contrato de `docs/DATA_MODEL.md`.
- `GET /health` passa a informar `chunks`.
- Tratamento de erro: 422 para entrada inválida, 503 se o índice estiver vazio, sem expor stack trace.

**Critérios de aceite**
- Testes com TestClient para os 3 endpoints e para os erros 422 e 503.
- README com exemplos de `curl` que funcionam com `LLM_PROVIDER=fake`.

**Depende de:** 5
