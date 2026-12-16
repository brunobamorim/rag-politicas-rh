# Estado atual

- Branch: issue-4-vector-store
- Último commit: #4 testes do store: idempotência, top 3 férias e lotes
- Issue atual: #4 — Vector store (Chroma) (PR aberto, aguardando revisão do proprietário)
- Testes: 2. Lint e testes passando — `ruff check .` sem erros, `pytest -q` 27 passed (health, config, providers, ingest, store), sem rede
- Notas #4: embeddings em lotes de até 100 via `VectorStore.index_chunks` / `embed_in_batches`; score = cosseno limitado a [0, 1] (`1 - distância`), compatível com `MIN_SCORE=0.35`; telemetria do Chroma desligada
- Bloqueios: D6 (provedor real para evals) só bloqueia a issue 8
- Próxima ação: proprietário revisa e faz merge do PR da #4; em seguida, #5 → #6 → #7
