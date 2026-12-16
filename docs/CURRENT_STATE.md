# Estado atual

- Branch: issue-3-ingest
- Último commit: #3 testes de ingestão: 6 políticas, determinismo e overlap
- Issue atual: #3 — Ingestão e chunking (PR aberto, aguardando revisão do proprietário)
- Testes: 2. Lint e testes passando — `ruff check .` sem erros, `pytest -q` 16 passed (health, config, providers, ingest), sem rede
- Bloqueios: D6 (provedor real para evals) só bloqueia a issue 8
- Nota issue #4: o vector store deve gerar embeddings em lotes de até 100 textos por chamada a `EmbeddingProvider.embed()` (decisão do proprietário)
- Próxima ação: proprietário revisa e faz merge do PR da #3; em seguida, issue #4 (vector store)
