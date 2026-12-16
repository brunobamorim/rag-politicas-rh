# Estado atual

- Branch: main
- Último commit: feat: #2 Provedores de LLM e embeddings trocáveis (0cb4b53)
- Issue atual: #3 — Ingestão e chunking (em andamento)
- Testes: pytest 11 passed (health, config, providers)
- Bloqueios: D6 (provedor real para evals) só bloqueia a issue 8
- Nota issue #4: embeddings em lotes de até 100 textos por chamada (decisão do proprietário)
- Próxima ação: executor implementa issue #3 (ingest/chunker.py, chunks com doc/section/id sha256)
