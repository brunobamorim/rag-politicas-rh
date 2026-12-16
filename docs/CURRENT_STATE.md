# Estado atual

- Branch: issue-5-rag-pipeline
- Último commit: #5 testes do pipeline: prompt, contrato e recusa
- Issues concluídas: #1 #2 #3 #4 (incluindo correção doc=path.name e embed_text)
- Issue atual: #5 — Pipeline RAG com citação e recusa (PR aberto, aguardando revisão do proprietário)
- Testes: 2. Lint e testes passando — `ruff check .` sem erros, `pytest -q` 36 passed (health, config, providers, ingest, store, pipeline), sem rede
- Notas #5: em recusa, `answer=""` (instrução do proprietário). O RF4 de `REQUIREMENTS.md` pede responder que a informação não consta nas políticas — **pendente do proprietário**: manter `""` ou usar uma mensagem fixa de recusa. Com o FakeEmbeddingProvider os scores ficam baixos (pergunta de férias ≈0,23–0,32), por isso os testes "em escopo" usam `MIN_SCORE=0.0`; o `MIN_SCORE=0.35` precisa ser calibrado com o provedor real nos evals (#8)
- Bloqueios: D6 (provedor real para evals) só bloqueia a issue 8
- Nota: branch residual `issue-4-vector-store` no GitHub — remover com `git push origin --delete issue-4-vector-store`
- Próxima ação: proprietário revisa e faz merge do PR da #5; em seguida, #6 (API /ask e /ingest)
