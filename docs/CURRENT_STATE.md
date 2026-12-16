# Estado atual

- Branch: issue-4-fix-embed-text (a partir da main com a #4 mergeada, 7b4d66a)
- Último commit: #4 embeddings gerados a partir de embed_text
- Issue atual: #4 — correção pós-merge (`doc` com `.md` + `embed_text`); PR aberto, aguardando revisão do proprietário
- Testes: 2. Lint e testes passando — `ruff check .` sem erros, `pytest -q` 30 passed (health, config, providers, ingest, store), sem rede
- Notas #4: embeddings em lotes de até 100 via `VectorStore.index_chunks` / `embed_in_batches`; score = cosseno limitado a [0, 1] (`1 - distância`), compatível com `MIN_SCORE=0.35`; telemetria do Chroma desligada
- Correção: `Chunk.doc` = nome do arquivo com `.md` (alinha com `expected_doc` dos evals); novo campo `Chunk.embed_text` ("<Doc> — <seção>\n<texto>") usado para gerar os embeddings; `text` segue como trecho exibido nas fontes. Os ids dos chunks mudaram (doc entra no hash): reindexar qualquer `chroma_data` existente
- Pendente do proprietário: a branch remota `issue-4-vector-store` foi recriada sem querer por um push após o merge do PR #15; pode ser apagada
- Bloqueios: D6 (provedor real para evals) só bloqueia a issue 8
- Próxima ação: proprietário revisa e faz merge do PR da correção; em seguida, #5 → #6 → #7
