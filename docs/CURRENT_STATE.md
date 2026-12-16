# Estado atual

- Branch: issue-6-api
- Último commit: #6 README com exemplos de curl (LLM_PROVIDER=fake)
- Issues concluídas: #1 #2 #3 #4 #5
- Issue atual: #6 — API /ingest e /ask (PR aberto, aguardando revisão do proprietário)
- Testes: 3. Testado funcionalmente — `ruff check .` sem erros, `pytest -q` 46 passed, sem rede; uvicorn + curl com `LLM_PROVIDER=fake`: /health 200, /ask antes do ingest 503, /ingest `{"chunks":30}`, /ask 200, body inválido 422
- Notas #6: `create_app(settings)` com lifespan (store, provedores via factory e pipeline no `app.state`); nova config `DATA_DIR` (padrão `./data`); handlers de erro sem stack trace (422 simplificado, 500 genérico). `/ingest` faz upsert: chunks removidos/alterados nas políticas continuam no índice até limpar `CHROMA_DIR`
- Bloqueios: D6 (provedor real para evals) só bloqueia a issue 8
- Pendente técnico: answer="" na recusa diverge do RF4 — calibrar no #8 com provedor real
- Próxima ação: proprietário revisa e faz merge do PR da #6; em seguida, #7 (guardrails)
