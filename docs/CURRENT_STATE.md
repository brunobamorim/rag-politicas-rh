# Estado atual

- Branch: issue-14-render (a partir da main 8add7a8; PR aberto, sem merge)
- Issue atual: #29 (14 · Deploy no Render) — provider OpenRouter com fallback de modelos, rate limit 10/h no POST /ask (slowapi), avisos de demo na tela, `Dockerfile.render`, `docs/DEPLOY_RENDER.md`
- Issues concluídas (na main): #1 #2 #3 #4 #5 #6 #7 #8 #9 #11 #12 #13
- Correção incluída: o squash do #8 (53290e3) apagou o AUTO_INGEST do #9 em `config.py`/`main.py` (3 testes de `test_docker.py` falhavam na main). Restaurado nesta branch.
- Testes: 150 passed (LLM_PROVIDER=fake); `ruff check .` limpo
- Teste funcional local (uvicorn + fake, AUTO_INGEST=true): /health = 30 chunks; 10 × POST /ask = 200, 11ª = 429 `{"detail":"Limite de 10 perguntas/hora atingido."}`; os 2 banners aparecem em `/`
- Não verificado: build do `Dockerfile.render` (Docker não instalado); chamadas reais à OpenRouter (sem chave usada nos testes); deploy no Render (proibido sem autorização — o passo a passo está em `docs/DEPLOY_RENDER.md`)
- Decisões tomadas (revisar): sem chave → LLM e embeddings fake (API sobe e responde `[fake]`); fallback de embeddings para o fake só antes da 1ª chamada remota bem-sucedida (evita misturar dimensões no índice); IP do rate limit = 1º item do X-Forwarded-For (forjável)
- Pendentes: calibrar REFUSE_SCORE/MIN_SCORE com nemotron (evals); critérios do Docker; teste funcional da tela com Ollama + screenshots; realinhar a main local com a origin/main (pedir autorização)
- Próxima ação: proprietário revisar o PR da #14; depois criar o serviço no Render seguindo `docs/DEPLOY_RENDER.md`
