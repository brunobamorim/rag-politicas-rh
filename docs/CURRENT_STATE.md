# Estado atual

- Branch: issue-2-providers
- Último commit: #2 smoke_provider.py documentado no README (b98b07f)
- Issue atual: #2 — Provedores de LLM e embeddings trocáveis (PR aberto, aguardando revisão do proprietário)
- Status: 2. Lint e testes passando — `ruff check .` sem erros, `pytest -q` 10 passed (test_health + test_providers), sem rede
- Smoke real (`scripts/smoke_provider.py`) não executado: exige `.env` real e autorização do proprietário
- Bloqueios: D6 (provedor real para evals) só bloqueia a issue 8
- Próxima ação: proprietário revisa e faz merge do PR da #2; em seguida, issue #3 (ingest)
