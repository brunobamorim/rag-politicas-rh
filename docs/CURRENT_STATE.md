# Estado atual

- Branch: issue-1-setup
- Último commit: #1 testes do /health e da config (7db0022)
- Issue atual: #1 — Setup do projeto e endpoint /health (PR aberto, aguardando revisão do proprietário)
- Status: 3. Testado funcionalmente — `ruff check .` sem erros, `pytest -q` 2 passed, `curl localhost:8000/health` → `{"status":"ok"}` (200)
- Ambiente: venv Python 3.12 via `uv venv --python 3.12 .venv` + `uv pip install -e ".[dev]"`
- Bloqueios: D6 (provedor real para evals) só bloqueia a issue 8
- Próxima ação: proprietário revisa e faz merge do PR da #1; em seguida, issue #2 (providers)
