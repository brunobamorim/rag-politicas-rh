# 1 · Setup do projeto e endpoint /health

**Objetivo:** esqueleto do pacote `src/rag_rh`, dependências e API mínima.

**Tarefas**
- `pyproject.toml` (Python 3.12) com fastapi, uvicorn, pydantic-settings, chromadb, openai, pytest, httpx, ruff.
- `src/rag_rh/config.py` lendo `.env` (ver `.env.example`).
- `src/rag_rh/api/main.py` com `GET /health` → `{"status":"ok"}`.
- `tests/test_health.py`.

**Critérios de aceite (colar a saída no PR)**
- `ruff check .` sem erros.
- `pytest -q` passa.
- `uvicorn rag_rh.api.main:app` + `curl localhost:8000/health` devolve 200.

**Depende de:** —
