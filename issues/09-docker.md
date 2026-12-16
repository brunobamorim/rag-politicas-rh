# 9 · Docker

**Objetivo:** subir tudo com um comando.

**Tarefas**
- `Dockerfile` (python:3.12-slim, usuário não-root).
- `docker-compose.yml` com volume para `chroma_data` e `env_file: .env`.
- Ingestão automática na subida se o índice estiver vazio.

**Critérios de aceite**
- `docker compose up -d` e depois `curl localhost:8000/health` → 200 com `chunks > 0`.
- `curl -X POST localhost:8000/ask ...` responde (provider fake).
- A imagem não contém o `.env`.

**Depende de:** 6
