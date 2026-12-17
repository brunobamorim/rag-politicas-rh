# Estado atual

- Branch: issue-9-docker (PR #26 aberto, aguardando merge pelo Hermes)
- Último commit na main: feat: #13 Painel debug — como cheguei nesta resposta (a7995b3)
- Issues concluídas (na main): #1 #2 #3 #4 #5 #6 #7 #12 #13
- PRs abertos: #24 (#8 Evals + MIN_SCORE=0.68), #26 (#9 Docker) — sem conflito entre si
- Testes: 110 passed nesta branch (LLM_PROVIDER=fake)
- Issue atual: #9 — Docker: Dockerfile (python:3.12-slim, não-root, HEALTHCHECK), .dockerignore (sem .env), docker-compose.yml (Ollama no host via host.docker.internal, volume chroma_data, env_file .env opcional), AUTO_INGEST na subida se o índice estiver vazio
- Pendente #9: critérios com Docker (`docker compose up -d`, `/health` com chunks > 0, `/ask`, imagem sem .env) NÃO verificados — Docker não instalado nesta máquina
- Próxima etapa (modo contínuo): #11 README final
- Pendente técnico: temperature=0 e juiz fixo nos evals; answer="" na recusa vs RF4; realinhar a main local com a origin/main (pedir autorização)
