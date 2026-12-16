# Estado atual

- Branch: issue-12-chat-web (PR aberto, aguardando revisão; trabalho paralelo à issue-8-evals)
- Último commit na main: docs: D6 atualizada — Ollama local qwen2.5 + nomic-embed-text (ad09785)
- Issues concluídas: #1 #2 #3 #4 #5 #6 #7
- Testes: 92 passed (nesta branch; LLM_PROVIDER=fake)
- Issue atual: #12 (GitHub #21) — Tela de chat web: `GET /` serve `src/rag_rh/api/static/index.html`, `/static` montado; HTML+CSS+JS puro (pergunta, fontes em cards, aviso amarelo de recusa com `reason`, latência/tokens, botão Reindexar)
- Em paralelo: #8 — Evals na branch `issue-8-evals` (D6 aprovada: Ollama local qwen2.5:3b/7b + nomic-embed-text)
- Pendente #12: teste funcional (uvicorn + Ollama, perguntas "Posso vender minhas férias?" e "Quem ganhou a Copa?") e screenshot no PR — aguarda término dos evals da #8
- Pendente técnico: answer="" na recusa diverge do RF4; MIN_SCORE 0.35 baixo para nomic-embed-text (perguntas fora do escopo pontuam ~0.6) — calibrar com os resultados da #8
- Próxima ação: após os evals, rodar o teste funcional da #12 e anexar screenshot ao PR
