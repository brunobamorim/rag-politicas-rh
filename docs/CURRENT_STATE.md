# Estado atual

- Branch: issue-11-readme (PR aberto; inclui os merges de issue-8-evals e issue-9-docker — mergear #24 e #26 antes)
- Último commit na main: feat: #13 Painel debug — como cheguei nesta resposta (a7995b3)
- Issues concluídas (na main): #1 #2 #3 #4 #5 #6 #7 #12 #13
- PRs abertos: #24 (#8 Evals + MIN_SCORE=0.68), #26 (#9 Docker), PR da #11 (README final + LICENSE MIT)
- Testes: 123 passed nesta branch (LLM_PROVIDER=fake)
- Issue atual: #11 — README final (problema, diagrama mermaid, como rodar com Ollama e Docker, exemplos de curl incluindo debug, métricas dos evals, decisões, evolução para produção) e LICENSE MIT
- Checklist de publicação: sem segredos no histórico (varredura manual; gitleaks não instalado), .env nunca commitado, só dados fictícios; AGENTS.md:11 cita nomes de empregadores reais (decisão do proprietário antes de tornar público)
- Visibilidade do repositório: continua privada — a mudança é do proprietário
- Pendentes: critérios do Docker não verificados (Docker não instalado); teste funcional da tela com Ollama + screenshots; temperature=0 e juiz fixo nos evals; 7b com MIN_SCORE=0.68; answer="" na recusa vs RF4; realinhar a main local com a origin/main (pedir autorização)
- Próxima ação: Hermes mergear #24, #26 e o PR da #11 (nessa ordem)
