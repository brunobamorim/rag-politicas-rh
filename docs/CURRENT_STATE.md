# Estado atual

- Branch: issue-8-evals (PR #24 aberto, aguardando merge pelo Hermes)
- Último commit na main: feat: #13 Painel debug — como cheguei nesta resposta (a7995b3)
- Issues concluídas (na main): #1 #2 #3 #4 #5 #6 #7 #12 #13
- Testes: 116 passed nesta branch (LLM_PROVIDER=fake)
- Issue atual: #8 — Evals, com calibração do MIN_SCORE
  - `.env.example`: MIN_SCORE=0.68 (calibrado com nomic-embed-text; com o provedor fake use 0)
  - 3b antes (0.35): hit@3 1.0 · citation 0.9474 · juiz 4.14 · refuse_ok 0.9091 · p95 26,5s
  - 3b depois (0.68): hit@3 1.0 · citation 0.7895 · juiz 3.82 · refuse_ok 1.0 · p95 14,0s → `reports/eval-2026-12-16-qwen2.5-3b-min068.md`
  - 7b (0.35): hit@3 1.0 · citation 1.0 · juiz 4.45 · refuse_ok 0.9091 · p95 67,8s (não rodado com 0.68)
  - Queda de citation/juiz no 3b calibrado: q01 (mesmas fontes, sem citar a seção) e q13 (citação malformada) por variação do LLM; q03/q13/q14 corretas com nota 1 (juiz 3b instável); q08 regressão real (1 trecho passou e o LLM respondeu "não consta")
- Próximas etapas (modo contínuo): #9 Docker (branch issue-9-docker pronta localmente; Docker não instalado nesta máquina — critérios de `docker compose up` não verificados), #11 README final
- Pendente técnico: temperature=0 e juiz fixo (7b) para reduzir ruído dos evals; answer="" na recusa vs RF4; realinhar a main local com a origin/main (pedir autorização)
