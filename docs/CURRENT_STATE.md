# Estado atual

- Branch: issue-8-evals (PR "feat: #8 Evals" aberto, aguardando revisão)
- Último commit na main: chore: CURRENT_STATE — eval 7b pendente, PR #22 chat web aberto (416d8b9)
- Issues concluídas: #1 #2 #3 #4 #5 #6 #7
- Issue #8 (Evals): `python -m rag_rh.evals.run [--provider fake|real] [--model M]`; testes com fake; 100 passed nesta branch
  - qwen2.5:3b (8m40s): hit@3 1.0 · citation_ok 0.95 · juiz 4.0 · refuse_ok 0.91 · p95 20,2s → `reports/eval-2026-12-16-qwen2.5-3b.md`
  - qwen2.5:7b (18m13s): hit@3 1.0 · citation_ok 1.0 · juiz 4.45 · refuse_ok 0.91 · p95 67,8s → `reports/eval-2026-12-16-qwen2.5-7b.md`
  - Abaixo da meta: só recusa (meta 100%). q20 (PLR) e q21 (Copa) têm top-1 0,64/0,61 > MIN_SCORE 0,35, então o pipeline chama o LLM; o LLM responde "Não consta nas políticas" mas `refused=false`
  - Proposta (decisão do proprietário, NÃO aplicada): MIN_SCORE=0,67 (menor top-1 respondível 0,70; maior top-1 fora do escopo 0,64 — margem estreita); juiz fixo (7b) para comparar modelos; tratar recusa textual do LLM como recusa (resolve também o RF4)
  - Juiz instável: 3b deu nota 1 a respostas corretas (q05, q18); 7b deu 1 a q04 (correta) e q20 (recusa textual correta)
- Issue #12/21 (Chat web): PR #22 aberto, 92 passed, aguarda teste funcional com Ollama + screenshot (liberado agora que os evals terminaram)
- Testes: 88 passed na main
- Bloqueios: nenhum
- Próxima ação: proprietário revisar PR da #8 e decidir MIN_SCORE/juiz; teste funcional da #12
