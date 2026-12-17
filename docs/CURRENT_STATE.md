# Estado atual

- Branch: issue-8-calibrate (PR "feat: #8 Evals + calibração REFUSE_SCORE=0.68 / MIN_SCORE=0.35" aberto; substitui e fecha o PR #24)
- Último commit na main: feat: #13 Painel debug — como cheguei nesta resposta (a7995b3)
- Issues concluídas (na main): #1 #2 #3 #4 #5 #6 #7 #12 #13
- PRs abertos: este (#8 calibrado), #26 (#9 Docker), #27 (#11 README — foi montado sobre issue-8-evals; precisa ser atualizado para os dois limiares depois que este entrar)
- Testes: 125 passed nesta branch (LLM_PROVIDER=fake)
- Issue atual: #8 — Evals + calibração com dois limiares (D6)
  - `REFUSE_SCORE=0.68`: recusa sem chamar o LLM se o top-1 < 0.68
  - `MIN_SCORE=0.35`: trechos >= 0.35 entram no prompt/sources
  - 3b, REFUSE 0.68 + MIN 0.35: hit@3 1.0 · citation 0.9474 · juiz 3.73 · refuse_ok 1.0 · p95 20,9s · 0 respondíveis recusadas → `reports/eval-2026-12-16-qwen2.5-3b-refuse068-min035.md`
  - Juiz 3b instável: as 6 notas 1 (q03, q07, q09, q16, q18, q19) são respostas corretas
- Commits locais (NÃO enviados; aguardando instrução): `temperature` em `LLMProvider.generate()` (base, fake, openai_compat; azure herda); pipeline gera com temperature=0; juiz com temperature=0; `--judge-model` no runner (LLM separado para o juiz, mesmo provedor/base_url/chave) e `judge_model`/temperature no bloco Config do relatório
- Atenção: `reports/eval-2026-12-16-qwen2.5-3b.json` e `...-min068.json` (ignorados pelo git) foram sobrescritos por execuções paralelas às 21:50–21:52; os `.md` versionados são a fonte das colunas antigas
- Pendentes: critérios do Docker não verificados (Docker não instalado); teste funcional da tela com Ollama + screenshots; temperature=0 e juiz fixo (7b); 7b com os dois limiares; atualizar o PR #27 (README) para REFUSE_SCORE/MIN_SCORE; realinhar a main local com a origin/main (pedir autorização)
- Próxima ação: Hermes mergear este PR, depois #26 e #27
