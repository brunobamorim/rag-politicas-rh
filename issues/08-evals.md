# 8 · Evals

**Objetivo:** medir a qualidade com `data/evals/questions.jsonl`.

**Tarefas**
- `python -m rag_rh.evals.run [--provider fake|real]`.
- Métricas de `docs/TEST_PLAN.md`: hit@k, citação correta, acerto (LLM-as-judge nota 1–5), acerto de recusa, latência p95, custo estimado.
- Relatório em `reports/eval-<data>.md` (versionado) e `.json` (ignorado).

**Critérios de aceite**
- Com `--provider fake`: roda de ponta a ponta e gera o relatório (valida o código, não a qualidade).
- Com provedor real: **só após decisão D6 do proprietário**. Relatório com as métricas; se ficar abaixo da meta, registrar a causa e propor ajuste (chunk, top_k, min_score, prompt).

**Depende de:** 7 · Bloqueio parcial: D6
