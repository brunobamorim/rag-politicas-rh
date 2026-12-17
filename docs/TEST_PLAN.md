# Plano de testes

## Unitários (sem rede, FakeProvider)
- Chunking: quantidade, metadados, overlap, idempotência.
- Store: upsert sem duplicar, busca devolve o documento certo (embedding fake determinístico).
- RAG: prompt contém os trechos, citações corretas, recusa com top-1 abaixo do `REFUSE_SCORE`, contexto só com trechos acima do `MIN_SCORE`.
- Guardrails: tamanho, prompt injection, mascaramento de PII.
- API: contratos de `/health`, `/ingest`, `/ask` com TestClient.

## Funcionais (com provedor real, gastam tokens)
- `scripts/smoke.sh`: ingest + 3 perguntas via curl.
- `python -m rag_rh.evals.run`: dataset completo.

## Métricas de eval e metas iniciais
| Métrica | Meta |
|---|---|
| Retrieval hit@k (documento esperado entre os top_k) | ≥ 0,90 |
| Citação correta (fonte citada = documento esperado) | ≥ 0,85 |
| Acerto da resposta (LLM-as-judge, nota 1–5, média) | ≥ 4,0 |
| Acerto de recusa (perguntas fora do escopo) | 100% |
| Latência p95 | registrar |
| Custo estimado por pergunta | registrar |

As metas podem ser ajustadas pelo proprietário; registrar em `DECISIONS.md`.
