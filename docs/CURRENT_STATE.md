# Estado atual

- Branch: issue-7-guardrails
- Último commit: #7 testes de guardrails: injection, tamanho, PII e log
- Issues concluídas: #1 #2 #3 #4 #5 #6
- Issue atual: #7 — Guardrails (PR aberto, aguardando revisão do proprietário)
- Testes: 3. Testado funcionalmente — `ruff check .` sem erros, `pytest -q` 67 passed, sem rede; uvicorn + curl (`LLM_PROVIDER=fake`): pergunta com CPF/e-mail → 200 e log JSON com `[REDACTED]`; injection → 422 "Pergunta não permitida." e log com `refused=true`
- Notas #7: `validate_question` (máx. 500 caracteres + 7 padrões de injection) roda antes do pipeline; logger `rag_rh.api` com `JSONFormatter` (campos `timestamp, level, logger, message, question_masked, refused, latency_ms, tokens` e `blocked` quando barrada). Pergunta barrada também é logada (mascarada). No Windows o console grava o log em cp1252 (acentos); em Linux/Docker sai UTF-8
- Bloqueios: D6 (provedor real para evals) só bloqueia a issue 8
- Pendente técnico: answer="" na recusa diverge do RF4 — calibrar no #8
- Próxima ação: proprietário revisa e faz merge do PR da #7; em seguida, #8 (evals, bloqueada por D6) ou #9 (Docker)
