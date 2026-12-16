# Estado atual

- Branch: fix/injection-200
- Último commit: fix: injection-200 testes e docs ajustados
- Issues concluídas: #1 #2 #3 #4 #5 #6 #7
- Em revisão: PR de correção "injection devolve 200 refused=true em vez de 422" (aguardando o proprietário)
- Testes: 3. Testado funcionalmente — `ruff check .` sem erros, `pytest -q` 88 passed, sem rede; uvicorn + curl (`LLM_PROVIDER=fake`): injection → 200 `{"answer":"Pergunta não permitida.","refused":true,"reason":"prompt_injection",...}`; pergunta só com espaços → 422 "Pergunta vazia."
- Notas da correção: `validate_question` só levanta 422 para pergunta vazia (inclusive só espaços) ou > 500 caracteres; `/ask` checa `is_injection` à parte e responde 200 sem chamar o pipeline (nem o 503 de índice vazio se aplica). Log JSON usa o campo `reason` (`prompt_injection` ou `invalid_question`) no lugar do antigo `blocked`. `reason` só aparece na resposta de injection (não está no `AskResponse` do OpenAPI)
- Bloqueios: D6 (provedor real para evals) só bloqueia a issue 8
- Pendente técnico: answer="" na recusa por MIN_SCORE diverge do RF4 — calibrar no #8
- Próxima ação: proprietário revisa e faz merge do PR da correção; em seguida, #8 (evals, bloqueada por D6) ou #9 (Docker)
