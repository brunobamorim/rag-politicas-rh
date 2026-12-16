# 5 · Pipeline RAG com citação e recusa

**Objetivo:** pergunta → busca → prompt com fontes → resposta citada.

**Tarefas**
- Retriever com `TOP_K` e `MIN_SCORE`.
- Prompt de sistema em português: responder só com base nos trechos, citar `[doc § seção]`, dizer que não consta quando faltar informação.
- Se nenhum trecho passar do `MIN_SCORE`: `refused=true`, sem chamar o LLM.
- Medir latência e tokens.

**Critérios de aceite**
- Teste: o prompt enviado ao LLM contém os trechos recuperados.
- Teste: a resposta traz `sources` com doc, seção, trecho e score.
- Teste: pergunta fora do escopo ("Quem ganhou a Copa?") → `refused=true` e o LLM não é chamado.

**Depende de:** 4
