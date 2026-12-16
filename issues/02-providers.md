# 2 · Provedores de LLM e embeddings trocáveis

**Objetivo:** interfaces `LLMProvider` e `EmbeddingProvider` com 3 implementações.

**Tarefas**
- `providers/base.py`: `generate(messages) -> (texto, uso_tokens)` e `embed(textos) -> vetores`.
- `providers/fake.py`: LLM devolve resposta determinística citando os trechos recebidos; embedding determinístico por bag-of-words com hashing (dimensão fixa, normalizado), para que textos parecidos fiquem próximos.
- `providers/openai_compat.py`: cliente `openai` com `base_url` configurável (OpenAI, OpenRouter, Ollama).
- `providers/azure.py`: Azure OpenAI.
- `providers/factory.py` escolhe pelo `LLM_PROVIDER`.

**Critérios de aceite**
- Testes unitários do fake: mesma entrada → mesmo vetor; similaridade de cosseno maior para frases com palavras em comum.
- `pytest -q` passa sem rede.
- `scripts/smoke_provider.py` documentado no README (só roda com `.env` real; **não executar sem autorização** do proprietário).

**Depende de:** 1
