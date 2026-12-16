# 10 · (Opcional) Azure AI Search

**Objetivo:** segunda implementação de `VectorStore`.

**Tarefas**
- `store/azure_search_store.py` com o SDK `azure-search-documents`: criação do índice com campo vetorial, upsert, busca vetorial (e híbrida, se possível).
- Selecionar por `VECTOR_STORE=azure`.

**Critérios de aceite**
- Testes de contrato com o cliente mockado (sem rede).
- Teste real **somente com autorização do proprietário** (decisão D7: envolve custo e recurso no Azure).

**Depende de:** 4 · Bloqueio: D7
