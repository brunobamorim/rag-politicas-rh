# 4 · Vector store (Chroma)

**Objetivo:** interface `VectorStore` e implementação Chroma persistente.

**Tarefas**
- `store/base.py`: `upsert(chunks, vetores)`, `query(vetor, top_k) -> [(chunk, score)]`, `count()`.
- `store/chroma_store.py` com `CHROMA_DIR`; score normalizado em 0–1 (1 = mais parecido).

**Critérios de aceite**
- Teste com FakeProvider: upsert duas vezes não duplica (`count()` igual).
- Teste: a consulta "dividir férias em períodos" traz `ferias.md` no top 3.
- Teste usa diretório temporário (não suja o repositório).

**Depende de:** 2, 3
