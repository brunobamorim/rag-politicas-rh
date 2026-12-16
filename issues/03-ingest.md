# 3 · Ingestão e chunking

**Objetivo:** transformar `data/policies/*.md` em chunks com metadados.

**Tarefas**
- Dividir por cabeçalho `##`; se a seção passar de `CHUNK_SIZE`, dividir por tamanho com `CHUNK_OVERLAP`.
- Metadados: `doc`, `section`, `position`; `id` = sha256(doc + section + texto).

**Critérios de aceite**
- Teste: as 6 políticas geram chunks com `doc` e `section` preenchidos; nenhuma seção vazia.
- Teste: rodar a ingestão 2 vezes gera os mesmos ids.
- Teste: seção maior que `CHUNK_SIZE` é dividida e respeita o overlap.

**Depende de:** 1
