# Requisitos

## Funcionais
- RF1 Ingerir os arquivos `.md` de `data/policies/`, dividindo por seção e por tamanho, com metadados (documento, seção, hash).
- RF2 Reindexar sem duplicar: o mesmo conteúdo gera o mesmo id.
- RF3 `POST /ask` recebe uma pergunta e devolve resposta, fontes (documento + seção + trecho), latência e tokens.
- RF4 Quando o melhor trecho fica abaixo do `REFUSE_SCORE` (ou nenhum trecho passa do `MIN_SCORE`), responder que a informação não consta nas políticas.
- RF5 `POST /ingest` reindexa; `GET /health` informa status e quantidade de chunks.
- RF6 Script de evals gera relatório em `reports/` com as métricas definidas em `TEST_PLAN.md`.

## Não funcionais
- RNF1 Provedor de LLM e embeddings trocável por configuração (fake, compatível com OpenAI, Azure OpenAI).
- RNF2 Testes unitários rodam sem rede e sem chave (FakeProvider).
- RNF3 Guardrails: limite de tamanho da pergunta, detecção básica de prompt injection, mascaramento de CPF/e-mail/telefone nos logs.
- RNF4 Sobe com `docker compose up`.
- RNF5 Nenhum segredo versionado.
