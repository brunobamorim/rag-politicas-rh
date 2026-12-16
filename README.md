# rag-politicas-rh

API de perguntas e respostas sobre políticas de RH usando **RAG (Retrieval-Augmented Generation)**, com citação da fonte, guardrails e avaliação automática da qualidade das respostas (evals).

> Projeto de portfólio. A empresa "Nortec Serviços S.A." e todas as políticas em `data/policies/` são **fictícias**.

## O que o projeto mostra
- Ingestão de documentos: divisão em chunks por seção, metadados e reindexação idempotente.
- Embeddings e busca semântica em banco vetorial (Chroma local; Azure AI Search opcional).
- Geração com LLM citando a fonte, e recusa quando a resposta não está nas políticas.
- Guardrails: tentativa de prompt injection, pergunta fora do escopo e dados pessoais nos logs.
- Evals: hit@k da busca, acerto das respostas (LLM-as-judge), acerto de recusa, latência e custo.
- API em FastAPI, Docker e testes automatizados.

## Stack
Python 3.12 · FastAPI · Pydantic · Chroma · cliente compatível com OpenAI (OpenAI, Azure OpenAI, OpenRouter, Ollama) · pytest · Docker

## Provedores de LLM
Escolhidos por `LLM_PROVIDER` no `.env`: `fake` (padrão, sem rede e sem custo, usado nos testes), `openai` (qualquer endpoint compatível via `LLM_BASE_URL`: OpenAI, OpenRouter, Ollama) ou `azure` (Azure OpenAI; `LLM_MODEL`/`EMBEDDING_MODEL` são os nomes dos deployments).

### Smoke test do provedor
```bash
python scripts/smoke_provider.py
```
Faz uma geração e um embedding com o provedor do `.env` e imprime texto, uso de tokens, dimensão e latência. Exige um `.env` real; com `openai`/`azure` faz chamadas pagas — **não executar sem autorização do proprietário**.

## Status
Em construção. Veja `docs/CURRENT_STATE.md`.
