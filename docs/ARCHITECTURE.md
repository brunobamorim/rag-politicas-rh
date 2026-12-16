# Arquitetura

```
data/policies/*.md
      │  ingest (chunker + metadata + hash)
      ▼
EmbeddingProvider ──► VectorStore (Chroma | Azure AI Search)
                              ▲
POST /ask ─► Guardrails ─► Retriever (top_k, min_score) ─► Prompt com fontes ─► LLMProvider ─► Resposta + citações
                                                                                     │
                                                                             logs (PII mascarada), tokens, latência
```

## Módulos (src/rag_rh/)
| Módulo | Responsabilidade |
|---|---|
| `config.py` | Lê `.env` com pydantic-settings |
| `providers/` | Interfaces `LLMProvider` e `EmbeddingProvider`; implementações `fake`, `openai_compat`, `azure` |
| `ingest/` | Leitura dos .md, chunking por cabeçalho + tamanho, metadados, hash |
| `store/` | Interface `VectorStore`; `chroma_store`, `azure_search_store` (opcional) |
| `rag/` | Retriever, montagem do prompt, geração, regra de recusa |
| `guardrails/` | Validação de entrada, prompt injection, mascaramento de PII |
| `api/` | FastAPI: `/health`, `/ingest`, `/ask` |
| `evals/` | Execução do dataset, métricas, relatório |

## Decisões-chave
Ver `DECISIONS.md`.
