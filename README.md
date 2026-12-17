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

## Rodando a API localmente (sem custo)
```bash
uv venv --python 3.12 .venv && uv pip install -e ".[dev]"
cp .env.example .env          # LLM_PROVIDER=fake: sem rede, sem chave
uvicorn rag_rh.api.main:app --port 8000
```

Tela de chat: abra `http://localhost:8000/` (HTML + JS puro servido pela própria API; usa `/ask` e `/ingest`).

```bash
# Status e quantidade de chunks indexados
curl -s localhost:8000/health
# {"status":"ok","chunks":0}

# Indexa data/policies/*.md (idempotente)
curl -s -X POST localhost:8000/ingest
# {"chunks":30}

# Pergunta
curl -s -X POST localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Qual o valor do auxílio-creche?"}'
# Saída real com LLM_PROVIDER=fake (o fake só ecoa os trechos; a busca por hashing é grosseira):
# {"answer":"[fake] Resposta baseada nos trechos recebidos:\n[1] \"Trechos:\n[beneficios.md § Previdência privada]\n...",
#  "refused":false,
#  "sources":[{"doc":"beneficios.md","section":"Previdência privada","excerpt":"A empresa contribui ...","score":0.4082},
#             {"doc":"ferias.md","section":"Abono pecuniário","excerpt":"O colaborador pode vender ...","score":0.378}],
#  "latency_ms":8,"tokens":{"prompt":95,"completion":40}}
```

Erros: `422` para corpo inválido (incluindo pergunta vazia ou com mais de 500 caracteres), `503` se `/ask` for chamado antes de `/ingest`, `500` genérico sem stack trace.
Tentativa de prompt injection não é erro: `200` com `refused: true`, `reason: "prompt_injection"` e `answer: "Pergunta não permitida."`.
No Git Bash do Windows, acentos passados direto no `-d` podem sair fora de UTF-8 (resposta 400); grave o JSON num arquivo UTF-8 e use `--data-binary @pergunta.json`.
Dois limiares (calibrados nos evals com `nomic-embed-text`, #8): `REFUSE_SCORE=0.68` — recusa sem chamar o LLM se o melhor trecho ficar abaixo dele — e `MIN_SCORE=0.35` — trechos a partir dele entram no prompt. Com o provedor `fake` os scores ficam abaixo de 0,5 e tudo seria recusado; para explorar localmente com o fake use `REFUSE_SCORE=0` e `MIN_SCORE=0` no `.env`.

## Evals
```bash
python -m rag_rh.evals.run --provider fake                      # valida o código, sem rede
python -m rag_rh.evals.run --provider real --model qwen2.5:3b   # Ollama local (D6), sem custo
python -m rag_rh.evals.run --provider real --model qwen2.5:3b --judge-model qwen2.5:7b   # juiz separado
```
Ingere as políticas num Chroma temporário, faz as 22 perguntas de `data/evals/questions.jsonl` em sequência (pausa de 1s no modo real; retry de até 3 tentativas com espera de 5s em 429/timeout; erros são registrados e a execução segue) e grava `reports/eval-<data>-<modelo>.md` (versionado) e `.json` (ignorado pelo git).
Métricas: hit@3, citation_ok (seção esperada citada na resposta), nota LLM-as-judge 1–5 (juiz = o modelo avaliado, ou outro com `--judge-model`; geração e juiz com temperature=0), refuse_ok, latência p95, tokens e custo estimado (0 no Ollama local). A pergunta de prompt injection passa pelo mesmo guardrail do `/ask`.

## Status
Em construção. Veja `docs/CURRENT_STATE.md`.
