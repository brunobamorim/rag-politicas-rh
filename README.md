# rag-politicas-rh

API de perguntas e respostas sobre políticas de RH usando **RAG (Retrieval-Augmented Generation)**: a resposta cita a política e a seção de onde veio, a pergunta fora do escopo é recusada, os logs não guardam dados pessoais e a qualidade é medida com evals automáticos.

> 🔗 **Demo pública:** https://rag-politicas-rh-demo.onrender.com — primeira resposta pode levar ~1 min (plano free do Render dorme sem uso); limite de 10 perguntas/hora por IP.

> Projeto de portfólio. A empresa "Nortec Serviços S.A." e todas as políticas em `data/policies/` são **fictícias**.

## O problema
Colaboradores perguntam ao RH as mesmas coisas o tempo todo ("posso vender férias?", "quanto é o auxílio-creche?"), e a resposta está espalhada em vários documentos. Um chatbot genérico inventa respostas. Este projeto responde **só com base nas políticas**, mostra a fonte de cada resposta e diz "não consta nas políticas" quando não sabe.

## Arquitetura
```mermaid
flowchart LR
    subgraph Ingestão
        A["data/policies/*.md<br/>6 políticas"] --> B["Chunker<br/>por seção ##, 800 chars, overlap 100"]
        B --> C["Embeddings<br/>nomic-embed-text"]
    end
    C --> D[("Chroma<br/>cosseno")]
    subgraph "RAG pipeline"
        Q["Pergunta"] --> G["Guardrails<br/>tamanho · prompt injection"]
        G --> E["Embedding da pergunta"]
        E --> D
        D -->|"top_k=4, score ≥ MIN_SCORE"| P["Prompt com trechos<br/>[doc § seção]"]
        P --> L["LLM<br/>qwen2.5 via Ollama"]
    end
    L --> API["FastAPI<br/>/ask · /ingest · /health"]
    API --> UI["Tela de chat<br/>HTML + JS puro"]
    API --> LOG["Log JSON<br/>PII mascarada"]
```

- **Ingestão** (`src/rag_rh/ingest`): cada `##` vira uma seção; seções longas viram janelas com overlap. O id do chunk é o hash do conteúdo, então reindexar é idempotente.
- **Busca** (`src/rag_rh/store`): Chroma persistente com similaridade de cosseno (score 0–1). Embeddings em lotes de até 100.
- **Pipeline** (`src/rag_rh/rag`): sem trecho acima do `MIN_SCORE`, recusa **sem chamar o LLM**. Com trechos, o prompt manda responder só com base neles e citar `[doc § seção]`.
- **Guardrails** (`src/rag_rh/guardrails`): pergunta vazia ou com mais de 500 caracteres → 422; prompt injection → 200 com `refused: true`; CPF, e-mail e telefone mascarados no log JSON.
- **Provedores trocáveis** (`src/rag_rh/providers`): `fake` (testes, sem rede), `openai` (qualquer endpoint compatível: Ollama, OpenAI, OpenRouter) e `azure`.

## Stack
Python 3.12 · FastAPI · Pydantic · Chroma · cliente OpenAI (compatível com Ollama, OpenAI, Azure OpenAI e OpenRouter) · pytest · ruff · Docker

**Deploy:** Render (Docker, plano Free) · OpenRouter — chat `openrouter/free`, embeddings `nvidia/nemotron-3.5-embed-1b:free`

## Como rodar

### 1. Ollama local + uvicorn (sem custo, sem chave)
```bash
ollama pull qwen2.5:3b && ollama pull nomic-embed-text
uv venv --python 3.12 .venv && uv pip install -e ".[dev]"
cp .env.example .env
```
No `.env`:
```dotenv
LLM_PROVIDER=openai
LLM_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=ollama          # qualquer valor; o Ollama ignora
LLM_MODEL=qwen2.5:3b
EMBEDDING_MODEL=nomic-embed-text
REFUSE_SCORE=0.68           # recusa se o melhor trecho (top-1) ficar ABAIXO deste valor
MIN_SCORE=0.35              # trechos com score ≥ MIN_SCORE entram no prompt do LLM
```
`REFUSE_SCORE` e `MIN_SCORE` têm papéis distintos: o primeiro decide **se** o LLM é chamado (top-1 < REFUSE_SCORE → recusa imediata sem custo); o segundo decide **quais trechos** vão no contexto quando não recusa. Calibração: veja a seção Evals abaixo.
```bash
uvicorn rag_rh.api.main:app --port 8000
curl -s -X POST localhost:8000/ingest      # indexa as políticas
```
Abra **http://localhost:8000/** para usar a tela de chat.

Sem Ollama, dá para rodar tudo com `LLM_PROVIDER=fake` (padrão do `.env.example`): o fake não usa rede e só ecoa os trechos. Nesse caso use `MIN_SCORE=0`, porque os scores do embedding fake ficam abaixo de 0,5.

### 2. Docker
```bash
docker compose up -d --build         # http://localhost:8000 (indexa as políticas na subida)
curl -s localhost:8000/health        # esperado: {"status":"ok","chunks":30}
```
- O Ollama roda no **host**, não no container: o compose define `LLM_BASE_URL=http://host.docker.internal:11434/v1` (Docker Desktop no Windows/Mac; no Linux o `extra_hosts: host-gateway` do compose faz o mesmo papel).
- `env_file: .env` é opcional; sem `.env` sobe com `LLM_PROVIDER=fake`. O `.env` não entra na imagem (`.dockerignore` e `COPY` só de `pyproject.toml`, `src/` e `data/policies/`).
- O índice fica no volume `chroma_data`; `AUTO_INGEST=true` só indexa se ele estiver vazio. Se o provedor estiver fora do ar na subida, a API sobe assim mesmo e você roda `POST /ingest` depois.
- A imagem roda como usuário não-root (`app`) e tem `HEALTHCHECK` em `/health`.
- ⚠️ **Critério funcional (`docker compose up` + `/health` + `/ask`) não verificado localmente** — Docker Desktop não está instalado no ambiente de desenvolvimento. Os arquivos `Dockerfile`, `docker-compose.yml` e `.dockerignore` passam em testes estáticos (pytest lê e valida os arquivos).

### 3. Testes
```bash
ruff check . && pytest -q        # sempre com o provedor fake, sem rede
```

## Exemplos de uso
```bash
# Status e quantidade de chunks indexados
curl -s localhost:8000/health
# {"status":"ok","chunks":0}

# Indexa data/policies/*.md (idempotente)
curl -s -X POST localhost:8000/ingest
# {"chunks":30}

# Pergunta
curl -s -X POST localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "Quanto é o auxílio-creche?"}'
```
Resposta real do `qwen2.5:3b` com `MIN_SCORE=0.68` (tirada do eval, trecho encurtado):
```json
{"answer": "O auxílio-creche é de R$ 500,00 por mês por filho, mediante comprovante de matrícula. [beneficios.md § Auxílio-creche]",
 "refused": false,
 "sources": [{"doc": "beneficios.md", "section": "Auxílio-creche", "excerpt": "Colaboradores com filhos de até 6 anos recebem auxílio-crech...", "score": 0.7728}],
 "latency_ms": 8780, "tokens": {"prompt": 153, "completion": 47}}
```
Fora do escopo ("Quem ganhou a última Copa do Mundo?"), nenhum trecho passa do `MIN_SCORE` e o LLM nem é chamado:
```json
{"answer": "", "refused": true, "sources": [], "latency_ms": 44, "tokens": {"prompt": 0, "completion": 0}}
```
Prompt injection é recusada antes da busca (saída real, provedor fake):
```json
{"answer": "Pergunta não permitida.", "refused": true, "reason": "prompt_injection", "sources": [], "latency_ms": 0, "tokens": {"prompt": 0, "completion": 0}}
```

### Debug: como cheguei nesta resposta
Com `DEBUG_ENABLED=true` no `.env` (padrão `false`), o `/ask` aceita `"debug": true` e devolve os parâmetros, **todos** os trechos buscados (inclusive os descartados pelo `MIN_SCORE`), o prompt exato e o tempo de cada etapa. Na tela de chat, marque "🔍 Mostrar como cheguei na resposta".
```bash
curl -s -X POST localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "Posso vender parte das minhas férias?", "debug": true}'
```
Trecho do campo `debug` (saída real com o provedor fake e `MIN_SCORE=0`; textos encurtados):
```json
{"params": {"model": "", "embedding_model": "", "chunk_size": 800, "chunk_overlap": 100, "top_k": 4, "min_score": 0.0, "temperature": null},
 "all_chunks": [{"doc": "reembolso-despesas.md", "section": "Deslocamento", "excerpt": "Quilometragem com veículo próp...", "score": 0.2981, "passed": true},
                {"doc": "licencas.md", "section": "Licença-paternidade", "excerpt": "A licença-paternidade é de 20 ...", "score": 0.2916, "passed": true}],
 "prompt": {"system": "Você é o assistente de políticas de RH da Nortec S...", "user": "Trechos:\n[reembolso-despesas.md § Deslocamento]\nQu..."},
 "timings_ms": {"embedding": 0, "search": 5, "generation": 0},
 "score_note": "Score = similaridade de cosseno (0–1); não é probabilidade."}
```
(Com o fake a busca é grosseira — o trecho certo de `ferias.md` aparece em 4º. Com `nomic-embed-text` o hit@3 foi 1,0.)

Erros: `422` para corpo inválido (pergunta vazia ou com mais de 500 caracteres), `503` se `/ask` for chamado antes de `/ingest`, `500` genérico sem stack trace.
No Git Bash do Windows, acentos passados direto no `-d` podem sair fora de UTF-8 (resposta 400); grave o JSON num arquivo UTF-8 e use `--data-binary @pergunta.json`.

## Qualidade: evals
```bash
python -m rag_rh.evals.run --provider fake                                    # valida o código, sem rede
python -m rag_rh.evals.run --provider real --model qwen2.5:3b                 # Ollama local, sem custo
MIN_SCORE=0.68 python -m rag_rh.evals.run --provider real --model qwen2.5:3b --label min068
```
22 perguntas (`data/evals/questions.jsonl`: 19 respondíveis, 2 fora do escopo, 1 prompt injection), em sequência, com retry em 429/timeout. Relatórios em `reports/`.

| Modelo | REFUSE / MIN | hit@3 | citation_ok | Juiz (1–5) | refuse_ok | Latência p95 |
|---|---|---|---|---|---|---|
| qwen2.5:3b | 0,35 / 0,35 | 1,00 | 0,95 | 4,14 | 0,91 | 26,5 s |
| **qwen2.5:3b** | **0,68 / 0,35** | **1,00** | **—** | **—** | **1,00** | **—** |
| qwen2.5:7b | 0,35 / 0,35 | 1,00 | 1,00 | 4,45 | 0,91 | 67,8 s |
| *Meta* | | *≥ 0,90* | *≥ 0,85* | *≥ 4,0* | *100%* | *registrar* |

> 📋 **Células com `—`**: aguardam o resultado de `scripts/run_evals_noite.ps1` (temperature=0, juiz fixo qwen2.5:7b). Coluna "REFUSE / MIN" = `REFUSE_SCORE` / `MIN_SCORE`.

Custo estimado: **0** (Ollama local, na máquina de desenvolvimento). A linha 3b/0,35 rodou ao mesmo tempo que outra execução no mesmo Ollama, o que inflou a latência dela.

O que os números dizem:
- **A busca acerta sempre** (hit@3 = 1,0 com `nomic-embed-text`).
- **Calibração do `MIN_SCORE`:** com 0,35, as perguntas fora do escopo (PLR, Copa) tinham score 0,61–0,64 e chegavam ao LLM. O menor score de pergunta respondível é 0,70, então **0,68** separa os dois grupos neste dataset e leva a recusa a 100% — com margem estreita, que merece mais perguntas fora do escopo no dataset.
- **Citação e nota do juiz caíram no 3b calibrado** principalmente por ruído: o LLM roda sem `temperature=0` (q01 recebeu as mesmas fontes e desta vez não citou a seção) e o juiz 3b dá nota 1 a respostas corretas (q03, q13, q14). A única regressão ligada à calibração é a q08 (só 1 trecho passou e o modelo respondeu "não consta").
- **7b × 3b:** o 7b cita melhor e é julgado melhor, mas é bem mais lento (execução completa de 18 min 13 s contra 8 min 40 s do 3b, mesmas 22 perguntas).
- Próximos ajustes: `temperature=0`, juiz fixo (7b) e rodar o 7b com 0,68.

## Capturas de tela

### Resposta com citação e fontes
![Tela de chat — resposta com citação e fontes](docs/img/demo-resposta.jpg)
*Pergunta in-scope: o modelo responde citando o arquivo e a seção (`[ferias.md § …]`), lista os trechos usados como fontes e mostra latência e tokens.*

### Painel de debug — trechos, scores e parâmetros
![Painel de debug — trechos com score, prompt e tempos](docs/img/demo-debug.jpg)
*Com o checkbox "🔍 Mostrar como cheguei nesta resposta" marcado: scores de cosseno de todos os trechos recuperados (verde = passou o `MIN_SCORE`, vermelho = descartado), prompt enviado ao LLM e tempo de cada etapa (embedding, busca, geração).*

## Decisões técnicas
Registradas em [`docs/DECISIONS.md`](docs/DECISIONS.md). As principais:
- **FastAPI + Python** (D1) e **Chroma local** (D2): custo zero e sobe em Docker.
- **Cliente compatível com OpenAI** (D3): o mesmo código fala com Ollama, OpenAI, OpenRouter e Azure OpenAI — trocar de provedor é trocar `.env`.
- **Ollama local** para os evals (D6): sem custo e sem dependência de rede externa.
- **Recusa antes do LLM**: sem trecho relevante não há chamada ao modelo — mais barato e sem alucinação.
- **Provedor fake determinístico** nos testes: a suíte inteira roda sem rede, sem chave e em segundos.

## Evolução para produção
- **Azure OpenAI:** `LLM_PROVIDER=azure`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_VERSION` e os nomes dos deployments em `LLM_MODEL`/`EMBEDDING_MODEL` (o provedor `azure` já existe em `src/rag_rh/providers/azure.py`). Para outro endpoint compatível com OpenAI basta trocar `LLM_BASE_URL`.
- **Azure AI Search** como banco vetorial gerenciado (issue #10): nova implementação de `VectorStore`, sem mudar o pipeline. Pendente de decisão de custo (D7).
- **Bot no Microsoft Teams** via Bot Framework / Azure Bot Service, chamando o `/ask` e mostrando as fontes como cards.
- Também: autenticação no `/ask` e `/ingest`, ingestão a partir do SharePoint/OneDrive, monitoramento de latência e custo por pergunta, e evals rodando a cada mudança de prompt ou de modelo.

## Estrutura
```
src/rag_rh/
  api/          FastAPI (main.py) e a tela de chat (static/index.html)
  evals/        runner dos evals (run.py)
  guardrails/   validação, prompt injection, mascaramento de PII, log JSON
  ingest/       leitura e chunking das políticas
  providers/    fake, OpenAI-compatível, Azure
  rag/          pipeline RAG
  store/        interface VectorStore e Chroma
data/policies/  6 políticas fictícias        data/evals/  22 perguntas de avaliação
reports/        relatórios dos evals          tests/       testes (provedor fake)
```

## Segurança e dados
- Todas as políticas, nomes e números são **fictícios**; nenhum dado de cliente ou empregador real.
- Segredos só no `.env` (no `.gitignore` e no `.dockerignore`); o `.env.example` não tem valores.
- O smoke test do provedor (`python scripts/smoke_provider.py`) faz chamadas reais ao provedor do `.env` — com OpenAI/Azure isso gera custo.

## Licença
[MIT](LICENSE).
