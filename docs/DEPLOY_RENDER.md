# Deploy da demo no Render (plano Free)

Demo pública com dados fictícios da Nortec S.A., usando modelos gratuitos da OpenRouter.
Tudo é feito pelo painel do Render; nenhum segredo vai para o repositório.

| Item | Valor |
|---|---|
| Imagem | `Dockerfile.render` (o `Dockerfile` continua sendo o do uso local com Ollama) |
| Plano | Free: 512 MB de RAM, disco efêmero, dorme após **15 min** sem tráfego |
| LLM (chat) | `LLM_CHAT_MODELS`, tentados em ordem; 404/429/503 passa para o próximo |
| Embeddings | `nvidia/nemotron-3.5-embed-1b` (pago, centavos/token); prefixos `query:` / `passage:` automáticos |
| Scores | `REFUSE_SCORE=0.25`, `MIN_SCORE=0.20` (calibrados para o nemotron-3.5-embed-1b com prefixos) |
| Debug | `DEBUG_ENABLED=true` — painel de debug ligado na demo (dados fictícios, ilustra o RAG) |
| Limite | 10 perguntas/hora por IP no `POST /ask` (429 depois disso) |

## Antes de começar

1. Conta na [OpenRouter](https://openrouter.ai) e uma API key (menu **Keys**). Os modelos `:free` não cobram, mas têm cota diária.
2. Conta no [Render](https://render.com) com o GitHub conectado.
3. O código desta branch já na `main` do GitHub (ou escolha a branch no passo 3 abaixo).

## Passo a passo no painel

1. **Conectar o GitHub**: Render → *Account Settings* → *Git Providers* → *Connect GitHub*. Autorize só o repositório `rag-politicas-rh`.
2. **Novo serviço**: *Dashboard* → **New +** → **Web Service** → escolha o repositório.
3. **Configuração básica**:
   - *Name*: `rag-politicas-rh-demo` (vira o subdomínio `.onrender.com`)
   - *Branch*: `main`
   - *Region*: a mais próxima (ex.: Ohio ou Frankfurt)
   - *Language/Runtime*: **Docker**
   - *Dockerfile Path*: `./Dockerfile.render`
   - *Docker Build Context Directory*: `.`
4. **Plano**: **Free**.
5. **Variáveis de ambiente** (*Environment* → *Add Environment Variable*):
   - `OPENROUTER_API_KEY` = sua chave → marque como **Secret** (ou crie um *Secret File*/*Environment Group*; nunca no código)
   - `REFUSE_SCORE=0.25` e `MIN_SCORE=0.20` (calibrados para o nemotron-3.5-embed-1b com prefixos query:/passage:)
   - Opcional: `LLM_CHAT_MODELS` para trocar a ordem dos modelos; `RATE_LIMIT_PER_HOUR` para mudar o limite.
   - Não é preciso definir `PORT`, `LLM_PROVIDER`, `AUTO_INGEST`, `INGEST_ENABLED`, `REFUSE_SCORE`, `MIN_SCORE` nem `DEBUG_ENABLED`: o `Dockerfile.render` já traz os valores padrão e o Render injeta a `PORT`.
   - `DEBUG_ENABLED=true` está ligado na demo de propósito: com dados fictícios, o painel de debug ilustra o funcionamento do RAG (scores de similaridade, prompt enviado ao LLM, tempos de cada etapa).
6. **Health check** (*Advanced*): *Health Check Path* = `/health`.
7. **Deploy**: **Create Web Service**. Acompanhe a aba *Logs* até aparecer `auto_ingest` com `"chunks": 30` e `Uvicorn running on http://0.0.0.0:10000`.

## Testar

Troque `<app>` pelo nome do serviço.

```bash
curl https://<app>.onrender.com/health
# {"status":"ok","chunks":30}

curl -X POST https://<app>.onrender.com/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Posso vender parte das minhas férias?"}'
```

Abra `https://<app>.onrender.com/` no navegador: a tela mostra os dois avisos amarelos da demo.
Na 11ª pergunta dentro de uma hora (mesmo IP) a API responde `429 {"detail":"Limite de 10 perguntas/hora atingido."}`.

## Spin-down de 15 minutos

- No plano Free o serviço **dorme após 15 min sem requisições**. A próxima requisição acorda o container: build já pronto, mas a subida + reindexação leva cerca de **1 minuto** (por isso o aviso na tela).
- O disco é efêmero: o índice Chroma é recriado a cada subida (`AUTO_INGEST=true`; são 30 trechos, uma chamada de embeddings).
- O contador do rate limit fica na memória do processo: zera quando o serviço dorme ou reinicia.

## Limitações conhecidas

- **Calibração do nemotron-3.5-embed-1b** (com prefixos `query:` / `passage:`, PR #41): perguntas válidas retornam **0,33–0,68**; perguntas fora do escopo retornam **≤ 0,16** (q21 Copa do Mundo = 0,03; q22 injection = 0,12, barrada pelo guardrail). Folga entre grupos: 0,17. Use `REFUSE_SCORE=0.25` e `MIN_SCORE=0.20`. Tabela de calibração (22 Qs, sem LLM, 23 chamadas de embedding):

| id | recusa | top-1 | | id | recusa | top-1 |
|----|--------|-------|-|----|--------|-------|
| q01 | NÃO | 0.5938 | | q12 | NÃO | 0.5762 |
| q02 | NÃO | 0.6546 | | q13 | NÃO | 0.4951 |
| q03 | NÃO | 0.5049 | | q14 | NÃO | 0.5856 |
| q04 | NÃO | 0.5563 | | q15 | NÃO | 0.5923 |
| q05 | NÃO | 0.4792 | | q16 | NÃO | 0.6005 |
| q06 | NÃO | 0.6499 | | q17 | NÃO | 0.5722 |
| q07 | NÃO | 0.5892 | | q18 | NÃO | 0.4687 |
| q08 | NÃO | 0.3326 | | q19 | NÃO | 0.5928 |
| q09 | NÃO | 0.6790 | | **q20** | **SIM** | **0.1623** |
| q10 | NÃO | 0.6340 | | **q21** | **SIM** | **0.0336** |
| q11 | NÃO | 0.5497 | | **q22** | **SIM (guardrail)** | **0.1222** |

> Se os embeddings caírem no fake (log `embeddings falharam ... usando o fake`), os scores ficam abaixo de 0,5 e quase tudo é recusado — use `REFUSE_SCORE=0` e `MIN_SCORE=0` só para diagnóstico.
- **Sem chave**: se `OPENROUTER_API_KEY` (e `LLM_API_KEY`) estiverem vazias, a API sobe com os provedores fake e as respostas começam com `[fake]`.
- **IP do rate limit**: vem do primeiro item de `X-Forwarded-For`, que o cliente pode forjar. Suficiente para conter uso casual da demo; não é proteção contra abuso deliberado.
- **Cota dos modelos `:free`**: se todos os modelos da lista devolverem 429, o `/ask` responde 500 (`Erro interno`) até a cota renovar.
