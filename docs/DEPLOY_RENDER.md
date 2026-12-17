# Deploy da demo no Render (plano Free)

Demo pública com dados fictícios da Nortec S.A., usando modelos gratuitos da OpenRouter.
Tudo é feito pelo painel do Render; nenhum segredo vai para o repositório.

| Item | Valor |
|---|---|
| Imagem | `Dockerfile.render` (o `Dockerfile` continua sendo o do uso local com Ollama) |
| Plano | Free: 512 MB de RAM, disco efêmero, dorme após **15 min** sem tráfego |
| LLM (chat) | `LLM_CHAT_MODELS`, tentados em ordem; 429/503 passa para o próximo |
| Embeddings | `nvidia/nemotron-3-embed-1b:free`; se falhar na subida, usa o embedding fake |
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
   - Opcional: `LLM_CHAT_MODELS` para trocar a ordem dos modelos; `RATE_LIMIT_PER_HOUR` para mudar o limite.
   - Não é preciso definir `PORT`, `LLM_PROVIDER`, `AUTO_INGEST` nem `DEBUG_ENABLED`: o `Dockerfile.render` já traz os valores (`openrouter`, `true`, `false`) e o Render injeta a `PORT`.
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

- **Calibração**: `REFUSE_SCORE=0.68` e `MIN_SCORE=0.35` foram calibrados com `nomic-embed-text` (#8). Com o nemotron os scores mudam; rode os evals e ajuste as duas variáveis no painel. Se os embeddings caírem no fake (log `embeddings falharam ... usando o fake`), os scores ficam abaixo de 0.5 e quase tudo é recusado — use `REFUSE_SCORE=0` e `MIN_SCORE=0` só para diagnóstico.
- **Sem chave**: se `OPENROUTER_API_KEY` (e `LLM_API_KEY`) estiverem vazias, a API sobe com os provedores fake e as respostas começam com `[fake]`.
- **IP do rate limit**: vem do primeiro item de `X-Forwarded-For`, que o cliente pode forjar. Suficiente para conter uso casual da demo; não é proteção contra abuso deliberado.
- **Cota dos modelos `:free`**: se todos os modelos da lista devolverem 429, o `/ask` responde 500 (`Erro interno`) até a cota renovar.
