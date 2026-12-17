# Decisões

| # | Decisão | Motivo | Status |
|---|---|---|---|
| D1 | Python + FastAPI | Stack pedida nas vagas de AI Engineer | Aprovada |
| D2 | Chroma local como store padrão | Custo zero, roda em Docker | Aprovada |
| D3 | Cliente compatível com OpenAI como provedor real | Cobre OpenAI, OpenRouter, Ollama e (com ajuste) Azure | Aprovada |
| D4 | Dados fictícios (Nortec Serviços S.A.) | Nada de dado de cliente em repositório público | Aprovada |
| D5 | Repositório privado durante o desenvolvimento, público no final | Portfólio | Aprovada |
| D6 | Ollama local: `LLM_PROVIDER=openai`, `LLM_BASE_URL=http://localhost:11434/v1`, `LLM_MODEL=qwen2.5:3b` (baseline) e `qwen2.5:7b` (comparação), `EMBEDDING_MODEL=nomic-embed-text` | GitHub Models aposentado em 30/07/2026; Ollama sem custo, sem dependência de rede externa, compatível com OpenAI SDK. **Ajuste de calibração (#8, 16/12/2026):** dois limiares — `REFUSE_SCORE=0.68` (recusa se o top-1 ficar abaixo; menor top-1 respondível 0,70 × maior fora do escopo 0,64) e `MIN_SCORE=0.35` (trechos de contexto). Com o 3b: refuse_ok 1,0, citation_ok 0,95, hit@3 1,0, sem respondíveis recusadas; o `MIN_SCORE` único em 0,68 cortava contexto (2,7 trechos por resposta × 4) e derrubava a citação para 0,79 | **Aprovada** |
| D7 | Azure AI Search (issue 10) | Envolve custo | **Pendente do proprietário** |
