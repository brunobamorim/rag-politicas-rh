# Decisões

| # | Decisão | Motivo | Status |
|---|---|---|---|
| D1 | Python + FastAPI | Stack pedida nas vagas de AI Engineer | Aprovada |
| D2 | Chroma local como store padrão | Custo zero, roda em Docker | Aprovada |
| D3 | Cliente compatível com OpenAI como provedor real | Cobre OpenAI, OpenRouter, Ollama e (com ajuste) Azure | Aprovada |
| D4 | Dados fictícios (Nortec Serviços S.A.) | Nada de dado de cliente em repositório público | Aprovada |
| D5 | Repositório privado durante o desenvolvimento, público no final | Portfólio | Aprovada |
| D6 | GitHub Models (free tier): `LLM_PROVIDER=openai`, `LLM_BASE_URL=https://models.inference.ai.azure.com`, `LLM_MODEL=gpt-4o-mini`, `EMBEDDING_MODEL=text-embedding-3-small` | Custo zero no free tier; API compatível com OpenAI SDK | **Aprovada** |
| D7 | Azure AI Search (issue 10) | Envolve custo | **Pendente do proprietário** |
