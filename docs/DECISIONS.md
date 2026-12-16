# Decisões

| # | Decisão | Motivo | Status |
|---|---|---|---|
| D1 | Python + FastAPI | Stack pedida nas vagas de AI Engineer | Aprovada |
| D2 | Chroma local como store padrão | Custo zero, roda em Docker | Aprovada |
| D3 | Cliente compatível com OpenAI como provedor real | Cobre OpenAI, OpenRouter, Ollama e (com ajuste) Azure | Aprovada |
| D4 | Dados fictícios (Nortec Serviços S.A.) | Nada de dado de cliente em repositório público | Aprovada |
| D5 | Repositório privado durante o desenvolvimento, público no final | Portfólio | Aprovada |
| D6 | Ollama local: `LLM_PROVIDER=openai`, `LLM_BASE_URL=http://localhost:11434/v1`, `LLM_MODEL=qwen2.5:3b` (baseline) e `qwen2.5:7b` (comparação), `EMBEDDING_MODEL=nomic-embed-text` | GitHub Models aposentado em 30/07/2026; Ollama sem custo, sem dependência de rede externa, compatível com OpenAI SDK | **Aprovada** |
| D7 | Azure AI Search (issue 10) | Envolve custo | **Pendente do proprietário** |
