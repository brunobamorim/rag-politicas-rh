# CLAUDE.md

Siga `AGENTS.md` (regras compartilhadas). Aqui ficam só as instruções específicas do Claude Code.

- Antes de começar, leia `docs/CURRENT_STATE.md` para saber em que issue parou.
- Prefira editar arquivos existentes a criar arquivos paralelos.
- Mantenha o código tipado (type hints) e com docstrings curtas em português; nomes de código em inglês.
- Não rode comandos que exijam a chave real do LLM sem que `.env` exista; se não existir, use `LLM_PROVIDER=fake`.
