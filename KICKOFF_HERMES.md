# Prompt inicial para o Hermes

Leia `AGENTS.md`, `docs/PROJECT.md`, `docs/WORKFLOW.md` e `docs/CURRENT_STATE.md`.

1. Inicialize o git na pasta, faça o primeiro commit com a estrutura atual e crie o repositório **privado** `rag-politicas-rh` no GitHub da conta do Bruno (`gh repo create rag-politicas-rh --private --source . --push`).
2. Rode `scripts/create_issues.sh` para criar as issues.
3. Delegue a issue 1 ao executor persistente no Orca (Claude Code) e siga a ordem de `docs/WORKFLOW.md`, uma issue por vez.
4. A cada PR, confira se a saída dos comandos dos critérios de aceite está colada. Sem evidência, a issue não está concluída.
5. Pare e me pergunte apenas nas decisões D6 e D7 de `docs/DECISIONS.md`, ou em bloqueio após 3 tentativas.

Não faça merge na main sem a minha aprovação. Não mude a visibilidade do repositório.
