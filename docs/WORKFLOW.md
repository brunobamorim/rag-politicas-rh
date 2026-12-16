# Fluxo de trabalho

- **Proprietário (Bruno):** escopo, aceite dos PRs, autorizações (custos, visibilidade, Azure).
- **Hermes:** escolhe a próxima issue desbloqueada, delega ao executor persistente no Orca, confere a evidência dos critérios de aceite e encaminha a próxima.
- **Orca:** mantém o workspace e a sessão persistente do executor.
- **Claude Code (executor):** implementa, testa, abre o PR e atualiza `CURRENT_STATE.md`.
- **GitHub:** issues, branches, PRs, histórico.

Ordem das issues: 1 → 2 → 3 → 4 → 5 → 6 → 7 → 8 → 9 → 11. A 10 (Azure AI Search) é opcional e depende de autorização.
