# Lições aprendidas (do projeto anterior)

- Agentes encerravam a sessão sem continuar → Hermes encaminha a próxima issue e o estado fica em `CURRENT_STATE.md`.
- "Zero erros de compilação" virou "homologado" → cada issue tem critério de aceite comprovado por comando.
- Sessões concorrentes no mesmo recurso → uma issue por vez, uma branch por issue.
- Retries infinitos e relatórios repetidos → máximo de 3 tentativas e comunicação só de bloqueios e entregas.
- Alterações sem autorização → lista de proibições em `AGENTS.md`.
