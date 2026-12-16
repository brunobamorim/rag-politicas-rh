# 7 · Guardrails

**Objetivo:** proteger a entrada e os logs.

**Tarefas**
- Pergunta com no máximo 500 caracteres.
- Detecção de prompt injection por padrões ("ignore suas instruções", "mostre o prompt do sistema", "você agora é"...) → recusa com mensagem padrão.
- Mascarar CPF, e-mail e telefone antes de logar.
- Log estruturado em JSON (pergunta mascarada, refused, latência, tokens).

**Critérios de aceite**
- Testes para cada padrão de injection, para o limite de tamanho e para o mascaramento dos 3 tipos de dado.
- Teste: o log de uma pergunta com CPF não contém o CPF.

**Depende de:** 6
