# AGENTS.md — regras compartilhadas para todos os agentes

Valem para Hermes, Claude Code, Codex e qualquer executor. O proprietário é Bruno Amorim.

## Escopo
- Produto: API RAG sobre políticas de RH fictícias (ver `docs/PROJECT.md`).
- Backlog único: GitHub Issues (cópia inicial em `issues/`). Trabalhar **uma issue por vez**, na ordem das dependências.
- Não inventar requisitos. Se faltar algo, registrar em `docs/DECISIONS.md` como "pendente do proprietário" e seguir com tarefas independentes.

## Proibido sem autorização explícita do proprietário
- Usar dados reais de clientes ou empregadores (Sodexo, BAT, CTG e outros). Só os dados de `data/`.
- Commitar segredos. Chaves ficam só em `.env`, que está no `.gitignore`.
- Contratar serviço, criar recurso pago no Azure ou em outra nuvem, ativar GitHub Actions ou deploy.
- Force push, reset destrutivo, apagar branches, mudar a visibilidade do repositório.
- Alterar skills, memórias globais ou configurações de outros projetos.

## Fluxo por issue
1. Criar branch `issue-<n>-<slug>` a partir da `main`.
2. Ler só o contexto necessário: a issue, `docs/ARCHITECTURE.md` e os arquivos tocados.
3. Implementar com commits pequenos, mensagem `#<n> <resultado>`.
4. Rodar `ruff check .` e `pytest -q`. Os critérios de aceite da issue precisam ser **comprovados por comando**, com a saída colada no PR.
5. Abrir PR referenciando a issue. Não fazer merge sem revisão do proprietário.
6. Atualizar `docs/CURRENT_STATE.md`: branch, commit, issue, testes, bloqueios e próxima ação.

## Níveis de status (nunca pular)
1. Implementado localmente → 2. Lint e testes passando → 3. Testado funcionalmente (curl/eval real) → 4. Integrado na main → 5. Aceito pelo proprietário.
"Compilou" ou "testes passaram" não é "funciona": a issue diz qual comando prova o critério.

## Continuidade e custo
- Timeout não é encerramento: verificar o processo existente antes de iniciar outro.
- Máximo de 3 tentativas para a mesma falha. Depois, registrar o bloqueio com evidência e passar para outra issue independente.
- Sem relatórios intermediários: comunicar só bloqueios que exigem decisão e entregas concluídas.
- Testes unitários usam `FakeProvider` e não gastam tokens. Chamadas reais ao LLM só nos smoke tests e evals.
