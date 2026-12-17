# Estado atual

- Branch: issue-13-debug-panel (criada a partir de issue-12-chat-web; PR aberto, aguardando revisão)
- Último commit na main: chore: CURRENT_STATE — eval 7b pendente, PR #22 chat web aberto (416d8b9)
- Issues concluídas: #1 #2 #3 #4 #5 #6 #7
- PRs abertos: #22 (#12 chat web), #24 (#8 evals), PR da #13 (painel debug; contém os commits da #12 — revisar/mergear #22 antes)
- Issue atual: #13 (GitHub #23) — `POST /ask {"debug": true}` devolve `debug` (params, all_chunks com passed, prompt, timings_ms, score_note); só com `DEBUG_ENABLED=true` (padrão false: o campo do body é ignorado); a tela tem checkbox desmarcado "Mostrar como cheguei na resposta" e mostra o painel recolhível quando a resposta traz `debug`
- Testes: 103 passed nesta branch (LLM_PROVIDER=fake)
- Pendente: teste funcional da #12/#13 com uvicorn + Ollama e screenshots; decisão de MIN_SCORE/juiz da #8 (proposta no PR #24); realinhar a main local com a origin/main (3 commits da #8 caíram nela por engano, já copiados para issue-8-evals; não enviados)
- Próxima ação: proprietário revisar #22, #24 e o PR da #13; autorizar o teste funcional com Ollama
