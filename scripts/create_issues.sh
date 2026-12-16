#!/usr/bin/env bash
# Cria as issues no GitHub a partir de issues/*.md. Rodar na raiz do repositório, já com `gh auth login`.
set -euo pipefail
for f in issues/*.md; do
  title=$(head -n1 "$f" | sed 's/^# //')
  tail -n +2 "$f" > /tmp/issue_body.md
  gh issue create --title "$title" --body-file /tmp/issue_body.md
done
