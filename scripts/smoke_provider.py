"""Smoke test do provedor configurado no `.env`.

ATENÇÃO: com LLM_PROVIDER=openai ou azure faz chamadas reais e pode gerar custo.
Não executar sem autorização do proprietário. Uso: `python scripts/smoke_provider.py`.
"""

import sys
import time
from pathlib import Path

from rag_rh.config import get_settings
from rag_rh.providers import get_providers


def main() -> int:
    """Faz uma geração e um embedding e imprime o resultado."""
    if not Path(".env").exists():
        print("Arquivo .env não encontrado; abortando (veja .env.example).")
        return 1
    settings = get_settings()
    print(f"LLM_PROVIDER={settings.llm_provider} model={settings.llm_model or '-'}")
    llm, embedder = get_providers(settings)

    start = time.perf_counter()
    text, usage = llm.generate([{"role": "user", "content": "Responda apenas: ok"}])
    print(f"generate: {text!r} usage={usage} ({time.perf_counter() - start:.2f}s)")

    start = time.perf_counter()
    vectors = embedder.embed(["teste de embedding"])
    print(f"embed: dim={len(vectors[0])} ({time.perf_counter() - start:.2f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
