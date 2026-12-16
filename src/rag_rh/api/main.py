"""Aplicação FastAPI."""

from fastapi import FastAPI

app = FastAPI(title="RAG Políticas de RH")


@app.get("/health")
def health() -> dict[str, str]:
    """Verifica se a API está no ar."""
    return {"status": "ok"}
