# API RAG de políticas de RH. O LLM (Ollama) roda fora do container, no host.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DATA_DIR=/app/data \
    CHROMA_DIR=/data/chroma

WORKDIR /app

# Só o necessário: o .env nunca entra na imagem (ver também .dockerignore).
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install .

COPY data/policies ./data/policies

RUN useradd --create-home --uid 10001 app \
    && mkdir -p /data/chroma \
    && chown -R app:app /data
USER app

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

CMD ["uvicorn", "rag_rh.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
