"""Aplicação FastAPI: /health, /ingest e /ask."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from rag_rh.config import Settings, get_settings
from rag_rh.ingest import chunk_all
from rag_rh.providers import get_providers
from rag_rh.rag import RAGPipeline
from rag_rh.store import ChromaStore

logger = logging.getLogger(__name__)


class AskRequest(BaseModel):
    """Corpo de POST /ask."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1)


class Source(BaseModel):
    """Trecho usado como fonte da resposta."""

    doc: str
    section: str
    excerpt: str
    score: float


class Tokens(BaseModel):
    """Uso de tokens do LLM."""

    prompt: int
    completion: int


class AskResponse(BaseModel):
    """Resposta de POST /ask (contrato de `docs/DATA_MODEL.md`)."""

    answer: str
    refused: bool
    sources: list[Source]
    latency_ms: int
    tokens: Tokens


class IngestResponse(BaseModel):
    """Resposta de POST /ingest."""

    chunks: int


class HealthResponse(BaseModel):
    """Resposta de GET /health."""

    status: str
    chunks: int


def create_app(settings: Settings | None = None) -> FastAPI:
    """Cria a aplicação; store, provedores e pipeline são montados no lifespan."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        config = settings or get_settings()
        store = ChromaStore(persist_dir=config.chroma_dir)
        llm, embedder = get_providers(config)
        app.state.config = config
        app.state.store = store
        app.state.embedder = embedder
        app.state.pipeline = RAGPipeline(store=store, llm=llm, embedder=embedder, config=config)
        yield

    app = FastAPI(title="RAG Políticas de RH", lifespan=lifespan)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        errors = [
            {"loc": list(err.get("loc", ())), "msg": err.get("msg", "")} for err in exc.errors()
        ]
        content = {"detail": "Entrada inválida", "errors": errors}
        return JSONResponse(status_code=422, content=content)

    @app.exception_handler(Exception)
    async def unexpected_error(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Erro não tratado: %s", type(exc).__name__)
        return JSONResponse(status_code=500, content={"detail": "Erro interno"})

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        """Status da API e quantidade de chunks indexados."""
        return HealthResponse(status="ok", chunks=request.app.state.store.count())

    @app.post("/ingest", response_model=IngestResponse)
    def ingest(request: Request) -> IngestResponse:
        """(Re)indexa as políticas de `DATA_DIR/policies` (upsert idempotente)."""
        state = request.app.state
        config: Settings = state.config
        chunks = chunk_all(Path(config.data_dir), config.chunk_size, config.chunk_overlap)
        state.store.index_chunks(chunks, state.embedder)
        return IngestResponse(chunks=len(chunks))

    @app.post("/ask", response_model=AskResponse)
    def ask(body: AskRequest, request: Request) -> AskResponse:
        """Responde a pergunta com fontes; 503 se o índice estiver vazio."""
        state = request.app.state
        if state.store.count() == 0:
            raise HTTPException(status_code=503, detail="Índice vazio: execute POST /ingest antes.")
        return AskResponse.model_validate(state.pipeline.ask(body.question))

    return app


app = create_app()
