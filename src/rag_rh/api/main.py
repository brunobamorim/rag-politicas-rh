"""Aplicação FastAPI: /health, /ingest e /ask (com limite de perguntas por IP)."""

import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from starlette.exceptions import HTTPException as StarletteHTTPException

from rag_rh.config import Settings, get_settings
from rag_rh.guardrails import (
    INJECTION_MESSAGE,
    INJECTION_REASON,
    get_api_logger,
    is_injection,
    mask_pii,
    validate_question,
)
from rag_rh.ingest import chunk_all
from rag_rh.providers import EmbeddingProvider, get_providers
from rag_rh.providers.langfuse_tracer import LangFuseTracer
from rag_rh.rag import RagGraphV2, RAGPipeline
from rag_rh.store import ChromaStore

logger = get_api_logger()
STATIC_DIR = Path(__file__).resolve().parent / "static"


def log_ask(
    question: str,
    refused: bool,
    latency_ms: int,
    tokens: dict[str, int],
    reason: str | None = None,
) -> None:
    """Registra a chamada de /ask em JSON, com a pergunta mascarada (sem PII)."""
    payload: dict[str, object] = {
        "question_masked": mask_pii(question),
        "refused": refused,
        "latency_ms": latency_ms,
        "tokens": tokens,
    }
    if reason:
        payload["reason"] = reason
    logger.info("ask", extra={"payload": payload})


class AskRequest(BaseModel):
    """Corpo de POST /ask."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1)
    debug: bool = False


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
    debug: dict[str, Any] | None = None


class IngestResponse(BaseModel):
    """Resposta de POST /ingest."""

    chunks: int


class HealthResponse(BaseModel):
    """Resposta de GET /health."""

    status: str
    chunks: int
    ingest_enabled: bool
    debug_enabled: bool
    rag_mode: str
    tracing_active: bool


def ingest_policies(config: Settings, store: ChromaStore, embedder: EmbeddingProvider) -> int:
    """Indexa `DATA_DIR/policies/*.md` (upsert idempotente) e devolve o total de chunks."""
    chunks = chunk_all(Path(config.data_dir), config.chunk_size, config.chunk_overlap)
    store.index_chunks(chunks, embedder)
    return len(chunks)


def auto_ingest_if_empty(config: Settings, store: ChromaStore, embedder: EmbeddingProvider) -> None:
    """Com AUTO_INGEST=true e índice vazio, indexa na subida; falha não derruba a API."""
    if not config.auto_ingest or store.count() > 0:
        return
    try:
        total = ingest_policies(config, store, embedder)
        logger.info("auto_ingest", extra={"payload": {"chunks": total}})
    except Exception as exc:  # noqa: BLE001 - provedor fora do ar: sobe assim mesmo (POST /ingest depois)
        logger.exception("auto_ingest falhou: %s", type(exc).__name__)


def client_ip(request: Request) -> str:
    """Chave do rate limit: 1º IP do X-Forwarded-For (proxy do Render) ou o IP da conexão."""
    forwarded = request.headers.get("x-forwarded-for", "")
    first = forwarded.split(",")[0].strip()
    return first or get_remote_address(request)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Cria a aplicação; store, provedores e pipeline são montados no lifespan."""
    limit_config = settings or get_settings()
    per_hour = limit_config.rate_limit_per_hour
    # Um Limiter por app (memória do processo): testes e instâncias não compartilham contagem.
    limiter = Limiter(key_func=client_ip, enabled=per_hour > 0)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        config = settings or get_settings()
        store = ChromaStore(persist_dir=config.chroma_dir)
        llm, embedder = get_providers(config)
        tracer = LangFuseTracer(config)
        app.state.config = config
        app.state.store = store
        app.state.embedder = embedder
        app.state.tracer = tracer
        if config.rag_mode == "v2":
            app.state.pipeline = RagGraphV2(
                store=store, llm=llm, embedder=embedder, config=config
            )
        else:
            app.state.pipeline = RAGPipeline(
                store=store, llm=llm, embedder=embedder, config=config
            )
        auto_ingest_if_empty(config, store, embedder)
        yield
        tracer.flush()

    app = FastAPI(title="RAG Políticas de RH", lifespan=lifespan)
    app.state.limiter = limiter
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})

    @app.exception_handler(RateLimitExceeded)
    async def rate_limited(_: Request, exc: RateLimitExceeded) -> JSONResponse:
        detail = f"Limite de {per_hour} perguntas/hora atingido."
        return JSONResponse(status_code=429, content={"detail": detail})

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

    @app.get("/", include_in_schema=False)
    def chat_page() -> FileResponse:
        """Tela de chat (HTML + JS puro) que usa /ask e /ingest."""
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html")

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        """Status da API e quantidade de chunks indexados."""
        state = request.app.state
        return HealthResponse(
            status="ok",
            chunks=state.store.count(),
            ingest_enabled=state.config.ingest_enabled,
            debug_enabled=state.config.debug_enabled,
            rag_mode=state.config.rag_mode,
            tracing_active=state.tracer.active,
        )

    @app.post("/ingest", response_model=IngestResponse)
    def ingest(request: Request) -> IngestResponse:
        """(Re)indexa as políticas de `DATA_DIR/policies` (upsert idempotente).

        403: `INGEST_ENABLED=false` (modo produção).
        """
        state = request.app.state
        if not state.config.ingest_enabled:
            raise HTTPException(status_code=403, detail="Reindexação desabilitada em produção.")
        return IngestResponse(chunks=ingest_policies(state.config, state.store, state.embedder))

    @app.post("/ask", response_model=AskResponse, response_model_exclude_none=True)
    @limiter.limit(f"{max(per_hour, 1)}/hour")
    def ask(body: AskRequest, request: Request) -> AskResponse | JSONResponse:
        """Guardrails, resposta com fontes e log.

        422: pergunta vazia ou longa. Injection: 200 com refused=True e
        reason="prompt_injection", sem chamar o pipeline. 503: índice vazio.
        429: passou de RATE_LIMIT_PER_HOUR perguntas na última hora (por IP).
        """
        start = time.perf_counter()
        zero = {"prompt": 0, "completion": 0}
        try:
            validate_question(body.question)
        except HTTPException:
            elapsed = round((time.perf_counter() - start) * 1000)
            log_ask(body.question, True, elapsed, zero, reason="invalid_question")
            raise

        if is_injection(body.question):
            elapsed = round((time.perf_counter() - start) * 1000)
            log_ask(body.question, True, elapsed, zero, reason=INJECTION_REASON)
            return JSONResponse(
                status_code=200,
                content={
                    "answer": INJECTION_MESSAGE,
                    "refused": True,
                    "reason": INJECTION_REASON,
                    "sources": [],
                    "latency_ms": elapsed,
                    "tokens": zero,
                },
            )

        state = request.app.state
        if state.store.count() == 0:
            raise HTTPException(status_code=503, detail="Índice vazio: execute POST /ingest antes.")
        debug = body.debug and state.config.debug_enabled
        # Para tracing v2, precisamos sempre do graph_path — rodamos com debug interno
        # quando o tracer está ativo e o modo é v2 (sem expor ao cliente se debug=False)
        need_internal_debug = state.tracer.active and state.config.rag_mode == "v2"
        answer = state.pipeline.ask(body.question, debug=debug or need_internal_debug)
        result = AskResponse.model_validate(answer)
        log_ask(body.question, result.refused, result.latency_ms, result.tokens.model_dump())
        # Tracing: extrai graph_path do debug interno (v2) ou envia trace simples (v1)
        graph_path = answer.get("debug", {}).get("graph_path") if answer.get("debug") else None
        state.tracer.trace_ask(
            question=mask_pii(body.question),
            result=answer,
            graph_path=graph_path,
            rag_mode=state.config.rag_mode,
        )
        # Se o debug foi só interno (não pedido pelo cliente), remove do resultado
        if need_internal_debug and not debug:
            answer.pop("debug", None)
            result = AskResponse.model_validate(answer)
        return result

    return app


app = create_app()
