"""Testes da #14: rate limit do /ask, Dockerfile.render e fallback de modelos da OpenRouter."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import APIStatusError

from rag_rh.api.main import create_app
from rag_rh.config import Settings
from rag_rh.providers import (
    FakeEmbeddingProvider,
    FakeLLMProvider,
    OpenRouterEmbeddingProvider,
    OpenRouterLLMProvider,
    get_providers,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODELS = ["modelo/a:free", "modelo/b:free", "modelo/c:free"]


def make_settings(tmp_path: Path, **overrides: object) -> Settings:
    """Settings fake, índice em tmp_path e sem recusa por score."""
    base: dict[str, Any] = {
        "_env_file": None,
        "llm_provider": "fake",
        "chroma_dir": str(tmp_path / "chroma"),
        "data_dir": str(DATA_DIR),
        "auto_ingest": True,
        "refuse_score": 0.0,
        "min_score": 0.0,
    }
    return Settings(**(base | overrides))


# --- Rate limit ---------------------------------------------------------------


def test_ask_rate_limit_10_ok_then_429(tmp_path: Path) -> None:
    """10 perguntas na hora passam; a 11ª devolve 429 com a mensagem em português."""
    with TestClient(create_app(make_settings(tmp_path))) as client:
        for _ in range(10):
            assert client.post("/ask", json={"question": "Posso vender férias?"}).status_code == 200
        response = client.post("/ask", json={"question": "Posso vender férias?"})
    assert response.status_code == 429
    assert response.json() == {"detail": "Limite de 10 perguntas/hora atingido."}


def test_rate_limit_is_per_client_ip(tmp_path: Path) -> None:
    """O limite conta por IP (X-Forwarded-For do proxy do Render)."""
    settings = make_settings(tmp_path, rate_limit_per_hour=1)
    with TestClient(create_app(settings)) as client:

        def ask(ip: str) -> int:
            body = {"question": "Posso vender férias?"}
            return client.post("/ask", json=body, headers={"X-Forwarded-For": ip}).status_code

        assert [ask("1.1.1.1"), ask("1.1.1.1"), ask("2.2.2.2")] == [200, 429, 200]


def test_rate_limit_does_not_touch_health_or_ingest(tmp_path: Path) -> None:
    """Só o POST /ask é limitado."""
    with TestClient(create_app(make_settings(tmp_path, rate_limit_per_hour=1))) as client:
        for _ in range(3):
            assert client.get("/health").status_code == 200
            assert client.post("/ingest").status_code == 200


def test_rate_limit_zero_disables(tmp_path: Path) -> None:
    """RATE_LIMIT_PER_HOUR=0 desliga o limite (uso local)."""
    with TestClient(create_app(make_settings(tmp_path, rate_limit_per_hour=0))) as client:
        for _ in range(12):
            assert client.post("/ask", json={"question": "Posso vender férias?"}).status_code == 200


def test_rate_limit_default_is_10() -> None:
    """Padrão do Settings."""
    assert Settings(_env_file=None).rate_limit_per_hour == 10


# --- Dockerfile.render ---------------------------------------------------------


@pytest.fixture(scope="module")
def dockerfile() -> str:
    """Conteúdo do Dockerfile.render."""
    return (ROOT / "Dockerfile.render").read_text(encoding="utf-8")


def test_render_dockerfile_has_no_env_file(dockerfile: str) -> None:
    """Sem `COPY . .` e sem .env: a chave vem do painel do Render."""
    copies = [line for line in dockerfile.splitlines() if line.startswith(("COPY", "ADD"))]
    assert copies and not any(line.split()[1] == "." for line in copies)
    assert not any(".env" in line for line in copies)
    assert "OPENROUTER_API_KEY=" not in dockerfile


def test_render_dockerfile_uses_port_env(dockerfile: str) -> None:
    """Uvicorn escuta na $PORT injetada pelo Render."""
    cmd = next(line for line in dockerfile.splitlines() if line.startswith("CMD"))
    assert "${PORT" in cmd and "--host 0.0.0.0" in cmd


def test_render_dockerfile_env_and_user(dockerfile: str) -> None:
    """AUTO_INGEST ligado, debug desligado, OpenRouter, imagem slim e usuário não-root."""
    assert "python:3.12-slim" in dockerfile
    assert "AUTO_INGEST=true" in dockerfile
    assert "INGEST_ENABLED=false" in dockerfile
    assert "DEBUG_ENABLED=true" in dockerfile
    assert "LLM_PROVIDER=openrouter" in dockerfile
    assert "REFUSE_SCORE=0.32" in dockerfile
    assert "MIN_SCORE=0.25" in dockerfile
    assert "\nUSER app" in dockerfile


def test_main_dockerfile_untouched() -> None:
    """O Dockerfile local (Ollama no host) continua com a porta 8000."""
    assert "--port\", \"8000\"" in (ROOT / "Dockerfile").read_text(encoding="utf-8")


# --- OpenRouter: fallback de modelo ---------------------------------------------


def status_error(code: int) -> APIStatusError:
    """Erro do SDK com o status HTTP pedido."""
    request = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    return APIStatusError(f"erro {code}", response=httpx.Response(code, request=request), body=None)


class FakeCompletions:
    """Imita `client.chat.completions`: devolve erro ou resposta por modelo."""

    def __init__(self, outcomes: dict[str, int | str]) -> None:
        self.outcomes = outcomes
        self.calls: list[str] = []

    def create(self, model: str, messages: list[dict[str, Any]], **_: Any) -> Any:
        self.calls.append(model)
        outcome = self.outcomes[model]
        if isinstance(outcome, int):
            raise status_error(outcome)
        usage = SimpleNamespace(prompt_tokens=5, completion_tokens=2, total_tokens=7)
        message = SimpleNamespace(content=outcome)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


def make_llm(outcomes: dict[str, int | str]) -> tuple[OpenRouterLLMProvider, FakeCompletions]:
    """Provedor com cliente mock."""
    completions = FakeCompletions(outcomes)
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return OpenRouterLLMProvider(client, MODELS), completions  # type: ignore[arg-type]


def test_llm_falls_back_on_429_and_503() -> None:
    """429 no 1º e 503 no 2º → responde com o 3º."""
    llm, completions = make_llm({MODELS[0]: 429, MODELS[1]: 503, MODELS[2]: "ok"})
    text, usage = llm.generate([{"role": "user", "content": "oi"}])
    assert text == "ok"
    assert usage == {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
    assert completions.calls == MODELS
    assert llm.last_model == MODELS[2]


def test_llm_uses_first_model_when_ok() -> None:
    """Sem erro, só o primeiro modelo é chamado."""
    llm, completions = make_llm({m: "ok" for m in MODELS})
    llm.generate([{"role": "user", "content": "oi"}])
    assert completions.calls == MODELS[:1]


def test_llm_raises_when_all_models_fail() -> None:
    """Todos em 429 → relança o último erro."""
    llm, completions = make_llm({m: 429 for m in MODELS})
    with pytest.raises(APIStatusError) as info:
        llm.generate([{"role": "user", "content": "oi"}])
    assert info.value.status_code == 429
    assert completions.calls == MODELS


def test_llm_does_not_retry_other_errors() -> None:
    """401 (chave errada) não tenta outro modelo."""
    llm, completions = make_llm({MODELS[0]: 401, MODELS[1]: "ok", MODELS[2]: "ok"})
    with pytest.raises(APIStatusError):
        llm.generate([{"role": "user", "content": "oi"}])
    assert completions.calls == MODELS[:1]


# --- OpenRouter: embeddings e factory --------------------------------------------


class BrokenEmbedding(FakeEmbeddingProvider):
    """Embedding remoto que falha a partir da chamada `fail_from`."""

    def __init__(self, fail_from: int = 0) -> None:
        super().__init__(dim=16)
        self.fail_from = fail_from
        self.calls = 0

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        if self.calls > self.fail_from:
            raise ConnectionError("openrouter fora do ar")
        return super().embed(texts)


def test_embedding_falls_back_to_fake_before_first_success() -> None:
    """Falha logo na 1ª chamada → usa o fake daí em diante (índice consistente)."""
    provider = OpenRouterEmbeddingProvider(BrokenEmbedding(fail_from=0))
    vectors = provider.embed(["férias"])
    assert provider.using_fallback is True
    assert len(vectors[0]) == FakeEmbeddingProvider().dim


def test_embedding_does_not_mix_models_after_success() -> None:
    """Depois de um sucesso remoto, erro sobe (misturar dimensões quebraria o índice)."""
    provider = OpenRouterEmbeddingProvider(BrokenEmbedding(fail_from=1))
    provider.embed(["férias"])
    with pytest.raises(ConnectionError):
        provider.embed(["férias"])


def test_factory_openrouter_key_fallback_and_models() -> None:
    """LLM_PROVIDER=openrouter: chave cai para LLM_API_KEY; modelos vêm da lista."""
    settings = Settings(
        _env_file=None,
        llm_provider="openrouter",
        llm_api_key="chave-de-teste",
        llm_chat_models=" a/x:free , b/y:free,, ",
    )
    llm, embedder = get_providers(settings)
    assert isinstance(llm, OpenRouterLLMProvider)
    assert llm.models == ["a/x:free", "b/y:free"]
    assert llm.client.api_key == "chave-de-teste"
    assert str(llm.client.base_url).startswith("https://openrouter.ai/api/v1")
    # O modelo de embedding padrão é Nemotron, então é envolto em NemotronPrefixedEmbedding;
    # verificamos o provedor interno (OpenRouterEmbeddingProvider) e que não usa fallback.
    inner_emb = getattr(embedder, "_inner", embedder)
    assert isinstance(inner_emb, OpenRouterEmbeddingProvider)
    assert embedder.using_fallback is False


def test_factory_openrouter_without_key_uses_fake_embeddings() -> None:
    """Sem chave nenhuma a API sobe: LLM e embeddings no fake (log de aviso)."""
    settings = Settings(_env_file=None, llm_provider="openrouter")
    llm, embedder = get_providers(settings)
    assert isinstance(llm, FakeLLMProvider)
    assert isinstance(embedder, OpenRouterEmbeddingProvider)
    assert embedder.using_fallback is True


# --- Tela ------------------------------------------------------------------------


def test_index_has_demo_banners(tmp_path: Path) -> None:
    """Os dois avisos amarelos da demo aparecem no topo da tela."""
    with TestClient(create_app(make_settings(tmp_path, auto_ingest=False))) as client:
        html = client.get("/").text
    assert "#fff9c4" in html
    assert "Demo com dados fictícios da Nortec S.A." in html
    assert "Primeira resposta pode levar ~1 min (serviço em modo sleep)." in html
    assert html.index("demo-banners") < html.index("<main>")


# --- Ajustes pós-deploy (#14) ---------------------------------------------------


def test_llm_falls_back_on_404_model_removed() -> None:
    """404 (modelo removido) também passa para o próximo, não relança na hora."""
    llm, completions = make_llm({MODELS[0]: 404, MODELS[1]: "ok", MODELS[2]: "ok"})
    text, _ = llm.generate([{"role": "user", "content": "oi"}])
    assert text == "ok"
    assert completions.calls == MODELS[:2]


def test_ingest_disabled_returns_403(tmp_path: Path) -> None:
    """INGEST_ENABLED=false → POST /ingest devolve 403."""
    settings = make_settings(tmp_path, ingest_enabled=False, auto_ingest=False)
    with TestClient(create_app(settings)) as client:
        response = client.post("/ingest")
    assert response.status_code == 403
    assert "desabilitada" in response.json()["detail"].lower()


def test_health_exposes_ingest_enabled(tmp_path: Path) -> None:
    """GET /health inclui o campo ingest_enabled para a UI esconder o botão."""
    settings = make_settings(tmp_path, ingest_enabled=False, auto_ingest=False)
    with TestClient(create_app(settings)) as client:
        data = client.get("/health").json()
    assert data["ingest_enabled"] is False
    assert "debug_enabled" in data


def test_health_exposes_debug_enabled(tmp_path: Path) -> None:
    """GET /health inclui debug_enabled para a UI esconder o checkbox de debug."""
    settings_on = make_settings(tmp_path, debug_enabled=True, auto_ingest=False)
    settings_off = make_settings(tmp_path, debug_enabled=False, auto_ingest=False)
    with TestClient(create_app(settings_on)) as c:
        assert c.get("/health").json()["debug_enabled"] is True
    with TestClient(create_app(settings_off)) as c:
        assert c.get("/health").json()["debug_enabled"] is False


def test_default_embedding_model_is_nemotron35() -> None:
    """DEFAULT_EMBEDDING_MODEL deve apontar para o nemotron-3.5 (3-embed-1b foi removido)."""
    from rag_rh.providers.openrouter import DEFAULT_EMBEDDING_MODEL

    assert "nemotron-3.5" in DEFAULT_EMBEDDING_MODEL
    assert DEFAULT_EMBEDDING_MODEL.endswith(":free")
