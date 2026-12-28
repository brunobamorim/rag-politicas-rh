"""Provedores OpenRouter (API compatível com OpenAI) para a demo no Render.

- Chat: tenta cada modelo de `LLM_CHAT_MODELS` em ordem; 404/429/503 passa para o próximo.
  404 = modelo removido; 429 = cota esgotada; 503 = indisponível.
- Embeddings: modelo free da OpenRouter; sem chave, ou se a 1ª chamada falhar,
  usa o `FakeEmbeddingProvider` (sem rede) até o processo reiniciar.
"""

import logging
import re

from openai import APIStatusError, OpenAI

from rag_rh.providers.base import EmbeddingProvider, LLMProvider, Message, Usage
from rag_rh.providers.fake import FakeEmbeddingProvider
from rag_rh.providers.openai_compat import OpenAICompatEmbeddingProvider, _usage_to_dict

logger = logging.getLogger(__name__)

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_EMBEDDING_MODEL = "nvidia/nemotron-3.5-embed-1b:free"
RETRY_STATUS = frozenset({404, 429, 503})

# Padrão para modelos Nemotron Embed (requerem prefixos query:/passage:)
_NEMOTRON_EMBED_RE = re.compile(r"nvidia/nemotron.*embed", re.IGNORECASE)


def make_openrouter_client(api_key: str, base_url: str = OPENROUTER_BASE_URL) -> OpenAI:
    """Cria o cliente OpenAI apontado para a OpenRouter (sem retries internos do SDK)."""
    return OpenAI(api_key=api_key, base_url=base_url or OPENROUTER_BASE_URL, max_retries=0)


class OpenRouterLLMProvider(LLMProvider):
    """Chat com fallback: 404 (removido), 429 (cota) ou 503 (indisponível) tenta o próximo."""

    def __init__(self, client: OpenAI, models: list[str]) -> None:
        if not models:
            raise ValueError("LLM_CHAT_MODELS precisa de pelo menos um modelo")
        self.client = client
        self.models = models
        self.last_model: str | None = None

    @classmethod
    def from_config(
        cls, api_key: str, models: list[str], base_url: str = OPENROUTER_BASE_URL
    ) -> "OpenRouterLLMProvider":
        """Cria o provedor a partir da configuração."""
        return cls(make_openrouter_client(api_key, base_url), models)

    def generate(
        self, messages: list[Message], temperature: float | None = None
    ) -> tuple[str, Usage]:
        """Devolve (texto, uso) do primeiro modelo que responder; relança se todos falharem."""
        extra: dict[str, float] = {} if temperature is None else {"temperature": temperature}
        last_error: APIStatusError | None = None
        for model in self.models:
            try:
                response = self.client.chat.completions.create(
                    model=model, messages=messages, **extra
                )
            except APIStatusError as exc:
                if exc.status_code not in RETRY_STATUS:
                    raise
                logger.warning(
                    "openrouter: %s devolveu %s, tentando o próximo", model, exc.status_code
                )
                last_error = exc
                continue
            self.last_model = getattr(response, "model", None) or model
            text = response.choices[0].message.content or ""
            return text, _usage_to_dict(response.usage)
        assert last_error is not None
        raise last_error


class OpenRouterEmbeddingProvider(EmbeddingProvider):
    """Embeddings da OpenRouter com fallback para o fake.

    O fallback só acontece antes da primeira chamada bem-sucedida: misturar vetores
    de modelos diferentes (dimensões diferentes) quebraria o índice.
    """

    def __init__(
        self,
        remote: EmbeddingProvider | None,
        fallback: EmbeddingProvider | None = None,
    ) -> None:
        self.remote = remote
        self.fallback = fallback or FakeEmbeddingProvider()
        self.using_fallback = remote is None
        self._remote_ok = False

    @classmethod
    def from_config(
        cls,
        api_key: str,
        model: str = DEFAULT_EMBEDDING_MODEL,
        base_url: str = OPENROUTER_BASE_URL,
    ) -> "OpenRouterEmbeddingProvider":
        """Sem chave, já começa no fake.

        Para modelos Nemotron Embed, devolve a instância embrulhada em
        ``NemotronPrefixedEmbedding`` para aplicar os prefixos query:/passage:.
        """
        if not api_key:
            logger.warning("openrouter: sem OPENROUTER_API_KEY, embeddings usam o fake")
            return cls(None)
        client = make_openrouter_client(api_key, base_url)
        provider = cls(OpenAICompatEmbeddingProvider(client, model or DEFAULT_EMBEDDING_MODEL))
        if _NEMOTRON_EMBED_RE.search(model or ""):
            logger.info("openrouter: Nemotron Embed detectado — aplicando prefixos query:/passage:")
            return NemotronPrefixedEmbedding(provider)  # type: ignore[return-value]
        return provider

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Vetores do modelo remoto; se ele falhar antes de qualquer sucesso, passa ao fake."""
        if self.using_fallback or self.remote is None:
            return self.fallback.embed(texts)
        try:
            vectors = self.remote.embed(texts)
        except Exception as exc:
            if self._remote_ok:
                raise
            name = type(exc).__name__
            logger.warning("openrouter: embeddings falharam (%s), usando o fake", name)
            self.using_fallback = True
            return self.fallback.embed(texts)
        self._remote_ok = True
        return vectors


class NemotronPrefixedEmbedding(EmbeddingProvider):
    """Envolve um ``OpenRouterEmbeddingProvider`` para Nemotron Embed.

    Aplica os prefixos que o modelo requer para maximizar a qualidade de retrieval:
    - ``query: ``   → perguntas (modo busca, chamado por embed())
    - ``passage: `` → trechos de documentos (modo indexação, chamado por embed_passages())

    Referência: https://huggingface.co/nvidia/Nemotron-3-Embed-1B-BF16

    ``using_fallback`` é delegado ao provedor interno para que o guard de abort
    no eval runner funcione corretamente.
    """

    QUERY_PREFIX = "query: "
    PASSAGE_PREFIX = "passage: "

    def __init__(self, inner: OpenRouterEmbeddingProvider) -> None:
        self._inner = inner

    @property
    def using_fallback(self) -> bool:
        """Delega ao provedor interno (usado pelo abort guard no eval runner)."""
        return self._inner.using_fallback

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Modo query — adiciona prefixo ``query: `` a cada texto."""
        return self._inner.embed([f"{self.QUERY_PREFIX}{t}" for t in texts])

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        """Modo passage — adiciona prefixo ``passage: `` a cada texto."""
        return self._inner.embed([f"{self.PASSAGE_PREFIX}{t}" for t in texts])
