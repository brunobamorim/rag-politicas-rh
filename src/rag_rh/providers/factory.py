"""Escolhe os provedores pela variável `LLM_PROVIDER`."""

from rag_rh.config import Settings, get_settings
from rag_rh.providers.azure import AzureEmbeddingProvider, AzureLLMProvider
from rag_rh.providers.base import EmbeddingProvider, LLMProvider
from rag_rh.providers.fake import FakeEmbeddingProvider, FakeLLMProvider
from rag_rh.providers.openai_compat import (
    OpenAICompatEmbeddingProvider,
    OpenAICompatLLMProvider,
)


def get_providers(settings: Settings | None = None) -> tuple[LLMProvider, EmbeddingProvider]:
    """Devolve (llm, embedding) conforme a configuração."""
    s = settings or get_settings()
    if s.llm_provider == "fake":
        return FakeLLMProvider(), FakeEmbeddingProvider()
    if s.llm_provider == "openai":
        return (
            OpenAICompatLLMProvider.from_config(s.llm_api_key, s.llm_model, s.llm_base_url),
            OpenAICompatEmbeddingProvider.from_config(
                s.llm_api_key, s.embedding_model, s.llm_base_url
            ),
        )
    if s.llm_provider == "azure":
        args = (s.azure_openai_endpoint, s.llm_api_key, s.azure_openai_api_version)
        return (
            AzureLLMProvider.from_azure_config(*args, s.llm_model),
            AzureEmbeddingProvider.from_azure_config(*args, s.embedding_model),
        )
    raise ValueError(f"LLM_PROVIDER inválido: {s.llm_provider!r}")
