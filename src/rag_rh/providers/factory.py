"""Escolhe os provedores pela variável `LLM_PROVIDER`."""

import logging

from rag_rh.config import Settings, get_settings
from rag_rh.providers.azure import AzureEmbeddingProvider, AzureLLMProvider
from rag_rh.providers.base import EmbeddingProvider, LLMProvider
from rag_rh.providers.fake import FakeEmbeddingProvider, FakeLLMProvider
from rag_rh.providers.openai_compat import (
    OpenAICompatEmbeddingProvider,
    OpenAICompatLLMProvider,
)
from rag_rh.providers.openrouter import OpenRouterEmbeddingProvider, OpenRouterLLMProvider

logger = logging.getLogger(__name__)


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
    if s.llm_provider == "openrouter":
        key = s.openrouter_api_key or s.llm_api_key
        if not key:
            # Sem chave a API sobe assim mesmo (respostas "[fake]"), para o erro ficar visível.
            logger.warning("LLM_PROVIDER=openrouter sem OPENROUTER_API_KEY: usando o fake")
            return FakeLLMProvider(), OpenRouterEmbeddingProvider(None)
        return (
            OpenRouterLLMProvider.from_config(key, s.chat_models, s.openrouter_base_url),
            OpenRouterEmbeddingProvider.from_config(
                key, s.openrouter_embedding_model, s.openrouter_base_url
            ),
        )
    raise ValueError(f"LLM_PROVIDER inválido: {s.llm_provider!r}")
