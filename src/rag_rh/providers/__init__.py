"""Provedores de LLM e de embeddings trocáveis."""

from rag_rh.providers.azure import AzureEmbeddingProvider, AzureLLMProvider
from rag_rh.providers.base import EmbeddingProvider, LLMProvider
from rag_rh.providers.factory import get_providers
from rag_rh.providers.fake import FakeEmbeddingProvider, FakeLLMProvider
from rag_rh.providers.openai_compat import (
    OpenAICompatEmbeddingProvider,
    OpenAICompatLLMProvider,
)
from rag_rh.providers.openrouter import (
    NemotronPrefixedEmbedding,
    OpenRouterEmbeddingProvider,
    OpenRouterLLMProvider,
)

__all__ = [
    "AzureEmbeddingProvider",
    "AzureLLMProvider",
    "EmbeddingProvider",
    "FakeEmbeddingProvider",
    "FakeLLMProvider",
    "LLMProvider",
    "NemotronPrefixedEmbedding",
    "OpenAICompatEmbeddingProvider",
    "OpenAICompatLLMProvider",
    "OpenRouterEmbeddingProvider",
    "OpenRouterLLMProvider",
    "get_providers",
]
