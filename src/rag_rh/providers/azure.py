"""Provedores Azure OpenAI (o `model` é o nome do deployment)."""

from openai import AzureOpenAI

from rag_rh.providers.openai_compat import (
    OpenAICompatEmbeddingProvider,
    OpenAICompatLLMProvider,
)


def make_azure_client(endpoint: str, api_key: str, api_version: str) -> AzureOpenAI:
    """Cria o cliente Azure OpenAI."""
    return AzureOpenAI(azure_endpoint=endpoint, api_key=api_key, api_version=api_version)


class AzureLLMProvider(OpenAICompatLLMProvider):
    """LLM no Azure OpenAI; mesma API de chat do cliente `openai`."""

    @classmethod
    def from_azure_config(
        cls, endpoint: str, api_key: str, api_version: str, deployment: str
    ) -> "AzureLLMProvider":
        """Cria o provedor a partir da configuração do Azure."""
        return cls(make_azure_client(endpoint, api_key, api_version), deployment)


class AzureEmbeddingProvider(OpenAICompatEmbeddingProvider):
    """Embeddings no Azure OpenAI."""

    @classmethod
    def from_azure_config(
        cls, endpoint: str, api_key: str, api_version: str, deployment: str
    ) -> "AzureEmbeddingProvider":
        """Cria o provedor a partir da configuração do Azure."""
        return cls(make_azure_client(endpoint, api_key, api_version), deployment)
