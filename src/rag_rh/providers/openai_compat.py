"""Provedores compatíveis com a API da OpenAI (OpenAI, OpenRouter, Ollama)."""

from openai import OpenAI

from rag_rh.providers.base import EmbeddingProvider, LLMProvider, Message, Usage


def _usage_to_dict(usage: object | None) -> Usage:
    """Converte o objeto de uso do SDK em dict."""
    keys = ("prompt_tokens", "completion_tokens", "total_tokens")
    return {k: int(getattr(usage, k, 0) or 0) for k in keys}


class OpenAICompatLLMProvider(LLMProvider):
    """LLM via endpoint compatível com OpenAI, com `base_url` configurável."""

    def __init__(self, client: OpenAI, model: str) -> None:
        self.client = client
        self.model = model

    @classmethod
    def from_config(cls, api_key: str, model: str, base_url: str = "") -> "OpenAICompatLLMProvider":
        """Cria o provedor a partir da configuração."""
        return cls(OpenAI(api_key=api_key, base_url=base_url or None), model)

    def generate(
        self, messages: list[Message], temperature: float | None = None
    ) -> tuple[str, Usage]:
        """Chama chat.completions e devolve (texto, uso); `temperature=None` omite o parâmetro."""
        extra: dict[str, float] = {} if temperature is None else {"temperature": temperature}
        response = self.client.chat.completions.create(model=self.model, messages=messages, **extra)
        text = response.choices[0].message.content or ""
        return text, _usage_to_dict(response.usage)


class OpenAICompatEmbeddingProvider(EmbeddingProvider):
    """Embeddings via endpoint compatível com OpenAI."""

    def __init__(self, client: OpenAI, model: str) -> None:
        self.client = client
        self.model = model

    @classmethod
    def from_config(
        cls, api_key: str, model: str, base_url: str = ""
    ) -> "OpenAICompatEmbeddingProvider":
        """Cria o provedor a partir da configuração."""
        return cls(OpenAI(api_key=api_key, base_url=base_url or None), model)

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Chama embeddings.create e devolve os vetores na ordem de entrada."""
        if not texts:
            return []
        response = self.client.embeddings.create(model=self.model, input=texts)
        ordered = sorted(response.data, key=lambda d: d.index)
        return [list(d.embedding) for d in ordered]
