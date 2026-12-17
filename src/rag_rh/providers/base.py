"""Interfaces dos provedores de LLM e de embeddings."""

from abc import ABC, abstractmethod
from typing import Any

Message = dict[str, Any]
Usage = dict[str, int]


class LLMProvider(ABC):
    """Gera texto a partir de mensagens no formato chat (role/content)."""

    @abstractmethod
    def generate(
        self, messages: list[Message], temperature: float | None = None
    ) -> tuple[str, Usage]:
        """Devolve (texto, uso_tokens) com prompt_tokens, completion_tokens e total_tokens.

        `temperature=None` usa o padrão do provedor.
        """


class EmbeddingProvider(ABC):
    """Converte textos em vetores."""

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Devolve um vetor por texto, na mesma ordem."""
