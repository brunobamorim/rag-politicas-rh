"""Provedores fake: determinísticos, sem rede e sem custo (para testes)."""

import hashlib
import math
import re

from rag_rh.providers.base import EmbeddingProvider, LLMProvider, Message, Usage

_WORD_RE = re.compile(r"\w+", re.UNICODE)


def _tokenize(text: str) -> list[str]:
    """Quebra o texto em palavras minúsculas."""
    return _WORD_RE.findall(text.lower())


class FakeLLMProvider(LLMProvider):
    """LLM determinístico que devolve os trechos recebidos nas mensagens."""

    def __init__(self, max_chars_per_message: int = 200) -> None:
        self.max_chars_per_message = max_chars_per_message

    def generate(
        self, messages: list[Message], temperature: float | None = None
    ) -> tuple[str, Usage]:
        """Monta uma resposta citando o conteúdo de cada mensagem não-system.

        `temperature` é ignorada: o fake já é determinístico.
        """
        excerpts = [
            str(m.get("content", "")).strip()[: self.max_chars_per_message]
            for m in messages
            if m.get("role") != "system" and str(m.get("content", "")).strip()
        ]
        lines = ["[fake] Resposta baseada nos trechos recebidos:"]
        lines += [f'[{i}] "{text}"' for i, text in enumerate(excerpts, start=1)]
        answer = "\n".join(lines)

        prompt_tokens = sum(len(_tokenize(str(m.get("content", "")))) for m in messages)
        completion_tokens = len(_tokenize(answer))
        usage: Usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
        return answer, usage


class FakeEmbeddingProvider(EmbeddingProvider):
    """Embedding bag-of-words com hashing, dimensão fixa e norma L2 = 1."""

    def __init__(self, dim: int = 128) -> None:
        if dim <= 0:
            raise ValueError("dim deve ser positivo")
        self.dim = dim

    def _embed_one(self, text: str) -> list[float]:
        """Gera o vetor de um texto (sinal do hash reduz colisões)."""
        vector = [0.0] * self.dim
        for word in _tokenize(text):
            digest = hashlib.md5(word.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(v * v for v in vector))
        return [v / norm for v in vector] if norm else vector

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Devolve um vetor por texto."""
        return [self._embed_one(t) for t in texts]
