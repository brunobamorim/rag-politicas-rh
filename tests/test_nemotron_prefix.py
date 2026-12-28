"""Testes unitários de NemotronPrefixedEmbedding e embed_in_batches."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from rag_rh.providers.openrouter import (
    _NEMOTRON_EMBED_RE,
    NemotronPrefixedEmbedding,
    OpenRouterEmbeddingProvider,
)
from rag_rh.store.base import embed_in_batches

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_inner(vectors: list[list[float]] | None = None) -> OpenRouterEmbeddingProvider:
    """Cria um OpenRouterEmbeddingProvider com cliente mock."""
    mock_inner = MagicMock(spec=["embed"])
    mock_inner.embed.return_value = vectors or [[0.1, 0.2, 0.3]]
    provider = OpenRouterEmbeddingProvider.__new__(OpenRouterEmbeddingProvider)
    provider.remote = mock_inner
    provider.fallback = MagicMock()
    provider.using_fallback = False
    provider._remote_ok = True
    return provider


# ---------------------------------------------------------------------------
# 1. NemotronPrefixedEmbedding — prefixos corretos
# ---------------------------------------------------------------------------


def test_nemotron_embed_adds_query_prefix() -> None:
    """embed() adiciona 'query: ' a cada texto (modo busca)."""
    captured: list[list[str]] = []

    inner = _make_inner()
    inner.remote.embed.side_effect = lambda texts: (captured.append(texts) or [[0.1, 0.2, 0.3]])

    nem = NemotronPrefixedEmbedding(inner)
    nem.embed(["política de férias"])

    assert len(captured) == 1
    assert captured[0] == ["query: política de férias"], (
        f"Esperado ['query: política de férias'], obtido {captured[0]}"
    )


def test_nemotron_embed_passages_adds_passage_prefix() -> None:
    """embed_passages() adiciona 'passage: ' a cada texto (modo indexação)."""
    captured: list[list[str]] = []

    inner = _make_inner()
    inner.remote.embed.side_effect = lambda texts: (captured.append(texts) or [[0.1, 0.2, 0.3]])

    nem = NemotronPrefixedEmbedding(inner)
    nem.embed_passages(["O colaborador tem direito a 30 dias de férias."])

    assert len(captured) == 1
    assert captured[0] == ["passage: O colaborador tem direito a 30 dias de férias."], (
        f"Esperado prefixo 'passage: ', obtido {captured[0]}"
    )


def test_nemotron_prefix_multiple_texts() -> None:
    """Prefixo aplicado a todos os textos de um batch."""
    captured: list[list[str]] = []

    inner = _make_inner([[0.1] * 3, [0.2] * 3])
    inner.remote.embed.side_effect = lambda texts: (
        captured.append(texts) or [[0.1, 0.2, 0.3]] * len(texts)
    )

    nem = NemotronPrefixedEmbedding(inner)
    nem.embed(["pergunta 1", "pergunta 2"])

    assert captured[0] == ["query: pergunta 1", "query: pergunta 2"]


def test_nemotron_passages_multiple_texts() -> None:
    """Prefixo passage aplicado a todos os textos de um batch."""
    captured: list[list[str]] = []

    inner = _make_inner([[0.1] * 3, [0.2] * 3])
    inner.remote.embed.side_effect = lambda texts: (
        captured.append(texts) or [[0.1, 0.2, 0.3]] * len(texts)
    )

    nem = NemotronPrefixedEmbedding(inner)
    nem.embed_passages(["trecho 1", "trecho 2"])

    assert all(t.startswith("passage: ") for t in captured[0])


def test_nemotron_using_fallback_delegated() -> None:
    """using_fallback é delegado ao provedor interno."""
    inner = _make_inner()
    inner.using_fallback = True
    nem = NemotronPrefixedEmbedding(inner)
    assert nem.using_fallback is True

    inner.using_fallback = False
    assert nem.using_fallback is False


# ---------------------------------------------------------------------------
# 2. Detecção do modelo — padrão regex
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model", [
    "nvidia/nemotron-3.5-embed-1b",
    "nvidia/nemotron-3.5-embed-1b:free",
    "nvidia/nemotron-3.5-embed-8b:free",
    "nvidia/Nemotron-3-Embed-1B-BF16",  # nome HuggingFace
])
def test_nemotron_regex_matches_embed_models(model: str) -> None:
    """Regex detecta corretamente modelos Nemotron Embed."""
    assert _NEMOTRON_EMBED_RE.search(model), f"Regex deveria casar com {model!r}"


@pytest.mark.parametrize("model", [
    "nvidia/nemotron-3.5-lightning:free",
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "openai/text-embedding-3-small",
    "intfloat/multilingual-e5-large",
    "baai/bge-m3",
    "google/gemma-4-26b-a4b-it:free",
])
def test_nemotron_regex_no_match_non_embed(model: str) -> None:
    """Regex NÃO casa com modelos que não são Nemotron Embed."""
    assert not _NEMOTRON_EMBED_RE.search(model), f"Regex não deveria casar com {model!r}"


# ---------------------------------------------------------------------------
# 3. from_config — wrap automático para Nemotron
# ---------------------------------------------------------------------------


def test_from_config_wraps_nemotron_embed() -> None:
    """from_config devolve NemotronPrefixedEmbedding para modelos Nemotron Embed."""
    from unittest.mock import patch

    with patch("rag_rh.providers.openrouter.make_openrouter_client", return_value=MagicMock()):
        result = OpenRouterEmbeddingProvider.from_config(
            api_key="sk-test",
            model="nvidia/nemotron-3.5-embed-1b",
        )

    assert isinstance(result, NemotronPrefixedEmbedding), (
        f"Esperado NemotronPrefixedEmbedding, obtido {type(result).__name__}"
    )


def test_from_config_no_wrap_for_other_models() -> None:
    """from_config devolve OpenRouterEmbeddingProvider diretamente para não-Nemotron."""
    from unittest.mock import patch

    with patch("rag_rh.providers.openrouter.make_openrouter_client", return_value=MagicMock()):
        result = OpenRouterEmbeddingProvider.from_config(
            api_key="sk-test",
            model="intfloat/multilingual-e5-large",
        )

    assert isinstance(result, OpenRouterEmbeddingProvider), (
        f"Esperado OpenRouterEmbeddingProvider, obtido {type(result).__name__}"
    )
    assert not isinstance(result, NemotronPrefixedEmbedding)


# ---------------------------------------------------------------------------
# 4. embed_in_batches usa embed_passages
# ---------------------------------------------------------------------------


def test_embed_in_batches_calls_embed_passages() -> None:
    """embed_in_batches chama embed_passages (não embed) para usar prefixo de passagem."""
    from rag_rh.providers.fake import FakeEmbeddingProvider

    class _TrackingEmbedder(FakeEmbeddingProvider):
        def __init__(self) -> None:
            super().__init__()  # inicializa self.dim
            self.query_calls: list[list[str]] = []
            self.passage_calls: list[list[str]] = []

        def embed(self, texts: list[str]) -> list[list[float]]:
            self.query_calls.append(texts)
            return super().embed(texts)

        def embed_passages(self, texts: list[str]) -> list[list[float]]:
            self.passage_calls.append(texts)
            return super().embed(texts)

    tracker = _TrackingEmbedder()
    embed_in_batches(tracker, ["texto a", "texto b", "texto c"])

    assert tracker.passage_calls, "embed_passages não foi chamado"
    assert not tracker.query_calls, "embed() não deveria ser chamado por embed_in_batches"


def test_embed_in_batches_fallback_default_implementation() -> None:
    """Para provedores sem embed_passages, embed_in_batches usa embed() via default."""
    from rag_rh.providers.fake import FakeEmbeddingProvider

    # FakeEmbeddingProvider herda embed_passages() → embed() da base
    embedder = FakeEmbeddingProvider()
    result = embed_in_batches(embedder, ["texto 1", "texto 2"])

    assert len(result) == 2
    assert all(isinstance(v, list) for v in result)
