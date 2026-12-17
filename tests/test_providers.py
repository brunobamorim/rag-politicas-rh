"""Testes dos provedores (só fakes e construção de clientes, sem rede)."""

import math
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from rag_rh.config import Settings
from rag_rh.providers import (
    AzureLLMProvider,
    FakeEmbeddingProvider,
    FakeLLMProvider,
    OpenAICompatLLMProvider,
    get_providers,
)


def _cosine(a: list[float], b: list[float]) -> float:
    """Similaridade de cosseno."""
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def test_fake_embedding_is_deterministic() -> None:
    """Mesma entrada gera o mesmo vetor, inclusive entre instâncias."""
    text = "Política de férias da Nortec"
    v1 = FakeEmbeddingProvider().embed([text])[0]
    v2 = FakeEmbeddingProvider().embed([text])[0]
    assert v1 == v2


def test_fake_embedding_fixed_dim_and_normalized() -> None:
    """Vetores têm dimensão fixa e norma 1."""
    vectors = FakeEmbeddingProvider(dim=128).embed(["um texto", "outro texto maior aqui"])
    assert all(len(v) == 128 for v in vectors)
    assert all(math.isclose(math.sqrt(sum(x * x for x in v)), 1.0) for v in vectors)


def test_fake_embedding_similar_texts_are_closer() -> None:
    """Frases com palavras em comum têm cosseno maior que frases sem relação."""
    a, b, c = FakeEmbeddingProvider().embed(
        [
            "quantos dias de férias o funcionário tem por ano",
            "o funcionário tem direito a trinta dias de férias",
            "reembolso de despesas com táxi em viagem",
        ]
    )
    assert _cosine(a, b) > _cosine(a, c)


def test_fake_embedding_empty_text_is_zero_vector() -> None:
    """Texto vazio não quebra e devolve vetor nulo."""
    assert FakeEmbeddingProvider(dim=8).embed([""]) == [[0.0] * 8]


def test_fake_llm_cites_excerpts_deterministically() -> None:
    """A resposta cita o conteúdo recebido e é sempre a mesma."""
    messages = [
        {"role": "system", "content": "Você é um assistente de RH."},
        {"role": "user", "content": "Trecho: férias de 30 dias. Pergunta: quantos dias?"},
    ]
    llm = FakeLLMProvider()
    text1, usage1 = llm.generate(messages)
    text2, usage2 = llm.generate(messages)
    assert (text1, usage1) == (text2, usage2)
    assert "férias de 30 dias" in text1
    assert "assistente de RH" not in text1
    assert usage1["total_tokens"] == usage1["prompt_tokens"] + usage1["completion_tokens"]


def test_factory_fake_by_default() -> None:
    """LLM_PROVIDER=fake devolve os fakes."""
    llm, emb = get_providers(Settings(_env_file=None, llm_provider="fake"))
    assert isinstance(llm, FakeLLMProvider)
    assert isinstance(emb, FakeEmbeddingProvider)


def test_openai_compat_generate_usage_none() -> None:
    """generate() não quebra quando response.usage é None (Ollama / streaming)."""
    fake_response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="resposta ok"))],
        usage=None,
    )
    client = MagicMock()
    client.chat.completions.create.return_value = fake_response

    provider = OpenAICompatLLMProvider(client=client, model="modelo-x")
    text, usage = provider.generate([{"role": "user", "content": "oi"}])

    assert text == "resposta ok"
    assert usage == {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


@pytest.mark.parametrize(
    ("provider", "expected"),
    [("openai", OpenAICompatLLMProvider), ("azure", AzureLLMProvider)],
)
def test_factory_builds_real_clients_without_network(provider: str, expected: type) -> None:
    """Construir os clientes reais não faz chamadas de rede (chave fictícia)."""
    settings = Settings(
        _env_file=None,
        llm_provider=provider,
        llm_api_key="dummy-key",
        llm_model="modelo-x",
        llm_base_url="http://localhost:1/v1",
        azure_openai_endpoint="https://exemplo.invalid",
        azure_openai_api_version="2024-06-01",
    )
    llm, _ = get_providers(settings)
    assert isinstance(llm, expected)
    assert llm.model == "modelo-x"


@pytest.mark.parametrize(("temperature", "expected"), [(0.0, {"temperature": 0.0}), (None, {})])
def test_openai_compat_generate_temperature(temperature: float | None, expected: dict) -> None:
    """temperature é repassada ao create; None omite o parâmetro."""
    client = MagicMock()
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))], usage=None
    )
    provider = OpenAICompatLLMProvider(client=client, model="modelo-x")
    provider.generate([{"role": "user", "content": "oi"}], temperature=temperature)

    kwargs = client.chat.completions.create.call_args.kwargs
    assert {k: v for k, v in kwargs.items() if k == "temperature"} == expected
    assert kwargs["model"] == "modelo-x"


def test_fake_generate_ignores_temperature() -> None:
    """O fake aceita temperature e devolve o mesmo texto."""
    llm = FakeLLMProvider()
    messages = [{"role": "user", "content": "oi"}]
    assert llm.generate(messages, temperature=0.0) == llm.generate(messages)
