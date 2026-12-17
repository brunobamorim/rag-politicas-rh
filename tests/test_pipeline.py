"""Testes do pipeline RAG (FakeProvider + Chroma em tmp_path, sem rede)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from rag_rh.config import Settings
from rag_rh.ingest import chunk_all
from rag_rh.providers import FakeEmbeddingProvider, FakeLLMProvider
from rag_rh.rag import SYSTEM_PROMPT, RAGPipeline
from rag_rh.rag.pipeline import fix_citation_placeholder
from rag_rh.store import ChromaStore

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
IN_SCOPE = "Em quantas partes posso dividir minhas férias?"
OUT_OF_SCOPE = "Quem ganhou a Copa?"


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory) -> ChromaStore:
    """Store temporário com as 6 políticas indexadas."""
    store = ChromaStore(persist_dir=tmp_path_factory.mktemp("chroma"))
    store.index_chunks(chunk_all(DATA_DIR, 800, 100), FakeEmbeddingProvider())
    return store


def make_pipeline(store: ChromaStore, llm: object, **overrides: object) -> RAGPipeline:
    """Pipeline com config isolada do .env."""
    config = Settings(_env_file=None, llm_provider="fake", **overrides)
    return RAGPipeline(store=store, llm=llm, embedder=FakeEmbeddingProvider(), config=config)


def spy_llm() -> MagicMock:
    """Mock que delega ao FakeLLMProvider e registra as chamadas."""
    return MagicMock(wraps=FakeLLMProvider())


def test_prompt_contains_retrieved_excerpts(store: ChromaStore) -> None:
    """O prompt enviado ao LLM contém instruções, trechos recuperados e a pergunta."""
    llm = spy_llm()
    result = make_pipeline(store, llm, refuse_score=0.0, min_score=0.0).ask(IN_SCOPE)

    llm.generate.assert_called_once()
    messages = llm.generate.call_args.args[0]
    assert messages[0] == {"role": "system", "content": SYSTEM_PROMPT}
    prompt = "\n".join(m["content"] for m in messages)
    assert IN_SCOPE in prompt
    assert result["sources"]
    for source in result["sources"]:
        assert source["excerpt"] in prompt
        assert f"[{source['doc']} § {source['section']}]" in prompt


def test_system_prompt_rules() -> None:
    """Prompt de sistema traz as regras pedidas em português."""
    assert "Responda SOMENTE com base nos trechos abaixo." in SYSTEM_PROMPT
    assert "[ferias.md § Abono pecuniário]" in SYSTEM_PROMPT
    assert "não consta nas políticas" in SYSTEM_PROMPT


def test_fix_citation_placeholder_replaces_generic() -> None:
    """'[doc §' é substituído pelo nome real do arquivo top-1."""
    text = "Sim, é permitido [doc § Abono pecuniário] conforme a política."
    assert fix_citation_placeholder(text, "ferias.md") == (
        "Sim, é permitido [ferias.md § Abono pecuniário] conforme a política."
    )


def test_fix_citation_placeholder_idempotent() -> None:
    """Citações corretas (já com nome de arquivo) não são alteradas."""
    text = "Veja [ferias.md § Abono pecuniário] e [beneficios.md § Plano de saúde]."
    assert fix_citation_placeholder(text, "ferias.md") == text


def test_fix_citation_placeholder_multiple_occurrences() -> None:
    """Todas as ocorrências de '[doc §' são substituídas."""
    text = "Ponto 1 [doc § A], ponto 2 [doc § B]."
    assert fix_citation_placeholder(text, "licencas.md") == (
        "Ponto 1 [licencas.md § A], ponto 2 [licencas.md § B]."
    )


def test_answer_follows_contract(store: ChromaStore) -> None:
    """Resposta segue o contrato: sources com doc/section/excerpt/score, latência e tokens."""
    result = make_pipeline(store, FakeLLMProvider(), refuse_score=0.0, min_score=0.0, top_k=4).ask(
        IN_SCOPE
    )

    assert set(result) == {"answer", "refused", "sources", "latency_ms", "tokens"}
    assert result["refused"] is False
    assert result["answer"]
    assert 0 < len(result["sources"]) <= 4
    assert "ferias.md" in {s["doc"] for s in result["sources"]}
    for source in result["sources"]:
        assert set(source) == {"doc", "section", "excerpt", "score"}
        assert source["doc"].endswith(".md") and source["section"] and source["excerpt"]
        assert 0.0 <= source["score"] <= 1.0
    assert isinstance(result["latency_ms"], int) and result["latency_ms"] >= 0
    assert set(result["tokens"]) == {"prompt", "completion"}
    assert result["tokens"]["prompt"] > 0 and result["tokens"]["completion"] > 0


def test_sources_respect_min_score(store: ChromaStore) -> None:
    """Só entram fontes com score >= MIN_SCORE."""
    result = make_pipeline(store, FakeLLMProvider(), refuse_score=0.0, min_score=0.3, top_k=4).ask(
        "Qual o valor do auxílio-creche?"
    )
    assert result["sources"]
    assert all(s["score"] >= 0.3 for s in result["sources"])


def test_out_of_scope_with_refuse_score_1_refuses_without_llm(store: ChromaStore) -> None:
    """REFUSE_SCORE=1.0: top-1 abaixo do limiar, refused=True e o LLM não é chamado."""
    llm = spy_llm()
    result = make_pipeline(store, llm, refuse_score=1.0).ask(OUT_OF_SCOPE)

    llm.generate.assert_not_called()
    assert result["refused"] is True
    assert result["answer"] == ""
    assert result["sources"] == []
    assert result["tokens"] == {"prompt": 0, "completion": 0}


def test_copa_question_refused_with_default_thresholds(store: ChromaStore) -> None:
    """Com os limiares padrão (REFUSE 0.68, MIN 0.35), 'Quem ganhou a Copa?' é recusada."""
    llm = spy_llm()
    result = make_pipeline(store, llm).ask(OUT_OF_SCOPE)

    llm.generate.assert_not_called()
    assert result["refused"] is True


def top_score(store: ChromaStore, question: str) -> float:
    """Score do melhor trecho para a pergunta (embedding fake)."""
    vector = FakeEmbeddingProvider().embed([question])[0]
    return store.query(vector, top_k=1)[0][1]


def test_refuses_when_top_below_refuse_score_even_above_min_score(store: ChromaStore) -> None:
    """top-1 >= MIN_SCORE mas < REFUSE_SCORE → recusa, sem fontes e sem chamar o LLM."""
    top = top_score(store, IN_SCOPE)
    llm = spy_llm()
    pipeline = make_pipeline(store, llm, refuse_score=top + 0.01, min_score=top - 0.01)
    result = pipeline.ask(IN_SCOPE)

    llm.generate.assert_not_called()
    assert result["refused"] is True
    assert result["sources"] == []
    assert pipeline.retrieve(IN_SCOPE) == ([], True)


def test_not_refused_uses_all_chunks_above_min_score(store: ChromaStore) -> None:
    """top-1 >= REFUSE_SCORE → responde com TODOS os trechos >= MIN_SCORE (mesmo < REFUSE)."""
    top = top_score(store, IN_SCOPE)
    llm = spy_llm()
    result = make_pipeline(store, llm, refuse_score=top, min_score=0.0, top_k=4).ask(IN_SCOPE)

    llm.generate.assert_called_once()
    assert result["refused"] is False
    assert len(result["sources"]) == 4
    assert any(s["score"] < top for s in result["sources"])
    prompt = llm.generate.call_args.args[0][1]["content"]
    assert all(s["excerpt"] in prompt for s in result["sources"])


def test_generation_uses_temperature_zero(store: ChromaStore) -> None:
    """O pipeline gera com temperature=0 e o debug mostra o valor."""
    llm = spy_llm()
    result = make_pipeline(store, llm, refuse_score=0.0, min_score=0.0).ask(IN_SCOPE, debug=True)

    assert llm.generate.call_args.kwargs == {"temperature": 0.0}
    assert result["debug"]["params"]["temperature"] == 0.0
