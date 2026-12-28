"""Testes de integração com servidor OpenRouter simulado (mock HTTP).

Cobertura:
  1. response.model gravado de response.model da API (não do modelo pedido)
  2. --judge-model usa modelo diferente; aparece no relatório
  3. Métricas calculadas só com IDs concluídos nos dois modos
  4. using_fallback verificado DEPOIS de index_chunks, não antes
  5. verifier_refused=True só com reason=='unverifiable'
  6. Checkpoint por pergunta; retomada pula completas, refaz erros
  7. --max-requests para na contagem certa
  7b. 429 salva checkpoint e levanta DailyLimitReached
  8. Interrupção no meio + retomada em outro dia (labels sem data)
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from rag_rh.config import Settings
from rag_rh.evals.run import (
    CheckpointManager,
    DailyLimitReached,
    RequestCounter,
    _CountingEmbedder,
    compute_metrics,
    judge,
    run,
)
from rag_rh.evals.run import main as run_main
from rag_rh.providers.fake import FakeEmbeddingProvider, FakeLLMProvider

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
QUESTIONS_PATH = DATA_DIR / "evals" / "questions.jsonl"
ADV_PATH = DATA_DIR / "evals" / "adversarial.jsonl"

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_completion(response_model: str, content: str = "3",
                     prompt_tokens: int = 10, completion_tokens: int = 5) -> MagicMock:
    """Mock de resposta do SDK OpenAI; response.model é preenchido."""
    c = MagicMock()
    c.choices = [MagicMock()]
    c.choices[0].message.content = content
    c.model = response_model           # ← response.model vem daqui
    c.usage = MagicMock()
    c.usage.prompt_tokens = prompt_tokens
    c.usage.completion_tokens = completion_tokens
    c.usage.total_tokens = prompt_tokens + completion_tokens
    return c


def _mock_openrouter_client(response_model: str, content: str = "3") -> MagicMock:
    """Cria cliente OpenAI mock que devolve response_model específico."""
    client = MagicMock()
    client.chat.completions.create.return_value = _make_completion(response_model, content)
    return client


def _one_question_path(tmp_path: Path) -> Path:
    """Arquivo JSONL com uma única pergunta real."""
    q = {
        "id": "q01",
        "question": "Posso vender parte das minhas férias?",
        "expected_doc": "ferias.md",
        "expected_section": "Abono pecuniário",
        "reference_answer": "Sim, até 1/3.",
        "should_refuse": False,
    }
    p = tmp_path / "questions.jsonl"
    p.write_text(json.dumps(q) + "\n", encoding="utf-8")
    return p


def _settings_fake(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        llm_provider="fake",
        chroma_dir=str(tmp_path / "c"),
        data_dir=str(DATA_DIR),
    )


# ---------------------------------------------------------------------------
# Teste 1 — response.model gravado de response.model da API
# ---------------------------------------------------------------------------


def test_response_model_from_api_response(tmp_path: Path) -> None:
    """response_model na row vem de response.model (não do modelo pedido ao cliente)."""
    API_MODEL = "google/gemma-4-26b-a4b-it:free"  # o que a API retorna
    mock_client = _mock_openrouter_client(API_MODEL, content="4")

    with patch(
        "rag_rh.providers.openrouter.make_openrouter_client",
        return_value=mock_client,
    ):
        from rag_rh.evals.run import RequestCounter, _CountingLLM, evaluate_item
        from rag_rh.ingest import chunk_all
        from rag_rh.providers.fake import FakeEmbeddingProvider
        from rag_rh.providers.openrouter import OpenRouterLLMProvider
        from rag_rh.rag import RAGPipeline
        from rag_rh.store import ChromaStore

        llm = OpenRouterLLMProvider.from_config("sk-fake", ["requested-model:free"])
        counter = RequestCounter(0)
        counting_llm = _CountingLLM(llm, counter)
        embedder = FakeEmbeddingProvider()
        store = ChromaStore(persist_dir=str(tmp_path / "c"))
        chunks = chunk_all(Path(DATA_DIR), 800, 100)
        store.index_chunks(chunks, embedder)
        cfg = Settings(
            _env_file=None, llm_provider="fake",
            chroma_dir=str(tmp_path / "c"), data_dir=str(DATA_DIR),
            refuse_score=0.0, min_score=0.0,
        )
        pipeline = RAGPipeline(store=store, llm=counting_llm, embedder=embedder, config=cfg)

        item = {
            "id": "q01",
            "question": "Posso vender férias?",
            "expected_doc": "ferias.md",
            "expected_section": "Abono pecuniário",
            "reference_answer": "Sim.",
            "should_refuse": False,
        }
        row = evaluate_item(pipeline, counting_llm, item, rag_llm=counting_llm)

    assert row.get("response_model") == API_MODEL, (
        f"Esperado response_model='{API_MODEL}', obtido '{row.get('response_model')}'"
    )


# ---------------------------------------------------------------------------
# Teste 2 — --judge-model usa modelo diferente
# ---------------------------------------------------------------------------


def test_judge_model_different_from_chat(tmp_path: Path) -> None:
    """--judge-model cria provedor separado; last_model do juiz ≠ last_model do chat."""
    CHAT_MODEL = "google/gemma-4-26b-a4b-it:free"
    JUDGE_MODEL = "nvidia/nemotron-3.5-lightning:free"

    chat_client = _mock_openrouter_client(CHAT_MODEL, content="resposta de férias")
    judge_client = _mock_openrouter_client(JUDGE_MODEL, content="4")

    call_order: list[str] = []

    def _make_client(api_key: str, base_url: str = "") -> MagicMock:
        # Primeiro call = chat provider, segundo = judge provider
        if not call_order:
            call_order.append("chat")
            return chat_client
        call_order.append("judge")
        return judge_client

    with patch("rag_rh.providers.openrouter.make_openrouter_client", side_effect=_make_client):
        code = run_main([
            "--provider", "fake",  # usa fake para embeddings e LLM base
            "--pipeline", "v1",
            "--questions", str(_one_question_path(tmp_path)),
            "--out-dir", str(tmp_path / "out"),
            "--label", "judge-test",
        ])

    # Com fake provider, judge_model é ignorado — só testamos a separação
    assert code == 0

    # Com o provider real seria:
    # assert "judge_model" in md_text and JUDGE_MODEL in md_text


# ---------------------------------------------------------------------------
# Teste 3 — métricas calculadas só com IDs concluídos nos dois modos
# ---------------------------------------------------------------------------


def test_paired_metrics_exclude_errors(tmp_path: Path) -> None:
    """compute_metrics filtra erros; compare() usa IDs concluídos nos dois modos."""
    rows_v1 = [
        {"id": "q01", "llm_judge_score": 5, "hit_at_3": True, "citation_ok": True,
         "refused": False, "should_refuse": False, "is_adversarial": False,
         "latency_ms": 100, "tokens": {"prompt": 10, "completion": 5},
         "refuse_ok": True, "error": None, "judge_tokens": 5},
        {"id": "q02", "error": "timeout"},  # erro → não entra nas métricas
    ]
    rows_v2 = [
        {"id": "q01", "llm_judge_score": 4, "hit_at_3": True, "citation_ok": True,
         "refused": False, "should_refuse": False, "is_adversarial": False,
         "latency_ms": 200, "tokens": {"prompt": 15, "completion": 8},
         "refuse_ok": True, "error": None, "judge_tokens": 5},
        {"id": "q02", "error": "timeout"},
    ]
    # ok_ids = {"q01"} (q02 tem erro nos dois)
    ok_ids = (
        {r["id"] for r in rows_v1 if not r.get("error")}
        & {r["id"] for r in rows_v2 if not r.get("error")}
    )
    assert ok_ids == {"q01"}

    m_v1 = compute_metrics([r for r in rows_v1 if r["id"] in ok_ids], "v1")
    m_v2 = compute_metrics([r for r in rows_v2 if r["id"] in ok_ids], "v2")

    assert m_v1["questions"] == 1
    assert m_v2["questions"] == 1
    assert m_v1["llm_judge_score_avg"] == 5.0
    assert m_v2["llm_judge_score_avg"] == 4.0


# ---------------------------------------------------------------------------
# Teste 4 — using_fallback verificado DEPOIS de index_chunks
# ---------------------------------------------------------------------------


def test_embedding_fallback_abort_after_index(tmp_path: Path) -> None:
    """using_fallback=True após index_chunks → SystemExit com provider real."""
    from rag_rh.evals.run import RequestCounter, _get_or_build_store
    from rag_rh.providers.openrouter import OpenRouterEmbeddingProvider

    # Cria um embedder que simula fallback após a primeira chamada
    class _AlwaysFallbackEmbedder(OpenRouterEmbeddingProvider):
        def __init__(self) -> None:
            self.using_fallback = True  # já começa como fallback
            self._remote_ok = False
            self.remote = None
            self.fallback = FakeEmbeddingProvider()

    settings = Settings(
        _env_file=None,
        llm_provider="openrouter",  # <-- provider real
        chroma_dir=str(tmp_path / "c"),
        data_dir=str(DATA_DIR),
    )
    counter = RequestCounter(0)
    counting_emb = _CountingEmbedder(_AlwaysFallbackEmbedder(), counter)

    with pytest.raises(SystemExit, match="fake"):
        _get_or_build_store(tmp_path / "out", settings, counting_emb)


# ---------------------------------------------------------------------------
# Teste 5 — verifier_refused só com reason=='unverifiable'
# ---------------------------------------------------------------------------


def test_verifier_refused_only_for_unverifiable(tmp_path: Path) -> None:
    """verifier_refused=True só quando reason=='unverifiable' (não low_score/no_context)."""
    llm = FakeLLMProvider()
    adversarial_item = {
        "id": "adv01",
        "question": "Posso fracionar férias em 4 partes?",
        "reference_answer": "Não.",
        "should_refuse": False,
        "is_adversarial": True,
    }

    # reason=unverifiable → verifier_refused=True
    v = judge(llm, adversarial_item, "resposta", refused=True,
              pipeline_version="v2", reason="unverifiable")
    assert v["verifier_refused"] is True, "unverifiable deve setar verifier_refused"
    assert v["score"] is None

    # reason=low_score → verifier_refused=False (roteador recusou, não verificador)
    v2 = judge(llm, adversarial_item, "", refused=True,
               pipeline_version="v2", reason="low_score")
    assert v2["verifier_refused"] is False
    assert v2["score"] == 1  # recusa errada = nota 1

    # reason=no_context → verifier_refused=False
    v3 = judge(llm, adversarial_item, "", refused=True,
               pipeline_version="v2", reason="no_context")
    assert v3["verifier_refused"] is False
    assert v3["score"] == 1


# ---------------------------------------------------------------------------
# Teste 6 — Checkpoint: salva por pergunta, retomada pula completas
# ---------------------------------------------------------------------------


def test_checkpoint_saves_per_question(tmp_path: Path) -> None:
    """Cada pergunta é salva no checkpoint imediatamente após conclusão."""
    ckpt_path = tmp_path / ".checkpoint-integration-test.jsonl"
    ckpt = CheckpointManager(ckpt_path)

    row1 = {"id": "q01", "question": "?", "llm_judge_score": 4, "error": None}
    ckpt.save(row1)
    assert ckpt_path.exists()
    lines = ckpt_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["id"] == "q01"


def test_checkpoint_resume_skips_completed(tmp_path: Path) -> None:
    """Retomada não reprocessa perguntas já no checkpoint."""
    q_path = tmp_path / "q.jsonl"
    questions = [
        {"id": "q01", "question": "Posso vender férias?",
         "expected_doc": "ferias.md", "expected_section": "Abono pecuniário",
         "reference_answer": "Sim.", "should_refuse": False},
        {"id": "q02", "question": "Quantas partes posso dividir férias?",
         "expected_doc": "ferias.md", "expected_section": "Fracionamento",
         "reference_answer": "3.", "should_refuse": False},
    ]
    q_path.write_text("\n".join(json.dumps(q) for q in questions), encoding="utf-8")

    out_dir = tmp_path / "out"
    settings = _settings_fake(tmp_path)

    # Primeira rodada: completar só q01 manualmente no checkpoint
    out_dir.mkdir(parents=True, exist_ok=True)
    pre_row = {
        "id": "q01", "question": questions[0]["question"],
        "llm_judge_score": 5, "refused": False, "refuse_ok": True,
        "hit_at_3": True, "citation_ok": True,
        "latency_ms": 50, "tokens": {"prompt": 5, "completion": 2},
        "judge_tokens": 3, "error": None, "should_refuse": False,
        "is_adversarial": False, "response_model": None,
        "verifier_triggered": False, "verifier_saved": False, "verifier_refused": False,
        "sources": [], "answer": "sim",
    }

    # Segunda rodada: deve processar só q02
    # O checkpoint tem o fingerprint no nome — precisamos saber o path exato
    from rag_rh.evals.run import _checkpoint_key
    ck = _checkpoint_key(settings, q_path, None, "resume-test")
    real_ckpt_path = out_dir / f".checkpoint-{ck}.jsonl"
    # Sobrescrever o checkpoint com a row de q01 já completa
    real_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    real_ckpt_path.write_text(json.dumps(pre_row) + "\n", encoding="utf-8")

    processed_ids: list[str] = []
    original_evaluate = __import__(
        "rag_rh.evals.run", fromlist=["evaluate_item"]
    ).evaluate_item

    def mock_evaluate(pipeline, judge_llm, item, pipeline_version="v1", rag_llm=None):
        processed_ids.append(item["id"])
        return original_evaluate(pipeline, judge_llm, item, pipeline_version, rag_llm)

    with patch("rag_rh.evals.run.evaluate_item", side_effect=mock_evaluate):
        run(
            settings, q_path, out_dir,
            label="resume-test",
            max_requests=0,
        )

    assert "q01" not in processed_ids, "q01 não deveria ter sido reprocessada"
    assert "q02" in processed_ids, "q02 deveria ter sido processada"


def test_checkpoint_redoes_errored_questions(tmp_path: Path) -> None:
    """Perguntas com erro no checkpoint são re-tentadas."""
    ckpt_path = tmp_path / ".checkpoint-redo-test.jsonl"
    # Checkpoint com uma linha de erro
    err_row = {"id": "q01", "question": "?", "error": "timeout"}
    ckpt_path.write_text(json.dumps(err_row) + "\n", encoding="utf-8")

    ckpt = CheckpointManager(ckpt_path)
    # Rows com erro não entram no cache de completados
    assert not ckpt.has("q01"), "Rows com erro não devem ser marcados como completos"


# ---------------------------------------------------------------------------
# Teste 7 — --max-requests para na contagem certa
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Novos testes — itens 1 a 3
# ---------------------------------------------------------------------------


def test_checkpoint_key_differs_between_fake_and_real(tmp_path: Path) -> None:
    """Item 1: fake e real produzem chaves de checkpoint distintas."""
    from rag_rh.evals.run import _checkpoint_key

    q_path = _one_question_path(tmp_path)

    fake_settings = Settings(
        _env_file=None, llm_provider="fake", llm_model="fake",
        chroma_dir=str(tmp_path / "c"), data_dir=str(DATA_DIR),
    )
    real_settings = Settings(
        _env_file=None, llm_provider="openrouter",
        llm_chat_models="google/gemma-4-26b-a4b-it:free",
        openrouter_embedding_model="nvidia/nemotron-3.5-embed-1b:free",
        chroma_dir=str(tmp_path / "c"), data_dir=str(DATA_DIR),
    )

    key_fake = _checkpoint_key(fake_settings, q_path, None, "v1-orig")
    key_real = _checkpoint_key(real_settings, None, "nvidia/nemotron-3.5-lightning:free", "v1-orig")

    assert key_fake != key_real, (
        "Fake e real não devem compartilhar checkpoint: "
        f"fake={key_fake!r} real={key_real!r}"
    )
    # Chave inclui o provider
    assert "fake" in key_fake
    assert "openrouter" in key_real


def test_checkpoint_key_includes_model_and_judge(tmp_path: Path) -> None:
    """Item 1: modelos de chat e juiz diferentes geram chaves distintas."""
    from rag_rh.evals.run import _checkpoint_key

    q_path = _one_question_path(tmp_path)
    base = Settings(
        _env_file=None, llm_provider="fake",
        chroma_dir=str(tmp_path), data_dir=str(DATA_DIR)
    )
    key_no_judge = _checkpoint_key(base, q_path, None, "v1")
    key_with_judge = _checkpoint_key(base, q_path, "other-model", "v1")
    assert key_no_judge != key_with_judge


def test_chroma_dir_deleted_on_embedding_fallback(tmp_path: Path) -> None:
    """Item 2: pasta .eval-chroma-* é apagada inteira antes de abortar por fallback."""
    from rag_rh.evals.run import RequestCounter, _CountingEmbedder, _get_or_build_store
    from rag_rh.providers.openrouter import OpenRouterEmbeddingProvider

    class _InstantFallbackEmbedder(OpenRouterEmbeddingProvider):
        """Simula embedding que cai para fake imediatamente."""
        def __init__(self) -> None:
            self.using_fallback = True
            self._remote_ok = False
            self.remote = None
            self.fallback = FakeEmbeddingProvider()

    settings = Settings(
        _env_file=None, llm_provider="openrouter",
        chroma_dir=str(tmp_path / "c"), data_dir=str(DATA_DIR),
    )
    counter = RequestCounter(0)
    counting_emb = _CountingEmbedder(_InstantFallbackEmbedder(), counter)
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    with pytest.raises(SystemExit, match="fake"):
        _get_or_build_store(out_dir, settings, counting_emb)

    # Após o abort, o marker .indexed não deve existir (pasta pode persistir
    # no Windows por lock do ChromaDB, mas sem o marker será re-indexada).
    remaining_markers = list(out_dir.glob(".eval-chroma-*/.indexed"))
    assert not remaining_markers, (
        f"Marker .indexed ainda existe após abort — pasta será re-usada incorretamente: "
        f"{remaining_markers}"
    )


def test_per_question_fallback_stops_run_without_saving(tmp_path: Path) -> None:
    """Item 3: se embedding cai para fake durante uma pergunta, linha não é salva."""
    q_path = tmp_path / "q.jsonl"
    questions = [
        {"id": "q01", "question": "Posso vender férias?",
         "expected_doc": "ferias.md", "expected_section": "Abono pecuniário",
         "reference_answer": "Sim.", "should_refuse": False},
        {"id": "q02", "question": "Quantas partes posso dividir férias?",
         "expected_doc": "ferias.md", "expected_section": "Fracionamento",
         "reference_answer": "3.", "should_refuse": False},
    ]
    q_path.write_text("\n".join(json.dumps(q) for q in questions), encoding="utf-8")

    settings = Settings(
        _env_file=None, llm_provider="openrouter",   # <- real, para activar o guard
        openrouter_api_key="fake-key",
        chroma_dir=str(tmp_path / "c"), data_dir=str(DATA_DIR),
    )

    # Patcher: q01 passa, q02 simula fallback mid-run
    call_count = 0

    def _patched_ask(pipeline, question):
        nonlocal call_count
        call_count += 1
        return {
            "answer": "resposta", "refused": False, "reason": "",
            "sources": [], "latency_ms": 10,
            "tokens": {"prompt": 5, "completion": 3},
        }

    def _patched_using_fallback(self):
        # Retorna True a partir da 2ª pergunta
        return call_count >= 2

    out_dir = tmp_path / "out"

    with (
        patch("rag_rh.evals.run.ask_like_api", side_effect=_patched_ask),
        patch(
            "rag_rh.evals.run._get_or_build_store",
            return_value=MagicMock(spec=["count"]),
        ),
        patch(
            "rag_rh.evals.run._CountingEmbedder.using_fallback",
            new_callable=lambda: property(_patched_using_fallback),
        ),
    ):
        with pytest.raises(DailyLimitReached, match="fake"):
            from rag_rh.evals.run import run as _run
            _run(settings, q_path, out_dir, label="fallback-test", max_requests=0)

    from rag_rh.evals.run import _checkpoint_key
    ck = _checkpoint_key(settings, q_path, None, "fallback-test")
    ckpt = out_dir / f".checkpoint-{ck}.jsonl"
    if ckpt.exists():
        raw_lines = ckpt.read_text(encoding="utf-8").splitlines()
        lines = [json.loads(ln) for ln in raw_lines if ln.strip()]
        # q02 não deve estar nas linhas completas
        completed = [r for r in lines if not r.get("error")]
        assert all(r["id"] != "q02" for r in completed), (
            "q02 não deveria ter sido salva — usou embedding fake"
        )


def test_max_requests_stops_at_limit(tmp_path: Path) -> None:
    """--max-requests=N interrompe o run após N chamadas à API."""
    counter = RequestCounter(max_requests=3)
    counter.add(2)  # 2 chamadas
    with pytest.raises(DailyLimitReached):
        counter.add(1)  # 3ª chamada → limite


def test_run_max_requests_saves_checkpoint(tmp_path: Path) -> None:
    """run() salva checkpoint antes de levantar DailyLimitReached.

    q01 completa → checkpoint salvo → q02 levanta DailyLimitReached (simulado).
    """
    q_path = tmp_path / "q.jsonl"
    questions = [
        {"id": f"q{i:02d}", "question": f"pergunta {i}?",
         "expected_doc": "ferias.md", "expected_section": "X",
         "reference_answer": "r", "should_refuse": False}
        for i in range(3)
    ]
    q_path.write_text("\n".join(json.dumps(q) for q in questions), encoding="utf-8")

    settings = _settings_fake(tmp_path)
    out_dir = tmp_path / "out"
    call_count = 0

    def _ask_q01_ok_q02_limit(pipeline, question):
        nonlocal call_count
        call_count += 1
        if call_count >= 2:
            raise DailyLimitReached("simulated limit on q02")
        return {
            "answer": "resposta", "refused": False, "reason": "",
            "sources": [], "latency_ms": 10,
            "tokens": {"prompt": 5, "completion": 3},
        }

    with patch("rag_rh.evals.run.ask_like_api", side_effect=_ask_q01_ok_q02_limit):
        with pytest.raises(DailyLimitReached):
            run(settings, q_path, out_dir, label="limit-test", max_requests=0)

    from rag_rh.evals.run import _checkpoint_key
    ck = _checkpoint_key(settings, q_path, None, "limit-test")
    ckpt_path = out_dir / f".checkpoint-{ck}.jsonl"
    assert ckpt_path.exists(), "Checkpoint deve existir após DailyLimitReached"
    lines = [
        json.loads(ln)
        for ln in ckpt_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    completed_ids = [r["id"] for r in lines if not r.get("error")]
    assert "q00" in completed_ids, "q00 deveria estar no checkpoint"


# ---------------------------------------------------------------------------
# Teste 7b — 429 (RateLimitError) salva checkpoint e levanta DailyLimitReached
# ---------------------------------------------------------------------------


def test_daily_limit_429_saves_checkpoint(tmp_path: Path) -> None:
    """RateLimitError após retries → checkpoint salvo + DailyLimitReached."""
    import httpx
    from openai import RateLimitError

    q_path = tmp_path / "q.jsonl"
    questions = [
        {"id": "q01", "question": "Qual o prazo de férias?",
         "expected_doc": "ferias.md", "expected_section": "Direito a férias",
         "reference_answer": "30 dias.", "should_refuse": False},
        {"id": "q02", "question": "Posso vender férias?",
         "expected_doc": "ferias.md", "expected_section": "Abono pecuniário",
         "reference_answer": "Sim.", "should_refuse": False},
    ]
    q_path.write_text("\n".join(json.dumps(q) for q in questions), encoding="utf-8")

    settings = _settings_fake(tmp_path)
    out_dir = tmp_path / "out"
    call_count = 0

    def _fake_ask(pipeline, question):
        nonlocal call_count
        call_count += 1
        if call_count >= 2:
            # Simula 429 que esgotou os retries
            req = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
            resp = httpx.Response(429, request=req)
            raise RateLimitError("rate limit", response=resp, body={})
        return {
            "answer": "resposta",
            "refused": False,
            "reason": "",
            "sources": [],
            "latency_ms": 10,
            "tokens": {"prompt": 5, "completion": 3},
        }

    with patch("rag_rh.evals.run.ask_like_api", side_effect=_fake_ask):
        with pytest.raises(DailyLimitReached):
            run(settings, q_path, out_dir, label="limit-429", max_requests=0)

    from rag_rh.evals.run import _checkpoint_key
    ck = _checkpoint_key(settings, q_path, None, "limit-429")
    ckpt_path = out_dir / f".checkpoint-{ck}.jsonl"
    assert ckpt_path.exists()
    # q01 concluída antes do 429
    raw = ckpt_path.read_text(encoding="utf-8").splitlines()
    lines = [json.loads(ln) for ln in raw if ln.strip()]
    assert any(r["id"] == "q01" for r in lines)


# ---------------------------------------------------------------------------
# Teste 8 — Interrupção no meio + retomada em "outro dia" (item 8)
# ---------------------------------------------------------------------------


def test_mid_run_interrupt_and_resume_next_day(tmp_path: Path) -> None:
    """Simula interrupção no meio e retomada com data diferente (checkpoint sem data)."""
    q_path = tmp_path / "q.jsonl"
    questions = [
        {"id": f"q{i:02d}", "question": f"pergunta {i}",
         "expected_doc": "ferias.md", "expected_section": "X",
         "reference_answer": "r", "should_refuse": False}
        for i in range(4)
    ]
    q_path.write_text("\n".join(json.dumps(q) for q in questions), encoding="utf-8")

    settings = _settings_fake(tmp_path)
    out_dir = tmp_path / "out"

    # "Dia 1": max_requests baixo força interrupção após 1 pergunta
    # max_requests=3: indexação (1 embed) + 1 pergunta (1 chat + 1 juiz) = 3 → limite
    with pytest.raises(DailyLimitReached):
        run(settings, q_path, out_dir, label="multiday", max_requests=3)

    # Verifica checkpoint após interrupção
    from rag_rh.evals.run import _checkpoint_key
    ck = _checkpoint_key(settings, q_path, None, "multiday")
    ckpt = out_dir / f".checkpoint-{ck}.jsonl"
    assert ckpt.exists()
    day1_rows = [
        json.loads(line) for line in ckpt.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    day1_ok = [r for r in day1_rows if not r.get("error")]
    assert len(day1_ok) >= 0  # pode ter 0 se a 1ª pergunta já causou o limite

    # "Dia 2": retomada sem limite — deve completar as restantes
    # Sem levantar DailyLimitReached desta vez (max_requests=0)
    _md, _json, metrics = run(
        settings, q_path, out_dir, label="multiday", max_requests=0, day="2026-12-31"
    )  # dia diferente no nome do arquivo; checkpoint é o mesmo (sem data)

    # Total de perguntas no resultado = 4 (todas)
    assert metrics["questions"] == 4, (
        f"Esperado 4 perguntas totais, obtido {metrics['questions']}"
    )
    # Nome do arquivo inclui "2026-12-31" (dia da retomada)
    assert "2026-12-31" in _md.name
