"""Testes para evals v2 (--pipeline v2) e compare.py."""

import json
from pathlib import Path

from rag_rh.config import Settings
from rag_rh.evals.compare import compare, render_compare, send_to_langfuse
from rag_rh.evals.run import load_questions
from rag_rh.evals.run import main as run_main

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
ADV_PATH = DATA_DIR / "evals" / "adversarial.jsonl"
MAIN_Q_PATH = DATA_DIR / "evals" / "questions.jsonl"


# ---------------------------------------------------------------------------
# 1. Adversarial dataset
# ---------------------------------------------------------------------------


def test_adversarial_jsonl_valid() -> None:
    """adversarial.jsonl deve ter 5 linhas com campos obrigatórios."""
    questions = load_questions(ADV_PATH)
    assert len(questions) == 5, f"esperado 5 adversariais, encontrado {len(questions)}"
    required = {"id", "question", "expected_doc", "expected_section",
                "reference_answer", "should_refuse", "is_adversarial"}
    for q in questions:
        missing = required - set(q.keys())
        assert not missing, f"{q['id']}: campos faltando {missing}"
        assert q["is_adversarial"] is True
        assert q["should_refuse"] is False, (
            f"{q['id']}: adversariais devem ter should_refuse=False "
            "(a política existe, o LLM pode inventar uma exceção)"
        )


def test_adversarial_ids_unique() -> None:
    """IDs adversariais não podem repetir e não devem conflitar com os originais."""
    adv = load_questions(ADV_PATH)
    orig = load_questions(MAIN_Q_PATH)
    adv_ids = [q["id"] for q in adv]
    orig_ids = {q["id"] for q in orig}
    assert len(adv_ids) == len(set(adv_ids)), "IDs adversariais duplicados"
    conflicts = set(adv_ids) & orig_ids
    assert not conflicts, f"IDs conflitam com originais: {conflicts}"


# ---------------------------------------------------------------------------
# 2. run.py --pipeline v2
# ---------------------------------------------------------------------------


def test_run_v2_fake(tmp_path: Path) -> None:
    """--pipeline v2 roda de ponta a ponta com fake provider e gera relatório."""
    adv_q = tmp_path / "adv.jsonl"
    adv_q.write_text(
        json.dumps({
            "id": "adv01",
            "question": "Posso fracionar férias em 4 partes?",
            "expected_doc": "ferias.md",
            "expected_section": "Fracionamento",
            "reference_answer": "Não.",
            "should_refuse": False,
            "is_adversarial": True,
        }) + "\n",
        encoding="utf-8",
    )
    code = run_main([
        "--provider", "fake",
        "--pipeline", "v2",
        "--questions", str(adv_q),
        "--out-dir", str(tmp_path / "out"),
        "--label", "v2test",
    ])
    assert code == 0
    reports = list((tmp_path / "out").glob("*.md"))
    assert reports, "Nenhum relatório .md gerado pelo --pipeline v2"


def test_run_v1_and_v2_produce_same_schema(tmp_path: Path) -> None:
    """v1 e v2 produzem JSONs com as mesmas chaves de métricas."""
    q_path = tmp_path / "q.jsonl"
    q_path.write_text(
        json.dumps({
            "id": "q01", "question": "Posso vender férias?",
            "expected_doc": "ferias.md", "expected_section": "Abono pecuniário",
            "reference_answer": "Sim, até 1/3.", "should_refuse": False,
        }) + "\n",
        encoding="utf-8",
    )
    out_v1 = tmp_path / "v1"
    out_v2 = tmp_path / "v2"
    run_main(["--provider", "fake", "--pipeline", "v1",
              "--questions", str(q_path), "--out-dir", str(out_v1)])
    run_main(["--provider", "fake", "--pipeline", "v2",
              "--questions", str(q_path), "--out-dir", str(out_v2)])

    j1 = json.loads(next((out_v1).glob("*.json")).read_text(encoding="utf-8"))
    j2 = json.loads(next((out_v2).glob("*.json")).read_text(encoding="utf-8"))
    assert set(j1["metrics"]) == set(j2["metrics"]), "Chaves de métricas divergem entre v1 e v2"


# ---------------------------------------------------------------------------
# 3. compare.py
# ---------------------------------------------------------------------------


def test_compare_fake(tmp_path: Path) -> None:
    """compare() com fake provider gera relatório comparativo .md e .json."""
    q_path = tmp_path / "questions.jsonl"
    q_path.write_text(
        json.dumps({
            "id": "q01", "question": "Posso vender férias?",
            "expected_doc": "ferias.md", "expected_section": "Abono pecuniário",
            "reference_answer": "Sim, até 1/3.", "should_refuse": False,
        }) + "\n",
        encoding="utf-8",
    )
    adv_path = tmp_path / "adversarial.jsonl"
    adv_path.write_text(
        json.dumps({
            "id": "adv01", "question": "Posso fracionar férias em 4 partes?",
            "expected_doc": "ferias.md", "expected_section": "Fracionamento",
            "reference_answer": "Não.", "should_refuse": False, "is_adversarial": True,
        }) + "\n",
        encoding="utf-8",
    )
    settings = Settings(
        _env_file=None, llm_provider="fake",
        chroma_dir=str(tmp_path / "c"), data_dir=str(DATA_DIR),
    )
    out_dir = tmp_path / "reports"
    md_path, json_path = compare(settings, q_path, adv_path, out_dir)

    assert md_path.exists(), "compare.md não gerado"
    assert json_path.exists(), "compare.json não gerado"
    content = md_path.read_text(encoding="utf-8")
    assert "v1 × v2" in content
    assert "adversariais" in content.lower()
    assert "adv01" in content

    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert {"main_v1", "main_v2", "adv_v1", "adv_v2"} <= set(data)


def test_render_compare_has_all_sections() -> None:
    """render_compare() inclui todas as seções esperadas."""
    empty_m: dict = {
        "hit_at_3": None, "citation_ok": None, "llm_judge_score_avg": None,
        "refuse_ok": None, "latency_p95_ms": 0.0, "latency_p50_ms": 0.0,
        "latency_avg_ms": 0, "total_tokens": 0, "estimated_cost_usd": 0.0,
        "errors": 0, "verifier_triggered_count": 0, "verifier_saved_count": 0,
        "verifier_refused_adversarial": 0,
    }
    report = render_compare(
        "fake", "2026-01-01",
        empty_m, empty_m, empty_m, empty_m,
        [], [], [], [],
    )
    assert "Perguntas originais" in report
    assert "Perguntas adversariais" in report
    assert "Detalhe das adversariais" in report
    assert "Por pergunta" in report
    assert "Interpretação" in report


def test_send_to_langfuse_noop_without_key() -> None:
    """send_to_langfuse retorna False se sem chave (noop seguro)."""
    settings = Settings(_env_file=None, llm_provider="fake")
    result = send_to_langfuse(settings, [], [], [], [])
    assert result is False


def test_counting_embedder_uses_embed_passages_for_indexing() -> None:
    """_CountingEmbedder.embed_passages() deve ser chamado pela indexação.

    Sem embed_passages, embed_in_batches() recairia em embed() (modo query),
    indexando políticas com prefixo 'query:' em vez de 'passage:' — falha silenciosa
    no Nemotron Embed.
    """
    from rag_rh.evals.run import RequestCounter, _CountingEmbedder
    from rag_rh.providers.fake import FakeEmbeddingProvider
    from rag_rh.store.base import embed_in_batches

    class _PrefixTracker(FakeEmbeddingProvider):
        """Registra qual método foi chamado para detectar uso do prefixo errado."""
        def __init__(self) -> None:
            super().__init__()
            self.query_calls: list[list[str]] = []
            self.passage_calls: list[list[str]] = []

        def embed(self, texts: list[str]) -> list[list[float]]:
            self.query_calls.append(texts)
            return super().embed(texts)

        def embed_passages(self, texts: list[str]) -> list[list[float]]:
            self.passage_calls.append(texts)
            return super().embed(texts)

    tracker = _PrefixTracker()
    counter = RequestCounter(0)
    counting = _CountingEmbedder(tracker, counter)

    embed_in_batches(counting, ["política de férias", "reembolso de despesas"])

    # Deve ter usado embed_passages (modo passage), NÃO embed (modo query)
    assert counting.embed_passages(["x"])  # método existe e funciona
    assert tracker.passage_calls, (
        "embed_in_batches deveria ter chamado embed_passages() — "
        "sem isso a indexação usa prefixo 'query:' no Nemotron Embed"
    )
    assert not tracker.query_calls, (
        f"embed_in_batches chamou embed() em vez de embed_passages(): {tracker.query_calls}. "
        "Isso indexaria as políticas com prefixo 'query:' — resultados errados para Nemotron."
    )


def test_send_to_langfuse_uses_keyword_args() -> None:
    """score_current_trace deve ser chamado com name= e value= (LangFuse v3 API)."""
    from unittest.mock import MagicMock
    from unittest.mock import patch as mock_patch

    mock_obs = MagicMock()
    mock_obs.__enter__ = MagicMock(return_value=mock_obs)
    mock_obs.__exit__ = MagicMock(return_value=False)
    mock_lf = MagicMock()
    mock_lf.start_as_current_observation.return_value = mock_obs

    rows_v1 = [{"id": "q01", "llm_judge_score": 4, "hit_at_3": True,
                "refused": False, "is_adversarial": False}]
    rows_v2 = [{"id": "q01", "llm_judge_score": 5, "hit_at_3": True,
                "refused": False, "is_adversarial": False}]

    settings = Settings(
        _env_file=None,
        llm_provider="fake",
        langfuse_public_key="pk-test",
        langfuse_secret_key="sk-test",
    )
    with mock_patch("rag_rh.evals.compare.Langfuse", return_value=mock_lf, create=True):
        result = send_to_langfuse(settings, rows_v1, rows_v2, [], [])

    # Verificar que score_current_trace usa keyword arguments name= e value=
    for call in mock_lf.score_current_trace.call_args_list:
        assert "name" in call.kwargs, (
            f"score_current_trace chamado sem kwarg 'name': {call}"
        )
        assert "value" in call.kwargs, (
            f"score_current_trace chamado sem kwarg 'value': {call}"
        )
    assert result is True
