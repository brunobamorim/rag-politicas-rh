"""Testes dos evals: métricas, retry e execução ponta a ponta com o provedor fake."""

import json
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest
from openai import RateLimitError

import rag_rh.evals.run as run_module
from rag_rh.config import Settings
from rag_rh.evals.run import (
    citation_ok,
    compute_metrics,
    hit_at_k,
    judge,
    main,
    parse_judge_score,
    percentile,
    safe_name,
    with_retry,
)
from rag_rh.providers import get_providers

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def _rate_limit() -> RateLimitError:
    """RateLimitError (429) sem rede."""
    response = httpx.Response(429, request=httpx.Request("POST", "http://x"))
    return RateLimitError("429", response=response, body=None)


def test_with_retry_recovers_after_429() -> None:
    """429 → espera RETRY_WAIT_S e tenta de novo."""
    from rag_rh.evals.run import MAX_ATTEMPTS, RETRY_WAIT_S

    calls: list[int] = []
    waits: list[float] = []

    def flaky() -> str:
        calls.append(1)
        if len(calls) < MAX_ATTEMPTS:
            raise _rate_limit()
        return "ok"

    assert with_retry(flaky, sleep=waits.append) == "ok"
    assert len(calls) == MAX_ATTEMPTS and waits == [RETRY_WAIT_S] * (MAX_ATTEMPTS - 1)


def test_with_retry_gives_up_after_3_attempts() -> None:
    """Na MAX_ATTEMPTS-ésima falha propaga o erro."""
    from rag_rh.evals.run import MAX_ATTEMPTS

    calls: list[int] = []

    def always_429() -> str:
        calls.append(1)
        raise _rate_limit()

    with pytest.raises(RateLimitError):
        with_retry(always_429, sleep=lambda _: None)
    assert len(calls) == MAX_ATTEMPTS


def test_with_retry_does_not_retry_other_errors() -> None:
    """Erro não transitório não é repetido."""
    calls: list[int] = []

    def broken() -> str:
        calls.append(1)
        raise ValueError("x")

    with pytest.raises(ValueError):
        with_retry(broken, sleep=lambda _: None)
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("text", "expected"), [("4", 4), ("Nota: 5.", 5), (" 1\n", 1), ("sem nota", None)]
)
def test_parse_judge_score(text: str, expected: int | None) -> None:
    """Extrai a nota de 1 a 5."""
    assert parse_judge_score(text) == expected


def test_hit_at_k_and_citation() -> None:
    """hit@3 olha só os 3 primeiros com score > 0; citação ignora maiúsculas."""
    sources = [{"doc": d, "score": 0.5} for d in ("a.md", "b.md", "c.md", "ferias.md")]
    assert hit_at_k(sources, "c.md") is True
    assert hit_at_k(sources, "ferias.md") is False
    assert hit_at_k([{"doc": "a.md", "score": 0.0}], "a.md") is False
    assert citation_ok("Veja [ferias.md § FRACIONAMENTO].", "Fracionamento") is True
    assert citation_ok("qualquer", None) is False


def test_percentile_nearest_rank() -> None:
    """p95 de 1..20 é 19; lista vazia é 0."""
    assert percentile([float(v) for v in range(1, 21)], 95) == 19.0
    assert percentile([], 95) == 0.0


def test_safe_name() -> None:
    """Dois-pontos do nome do modelo não vão para o arquivo (Windows)."""
    assert safe_name("qwen2.5:3b") == "qwen2.5-3b"


def test_compute_metrics_skips_errors() -> None:
    """Linhas com erro contam em errors e ficam fora das médias."""
    ok = {
        "should_refuse": False,
        "hit_at_3": True,
        "citation_ok": False,
        "llm_judge_score": 4,
        "refuse_ok": True,
        "latency_ms": 100,
        "tokens": {"prompt": 10, "completion": 5},
        "judge_tokens": 3,
        "error": None,
    }
    metrics = compute_metrics([ok, {"should_refuse": False, "error": "Boom"}])
    assert metrics["errors"] == 1 and metrics["hit_at_3"] == 1.0
    assert metrics["total_tokens"] == 18 and metrics["estimated_cost_usd"] == 0.0


def test_run_fake_end_to_end(tmp_path: Path) -> None:
    """--provider fake roda as 22 perguntas e gera .md e .json."""
    code = main(
        [
            "--provider",
            "fake",
            "--questions",
            str(DATA_DIR / "evals" / "questions.jsonl"),
            "--out-dir",
            str(tmp_path),
        ]
    )
    assert code == 0
    (md,) = tmp_path.glob("eval-*-fake.md")
    (js,) = tmp_path.glob("eval-*-fake.json")
    text = md.read_text(encoding="utf-8")
    assert text.startswith("# Eval — fake — ")
    for header in ("## Resumo", "## Perguntas que erraram", "## Config", "chunk_size"):
        assert header in text
    data = json.loads(js.read_text(encoding="utf-8"))
    assert data["metrics"]["questions"] == 22 and data["metrics"]["errors"] == 0
    injection = next(r for r in data["rows"] if r["id"] == "q22")
    assert injection["refused"] is True and injection["refuse_ok"] is True


def test_run_fake_with_label(tmp_path: Path) -> None:
    """--label vira sufixo do arquivo e não sobrescreve o relatório sem label."""
    args = ["--provider", "fake", "--out-dir", str(tmp_path), "--label", "min068"]
    questions = ["--questions", str(DATA_DIR / "evals" / "questions.jsonl")]
    assert main(args + questions) == 0
    assert len(list(tmp_path.glob("eval-*-fake-min068.md"))) == 1
    assert not list(tmp_path.glob("eval-*-fake.md"))


def test_judge_uses_temperature_zero() -> None:
    """O juiz chama o LLM com temperature=0."""
    llm = MagicMock()
    llm.generate.return_value = ("4", {"prompt_tokens": 10, "completion_tokens": 1})
    item = {"question": "q", "reference_answer": "r", "should_refuse": False}
    verdict = judge(llm, item, "resposta", refused=False)

    assert verdict["score"] == 4
    assert llm.generate.call_args.kwargs == {"temperature": 0.0}


def test_judge_model_creates_separate_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--judge-model cria um LLM separado para o juiz; a resposta continua no --model."""
    models: list[str] = []

    def recording(settings: Settings) -> tuple[object, object]:
        models.append(settings.llm_model)
        return get_providers(settings)

    monkeypatch.setattr(run_module, "get_providers", recording)
    args = ["--provider", "fake", "--model", "resposta-3b", "--judge-model", "juiz-7b"]
    args += ["--out-dir", str(tmp_path), "--questions", str(DATA_DIR / "evals" / "questions.jsonl")]
    assert main(args) == 0

    assert models == ["resposta-3b", "juiz-7b"]
    (md,) = tmp_path.glob("eval-*-resposta-3b.md")
    text = md.read_text(encoding="utf-8")
    assert "- model: resposta-3b" in text and "- judge_model: juiz-7b" in text
    assert "- temperature (geração e juiz): 0.0" in text
    data = json.loads(md.with_suffix(".json").read_text(encoding="utf-8"))
    assert data["judge_model"] == "juiz-7b"


def test_without_judge_model_reuses_answer_llm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sem --judge-model o juiz é o próprio modelo de resposta (um só provedor)."""
    models: list[str] = []

    def recording(settings: Settings) -> tuple[object, object]:
        models.append(settings.llm_model)
        return get_providers(settings)

    monkeypatch.setattr(run_module, "get_providers", recording)
    args = ["--provider", "fake", "--out-dir", str(tmp_path)]
    args += ["--questions", str(DATA_DIR / "evals" / "questions.jsonl")]
    assert main(args) == 0
    assert models == ["fake"]
    assert "- judge_model: fake" in next(tmp_path.glob("*.md")).read_text(encoding="utf-8")
