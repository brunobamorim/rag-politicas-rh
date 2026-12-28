"""Roda o dataset de evals e gera o relatório em `reports/`.

Uso: `python -m rag_rh.evals.run [--provider fake|real] [--model MODEL]`
     `python -m rag_rh.evals.run --provider real --model google/gemma-4-26b-a4b-it:free \\
         --judge-model nvidia/nemotron-3.5-lightning:free`
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import re
import shutil
import sys
import time
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

from openai import APIConnectionError, APITimeoutError, RateLimitError

from rag_rh.config import Settings
from rag_rh.guardrails import INJECTION_MESSAGE, INJECTION_REASON, is_injection
from rag_rh.ingest import chunk_all
from rag_rh.providers import get_providers
from rag_rh.providers.base import EmbeddingProvider, LLMProvider, Message, Usage
from rag_rh.providers.fake import FakeEmbeddingProvider
from rag_rh.rag import RagGraphV2, RAGPipeline
from rag_rh.rag.pipeline import GENERATION_TEMPERATURE
from rag_rh.store import ChromaStore

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

HIT_K = 3
MAX_ATTEMPTS = 5
RETRY_WAIT_S = 30.0  # pool compartilhado OpenRouter: 5s não é suficiente; 30s permite recuperar
PAUSE_REAL_S = 15.0  # pausa entre perguntas com provider real
JUDGE_TEMPERATURE = 0.0
RETRYABLE_ERRORS = (RateLimitError, APITimeoutError, APIConnectionError)
JUDGE_PROMPT = (
    "Nota de 1 a 5: a resposta {answer} responde corretamente a {question} "
    "com base na referência {reference}? Responda apenas com o número."
)
DEFAULT_MAX_REQUESTS = 45  # suficiente para v1 (22 Qs × 2 calls + 1 embed)


# ---------------------------------------------------------------------------
# Exceções
# ---------------------------------------------------------------------------


class DailyLimitReached(RuntimeError):
    """Levantado quando o limite diário da API é atingido.

    O checkpoint já foi salvo antes da exceção ser lançada.
    """


# ---------------------------------------------------------------------------
# Contador de requisições (item 7)
# ---------------------------------------------------------------------------


class RequestCounter:
    """Conta chamadas à API; levanta DailyLimitReached ao atingir max_requests."""

    def __init__(self, max_requests: int = 0) -> None:
        self.count = 0
        self.max = max_requests  # 0 = sem limite

    def add(self, n: int = 1) -> None:
        """Incrementa o contador; levanta DailyLimitReached se limite atingido."""
        self.count += n
        if self.max > 0 and self.count >= self.max:
            raise DailyLimitReached(
                f"--max-requests={self.max} atingido ({self.count} requisições)"
            )


# ---------------------------------------------------------------------------
# Wrappers de contagem (item 7)
# ---------------------------------------------------------------------------


class _CountingLLM(LLMProvider):
    """Proxy que conta chamadas generate() e expõe last_model do provedor real."""

    def __init__(self, inner: LLMProvider, counter: RequestCounter) -> None:
        self._inner = inner
        self._counter = counter

    @property
    def last_model(self) -> str | None:
        return getattr(self._inner, "last_model", None)

    def generate(  # noqa: E501
        self, messages: list[Message], temperature: float | None = None
    ) -> tuple[str, Usage]:
        self._counter.add()
        return self._inner.generate(messages, temperature)


class _CountingEmbedder(EmbeddingProvider):
    """Proxy que conta chamadas embed()/embed_passages() e delega using_fallback."""

    def __init__(self, inner: EmbeddingProvider, counter: RequestCounter) -> None:
        self._inner = inner
        self._counter = counter

    @property
    def using_fallback(self) -> bool:
        return getattr(self._inner, "using_fallback", False)

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Modo query — conta a chamada e delega ao provedor interno."""
        self._counter.add()
        return self._inner.embed(texts)

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        """Modo passage — conta a chamada e delega embed_passages() do interno.

        Sem este método, embed_in_batches() recairia no default embed() da base,
        fazendo a indexação das políticas com prefixo ``query:`` em vez de ``passage:``.
        """
        self._counter.add()
        return self._inner.embed_passages(texts)


# ---------------------------------------------------------------------------
# Checkpoint por pergunta (item 6)
# ---------------------------------------------------------------------------


class CheckpointManager:
    """Salva o progresso pergunta a pergunta; retoma sem repetir as completas.

    Arquivo: ``out_dir/.checkpoint-{label}.jsonl`` (sem data — estável entre dias).
    Perguntas com erro são re-tentadas na retomada.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self._completed: dict[str, dict[str, Any]] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                    if not r.get("error"):  # só rows sem erro
                        self._completed[r["id"]] = r
                except (json.JSONDecodeError, KeyError):
                    pass

    def has(self, qid: str) -> bool:
        return qid in self._completed

    def get(self, qid: str) -> dict[str, Any] | None:
        return self._completed.get(qid)

    def save(self, row: dict[str, Any]) -> None:
        """Grava a linha no arquivo imediatamente (append); atualiza o cache."""
        if not row.get("error"):
            self._completed[row["id"]] = row
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def all_rows(self, questions: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Linhas na ordem das perguntas, incluindo as carregadas do checkpoint."""
        return [self._completed[q["id"]] for q in questions if q["id"] in self._completed]


# ---------------------------------------------------------------------------
# Índice de embeddings persistente (item 7)
# ---------------------------------------------------------------------------


def _data_hash(data_dir: str | Path) -> str:
    """Hash MD5 dos arquivos de política (detecta mudanças no corpus)."""
    h = hashlib.md5()
    for f in sorted(Path(data_dir).glob("policies/*.md")):
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def _checkpoint_key(
    settings: Settings,
    questions_path: Path,
    judge_model: str | None,
    label: str,
) -> str:
    """Chave única para o checkpoint: provider + modelos + hash das perguntas + config.

    Fake e real nunca compartilham o mesmo arquivo: o provider já garante divergência.
    """
    h = hashlib.md5()
    h.update(settings.llm_provider.encode())
    h.update(settings.llm_chat_models.encode())
    h.update((judge_model or "").encode())
    h.update((settings.openrouter_embedding_model or settings.embedding_model or "").encode())
    if questions_path is not None:
        h.update(questions_path.read_bytes())      # hash das perguntas
    cfg = (
        f"{settings.refuse_score}:{settings.min_score}"
        f":{settings.top_k}:{settings.chunk_size}:{settings.chunk_overlap}"
    )
    h.update(cfg.encode())
    fingerprint = h.hexdigest()[:12]
    provider_part = safe_name(settings.llm_provider)
    chat_part = safe_name(
        settings.chat_models[0] if settings.chat_models else (settings.llm_model or "model")
    )
    judge_part = safe_name(judge_model or chat_part)
    stem = f"{provider_part}-{chat_part}-j{judge_part}-{fingerprint}"
    return f"{stem}-{safe_name(label)}" if label else stem


def _chroma_key(settings: Settings) -> str:
    """Chave única para a pasta .eval-chroma-*: embedding model + provider."""
    embed = safe_name(
        settings.openrouter_embedding_model or settings.embedding_model or settings.llm_provider
    )
    return f"{embed}-{safe_name(settings.llm_provider)}"


def _get_or_build_store(
    out_dir: Path,
    settings: Settings,
    embedder: EmbeddingProvider,
) -> ChromaStore:
    """Reutiliza índice Chroma se o corpus não mudou; economiza chamadas de embedding.

    O check de ``using_fallback`` é feito DEPOIS do primeiro embed real,
    para capturar quedas do OpenRouter para o fake durante a indexação (item 4).
    """
    data_hash = _data_hash(settings.data_dir)
    chroma_dir = out_dir / f".eval-chroma-{_chroma_key(settings)}-{data_hash}"

    chroma_dir.mkdir(parents=True, exist_ok=True)
    marker = chroma_dir / ".indexed"
    store = ChromaStore(persist_dir=str(chroma_dir))

    if marker.exists() and store.count() > 0:
        print(f"  ↩ Reutilizando índice de embeddings ({chroma_dir.name})")
        return store

    print(f"  → Indexando políticas em {chroma_dir.name}…")
    chunks = chunk_all(Path(settings.data_dir), settings.chunk_size, settings.chunk_overlap)
    with_retry(lambda: store.index_chunks(chunks, embedder))

    # Verificar using_fallback APÓS index_chunks (itens 2+4)
    actual_emb = getattr(embedder, "_inner", embedder)
    if hasattr(actual_emb, "using_fallback") and actual_emb.using_fallback:
        if settings.llm_provider != "fake":
            # Apaga TODA a pasta .eval-chroma-* antes de abortar (item 2):
            # dados corrompidos (mistura fake+real) não devem ser reaproveitados.
            # Libera o client do ChromaDB antes de tentar apagar (evita lock no Windows).
            del store
            gc.collect()
            shutil.rmtree(chroma_dir, ignore_errors=True)
            # Se ainda existir (Windows lock), apaga pelo menos o marker.
            if marker.exists():
                marker.unlink(missing_ok=True)
            raise SystemExit(
                f"ERRO: embedding caiu para o fake durante index_chunks "
                f"({chroma_dir.name} apagado). Verifique OPENROUTER_API_KEY."
            )

    marker.write_text("ok")
    return store


# ---------------------------------------------------------------------------
# Utilitários
# ---------------------------------------------------------------------------


def with_retry(
    fn: Callable[[], Any],
    attempts: int = MAX_ATTEMPTS,
    wait_s: float = RETRY_WAIT_S,
    sleep: Callable[[float], None] = time.sleep,
) -> Any:
    """Chama `fn`; em 429/timeout espera `wait_s` e tenta de novo, até `attempts` vezes."""
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except RETRYABLE_ERRORS:
            if attempt == attempts:
                raise
            sleep(wait_s)
    raise RuntimeError("inalcançável")


def load_questions(path: Path) -> list[dict[str, Any]]:
    """Lê o dataset JSONL (uma pergunta por linha)."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def parse_judge_score(text: str) -> int | None:
    """Extrai a primeira nota inteira de 1 a 5 da resposta do juiz."""
    match = re.search(r"[1-5]", text)
    return int(match.group()) if match else None


def judge(
    llm: LLMProvider,
    item: dict[str, Any],
    answer: str,
    refused: bool,
    pipeline_version: str = "v1",
    reason: str = "",
) -> dict[str, Any]:
    """Nota LLM-as-judge.

    - Recusa correta (should_refuse=True): score=5.
    - Recusa errada em v1: score=1.
    - Recusa v2 adversarial com reason=='unverifiable': verifier_refused=True, score=None
      (o verificador evitou alucinação — NÃO entra na média do juiz).
    - Recusa v2 por low_score/no_context: score=1 (não é mérito do verificador).
    """
    if refused:
        if item["should_refuse"]:
            return {"score": 5, "raw": "", "tokens": 0, "verifier_refused": False}
        if (
            pipeline_version == "v2"
            and item.get("is_adversarial")
            and reason == "unverifiable"
        ):
            return {"score": None, "raw": "", "tokens": 0, "verifier_refused": True}
        return {"score": 1, "raw": "", "tokens": 0, "verifier_refused": False}
    prompt = JUDGE_PROMPT.format(
        answer=json.dumps(answer, ensure_ascii=False),
        question=json.dumps(item["question"], ensure_ascii=False),
        reference=json.dumps(item["reference_answer"], ensure_ascii=False),
    )
    messages = [{"role": "user", "content": prompt}]
    text, usage = with_retry(lambda: llm.generate(messages, temperature=JUDGE_TEMPERATURE))
    tokens = int(usage.get("prompt_tokens", 0)) + int(usage.get("completion_tokens", 0))
    return {"score": parse_judge_score(text), "raw": text.strip(), "tokens": tokens,
            "verifier_refused": False}


def hit_at_k(sources: list[dict[str, Any]], expected_doc: str | None, k: int = HIT_K) -> bool:
    """O documento esperado está entre os top-k sources com score > 0."""
    return any(s["doc"] == expected_doc and s["score"] > 0 for s in sources[:k])


def citation_ok(answer: str, expected_section: str | None) -> bool:
    """A seção esperada aparece no texto da resposta (sem diferenciar maiúsculas)."""
    return bool(expected_section) and expected_section.lower() in answer.lower()


def percentile(values: list[float], pct: float) -> float:
    """Percentil pelo método nearest-rank (0 se vazio)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return float(ordered[rank - 1])


def ask_like_api(pipeline: RAGPipeline | RagGraphV2, question: str) -> dict[str, Any]:
    """Como o /ask: injection é recusada pelo guardrail antes do pipeline."""
    if is_injection(question):
        return {
            "answer": INJECTION_MESSAGE,
            "refused": True,
            "reason": INJECTION_REASON,
            "sources": [],
            "latency_ms": 0,
            "tokens": {"prompt": 0, "completion": 0},
        }
    return with_retry(lambda: pipeline.ask(question))


def evaluate_item(
    pipeline: RAGPipeline | RagGraphV2,
    judge_llm: LLMProvider,
    item: dict[str, Any],
    pipeline_version: str = "v1",
    rag_llm: LLMProvider | None = None,
) -> dict[str, Any]:
    """Pergunta (pipeline), julga (`judge_llm`) e mede um item; erro vira registro.

    `rag_llm` é o wrapper de contagem que envolve o LLM do pipeline — usado para
    ler `last_model` (response.model real da API) após a chamada.
    """
    row: dict[str, Any] = {
        k: item.get(k) for k in ("id", "question", "expected_doc", "expected_section")
    }
    row["should_refuse"] = bool(item["should_refuse"])
    row["is_adversarial"] = bool(item.get("is_adversarial", False))
    try:
        result = ask_like_api(pipeline, item["question"])
        # response_model: lê do rag_llm wrapper APÓS a chamada (item 1)
        response_model = getattr(rag_llm, "last_model", None) if rag_llm else None
        row.update(
            answer=result["answer"],
            refused=result["refused"],
            sources=result["sources"],
            latency_ms=result["latency_ms"],
            tokens=result["tokens"],
            response_model=response_model,
            verifier_triggered=result.get("verifier_triggered", False),
            verifier_saved=result.get("verifier_saved", False),
        )
        verdict = judge(
            judge_llm,
            item,
            result["answer"],
            result["refused"],
            pipeline_version,
            reason=result.get("reason", ""),
        )
        answerable = not row["should_refuse"]
        row.update(
            hit_at_3=hit_at_k(result["sources"], item["expected_doc"]) if answerable else None,
            citation_ok=citation_ok(result["answer"], item["expected_section"])
            if answerable
            else None,
            llm_judge_score=verdict["score"],
            judge_raw=verdict["raw"],
            judge_tokens=verdict["tokens"],
            verifier_refused=verdict.get("verifier_refused", False),
            refuse_ok=result["refused"] == row["should_refuse"],
            error=None,
        )
    except (DailyLimitReached, RateLimitError):
        raise  # propagar para run() — não registrar como erro de item
    except Exception as exc:  # noqa: BLE001 - outros erros: registra e segue
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def _rate(values: list[bool]) -> float | None:
    """Fração de verdadeiros (None se não houver valores)."""
    return round(sum(values) / len(values), 4) if values else None


def compute_metrics(rows: list[dict[str, Any]], pipeline_version: str = "v1") -> dict[str, Any]:
    """Agrega as métricas do relatório."""
    ok = [r for r in rows if not r.get("error")]
    answerable = [r for r in ok if not r["should_refuse"]]
    # Média excluindo verifier_refused (recusa v2 adversarial = bom comportamento)
    judged = [
        r for r in ok
        if r.get("llm_judge_score") is not None and not r.get("verifier_refused")
    ]
    scores = [r["llm_judge_score"] for r in judged]
    # Média incluindo todas as recusas (verifier_refused conta como 1)
    all_scores = [
        r["llm_judge_score"] if r.get("llm_judge_score") is not None else 1
        for r in ok
        if r.get("llm_judge_score") is not None or r.get("verifier_refused")
    ]
    latencies = [float(r["latency_ms"]) for r in ok]
    rag_tokens = sum(r["tokens"]["prompt"] + r["tokens"]["completion"] for r in ok)
    judge_tokens = sum(r.get("judge_tokens", 0) for r in ok)
    adversarial_ok = [r for r in ok if r.get("is_adversarial")]
    verifier_refused_adv = sum(1 for r in adversarial_ok if r.get("verifier_refused"))
    return {
        "questions": len(rows),
        "errors": len(rows) - len(ok),
        "hit_at_3": _rate(
            [r["hit_at_3"] for r in answerable if r.get("hit_at_3") is not None]
        ),
        "citation_ok": _rate(
            [r["citation_ok"] for r in answerable if r.get("citation_ok") is not None]
        ),
        "llm_judge_score_avg": round(sum(scores) / len(scores), 2) if scores else None,
        "llm_judge_score_avg_incl_refused": (
            round(sum(all_scores) / len(all_scores), 2) if all_scores else None
        ),
        "llm_judge_unparsed": len([
            r for r in ok
            if r.get("llm_judge_score") is None and not r.get("verifier_refused")
        ]),
        "refuse_ok": _rate([r["refuse_ok"] for r in ok]),
        "verifier_triggered_count": sum(1 for r in ok if r.get("verifier_triggered")),
        "verifier_saved_count": sum(1 for r in ok if r.get("verifier_saved")),
        "verifier_refused_adversarial": verifier_refused_adv,
        "latency_p95_ms": percentile(latencies, 95),
        "latency_p50_ms": percentile(latencies, 50),
        "latency_avg_ms": round(sum(latencies) / len(latencies)) if latencies else 0,
        "rag_tokens": rag_tokens,
        "judge_tokens": judge_tokens,
        "total_tokens": rag_tokens + judge_tokens,
        "estimated_cost_usd": 0.0,
        "pipeline_version": pipeline_version,
    }


def is_failure(row: dict[str, Any]) -> bool:
    """Entra na tabela de erros: hit@3=False, nota <= 2 ou exceção."""
    if row.get("error"):
        return True
    score = row.get("llm_judge_score")
    return row.get("hit_at_3") is False or score is None or score <= 2


def _cell(value: Any) -> str:
    """Valor seguro para célula de tabela markdown."""
    return str(value).replace("|", "\\|").replace("\n", " ").strip()


def _expected(row: dict[str, Any]) -> str:
    """Fonte esperada ou 'recusa'."""
    if row["should_refuse"]:
        return "recusa"
    return f"{row['expected_doc']} § {row['expected_section']}"


def _received(row: dict[str, Any]) -> str:
    """Primeira fonte recebida, recusa ou erro."""
    if row.get("error"):
        return f"ERRO: {row['error']}"
    if row.get("refused"):
        return "recusa"
    if not row.get("sources"):
        return "sem fontes"
    top = row["sources"][0]
    return f"{top['doc']} § {top['section']} ({top['score']})"


def _fmt(value: Any) -> str:
    """Formata métrica (None → n/a)."""
    return "n/a" if value is None else str(value)


def render_markdown(
    model: str,
    day: str,
    metrics: dict[str, Any],
    rows: list[dict[str, Any]],
    config: Settings,
    judge_model: str | None = None,
) -> str:
    """Monta o relatório markdown."""
    response_models = sorted({r.get("response_model") for r in rows if r.get("response_model")})
    judge_name = judge_model or model
    lines = [
        f"# Eval — {model} — {day}",
        "",
        "## Configuração real",
        f"- pipeline: `{metrics.get('pipeline_version', 'v1')}`",
        f"- modelo chat: `{config.llm_chat_models}`",
        f"- modelo juiz: `{judge_name}`",
        f"- embedding: `{config.openrouter_embedding_model or config.embedding_model or 'fake'}`",
        f"- refuse_score: `{config.refuse_score}` | min_score: `{config.min_score}`",
        f"- top_k: `{config.top_k}` | chunk_size: `{config.chunk_size}`",
        f"- provider: `{config.llm_provider}`",
        f"- response.model real: {', '.join(f'`{m}`' for m in response_models) or 'n/a'}",
        "",
        "## Resumo",
        "| Métrica | Valor |",
        "|---|---|",
        f"| Perguntas | {metrics['questions']} |",
        f"| Erros de execução | {metrics['errors']} |",
        f"| hit@3 (respondíveis) | {_fmt(metrics['hit_at_3'])} |",
        f"| citation_ok (respondíveis) | {_fmt(metrics['citation_ok'])} |",
        ("| llm_judge_score médio (excl. verifier_refused)"
         f" | {_fmt(metrics['llm_judge_score_avg'])} |"),
        ("| llm_judge_score médio (incl. recusas como 1)"
         f" | {_fmt(metrics.get('llm_judge_score_avg_incl_refused'))} |"),
        f"| Notas do juiz não interpretadas | {metrics['llm_judge_unparsed']} |",
        f"| refuse_ok | {_fmt(metrics['refuse_ok'])} |",
        f"| verifier_triggered | {metrics.get('verifier_triggered_count', 0)} |",
        f"| verifier_saved | {metrics.get('verifier_saved_count', 0)} |",
        f"| verifier_refused (unverifiable) | {metrics.get('verifier_refused_adversarial', 0)} |",
        f"| latency_p95 (ms) | {metrics['latency_p95_ms']:.0f} |",
        f"| latency_p50 (ms) | {metrics.get('latency_p50_ms', 0):.0f} |",
        f"| latency média (ms) | {metrics['latency_avg_ms']} |",
        f"| Tokens RAG | {metrics['rag_tokens']} |",
        f"| Tokens juiz | {metrics['judge_tokens']} |",
        f"| total_tokens | {metrics['total_tokens']} |",
        f"| estimated_cost (USD) | {metrics['estimated_cost_usd']:.2f} |",
        "",
        "## Perguntas que erraram (hit@3=False OU llm_judge_score<=2)",
        "| id | Pergunta | Expected | Received | Nota |",
        "|---|---|---|---|---|",
    ]
    failures = [r for r in rows if is_failure(r)]
    for r in failures:
        cells = (r["id"], r["question"], _expected(r), _received(r), r.get("llm_judge_score"))
        lines.append("| " + " | ".join(_cell(_fmt(c)) for c in cells) + " |")
    if not failures:
        lines.append("| — | nenhuma | | | |")
    lines += [
        "",
        "## Config",
        f"- chunk_size: {config.chunk_size}",
        f"- chunk_overlap: {config.chunk_overlap}",
        f"- top_k: {config.top_k}",
        f"- refuse_score: {config.refuse_score}",
        f"- min_score: {config.min_score}",
        f"- model: {model}",
        f"- judge_model: {judge_name}",
        f"- temperature (geração e juiz): {GENERATION_TEMPERATURE}",
        ("- embedding_model: "
         f"{config.openrouter_embedding_model or config.embedding_model or 'fake'}"),
        f"- llm_provider: {config.llm_provider}",
        "",
    ]
    return "\n".join(lines)


def safe_name(model: str) -> str:
    """Nome de modelo seguro para arquivo (ex.: qwen2.5:3b → qwen2.5-3b)."""
    return re.sub(r"[^\w.-]+", "-", model).strip("-") or "model"


def build_settings(provider: str, model: str | None) -> Settings:
    """Fake: sem .env e sem rede. Real: .env (deve apontar para um provedor real).

    Quando `--model` é fornecido com provider real, substitui `llm_chat_models`
    por um único modelo (sem fallback) — igual para OpenRouter e OpenAI-compat.
    """
    if provider == "fake":
        return Settings(_env_file=None, llm_provider="fake", llm_model=model or "fake")
    settings = Settings()
    if settings.llm_provider == "fake":
        raise SystemExit("--provider real exige LLM_PROVIDER real no .env")
    if model:
        return settings.model_copy(update={"llm_chat_models": model, "llm_model": model})
    return settings


def run(
    settings: Settings,
    questions_path: Path,
    out_dir: Path,
    pause_s: float = 0.0,
    day: str | None = None,
    label: str = "",
    judge_model: str | None = None,
    pipeline_version: str = "v1",
    max_requests: int = DEFAULT_MAX_REQUESTS,
) -> tuple[Path, Path, dict[str, Any]]:
    """Ingere num Chroma persistente, roda as perguntas e grava os relatórios.

    Checkpoint por pergunta (item 6): ``out_dir/.checkpoint-{label}.jsonl``.
    Contador de requisições (item 7): para em ``max_requests`` chamadas.
    Levanta ``DailyLimitReached`` em 429 após os retries; checkpoint já salvo.
    """
    day = day or date.today().isoformat()
    # Para fake: llm_model (ex.: "fake"); para real: chat_models[0] ou llm_model
    if settings.llm_provider == "fake":
        model = settings.llm_model or "fake"
    else:
        model = (
            settings.chat_models[0] if settings.chat_models
            else settings.llm_model or settings.llm_provider
        )
    questions = load_questions(questions_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Contador de requisições (item 7)
    counter = RequestCounter(max_requests)

    # Provedores + wrappers de contagem
    llm_raw, embedder_raw = get_providers(settings)

    # Abort se embedder é fake com provider real (antes de qualquer chamada)
    if isinstance(embedder_raw, FakeEmbeddingProvider) and settings.llm_provider != "fake":
        raise SystemExit(
            "ERRO: embedding provider é fake com provider real. "
            "Verifique OPENROUTER_API_KEY ou EMBEDDING_MODEL."
        )

    counting_llm = _CountingLLM(llm_raw, counter)
    counting_embedder = _CountingEmbedder(embedder_raw, counter)

    # Judge separado (item 2: --judge-model funciona com openrouter)
    judge_name = judge_model or model
    if judge_model and judge_model != model:
        judge_settings = settings.model_copy(
            update={"llm_model": judge_model, "llm_chat_models": judge_model}
        )
        judge_llm_raw, _ = get_providers(judge_settings)
        counting_judge = _CountingLLM(judge_llm_raw, counter)
    else:
        counting_judge = counting_llm

    # Índice persistente + check using_fallback após index_chunks (item 4)
    store = _get_or_build_store(out_dir, settings, counting_embedder)

    # Pipeline
    if pipeline_version == "v2":
        settings_v2 = settings.model_copy(update={"rag_mode": "v2"})
        pipeline: RAGPipeline | RagGraphV2 = RagGraphV2(
            store=store, llm=counting_llm, embedder=counting_embedder, config=settings_v2
        )
    else:
        pipeline = RAGPipeline(
            store=store, llm=counting_llm, embedder=counting_embedder, config=settings
        )

    # Checkpoint (item 6)
    ckpt_stem = f".checkpoint-{_checkpoint_key(settings, questions_path, judge_model, label)}"
    checkpoint = CheckpointManager(out_dir / f"{ckpt_stem}.jsonl")

    rows: list[dict[str, Any]] = checkpoint.all_rows(questions)
    pending = [q for q in questions if not checkpoint.has(q["id"])]
    if pending != questions:
        print(f"  ↩ Retomando: {len(rows)} prontas, {len(pending)} restantes.")

    try:
        for i, item in enumerate(pending):
            if i and pause_s:
                time.sleep(pause_s)
            try:
                row = evaluate_item(
                    pipeline, counting_judge, item,
                    pipeline_version=pipeline_version,
                    rag_llm=counting_llm,
                )
            except DailyLimitReached:
                raise  # salvo pela exceção + checkpoint já gravado
            except RateLimitError as exc:
                # 429 que esgotou os retries = limite diário
                dummy = {
                    **{k: item.get(k) for k in ("id", "question")},
                    "error": f"DailyLimit: {exc}",
                }
                checkpoint.save(dummy)
                raise DailyLimitReached("Limite da API atingido (429)") from exc

            # Item 3: checar using_fallback após o embedding da pergunta
            if counting_embedder.using_fallback and settings.llm_provider != "fake":
                # Não salvar linha inválida (usou embedding fake); parar como limite
                raise DailyLimitReached(
                    "Embedding caiu para o fake durante a pergunta "
                    f"(id={item['id']}). Linha descartada. Verifique OPENROUTER_API_KEY."
                )

            checkpoint.save(row)
            vr = " [verifier_refused]" if row.get("verifier_refused") else ""
            status = row.get("error") or f"nota={row.get('llm_judge_score')}{vr}"
            print(
                f"[{len(rows) + 1}/{len(questions)}] {item['id']} {status}"
                f" req={counter.count}",
                flush=True,
            )
            rows.append(row)
    except DailyLimitReached:
        # Relatório parcial
        print(
            f"\n⚠ Limite atingido com {len(rows)}/{len(questions)} perguntas. "
            "Checkpoint salvo — retome com o mesmo --label.",
            flush=True,
        )
        raise

    metrics = compute_metrics(rows, pipeline_version=pipeline_version)
    stem = f"eval-{day}-{safe_name(model)}" + (f"-{safe_name(label)}" if label else "")
    md_path = out_dir / f"{stem}.md"
    json_path = out_dir / f"{stem}.json"
    md_path.write_text(
        render_markdown(model, day, metrics, rows, settings, judge_name), encoding="utf-8"
    )
    payload = {
        "model": model,
        "judge_model": judge_name,
        "date": day,
        "metrics": metrics,
        "rows": rows,
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return md_path, json_path, metrics


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada da linha de comando."""
    parser = argparse.ArgumentParser(description="Roda os evals do RAG.")
    parser.add_argument("--provider", choices=["fake", "real"], default="fake")
    parser.add_argument("--model", default=None, help="sobrescreve LLM_MODEL / LLM_CHAT_MODELS")
    parser.add_argument("--questions", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("reports"))
    parser.add_argument("--label", default="", help="sufixo do checkpoint e do arquivo")
    parser.add_argument(
        "--judge-model", default=None,
        help="modelo do juiz (padrão: o mesmo de --model)"
    )
    parser.add_argument(
        "--pipeline", choices=["v1", "v2"], default="v1",
        help="v1=RAGPipeline (padrão), v2=RagGraphV2 com verificador"
    )
    parser.add_argument(
        "--max-requests", type=int, default=DEFAULT_MAX_REQUESTS,
        help=(
            f"máximo de chamadas à API (chat+juiz+embed);"
            f" 0=sem limite (padrão: {DEFAULT_MAX_REQUESTS})"
        )
    )
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    settings = build_settings(args.provider, args.model)
    questions = args.questions or Path(settings.data_dir) / "evals" / "questions.jsonl"
    pause = PAUSE_REAL_S if args.provider == "real" else 0.0
    try:
        md_path, json_path, metrics = run(
            settings,
            questions,
            args.out_dir,
            pause_s=pause,
            label=args.label,
            judge_model=args.judge_model,
            pipeline_version=args.pipeline,
            max_requests=args.max_requests,
        )
    except DailyLimitReached as exc:
        print(f"\nParado: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(metrics, ensure_ascii=False))
    print(f"Relatórios: {md_path} e {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
