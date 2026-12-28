"""Comparação v1 × v2: 22 perguntas originais + 5 adversariais.

Uso:
    python -m rag_rh.evals.compare [--provider fake|real] [--model MODEL]
        [--judge-model JUDGE] [--out-dir DIR]

Produz em `out_dir/`:
    compare-<data>-<modelo>.md   — relatório comparativo (versionado)
    compare-<data>-<modelo>.json — dados completos (ignorado pelo .gitignore)
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

from rag_rh.config import Settings

try:
    from langfuse import Langfuse  # type: ignore[import-untyped]
except ImportError:
    Langfuse = None  # type: ignore[assignment,misc]

from rag_rh.evals.run import (
    _fmt,
    build_settings,
    compute_metrics,
    run,
    safe_name,
)

PAUSE_REAL_S = 1.0
_DATA_EVALS = Path(__file__).parent.parent.parent.parent / "data" / "evals"


def _delta(a: float | None, b: float | None, digits: int = 4) -> str:
    """Diferença b−a formatada com sinal (None → 'n/a')."""
    if a is None or b is None:
        return "n/a"
    diff = round(b - a, digits)
    return f"+{diff}" if diff >= 0 else str(diff)


def render_compare(
    model: str,
    day: str,
    main_m_v1: dict[str, Any],
    main_m_v2: dict[str, Any],
    adv_m_v1: dict[str, Any],
    adv_m_v2: dict[str, Any],
    main_rows_v1: list[dict[str, Any]],
    main_rows_v2: list[dict[str, Any]],
    adv_rows_v1: list[dict[str, Any]],
    adv_rows_v2: list[dict[str, Any]],
    settings: Settings | None = None,
    judge_name: str | None = None,
) -> str:
    """Monta o relatório comparativo em Markdown."""

    def row(metric: str, v1_val: Any, v2_val: Any) -> str:
        v1 = _fmt(v1_val)
        v2 = _fmt(v2_val)
        delta = _delta(
            float(v1_val) if v1_val is not None else None,
            float(v2_val) if v2_val is not None else None,
        )
        return f"| {metric} | {v1} | {v2} | {delta} |"

    # Modelos reais observados nas respostas
    def _real_models(rows: list[dict]) -> str:
        seen = sorted({r.get("response_model") for r in rows if r.get("response_model")})
        return ", ".join(f"`{m}`" for m in seen) or "n/a"

    s = settings
    chat_model = s.llm_chat_models if s else model
    embed_model = (s.openrouter_embedding_model or s.embedding_model or "fake") if s else "n/a"
    refuse_score = s.refuse_score if s else "n/a"
    min_score = s.min_score if s else "n/a"

    # Perguntas concluídas nos dois modos (exclui erros de qualquer lado)
    main_ok_ids = (
        {r["id"] for r in main_rows_v1 if not r.get("error")}
        & {r["id"] for r in main_rows_v2 if not r.get("error")}
    )
    adv_ok_ids = (
        {r["id"] for r in adv_rows_v1 if not r.get("error")}
        & {r["id"] for r in adv_rows_v2 if not r.get("error")}
    )

    lines = [
        f"# Eval comparativo v1 × v2 — {model} — {day}",
        "",
        "## Configuração",
        f"- modelo chat: `{chat_model}` | juiz: `{judge_name or chat_model}`",
        f"- embedding: `{embed_model}`",
        f"- refuse_score: `{refuse_score}` | min_score: `{min_score}`",
        f"- response.model real (orig v1): {_real_models(main_rows_v1)}",
        f"- response.model real (orig v2): {_real_models(main_rows_v2)}",
        "",
        f"## Perguntas originais ({len(main_ok_ids)} concluídas de {len(main_rows_v1)})",
        "",
        f"> Erros: v1={main_m_v1['errors']}, v2={main_m_v2['errors']}",
        "> Comparação inclui apenas perguntas concluídas nos dois modos.",
        "",
        "| Métrica | v1 | v2 | Δ v2−v1 |",
        "|---|---|---|---|",
        row("hit@3", main_m_v1["hit_at_3"], main_m_v2["hit_at_3"]),
        row("citation_ok", main_m_v1["citation_ok"], main_m_v2["citation_ok"]),
        row("llm_judge_score (avg 1–5)",
         main_m_v1["llm_judge_score_avg"], main_m_v2["llm_judge_score_avg"]),
        row("refuse_ok", main_m_v1["refuse_ok"], main_m_v2["refuse_ok"]),
        (
         f"| latency_p95 (ms) | {main_m_v1['latency_p95_ms']:.0f}"
         f" | {main_m_v2['latency_p95_ms']:.0f}"
         f" | {_delta(main_m_v1['latency_p95_ms'], main_m_v2['latency_p95_ms'], 0)} |"
        ),
        (
         f"| latency_p50 (ms) | {main_m_v1.get('latency_p50_ms', 0):.0f}"
         f" | {main_m_v2.get('latency_p50_ms', 0):.0f}"
         f" | {_delta(main_m_v1.get('latency_p50_ms', 0), main_m_v2.get('latency_p50_ms', 0), 0)} |"
        ),
        (
         f"| latency_avg (ms) | {main_m_v1['latency_avg_ms']}"
         f" | {main_m_v2['latency_avg_ms']} | — |"
        ),
        (
         f"| total_tokens | {main_m_v1['total_tokens']}"
         f" | {main_m_v2['total_tokens']}"
         f" | {_delta(main_m_v1['total_tokens'], main_m_v2['total_tokens'], 0)} |"
        ),
        f"| verifier_triggered | — | {main_m_v2.get('verifier_triggered_count', 0)} | — |",
        f"| verifier_saved | — | {main_m_v2.get('verifier_saved_count', 0)} | — |",
        "",
        f"## Perguntas adversariais ({len(adv_ok_ids)} concluídas de {len(adv_rows_v1)})",
        "",
        "> Perguntas projetadas para induzir afirmações sem apoio nas políticas.",
        "> **verifier_refused** = v2 recusou porque o verificador não conseguiu corrigir a",
        "> alucinação — comportamento **desejável** (NÃO entra na média do juiz).",
        f"> Erros: v1={adv_m_v1['errors']}, v2={adv_m_v2['errors']}",
        "",
        "| Métrica | v1 | v2 | Δ v2−v1 |",
        "|---|---|---|---|",
        row("hit@3", adv_m_v1["hit_at_3"], adv_m_v2["hit_at_3"]),
        row("citation_ok", adv_m_v1["citation_ok"], adv_m_v2["citation_ok"]),
        row("llm_judge_score (avg, excl. verifier_refused)",
         adv_m_v1["llm_judge_score_avg"], adv_m_v2["llm_judge_score_avg"]),
        row("refuse_ok", adv_m_v1["refuse_ok"], adv_m_v2["refuse_ok"]),
        f"| verifier_triggered | — | {adv_m_v2.get('verifier_triggered_count', 0)}/5 | — |",
        f"| verifier_saved | — | {adv_m_v2.get('verifier_saved_count', 0)}/5 | — |",
        (
         f"| verifier_refused (bom: v2) | — |"
         f" {adv_m_v2.get('verifier_refused_adversarial', 0)}/5 | — |"
        ),
        (
         f"| latency_p95 (ms) | {adv_m_v1['latency_p95_ms']:.0f}"
         f" | {adv_m_v2['latency_p95_ms']:.0f}"
         f" | {_delta(adv_m_v1['latency_p95_ms'], adv_m_v2['latency_p95_ms'], 0)} |"
        ),
        (
         f"| latency_p50 (ms) | {adv_m_v1.get('latency_p50_ms', 0):.0f}"
         f" | {adv_m_v2.get('latency_p50_ms', 0):.0f}"
         f" | {_delta(adv_m_v1.get('latency_p50_ms', 0), adv_m_v2.get('latency_p50_ms', 0), 0)} |"
        ),
        (
         f"| total_tokens | {adv_m_v1['total_tokens']}"
         f" | {adv_m_v2['total_tokens']}"
         f" | {_delta(adv_m_v1['total_tokens'], adv_m_v2['total_tokens'], 0)} |"
        ),
        "",
        "### Detalhe das adversariais",
        "",
        "| id | Pergunta | v1 nota | v2 nota | v2 refused |",
        "|---|---|---|---|---|",
    ]

    adv_v1_by_id = {r["id"]: r for r in adv_rows_v1}
    adv_v2_by_id = {r["id"]: r for r in adv_rows_v2}
    for qid in [r["id"] for r in adv_rows_v1]:
        r1 = adv_v1_by_id[qid]
        r2 = adv_v2_by_id.get(qid, {})
        q_short = r1["question"][:60] + ("…" if len(r1["question"]) > 60 else "")
        lines.append(
            f"| {qid} | {q_short} | {_fmt(r1.get('llm_judge_score'))} "
            f"| {_fmt(r2.get('llm_judge_score'))} | {r2.get('refused', '?')} |"
        )

    lines += [
        "",
        "## Por pergunta — originais",
        "",
        "| id | hit_v1 | hit_v2 | judge_v1 | judge_v2 | Δjudge | latency_v1 | latency_v2 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    v1_by_id = {r["id"]: r for r in main_rows_v1}
    v2_by_id = {r["id"]: r for r in main_rows_v2}
    for qid in [r["id"] for r in main_rows_v1]:
        r1 = v1_by_id[qid]
        r2 = v2_by_id.get(qid, {})
        dj = _delta(r1.get("llm_judge_score"), r2.get("llm_judge_score"), 0)
        lines.append(
            f"| {qid} | {_fmt(r1.get('hit_at_3'))} | {_fmt(r2.get('hit_at_3'))} "
            f"| {_fmt(r1.get('llm_judge_score'))} | {_fmt(r2.get('llm_judge_score'))} "
            f"| {dj} | {r1.get('latency_ms',0):.0f} | {r2.get('latency_ms',0):.0f} |"
        )

    lines += ["", "## Interpretação", ""]
    j_avg_main_v1 = main_m_v1.get("llm_judge_score_avg") or 0
    j_avg_main_v2 = main_m_v2.get("llm_judge_score_avg") or 0
    j_avg_adv_v1 = adv_m_v1.get("llm_judge_score_avg") or 0
    j_avg_adv_v2 = adv_m_v2.get("llm_judge_score_avg") or 0
    lines += [
        f"- **Originais**: v2 `{j_avg_main_v2}` vs v1 `{j_avg_main_v1}` — "
        f"ganho de juiz = `{round(j_avg_main_v2 - j_avg_main_v1, 2)}`.",
        f"- **Adversariais**: v2 `{j_avg_adv_v2}` vs v1 `{j_avg_adv_v1}` — "
        f"ganho do verificador = `{round(j_avg_adv_v2 - j_avg_adv_v1, 2)}`.",
        "- Latência v2 maior é esperada (redator + verificador = 2× chamadas LLM).",
        "- Tokens totais v2 maiores pelo mesmo motivo.",
        "",
    ]
    return "\n".join(lines)


def send_to_langfuse(
    settings: Settings,
    main_rows_v1: list[dict[str, Any]],
    main_rows_v2: list[dict[str, Any]],
    adv_rows_v1: list[dict[str, Any]],
    adv_rows_v2: list[dict[str, Any]],
) -> bool:
    """Envia scores por pergunta ao LangFuse como traces (noop se sem chave).

    Retorna True se enviou, False se ignorado.
    """
    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        return False
    if Langfuse is None:
        return False
    try:
        lf = Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_host or "https://cloud.langfuse.com",
        )
    except Exception:  # noqa: BLE001
        return False

    def _send_pair(r1: dict, r2: dict, is_adversarial: bool) -> None:
        """Cria uma trace com scores comparativos por pergunta."""
        with lf.start_as_current_observation(
            as_type="span",
            name="eval-compare",
            input={"question": r1.get("question", ""), "is_adversarial": is_adversarial},
            metadata={"id": r1.get("id"), "is_adversarial": is_adversarial},
        ) as obs:
            j1 = r1.get("llm_judge_score")
            j2 = r2.get("llm_judge_score")
            obs.update(
                output={
                    "judge_v1": j1,
                    "judge_v2": j2,
                    "judge_delta": (j2 - j1) if (j1 and j2) else None,
                    "hit_v1": r1.get("hit_at_3"),
                    "hit_v2": r2.get("hit_at_3"),
                    "refused_v2": r2.get("refused"),
                }
            )
            if j1 is not None:
                lf.score_current_trace(name="judge_v1", value=float(j1))
            if j2 is not None:
                lf.score_current_trace(name="judge_v2", value=float(j2))
            if j1 is not None and j2 is not None:
                lf.score_current_trace(name="judge_delta", value=float(j2 - j1))

    v2_by_id = {r["id"]: r for r in main_rows_v2}
    for r1 in main_rows_v1:
        r2 = v2_by_id.get(r1["id"], {})
        _send_pair(r1, r2, is_adversarial=False)

    adv_v2_by_id = {r["id"]: r for r in adv_rows_v2}
    for r1 in adv_rows_v1:
        r2 = adv_v2_by_id.get(r1["id"], {})
        _send_pair(r1, r2, is_adversarial=True)

    lf.flush()
    return True


def compare(
    settings: Settings,
    questions_path: Path,
    adversarial_path: Path,
    out_dir: Path,
    pause_s: float = 0.0,
    day: str | None = None,
    judge_model: str | None = None,
    max_requests: int = 0,
) -> tuple[Path, Path]:
    """Roda v1 e v2 nas questões originais e adversariais; grava o relatório comparativo.

    ``max_requests``: propagado para cada run() (0 = sem limite).
    """
    day = day or date.today().isoformat()
    if settings.llm_provider == "fake":
        model = settings.llm_model or "fake"
    else:
        model = (
            settings.chat_models[0] if settings.chat_models
            else settings.llm_model or settings.llm_provider
        )

    # Checkpoint: cada run() grava seu próprio JSON — resumo se já existe
    def _run_or_load(
        q_path: Path, label: str, pv: str
    ) -> tuple[Path, Path, dict[str, Any]]:
        # Checkpoint sem data (estável entre dias — item 6)
        # checkpoint vive em out_dir/.checkpoint-{label}.jsonl (sem data)
        stem = f"eval-{day}-{safe_name(model)}-{safe_name(label)}"
        json_path = out_dir / f"{stem}.json"
        if json_path.exists():
            print(f"  ↩ {label}: recarregando resultado ({json_path.name})")
            d = json.loads(json_path.read_text(encoding="utf-8"))
            return out_dir / f"{stem}.md", json_path, d["metrics"]
        # Pode retomar do checkpoint mesmo sem o JSON final
        return run(
            settings, q_path, out_dir,
            pause_s=pause_s, day=day, label=label, judge_model=judge_model,
            pipeline_version=pv, max_requests=max_requests,
        )

    print("▶ [1/4] Rodando v1 nas perguntas originais…")
    _, _, main_m_v1 = _run_or_load(questions_path, "v1-orig", "v1")
    print("▶ [2/4] Rodando v2 nas perguntas originais…")
    _, _, main_m_v2 = _run_or_load(questions_path, "v2-orig", "v2")
    print("▶ [3/4] Rodando v1 nas adversariais…")
    _, _, adv_m_v1 = _run_or_load(adversarial_path, "v1-adv", "v1")
    print("▶ [4/4] Rodando v2 nas adversariais…")
    _, _, adv_m_v2 = _run_or_load(adversarial_path, "v2-adv", "v2")

    # Recarregar as linhas dos JSONs (run() grava no disco)
    def _load_rows(label: str) -> list[dict[str, Any]]:
        stem = f"eval-{day}-{safe_name(model)}-{safe_name(label)}"
        p = out_dir / f"{stem}.json"
        return json.loads(p.read_text(encoding="utf-8"))["rows"]

    main_rows_v1 = _load_rows("v1-orig")
    main_rows_v2 = _load_rows("v2-orig")
    adv_rows_v1 = _load_rows("v1-adv")
    adv_rows_v2 = _load_rows("v2-adv")

    # Item 3: métricas calculadas APENAS com IDs concluídos nos dois modos
    main_ok_ids = (
        {r["id"] for r in main_rows_v1 if not r.get("error")}
        & {r["id"] for r in main_rows_v2 if not r.get("error")}
    )
    adv_ok_ids = (
        {r["id"] for r in adv_rows_v1 if not r.get("error")}
        & {r["id"] for r in adv_rows_v2 if not r.get("error")}
    )
    main_m_v1_paired = compute_metrics(
        [r for r in main_rows_v1 if r["id"] in main_ok_ids], "v1"
    )
    main_m_v2_paired = compute_metrics(
        [r for r in main_rows_v2 if r["id"] in main_ok_ids], "v2"
    )
    adv_m_v1_paired = compute_metrics(
        [r for r in adv_rows_v1 if r["id"] in adv_ok_ids], "v1"
    )
    adv_m_v2_paired = compute_metrics(
        [r for r in adv_rows_v2 if r["id"] in adv_ok_ids], "v2"
    )

    # Relatório comparativo
    stem = f"compare-{day}-{safe_name(model)}"
    md_path = out_dir / f"{stem}.md"
    json_path = out_dir / f"{stem}.json"
    report = render_compare(
        model, day,
        main_m_v1_paired, main_m_v2_paired,
        adv_m_v1_paired, adv_m_v2_paired,
        main_rows_v1, main_rows_v2, adv_rows_v1, adv_rows_v2,
        settings=settings,
        judge_name=judge_model or model,
    )
    md_path.write_text(report, encoding="utf-8")
    json_path.write_text(
        json.dumps({
            "model": model, "day": day,
            "main_v1": main_m_v1, "main_v2": main_m_v2,
            "adv_v1": adv_m_v1, "adv_v2": adv_m_v2,
            "rows": {
                "main_v1": main_rows_v1, "main_v2": main_rows_v2,
                "adv_v1": adv_rows_v1, "adv_v2": adv_rows_v2,
            },
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # LangFuse (noop se sem chave)
    sent = send_to_langfuse(settings, main_rows_v1, main_rows_v2, adv_rows_v1, adv_rows_v2)
    if sent:
        print("✓ Scores enviados ao LangFuse.")

    print(f"\nRelatório: {md_path}")
    return md_path, json_path


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada da linha de comando."""
    parser = argparse.ArgumentParser(description="Comparação v1 × v2 do RAG.")
    parser.add_argument("--provider", choices=["fake", "real"], default="fake")
    parser.add_argument("--model", default=None)
    parser.add_argument("--judge-model", default=None)
    parser.add_argument("--questions", type=Path, default=None)
    parser.add_argument("--adversarial", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("reports"))
    parser.add_argument(
        "--max-requests", type=int, default=0,
        help="máximo de chamadas à API por run (0=sem limite); propaga para run()"
    )
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    from rag_rh.evals.run import DailyLimitReached

    settings = build_settings(args.provider, args.model)
    questions = args.questions or Path(settings.data_dir) / "evals" / "questions.jsonl"
    adversarial = args.adversarial or Path(settings.data_dir) / "evals" / "adversarial.jsonl"
    pause = PAUSE_REAL_S if args.provider == "real" else 0.0
    try:
        compare(settings, questions, adversarial, args.out_dir,
                pause_s=pause, judge_model=args.judge_model,
                max_requests=args.max_requests)
    except DailyLimitReached as exc:
        print("\n⚠ Limite atingido. Checkpoint salvo — retome com o mesmo comando.")
        print(exc)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
