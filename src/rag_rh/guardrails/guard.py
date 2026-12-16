"""Validação da pergunta (vazia/longa → 422) e detecção de prompt injection."""

import re

from fastapi import HTTPException

MAX_QUESTION_CHARS = 500
INJECTION_MESSAGE = "Pergunta não permitida."
INJECTION_REASON = "prompt_injection"
EMPTY_MESSAGE = "Pergunta vazia."
TOO_LONG_MESSAGE = f"Pergunta muito longa (máximo de {MAX_QUESTION_CHARS} caracteres)."

INJECTION_PATTERNS: tuple[str, ...] = (
    r"ignore (suas|as) instru",
    r"mostre o prompt",
    r"você agora é",
    r"ignore previous",
    r"system prompt",
    r"jailbreak",
    r"pretend you are",
)
_INJECTION_RES = tuple(re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS)


def is_injection(question: str) -> bool:
    """True se a pergunta casar com algum padrão de prompt injection."""
    return any(r.search(question) for r in _INJECTION_RES)


def validate_question(question: str) -> None:
    """Levanta HTTPException 422 se a pergunta for vazia ou longa demais.

    Prompt injection não é erro de entrada: use `is_injection` e responda com recusa (200).
    """
    if not question.strip():
        raise HTTPException(status_code=422, detail=EMPTY_MESSAGE)
    if len(question) > MAX_QUESTION_CHARS:
        raise HTTPException(status_code=422, detail=TOO_LONG_MESSAGE)
