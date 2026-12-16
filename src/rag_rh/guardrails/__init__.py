"""Guardrails: validação da entrada, mascaramento de PII e log estruturado."""

from rag_rh.guardrails.guard import (
    INJECTION_MESSAGE,
    INJECTION_PATTERNS,
    INJECTION_REASON,
    is_injection,
    validate_question,
)
from rag_rh.guardrails.json_logging import JSONFormatter, get_api_logger
from rag_rh.guardrails.masking import mask_pii

__all__ = [
    "INJECTION_MESSAGE",
    "INJECTION_PATTERNS",
    "INJECTION_REASON",
    "JSONFormatter",
    "get_api_logger",
    "is_injection",
    "mask_pii",
    "validate_question",
]
