"""Guardrails: validação da entrada, mascaramento de PII e log estruturado."""

from rag_rh.guardrails.guard import INJECTION_MESSAGE, INJECTION_PATTERNS, validate_question
from rag_rh.guardrails.json_logging import JSONFormatter, get_api_logger
from rag_rh.guardrails.masking import mask_pii

__all__ = [
    "INJECTION_MESSAGE",
    "INJECTION_PATTERNS",
    "JSONFormatter",
    "get_api_logger",
    "mask_pii",
    "validate_question",
]
