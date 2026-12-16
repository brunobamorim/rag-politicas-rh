"""Mascaramento de dados pessoais (CPF, e-mail, telefone) antes de logar."""

import re

REDACTED = "[REDACTED]"

CPF_RE = re.compile(r"\d{3}\.\d{3}\.\d{3}-\d{2}")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE_RE = re.compile(r"(\+55\s?)?\(?\d{2}\)?\s?\d{4,5}[-\s]?\d{4}")


def mask_pii(text: str) -> str:
    """Substitui CPF, e-mail e telefone por [REDACTED] (CPF primeiro, telefone por último)."""
    for pattern in (CPF_RE, EMAIL_RE, PHONE_RE):
        text = pattern.sub(REDACTED, text)
    return text
