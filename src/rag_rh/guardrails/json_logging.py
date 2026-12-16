"""Log estruturado em JSON."""

import json
import logging
from datetime import UTC, datetime

API_LOGGER_NAME = "rag_rh.api"


class JSONFormatter(logging.Formatter):
    """Formata o LogRecord como uma linha JSON; campos extras vêm de `extra={"payload": {...}}`."""

    def format(self, record: logging.LogRecord) -> str:
        """Serializa nível, logger, mensagem, timestamp e o payload."""
        data: dict[str, object] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        payload = getattr(record, "payload", None)
        if isinstance(payload, dict):
            data.update(payload)
        return json.dumps(data, ensure_ascii=False)


def get_api_logger() -> logging.Logger:
    """Logger `rag_rh.api` com um handler JSON (adicionado uma única vez)."""
    logger = logging.getLogger(API_LOGGER_NAME)
    if not any(isinstance(h.formatter, JSONFormatter) for h in logger.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(JSONFormatter())
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger
