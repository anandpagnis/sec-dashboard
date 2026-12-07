"""Structured logs: one JSON object per line, with the request ID of the HTTP request being served.

    {"time": "...", "level": "INFO", "logger": "sec_dashboard.http", "message": "request", "request_id": "3f2a...",
     "method": "POST", "path": "/api/agent/ask", "status": 200, "duration_ms": 8123}

LOG_LEVEL sets the level (default INFO). LOG_FORMAT=text switches to plain text for local reading.
"""

import contextvars
import json
import logging
import os
from datetime import datetime, timezone

request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")
_STANDARD = set(vars(logging.LogRecord("", 0, "", 0, "", (), None))) | {"message", "asctime"}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "time": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": request_id_var.get(),
        }
        payload.update({k: v for k, v in vars(record).items() if k not in _STANDARD and not k.startswith("_")})
        if record.exc_info:
            payload["error"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging() -> None:
    logger = logging.getLogger("sec_dashboard")
    if any(getattr(h, "_sec_dashboard", False) for h in logger.handlers):
        return  # already configured (for example after a reload)
    handler = logging.StreamHandler()
    handler._sec_dashboard = True
    if os.getenv("LOG_FORMAT", "json") == "text":
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    else:
        handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    logger.setLevel(os.getenv("LOG_LEVEL", "INFO"))
    logger.propagate = False
