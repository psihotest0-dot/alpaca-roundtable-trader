"""The log as JSON lines, with the secrets taken out."""

import json
import logging
import logging.handlers
import re
from datetime import datetime
from typing import Any, Dict


class SensitiveDataRedactor:
    """Redacts sensitive information from log records."""

    # Patterns or keys to look for in dictionaries or strings
    SENSITIVE_KEYS = {"api_key", "secret", "authorization", "password", "token"}

    # Regex to catch Authorization headers, Bearer tokens, etc., in strings. A token may be
    # base64 (RFC 6750 allows + / and trailing =): those characters are part of it, or the
    # pattern would cut the token there and leave the rest in the log.
    SENSITIVE_PATTERNS = [
        re.compile(r"Bearer\s+[A-Za-z0-9\-\._~+/]+=*", re.IGNORECASE),
        re.compile(r"api_key=['\"]?[A-Za-z0-9\-\._]+['\"]?", re.IGNORECASE),
        re.compile(r"secret_key=['\"]?[A-Za-z0-9\-\._]+['\"]?", re.IGNORECASE),
        re.compile(r"authorization:\s*['\"]?[A-Za-z0-9\-\._~+/=\s]+['\"]?", re.IGNORECASE),
    ]

    @classmethod
    def redact(cls, data: Any) -> Any:
        """The same data with every secret replaced."""
        if isinstance(data, dict):
            return {k: cls._redact_value(k, v) for k, v in data.items()}
        elif isinstance(data, list):
            return [cls.redact(v) for v in data]
        elif isinstance(data, str):
            return cls._redact_string(data)
        return data

    @classmethod
    def _redact_value(cls, key: str, value: Any) -> Any:
        """Hides the whole value if its name sounds secret."""
        key_lower = str(key).lower()
        if (
            any(sensitive_key in key_lower for sensitive_key in cls.SENSITIVE_KEYS)
            or key_lower == "env"
            or key_lower == "environment"
        ):
            return "***REDACTED***"
        return cls.redact(value)

    @classmethod
    def _redact_string(cls, text: str) -> str:
        """Hides the parts of a text that look like a secret."""
        redacted_text = text
        for pattern in cls.SENSITIVE_PATTERNS:
            redacted_text = pattern.sub("***REDACTED***", redacted_text)
        return redacted_text


class JSONFormatter(logging.Formatter):
    """
    JSON Formatter for structured logs.
    Includes explicit fields to match trading observability requirements.
    """

    def format(self, record: logging.LogRecord) -> str:
        """The record as one line of JSON."""
        # Standard fields from LogRecord
        log_data: Dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created).astimezone().isoformat(),
            "level": record.levelname,
            "component": getattr(record, "component", record.name),
            "event": record.getMessage(),
        }

        # Trading specific fields
        optional_fields = [
            "signal_id",
            "intent_id",
            "broker_order_id",
            "symbol",
            "reason_code",
        ]

        for field in optional_fields:
            if hasattr(record, field):
                log_data[field] = getattr(record, field)
            else:
                log_data[field] = None

        # Include additional extra fields
        if hasattr(record, "extra_data") and isinstance(getattr(record, "extra_data"), dict):
            for k, v in getattr(record, "extra_data").items():
                if k not in log_data:
                    log_data[k] = v

        # Add exception info if any
        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)

        # Redact sensitive data (also the whole `env` / `environment`: see _redact_value)
        return json.dumps(SensitiveDataRedactor.redact(log_data))


# The log file is rotated: 5 files of up to 5 MB. A week of a quiet system is well under one.
LOG_MAX_BYTES = 5 * 1024 * 1024
LOG_BACKUP_COUNT = 5


def setup_json_logger(
    name: str,
    level: int = logging.INFO,
    log_file: str | None = None,
    *,
    max_bytes: int = LOG_MAX_BYTES,
    backup_count: int = LOG_BACKUP_COUNT,
) -> logging.Logger:
    """Gives the logger one JSON handler for the console and, if asked, one for a rotated file."""
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Remove existing handlers to avoid duplicates
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)

    # Add stream handler
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(JSONFormatter())
    logger.addHandler(stream_handler)

    # Add file handler if log_file is provided
    if log_file:
        import os

        # Ensure directory exists
        log_dir = os.path.dirname(log_file)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        file_handler = logging.handlers.RotatingFileHandler(
            log_file, maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8"
        )
        file_handler.setFormatter(JSONFormatter())
        logger.addHandler(file_handler)

    return logger
