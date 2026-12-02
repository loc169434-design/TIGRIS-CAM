"""Elapsed timing logger and SSL certificate configuration."""

from __future__ import annotations

import logging
import os
import sys
import time

import certifi

_PROCESS_START_MONOTONIC = time.monotonic()


def ensure_ssl_certs() -> str:
    """Point SSL_CERT_FILE and REQUESTS_CA_BUNDLE to certifi's CA bundle."""
    ca_bundle = certifi.where()
    os.environ["SSL_CERT_FILE"] = ca_bundle
    os.environ["REQUESTS_CA_BUNDLE"] = ca_bundle
    return ca_bundle


class ElapsedFormatter(logging.Formatter):
    """Formats log records with `[+MM:SS]` elapsed time since process start."""

    def __init__(self, start_time: float | None = None) -> None:
        super().__init__()
        self._start_time = _PROCESS_START_MONOTONIC if start_time is None else start_time

    def format(self, record: logging.LogRecord) -> str:
        elapsed = max(0, int(time.monotonic() - self._start_time))
        minutes, seconds = divmod(elapsed, 60)
        message = record.getMessage()
        if record.exc_info:
            exc_text = self.formatException(record.exc_info)
            message = f"{message}\n{exc_text}"
        return f"[+{minutes:02d}:{seconds:02d}] [{record.levelname}] {record.name}: {message}"


class ElapsedLogger:
    """Thin wrapper providing elapsed `[+MM:SS]` logging helpers."""

    def __init__(self, name: str = "tigris.ml", level: int = logging.INFO) -> None:
        self.logger = get_logger(name=name, level=level)

    def info(self, msg: str, *args: object) -> None:
        self.logger.info(msg, *args)

    def warning(self, msg: str, *args: object) -> None:
        self.logger.warning(msg, *args)

    def error(self, msg: str, *args: object) -> None:
        self.logger.error(msg, *args)


def get_logger(name: str = "tigris.ml", level: int = logging.INFO) -> logging.Logger:
    """Return a logger configured with `[+MM:SS]` elapsed timestamps."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(ElapsedFormatter())
        logger.addHandler(handler)
        logger.propagate = False
    return logger
