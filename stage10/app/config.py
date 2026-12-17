"""
Settings for the RAG service, read from environment variables (the "12-factor app" rule:
the same code runs on your PC, in Docker and in the cloud - only the environment changes).

Locally they come from D:\\RAG System\\.env. In Docker they come from docker-compose.yml.
"""
import json
import logging
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()                      # finds the .env file in this folder or any parent folder

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent              # the stage10 folder (or /app inside the container)


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


@dataclass
class Settings:
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY", ""))
    chat_models: list[str] = field(default_factory=lambda: [
        os.getenv("GEMINI_MODEL", "gemini-3.6-flash"), "gemini-3.5-flash", "gemini-3.1-flash-lite"])
    embed_model: str = "gemini-embedding-001"
    embed_dim: int = 768

    kb_path: Path = ROOT / "data" / "it_helpdesk.md"
    index_dir: Path = field(default_factory=lambda: Path(os.getenv("INDEX_DIR", ROOT / "index")))
    models_dir: Path = field(default_factory=lambda: Path(os.getenv("MODELS_DIR", ROOT / "models")))

    top_k: int = field(default_factory=lambda: _int("TOP_K", 3))
    # Protects your Gemini quota: requests per minute allowed from one client (0 = no limit)
    rate_limit_per_minute: int = field(default_factory=lambda: _int("RATE_LIMIT_PER_MINUTE", 10))
    cache_ttl_seconds: int = field(default_factory=lambda: _int("CACHE_TTL_SECONDS", 3600))
    cache_max_items: int = field(default_factory=lambda: _int("CACHE_MAX_ITEMS", 500))
    # If set, every /ask request must send the header  X-API-Key: <this value>
    app_api_key: str = field(default_factory=lambda: os.getenv("APP_API_KEY", ""))
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))


class JsonFormatter(logging.Formatter):
    """One JSON object per log line. Log tools (Grafana Loki, CloudWatch, Datadog, ...)
    can then search and chart fields such as latency_ms or model."""

    def format(self, record: logging.LogRecord) -> str:
        entry = {"time": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"), "level": record.levelname,
                 "logger": record.name, "msg": record.getMessage()}
        entry.update(getattr(record, "extra_fields", {}))
        if record.exc_info:
            entry["error"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False)


def setup_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)
    for noisy in ("httpx", "httpx2", "httpcore", "google_genai", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def log_event(logger: logging.Logger, msg: str, **fields) -> None:
    """logger.info with extra JSON fields:  log_event(log, "answered", latency_ms=812)"""
    logger.info(msg, extra={"extra_fields": fields})
