"""Validated settings for the Week 02 API, built explicitly or from environment variables."""

import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_DB_FILENAME = "agentic-ai-lab-week02.sqlite3"
DEFAULT_MERCHANT_SERVICE_URL = "http://127.0.0.1:8001"
DEFAULT_MAX_CSV_BYTES = 256 * 1024


class SettingsError(ValueError):
    """Raised when a setting is missing or invalid."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Settings:
    """API settings.

    api_key is excluded from repr so it never appears in logs or tracebacks. When api_key
    is None, the protected endpoints refuse every request with 503.
    """

    db_path: Path
    api_key: str | None = field(default=None, repr=False)
    max_csv_bytes: int = DEFAULT_MAX_CSV_BYTES
    merchant_service_url: str = DEFAULT_MERCHANT_SERVICE_URL
    upstream_connect_timeout_s: float = 1.0
    upstream_read_timeout_s: float = 2.0
    upstream_max_attempts: int = 3
    upstream_retry_delay_s: float = 0.05

    def __post_init__(self) -> None:
        if not isinstance(self.db_path, Path):
            raise SettingsError("db_path must be a pathlib.Path")
        if self.api_key is not None and (not self.api_key.strip() or len(self.api_key) < 8):
            raise SettingsError("api_key must be at least 8 non-blank characters when set")
        if type(self.max_csv_bytes) is not int or self.max_csv_bytes < 1:
            raise SettingsError("max_csv_bytes must be a positive integer")
        if not self.merchant_service_url.startswith(("http://", "https://")):
            raise SettingsError("merchant_service_url must be an http or https URL")
        for name in ("upstream_connect_timeout_s", "upstream_read_timeout_s"):
            if getattr(self, name) <= 0:
                raise SettingsError(f"{name} must be greater than zero")
        if type(self.upstream_max_attempts) is not int or not 1 <= self.upstream_max_attempts <= 5:
            raise SettingsError("upstream_max_attempts must be an integer from 1 to 5")
        if self.upstream_retry_delay_s < 0:
            raise SettingsError("upstream_retry_delay_s must not be negative")

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "Settings":
        """Read LAB_DB_PATH, LAB_API_KEY and LAB_MERCHANT_SERVICE_URL. No network access."""
        env = os.environ if environ is None else environ
        db_path = env.get("LAB_DB_PATH") or str(Path(tempfile.gettempdir()) / DEFAULT_DB_FILENAME)
        api_key = env.get("LAB_API_KEY") or None
        url = env.get("LAB_MERCHANT_SERVICE_URL") or DEFAULT_MERCHANT_SERVICE_URL
        return cls(db_path=Path(db_path), api_key=api_key, merchant_service_url=url)
