"""Configuration loader using environment variables.

Why a dedicated config module?
Keeping environment variable loading in one place prevents API keys from being
scattered across UI or business logic files and avoids hardcoding secrets.
"""

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# Resolve the project root directory (parent of src/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"

_GROQ_PLACEHOLDER = "your_groq_api_key_here"
_HINDSIGHT_PLACEHOLDER = "your_hindsight_api_key_here"


@dataclass(frozen=True)
class AppConfig:
    """Holds non-secret metadata and safely read environment settings."""

    groq_api_key: Optional[str]
    groq_model: str
    hindsight_base_url: Optional[str]
    hindsight_api_key: Optional[str]
    hindsight_bank_id: str
    incident_db_path: Path
    env_file_exists: bool

    @property
    def has_groq_key(self) -> bool:
        """Return True only when a non-placeholder Groq API key is set."""
        return bool(
            self.groq_api_key
            and self.groq_api_key.strip()
            and self.groq_api_key.strip() != _GROQ_PLACEHOLDER
        )

    @property
    def has_hindsight_url(self) -> bool:
        """Return True when a Hindsight base URL is configured."""
        return bool(self.hindsight_base_url and self.hindsight_base_url.strip())

    @property
    def has_hindsight_api_key(self) -> bool:
        """Return True when a non-placeholder Hindsight API key is set."""
        return bool(
            self.hindsight_api_key
            and self.hindsight_api_key.strip()
            and self.hindsight_api_key.strip() != _HINDSIGHT_PLACEHOLDER
        )


def _resolve_db_path(raw_path: Optional[str]) -> Path:
    if raw_path and raw_path.strip():
        candidate = Path(raw_path.strip())
        return candidate if candidate.is_absolute() else (PROJECT_ROOT / candidate)
    return PROJECT_ROOT / "data" / "incidents.db"


def load_config() -> AppConfig:
    """Load settings from .env (if present) and OS environment variables."""
    env_exists = ENV_PATH.is_file()
    if env_exists:
        # override=True ensures edits to .env are picked up on Streamlit reruns.
        load_dotenv(dotenv_path=ENV_PATH, override=True)

    return AppConfig(
        groq_api_key=os.getenv("GROQ_API_KEY"),
        groq_model=(os.getenv("GROQ_MODEL") or "openai/gpt-oss-120b").strip() or "openai/gpt-oss-120b",
        hindsight_base_url=os.getenv("HINDSIGHT_BASE_URL") or os.getenv("HINDSIGHT_API_URL"),
        hindsight_api_key=os.getenv("HINDSIGHT_API_KEY"),
        hindsight_bank_id=os.getenv("HINDSIGHT_BANK_ID", "incident-response-bank"),
        incident_db_path=_resolve_db_path(os.getenv("INCIDENT_DB_PATH")),
        env_file_exists=env_exists,
    )


def get_configuration_diagnostics(config: AppConfig) -> list[str]:
    """Explain clearly why any external service shows Not Configured."""
    reasons: list[str] = []
    if not config.env_file_exists:
        reasons.append(
            "No `.env` file exists in the project root. Copy `.env.example` to `.env` and add your keys."
        )
    if not config.has_groq_key:
        reasons.append("`GROQ_API_KEY` is missing or still set to `your_groq_api_key_here`.")
    if not config.has_hindsight_url:
        reasons.append("`HINDSIGHT_BASE_URL` (or `HINDSIGHT_API_URL`) is not set.")
    else:
        url = (config.hindsight_base_url or "").strip()
        is_local = url.startswith("http://localhost") or url.startswith("http://127.0.0.1")
        if not is_local and not config.has_hindsight_api_key:
            reasons.append(
                "`HINDSIGHT_API_KEY` is missing or still set to `your_hindsight_api_key_here` for remote Hindsight."
            )
    return reasons
