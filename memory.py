"""Hindsight memory integration for the Incident Response Agent.

Why this module exists:
It isolates all interactions with the official `hindsight-client` SDK (`retain`,
`recall`, `reflect`, `list_memories`, and `get_version`) so the Streamlit UI
never handles raw HTTP calls or API credentials directly, and every API failure
is caught and reported honestly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
from typing import Any

import aiohttp
from hindsight_client import Hindsight
from hindsight_client_api.exceptions import ApiException, OpenApiException

from src.config import AppConfig, load_config

logger = logging.getLogger(__name__)


class HindsightMemoryError(Exception):
    """Raised when Hindsight configuration is incomplete or an API call fails."""


@dataclass(frozen=True)
class MemoryStatus:
    """Represents the configuration status of Hindsight (never fakes connection)."""

    configured: bool
    message: str


@dataclass(frozen=True)
class ConnectionCheckResult:
    """Result of a real health/version check against the Hindsight API."""

    connected: bool
    message: str
    api_version: str | None = None


@dataclass(frozen=True)
class IncidentRecord:
    """Structured software incident payload stored in Hindsight memory."""

    incident_id: str
    title: str
    description: str
    error_logs: str
    severity: str
    root_cause: str
    resolution_steps: str
    resolution_outcome: str
    resolution_status: str = "Resolved"
    previous_incident_history: str = ""

    def validate(self) -> None:
        """Ensure required incident fields are populated before sending to Hindsight."""
        required = {
            "Incident ID": self.incident_id,
            "Incident Title": self.title,
            "Description": self.description,
            "Severity": self.severity,
            "Root Cause": self.root_cause,
            "Resolution Steps": self.resolution_steps,
            "Resolution Outcome": self.resolution_outcome,
            "Resolution Status": self.resolution_status,
        }
        missing = [label for label, value in required.items() if not value or not value.strip()]
        if missing:
            raise HindsightMemoryError(
                f"Please fill in all required incident fields: {', '.join(missing)}."
            )

    def to_memory_content(self) -> str:
        """Format all incident fields into clear structured text for Hindsight extraction."""
        logs_section = self.error_logs.strip() if self.error_logs and self.error_logs.strip() else "None provided"
        history_section = (
            self.previous_incident_history.strip()
            if self.previous_incident_history and self.previous_incident_history.strip()
            else "None referenced"
        )
        return (
            f"Software Incident Record\n"
            f"Incident ID: {self.incident_id.strip()}\n"
            f"Title: {self.title.strip()}\n"
            f"Severity Classification: {self.severity.strip()}\n"
            f"Resolution Status: {self.resolution_status.strip()}\n"
            f"Description: {self.description.strip()}\n"
            f"Error Logs:\n{logs_section}\n"
            f"Identified Root Cause: {self.root_cause.strip()}\n"
            f"Remediation Actions / Resolution Steps: {self.resolution_steps.strip()}\n"
            f"Resolution Outcome: {self.resolution_outcome.strip()}\n"
            f"Previous Incident History: {history_section}"
        )

    def to_metadata(self) -> dict[str, str]:
        """Build string-only metadata supported by Hindsight's retain API."""
        meta = {
            "incident_id": self.incident_id.strip(),
            "title": self.title.strip(),
            "severity": self.severity.strip(),
            "resolution_status": self.resolution_status.strip(),
            "root_cause": self.root_cause.strip()[:500],
            "resolution_outcome": self.resolution_outcome.strip(),
        }
        if self.previous_incident_history and self.previous_incident_history.strip():
            meta["previous_incident_history"] = self.previous_incident_history.strip()[:500]
        return meta

    def to_tags(self) -> list[str]:
        """Create normalized tags for optional filtering during recall/reflect."""
        severity_tag = f"severity:{self.severity.strip().lower().replace(' ', '_')}"
        status_tag = f"status:{self.resolution_status.strip().lower().replace(' ', '_')}"
        outcome_tag = f"outcome:{self.resolution_outcome.strip().lower().replace(' ', '_')}"
        return ["incident", severity_tag, status_tag, outcome_tag]


@dataclass(frozen=True)
class RetainOutcome:
    """Normalized result returned after a real Hindsight retain call."""

    success: bool
    bank_id: str
    items_count: int
    incident_id: str
    is_async: bool = False
    operation_id: str | None = None


@dataclass(frozen=True)
class RecalledIncident:
    """A single historical memory item returned by Hindsight recall."""

    memory_id: str
    text: str
    memory_type: str
    context: str | None = None
    document_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    occurred_start: str | None = None
    mentioned_at: str | None = None
    chunk_text: str | None = None
    score: float | None = None


@dataclass(frozen=True)
class RecallOutcome:
    """Normalized result returned after a real Hindsight recall call."""

    query: str
    bank_id: str
    results: list[RecalledIncident]


@dataclass(frozen=True)
class ReflectionOutcome:
    """Normalized result returned after a real Hindsight reflect call."""

    query: str
    bank_id: str
    text: str
    based_on_facts: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class StoredMemoryItem:
    """Summary of a memory unit stored in the Hindsight bank."""

    memory_id: str
    text: str
    memory_type: str
    context: str | None = None
    document_id: str | None = None
    tags: list[str] = field(default_factory=list)
    created_at: str | None = None


def _resolve_config(config: AppConfig | None) -> AppConfig:
    return config if config is not None else load_config()


def _extract_api_detail(exc: ApiException) -> str | None:
    """Extract a clean detail message from an ApiException JSON body, if available."""
    body = getattr(exc, "body", None)
    if not body:
        return None
    try:
        parsed = json.loads(body) if isinstance(body, str) else body
        if isinstance(parsed, dict) and parsed.get("detail"):
            return str(parsed["detail"]).strip()
    except (ValueError, TypeError):
        pass
    return None


def _format_api_error(action: str, exc: Exception) -> str:
    """Convert low-level SDK or network exceptions into clear user-facing errors."""
    if isinstance(exc, ApiException):
        status = getattr(exc, "status", "unknown")
        reason = getattr(exc, "reason", str(exc))
        detail = _extract_api_detail(exc)
        detail_suffix = f" Details: {detail}" if detail else ""
        if status in (401, 403):
            return (
                f"Hindsight authentication failed during {action} (HTTP {status}: {reason}). "
                f"Check HINDSIGHT_API_KEY in your .env file.{detail_suffix}"
            )
        if status == 402:
            return (
                f"Hindsight Cloud account requires credits during {action} "
                f"(HTTP 402: {reason}).{detail_suffix}"
            )
        return f"Hindsight API error during {action} (HTTP {status}: {reason}).{detail_suffix}"

    if isinstance(exc, (aiohttp.ClientError, OSError, TimeoutError)):
        return (
            f"Could not connect to Hindsight server during {action}: {exc}. "
            "Verify HINDSIGHT_BASE_URL in .env and ensure the Hindsight server is reachable."
        )

    if isinstance(exc, OpenApiException):
        return f"Hindsight client request failed during {action}: {exc}"

    return f"Unexpected error during Hindsight {action}: {exc}"


def _build_client(config: AppConfig) -> Hindsight:
    """Create a real Hindsight SDK client from environment configuration."""
    if not config.has_hindsight_url:
        raise HindsightMemoryError(
            "HINDSIGHT_BASE_URL is not configured. Copy .env.example to .env and set HINDSIGHT_BASE_URL."
        )

    base_url = config.hindsight_base_url.strip()  # type: ignore[union-attr]
    api_key = config.hindsight_api_key.strip() if config.has_hindsight_api_key and config.hindsight_api_key else None

    # Local http://localhost or 127.0.0.1 servers may not require an API key,
    # whereas hosted Hindsight endpoints require a valid Bearer key.
    is_local = base_url.startswith("http://localhost") or base_url.startswith("http://127.0.0.1")
    if not is_local and not api_key:
        raise HindsightMemoryError(
            "HINDSIGHT_API_KEY is missing or still set to the placeholder value in .env."
        )

    return Hindsight(base_url=base_url, api_key=api_key, timeout=60.0)


def get_hindsight_status(config: AppConfig | None = None) -> MemoryStatus:
    """Report configuration status honestly without claiming a live connection."""
    cfg = _resolve_config(config)
    if not cfg.has_hindsight_url:
        return MemoryStatus(
            configured=False,
            message="HINDSIGHT_BASE_URL is not set in .env.",
        )

    base_url = cfg.hindsight_base_url.strip()  # type: ignore[union-attr]
    is_local = base_url.startswith("http://localhost") or base_url.startswith("http://127.0.0.1")
    if not is_local and not cfg.has_hindsight_api_key:
        return MemoryStatus(
            configured=False,
            message="HINDSIGHT_API_KEY is not set in .env for the configured remote endpoint.",
        )

    return MemoryStatus(
        configured=True,
        message=f"Configured for {base_url} (bank: {cfg.hindsight_bank_id}). Use 'Test Connection' to verify live reachability.",
    )


def check_connection(config: AppConfig | None = None) -> ConnectionCheckResult:
    """Verify live connectivity, authentication, and bank access against Hindsight."""
    cfg = _resolve_config(config)
    try:
        with _build_client(cfg) as client:
            version_resp = client.get_version()
            api_version = getattr(version_resp, "api_version", None)
            try:
                client.list_memories(bank_id=cfg.hindsight_bank_id, limit=1)
            except ApiException as bank_exc:
                # A 404 only means the bank has not been created yet; 401/403 means bad credentials.
                if getattr(bank_exc, "status", None) != 404:
                    raise
            return ConnectionCheckResult(
                connected=True,
                message=(
                    f"Connected to Hindsight API (version: {api_version or 'unknown'}, "
                    f"bank: {cfg.hindsight_bank_id})."
                ),
                api_version=api_version,
            )
    except HindsightMemoryError as exc:
        logger.warning("Hindsight configuration check failed: %s", exc)
        return ConnectionCheckResult(connected=False, message=str(exc))
    except Exception as exc:
        formatted = _format_api_error("connection check", exc)
        logger.warning("Hindsight live connection check failed: %s", formatted)
        return ConnectionCheckResult(connected=False, message=formatted)


def retain_incident(incident: IncidentRecord, config: AppConfig | None = None) -> RetainOutcome:
    """Persist a structured incident record into Hindsight memory."""
    incident.validate()
    cfg = _resolve_config(config)

    try:
        with _build_client(cfg) as client:
            response = client.retain(
                bank_id=cfg.hindsight_bank_id,
                content=incident.to_memory_content(),
                context=f"Incident {incident.incident_id.strip()}: {incident.title.strip()} ({incident.severity.strip()})",
                document_id=incident.incident_id.strip(),
                metadata=incident.to_metadata(),
                tags=incident.to_tags(),
            )
            return RetainOutcome(
                success=bool(getattr(response, "success", True)),
                bank_id=getattr(response, "bank_id", cfg.hindsight_bank_id),
                items_count=int(getattr(response, "items_count", 0) or 0),
                incident_id=incident.incident_id.strip(),
                is_async=bool(getattr(response, "var_async", False)),
                operation_id=getattr(response, "operation_id", None),
            )
    except HindsightMemoryError:
        raise
    except Exception as exc:
        formatted = _format_api_error("retain", exc)
        logger.exception("Hindsight retain failed for incident %s", incident.incident_id.strip())
        raise HindsightMemoryError(formatted) from exc


def _extract_top_score(scores: Any) -> float | None:
    """Extract the highest-priority relevance score from a RecallScores model or dict."""
    if scores is None:
        return None
    for key in ("final", "reranker", "semantic", "keyword"):
        raw = scores.get(key) if isinstance(scores, dict) else getattr(scores, key, None)
        if raw is not None:
            return float(raw)
    return None


def recall_similar_incidents(
    incident_description: str,
    config: AppConfig | None = None,
    max_tokens: int = 4096,
    budget: str = "mid",
    tags: list[str] | None = None,
) -> RecallOutcome:
    """Retrieve historical incidents relevant to the given incident description."""
    query = incident_description.strip()
    if not query:
        raise HindsightMemoryError("Please enter an incident description or search query to recall memories.")

    cfg = _resolve_config(config)
    try:
        with _build_client(cfg) as client:
            response = client.recall(
                bank_id=cfg.hindsight_bank_id,
                query=query,
                max_tokens=max_tokens,
                budget=budget,
                include_chunks=True,
                tags=tags,
            )

            chunks_map = getattr(response, "chunks", None) or {}
            recalled: list[RecalledIncident] = []
            for item in getattr(response, "results", None) or []:
                chunk_id = getattr(item, "chunk_id", None)
                chunk_obj = chunks_map.get(chunk_id) if chunk_id else None
                chunk_text = getattr(chunk_obj, "text", None) if chunk_obj else None

                scores = getattr(item, "scores", None)
                top_score = _extract_top_score(scores)

                recalled.append(
                    RecalledIncident(
                        memory_id=str(getattr(item, "id", "")),
                        text=str(getattr(item, "text", "")),
                        memory_type=str(getattr(item, "type", "unknown")),
                        context=getattr(item, "context", None),
                        document_id=getattr(item, "document_id", None),
                        metadata=dict(getattr(item, "metadata", None) or {}),
                        tags=list(getattr(item, "tags", None) or []),
                        occurred_start=getattr(item, "occurred_start", None),
                        mentioned_at=getattr(item, "mentioned_at", None),
                        chunk_text=chunk_text,
                        score=top_score,
                    )
                )

            return RecallOutcome(
                query=query,
                bank_id=cfg.hindsight_bank_id,
                results=recalled,
            )
    except HindsightMemoryError:
        raise
    except Exception as exc:
        logger.exception("Hindsight recall failed")
        raise HindsightMemoryError(_format_api_error("recall", exc)) from exc


def reflect_on_incidents(
    query: str,
    config: AppConfig | None = None,
    context: str | None = None,
    budget: str = "low",
) -> ReflectionOutcome:
    """Synthesize insights across stored incidents using Hindsight's reflect API."""
    cleaned_query = query.strip()
    if not cleaned_query:
        raise HindsightMemoryError("Please enter a question or incident context for Hindsight reflection.")

    cfg = _resolve_config(config)
    try:
        with _build_client(cfg) as client:
            response = client.reflect(
                bank_id=cfg.hindsight_bank_id,
                query=cleaned_query,
                context=context,
                budget=budget,
                include_facts=True,
            )

            facts: list[str] = []
            based_on = getattr(response, "based_on", None)
            memories_list = None
            if based_on is not None:
                memories_list = (
                    based_on.get("memories")
                    if isinstance(based_on, dict)
                    else getattr(based_on, "memories", None)
                )
            for fact in memories_list or []:
                fact_text = getattr(fact, "text", None) or (fact.get("text") if isinstance(fact, dict) else None)
                if fact_text:
                    facts.append(str(fact_text))

            return ReflectionOutcome(
                query=cleaned_query,
                bank_id=cfg.hindsight_bank_id,
                text=str(getattr(response, "text", "") or ""),
                based_on_facts=facts,
            )
    except HindsightMemoryError:
        raise
    except Exception as exc:
        logger.exception("Hindsight reflect failed")
        raise HindsightMemoryError(_format_api_error("reflect", exc)) from exc


def list_stored_incidents(config: AppConfig | None = None, limit: int = 50) -> list[StoredMemoryItem]:
    """List recently stored memory units from the configured Hindsight bank."""
    cfg = _resolve_config(config)
    try:
        with _build_client(cfg) as client:
            response = client.list_memories(bank_id=cfg.hindsight_bank_id, limit=limit)
            items = getattr(response, "items", None) or []
            results: list[StoredMemoryItem] = []
            for unit in items:
                raw_date = getattr(unit, "var_date", None) or getattr(unit, "updated_at", None)
                unit_type = getattr(unit, "fact_type", None) or getattr(unit, "type", "unknown")
                results.append(
                    StoredMemoryItem(
                        memory_id=str(getattr(unit, "id", "")),
                        text=str(getattr(unit, "text", "")),
                        memory_type=str(unit_type),
                        context=getattr(unit, "context", None),
                        document_id=getattr(unit, "document_id", None),
                        tags=list(getattr(unit, "tags", None) or []),
                        created_at=str(raw_date) if raw_date else None,
                    )
                )
            return results
    except HindsightMemoryError:
        raise
    except Exception as exc:
        logger.exception("Hindsight list_memories failed")
        raise HindsightMemoryError(_format_api_error("list_memories", exc)) from exc


def extract_successful_resolutions(recall_outcome: RecallOutcome | None) -> list[RecalledIncident]:
    """Identify recalled historical incidents whose recorded resolution succeeded."""
    if recall_outcome is None or not recall_outcome.results:
        return []

    successful: list[RecalledIncident] = []
    for item in recall_outcome.results:
        meta = item.metadata or {}
        outcome = str(meta.get("resolution_outcome") or "").lower()
        status = str(meta.get("resolution_status") or "").lower()
        tags_text = " ".join(item.tags or []).lower()
        text_lower = (item.chunk_text or item.text or "").lower()

        is_failed = "unresolved" in outcome or "failed" in outcome or "unresolved" in tags_text
        is_success = (
            "successful" in outcome
            or ("resolved" in outcome and not is_failed)
            or status in ("resolved", "closed")
            or "outcome:resolved_(successful)" in tags_text
            or "resolution outcome: resolved (successful)" in text_lower
        )
        if is_success and not is_failed:
            successful.append(item)
    return successful


def build_comparison_rows(
    current_title: str,
    current_severity: str,
    recall_outcome: RecallOutcome | None,
) -> list[dict[str, str]]:
    """Build structured comparison rows from real recalled Hindsight items."""
    if recall_outcome is None or not recall_outcome.results:
        return []

    rows: list[dict[str, str]] = []
    for item in recall_outcome.results:
        meta = item.metadata or {}
        rows.append(
            {
                "Current Incident": f"{current_title.strip() or 'Current Incident'} ({current_severity})",
                "Historical Incident ID": str(item.document_id or meta.get("incident_id") or item.memory_id[:12]),
                "Historical Title": str(meta.get("title") or item.context or "Recorded Memory"),
                "Historical Severity": str(meta.get("severity") or "Unknown"),
                "Resolution Status": str(meta.get("resolution_status") or "Unknown"),
                "Recorded Outcome": str(meta.get("resolution_outcome") or "Unrecorded"),
                "Similarity Score": f"{item.score:.3f}" if item.score is not None else "N/A",
                "Memory Summary": item.text,
            }
        )
    return rows
