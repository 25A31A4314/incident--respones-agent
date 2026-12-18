"""Groq AI incident investigation engine.

Why keep AI investigation logic in its own module?
Isolating prompt construction, Groq SDK calls, response validation, and API
error handling here keeps the Streamlit UI clean and ensures we never mix
raw API credentials or unvalidated LLM output into frontend code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
import re
from typing import Any

import groq
from groq import Groq

from memory import RecallOutcome, ReflectionOutcome, extract_successful_resolutions
from src.config import AppConfig, load_config

logger = logging.getLogger(__name__)


class GroqAnalysisError(Exception):
    """Raised when Groq configuration is missing or the API returns an error/invalid payload."""


@dataclass(frozen=True)
class IntegrationStatus:
    """Represents the configuration status of Groq AI (never fakes live connectivity)."""

    integrated: bool
    configured: bool
    message: str


@dataclass(frozen=True)
class GroqConnectionResult:
    """Result of a real connectivity check against the Groq API."""

    connected: bool
    message: str
    model_count: int | None = None


@dataclass(frozen=True)
class IncidentInvestigationRequest:
    """Validated current incident submitted by the engineer for AI investigation."""

    title: str
    description: str
    error_logs: str
    severity: str

    def validate(self) -> None:
        """Ensure sufficient incident details are provided before calling Groq."""
        if not self.description or not self.description.strip():
            raise GroqAnalysisError("Please enter an incident description before running an investigation.")
        if not self.severity or not self.severity.strip():
            raise GroqAnalysisError("Please select an incident severity.")


@dataclass(frozen=True)
class RootCauseHypothesis:
    """One possible root cause returned by Groq, explicitly distinguishing evidence vs hypothesis."""

    hypothesis: str
    basis: str
    confidence: str
    reasoning: str


@dataclass(frozen=True)
class TroubleshootingStep:
    """One recommended troubleshooting action requiring human review."""

    step: str
    rationale: str
    evidence_status: str
    requires_human_review: bool = True


@dataclass(frozen=True)
class InvestigationReport:
    """Structured investigation returned by Groq, grounded in Hindsight context when available."""

    model: str
    incident_summary: str
    severity_classification: str
    severity_rationale: str
    historical_evidence_summary: str
    historical_comparison: str
    potential_impact: str
    possible_root_causes: list[RootCauseHypothesis] = field(default_factory=list)
    recommended_troubleshooting_steps: list[TroubleshootingStep] = field(default_factory=list)
    preventive_measures: list[str] = field(default_factory=list)
    human_review_notice: str = (
        "Human review required: No commands or infrastructure changes are executed automatically."
    )
    used_historical_evidence: bool = False


SYSTEM_PROMPT = """You are an expert Site Reliability Engineer (SRE) and incident response investigator.

Your job is to analyze a software incident using ONLY:
1. The current incident details (title, severity, description, and error logs).
2. Any real historical incidents retrieved from Hindsight memory (provided in the prompt).

STRICT RULES:
- NEVER invent, fabricate, or assume historical incidents if none are provided.
- NEVER claim that a fix previously worked unless the provided Hindsight records explicitly state that it succeeded.
- ALWAYS clearly distinguish between facts grounded in Hindsight historical evidence ("Historical Evidence") and new reasoning ("New AI Hypothesis").
- For troubleshooting steps, mark "evidence_status" as "Backed by Historical Evidence" ONLY when directly supported by a provided Hindsight record; otherwise mark it "Unverified AI Suggestion".
- NEVER claim to have executed commands or changed infrastructure; every recommendation requires human review.

Respond with a single valid JSON object matching this exact structure:
{
  "incident_summary": "Concise technical summary of the current incident, error logs, and severity.",
  "severity_classification": "Critical, High, Medium, or Low",
  "severity_rationale": "Why this severity classification is appropriate based on impact and error logs.",
  "historical_evidence_summary": "Summary of relevant Hindsight historical records provided, or explicitly state that no historical evidence was available.",
  "historical_comparison": "Direct comparison of similarities/differences between the current incident and retrieved past incidents, or state that no historical records were available for comparison.",
  "potential_impact": "Assessment of service, user, and operational impact given the severity and symptoms.",
  "possible_root_causes": [
    {
      "hypothesis": "Clear root cause hypothesis",
      "basis": "Historical Evidence or New AI Hypothesis",
      "confidence": "High, Medium, or Low",
      "reasoning": "Why this cause fits the logs/symptoms and whether it matches past incidents"
    }
  ],
  "recommended_troubleshooting_steps": [
    {
      "step": "Concrete diagnostic or remediation step for an engineer to review",
      "rationale": "What this step checks or mitigates",
      "evidence_status": "Backed by Historical Evidence or Unverified AI Suggestion",
      "requires_human_review": true
    }
  ],
  "preventive_measures": [
    "Concrete long-term preventive measure or monitoring improvement to prevent recurrence"
  ],
  "human_review_notice": "Explicit reminder that an engineer must review and approve all steps before running commands or changing infrastructure."
}
"""


def _resolve_config(config: AppConfig | None) -> AppConfig:
    return config if config is not None else load_config()


def get_groq_status(config: AppConfig | None = None) -> IntegrationStatus:
    """Report honest Groq configuration state without pretending to be connected."""
    cfg = _resolve_config(config)
    if not cfg.has_groq_key:
        return IntegrationStatus(
            integrated=True,
            configured=False,
            message="GROQ_API_KEY is not set in .env (or still uses the placeholder value).",
        )
    return IntegrationStatus(
        integrated=True,
        configured=True,
        message=f"Configured for model `{cfg.groq_model}`. Use 'Test Groq Connection' to verify live API access.",
    )


def _format_groq_error(action: str, exc: Exception) -> str:
    """Turn Groq SDK exceptions into clear, beginner-friendly messages."""
    if isinstance(exc, groq.AuthenticationError):
        return (
            f"Groq authentication failed during {action}. "
            "Check that GROQ_API_KEY in your .env file is valid."
        )
    if isinstance(exc, groq.PermissionDeniedError):
        return f"Groq API permission denied during {action}: {exc}"
    if isinstance(exc, groq.RateLimitError):
        return f"Groq API rate limit reached during {action}. Please wait a moment and try again."
    if isinstance(exc, groq.APITimeoutError):
        return f"Groq API request timed out during {action}. Please try again."
    if isinstance(exc, groq.APIConnectionError):
        return (
            f"Could not reach the Groq API during {action}: {exc}. "
            "Check your internet connection or firewall."
        )
    if isinstance(exc, groq.BadRequestError):
        return f"Groq rejected the request during {action}: {exc}"
    if isinstance(exc, groq.APIStatusError):
        return f"Groq API returned HTTP {exc.status_code} during {action}: {exc.message}"
    if isinstance(exc, groq.GroqError):
        return f"Groq SDK error during {action}: {exc}"
    return f"Unexpected error during Groq {action}: {exc}"


def _build_groq_client(config: AppConfig) -> Groq:
    """Instantiate an official Groq SDK client from environment variables."""
    if not config.has_groq_key or not config.groq_api_key:
        raise GroqAnalysisError(
            "GROQ_API_KEY is not configured. Copy .env.example to .env and set your real Groq API key."
        )
    return Groq(api_key=config.groq_api_key.strip(), timeout=60.0)


def check_groq_connection(config: AppConfig | None = None) -> GroqConnectionResult:
    """Verify live Groq API access by listing available models."""
    cfg = _resolve_config(config)
    try:
        client = _build_groq_client(cfg)
        models_resp = client.models.list()
        model_list = getattr(models_resp, "data", None) or []
        return GroqConnectionResult(
            connected=True,
            message=f"Connected to Groq API ({len(model_list)} model(s) accessible).",
            model_count=len(model_list),
        )
    except GroqAnalysisError as exc:
        logger.warning("Groq configuration check failed: %s", exc)
        return GroqConnectionResult(connected=False, message=str(exc))
    except Exception as exc:
        formatted = _format_groq_error("connection check", exc)
        logger.warning("Groq live connection check failed: %s", formatted)
        return GroqConnectionResult(connected=False, message=formatted)


def _format_hindsight_context(
    recall_outcome: RecallOutcome | None,
    reflection_outcome: ReflectionOutcome | None,
    hindsight_error: str | None,
) -> tuple[str, bool]:
    """Serialize real Hindsight evidence into explicit prompt context."""
    if hindsight_error:
        return (
            f"HINDSIGHT MEMORY STATUS: Unavailable ({hindsight_error}).\n"
            "No historical incidents were retrieved. Do NOT invent any past incidents.",
            False,
        )

    if recall_outcome is None or not recall_outcome.results:
        return (
            "HINDSIGHT MEMORY STATUS: Connected, but 0 matching historical incidents were found.\n"
            "Do NOT invent any past incidents.",
            False,
        )

    lines = [
        f"HINDSIGHT RECALLED HISTORICAL INCIDENTS ({len(recall_outcome.results)} item(s) from bank '{recall_outcome.bank_id}'):"
    ]
    for idx, item in enumerate(recall_outcome.results, start=1):
        lines.append(f"\n--- Historical Record #{idx} ---")
        lines.append(f"Type: {item.memory_type}")
        if item.document_id:
            lines.append(f"Incident ID: {item.document_id}")
        if item.score is not None:
            lines.append(f"Relevance Score: {item.score:.3f}")
        if item.metadata:
            lines.append(f"Metadata: {json.dumps(item.metadata)}")
        lines.append(f"Memory Text: {item.text}")
        if item.chunk_text:
            lines.append(f"Full Stored Record:\n{item.chunk_text}")

    successful_matches = extract_successful_resolutions(recall_outcome)
    if successful_matches:
        ids = [
            str(m.document_id or (m.metadata or {}).get("incident_id") or m.memory_id[:12])
            for m in successful_matches
        ]
        lines.append(
            f"\n--- Verified Successful Historical Resolutions ({len(successful_matches)}) ---"
        )
        lines.append(f"Incident IDs with recorded successful resolutions: {', '.join(ids)}")

    if reflection_outcome and reflection_outcome.text:
        lines.append("\n--- Hindsight Reflection Summary ---")
        lines.append(reflection_outcome.text)

    return "\n".join(lines), True


def _strip_markdown_code_fence(raw_text: str) -> str:
    """Remove only an outer Markdown code fence (e.g. ```json ... ```) if present."""
    cleaned = raw_text.strip()
    match = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\n?```", cleaned, flags=re.IGNORECASE | re.DOTALL)
    return match.group(1).strip() if match else cleaned


def _parse_investigation_json(
    raw_text: str,
    model: str,
    used_history: bool,
    fallback_severity: str = "High",
) -> InvestigationReport:
    """Validate and normalize Groq's JSON response into an InvestigationReport."""
    if not raw_text or not raw_text.strip():
        raise GroqAnalysisError("Groq returned an empty response.")

    cleaned = _strip_markdown_code_fence(raw_text)

    try:
        payload: dict[str, Any] = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise GroqAnalysisError(f"Groq returned invalid JSON output: {exc}") from exc

    if not isinstance(payload, dict):
        raise GroqAnalysisError("Groq response JSON must be an object.")

    required_keys = (
        "incident_summary",
        "historical_evidence_summary",
        "potential_impact",
        "possible_root_causes",
        "recommended_troubleshooting_steps",
    )
    missing = [key for key in required_keys if key not in payload]
    if missing:
        raise GroqAnalysisError(
            f"Groq response was missing required field(s): {', '.join(missing)}."
        )

    root_causes: list[RootCauseHypothesis] = []
    raw_causes = payload.get("possible_root_causes")
    if not isinstance(raw_causes, list):
        raise GroqAnalysisError("Groq response field 'possible_root_causes' must be a list.")
    for item in raw_causes:
        if not isinstance(item, dict):
            continue
        hypothesis = str(item.get("hypothesis", "")).strip()
        if not hypothesis:
            continue
        raw_basis = str(item.get("basis", "New AI Hypothesis")).strip()
        if not used_history or "historical" not in raw_basis.lower():
            basis = "New AI Hypothesis"
        else:
            basis = "Historical Evidence"
        root_causes.append(
            RootCauseHypothesis(
                hypothesis=hypothesis,
                basis=basis,
                confidence=str(item.get("confidence", "Medium")).strip() or "Medium",
                reasoning=str(item.get("reasoning", "")).strip(),
            )
        )

    steps: list[TroubleshootingStep] = []
    raw_steps = payload.get("recommended_troubleshooting_steps")
    if not isinstance(raw_steps, list):
        raise GroqAnalysisError("Groq response field 'recommended_troubleshooting_steps' must be a list.")
    for item in raw_steps:
        if not isinstance(item, dict):
            continue
        step_text = str(item.get("step", "")).strip()
        if not step_text:
            continue
        raw_ev = str(item.get("evidence_status", "Unverified AI Suggestion")).strip()
        if not used_history or "historical" not in raw_ev.lower():
            ev_status = "Unverified AI Suggestion"
        else:
            ev_status = "Backed by Historical Evidence"
        steps.append(
            TroubleshootingStep(
                step=step_text,
                rationale=str(item.get("rationale", "")).strip(),
                evidence_status=ev_status,
                requires_human_review=True,
            )
        )

    raw_sev = str(payload.get("severity_classification", fallback_severity)).strip()
    severity_classification = raw_sev if raw_sev in {"Critical", "High", "Medium", "Low"} else fallback_severity
    severity_rationale = str(
        payload.get("severity_rationale", "Classified based on submitted severity and incident symptoms.")
    ).strip()

    preventive_measures: list[str] = []
    raw_prev = payload.get("preventive_measures") or []
    if isinstance(raw_prev, list):
        for item in raw_prev:
            text_item = str(item).strip()
            if text_item:
                preventive_measures.append(text_item)

    if used_history:
        historical_comparison = str(
            payload.get(
                "historical_comparison",
                "Compared current incident symptoms against retrieved Hindsight memory records.",
            )
        ).strip()
    else:
        historical_comparison = (
            "No historical incidents were available from Hindsight for comparison."
        )

    return InvestigationReport(
        model=model,
        incident_summary=str(payload["incident_summary"]).strip(),
        severity_classification=severity_classification,
        severity_rationale=severity_rationale,
        historical_evidence_summary=str(payload["historical_evidence_summary"]).strip(),
        historical_comparison=historical_comparison,
        potential_impact=str(payload["potential_impact"]).strip(),
        possible_root_causes=root_causes,
        recommended_troubleshooting_steps=steps,
        preventive_measures=preventive_measures,
        human_review_notice=str(
            payload.get(
                "human_review_notice",
                "Human review required: No server commands or infrastructure changes are executed automatically.",
            )
        ).strip(),
        used_historical_evidence=used_history,
    )


def investigate_incident(
    request: IncidentInvestigationRequest,
    config: AppConfig | None = None,
    recall_outcome: RecallOutcome | None = None,
    reflection_outcome: ReflectionOutcome | None = None,
    hindsight_error: str | None = None,
) -> InvestigationReport:
    """Analyze a software incident with Groq, grounded in recalled Hindsight history."""
    request.validate()
    cfg = _resolve_config(config)
    client = _build_groq_client(cfg)

    history_block, used_history = _format_hindsight_context(
        recall_outcome=recall_outcome,
        reflection_outcome=reflection_outcome,
        hindsight_error=hindsight_error,
    )

    logs_text = request.error_logs.strip() if request.error_logs and request.error_logs.strip() else "None provided"
    title_text = request.title.strip() if request.title and request.title.strip() else "Untitled Incident"

    user_prompt = (
        f"CURRENT INCIDENT DETAILS\n"
        f"Title: {title_text}\n"
        f"Severity: {request.severity.strip()}\n"
        f"Description:\n{request.description.strip()}\n\n"
        f"Error Logs:\n{logs_text}\n\n"
        f"HISTORICAL MEMORY CONTEXT (FROM HINDSIGHT)\n"
        f"{history_block}"
    )

    try:
        completion = client.chat.completions.create(
            model=cfg.groq_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
            max_tokens=1600,
            response_format={"type": "json_object"},
        )
    except Exception as exc:
        logger.exception("Groq incident investigation failed for model %s", cfg.groq_model)
        raise GroqAnalysisError(_format_groq_error("incident investigation", exc)) from exc

    choices = getattr(completion, "choices", None) or []
    if not choices or not getattr(choices[0], "message", None):
        raise GroqAnalysisError("Groq API returned a completion without message content.")

    raw_content = getattr(choices[0].message, "content", None) or ""
    return _parse_investigation_json(
        raw_text=raw_content,
        model=cfg.groq_model,
        used_history=used_history,
        fallback_severity=request.severity.strip(),
    )
