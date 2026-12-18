"""SQLite persistence and real analytics for the Incident Response Agent.

Why a local SQLite database?
Hindsight stores semantic long-term agent memories, while a local SQLite
database gives the Incident Management and Analytics modules fast, structured,
exact CRUD records and real statistics without mocking any numbers.
"""

from __future__ import annotations

from contextlib import contextmanager
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import io
from pathlib import Path
import sqlite3
from typing import Iterator
import uuid


class DatabaseError(Exception):
    """Raised when an incident database operation fails."""


SEVERITY_OPTIONS = ("Critical", "High", "Medium", "Low")
STATUS_OPTIONS = ("Open", "Investigating", "Mitigated", "Resolved", "Closed")
OUTCOME_OPTIONS = (
    "Pending",
    "Resolved (Successful)",
    "Partially Resolved",
    "Mitigated (Temporary)",
    "Unresolved (Failed Attempt)",
)


@dataclass(frozen=True)
class DatabaseStatus:
    """Real connectivity check result for the local SQLite database."""

    connected: bool
    message: str
    db_path: str
    record_count: int = 0


@dataclass(frozen=True)
class StoredIncident:
    """Structured incident record stored in the local SQLite database."""

    incident_id: str
    title: str
    description: str
    error_logs: str
    severity: str
    status: str = "Open"
    root_cause: str = ""
    resolution_steps: str = ""
    resolution_outcome: str = "Pending"
    ai_summary: str = ""
    hindsight_synced: bool = False
    created_at: str = ""
    updated_at: str = ""


@dataclass(frozen=True)
class IncidentAnalytics:
    """Exact counts and distributions computed from stored database records."""

    total_incidents: int
    open_incidents: int
    resolved_incidents: int
    hindsight_synced_count: int
    by_severity: dict[str, int] = field(default_factory=dict)
    by_status: dict[str, int] = field(default_factory=dict)
    by_outcome: dict[str, int] = field(default_factory=dict)
    recent_incidents: list[StoredIncident] = field(default_factory=list)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def generate_incident_id() -> str:
    """Generate a readable unique incident ID such as INC-20261217-A1B2."""
    date_part = datetime.now(timezone.utc).strftime("%Y%m%d")
    suffix = uuid.uuid4().hex[:4].upper()
    return f"INC-{date_part}-{suffix}"


@contextmanager
def _connect(db_path: Path) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection and guarantee it closes when leaving the context."""
    conn: sqlite3.Connection | None = None
    try:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        yield conn
    except sqlite3.Error as exc:
        raise DatabaseError(f"SQLite database error at '{db_path}': {exc}") from exc
    finally:
        if conn is not None:
            conn.close()


def init_db(db_path: Path) -> None:
    """Create the incidents table if it does not already exist."""
    try:
        with _connect(db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS incidents (
                    incident_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    description TEXT NOT NULL,
                    error_logs TEXT NOT NULL DEFAULT '',
                    severity TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'Open',
                    root_cause TEXT NOT NULL DEFAULT '',
                    resolution_steps TEXT NOT NULL DEFAULT '',
                    resolution_outcome TEXT NOT NULL DEFAULT 'Pending',
                    ai_summary TEXT NOT NULL DEFAULT '',
                    hindsight_synced INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()
    except DatabaseError:
        raise
    except sqlite3.Error as exc:
        raise DatabaseError(f"Failed to initialize database schema: {exc}") from exc


def _row_to_incident(row: sqlite3.Row) -> StoredIncident:
    return StoredIncident(
        incident_id=str(row["incident_id"]),
        title=str(row["title"]),
        description=str(row["description"]),
        error_logs=str(row["error_logs"] or ""),
        severity=str(row["severity"]),
        status=str(row["status"]),
        root_cause=str(row["root_cause"] or ""),
        resolution_steps=str(row["resolution_steps"] or ""),
        resolution_outcome=str(row["resolution_outcome"] or "Pending"),
        ai_summary=str(row["ai_summary"] or ""),
        hindsight_synced=bool(row["hindsight_synced"]),
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
    )


def check_database_connection(db_path: Path) -> DatabaseStatus:
    """Verify SQLite database connectivity and return exact stored record count."""
    try:
        init_db(db_path)
        with _connect(db_path) as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM incidents").fetchone()
            count = int(row["cnt"]) if row else 0
            return DatabaseStatus(
                connected=True,
                message=f"Connected to SQLite database ({count} incident record(s)).",
                db_path=str(db_path),
                record_count=count,
            )
    except Exception as exc:
        return DatabaseStatus(
            connected=False,
            message=f"Database connection error: {exc}",
            db_path=str(db_path),
            record_count=0,
        )


def upsert_incident(incident: StoredIncident, db_path: Path) -> StoredIncident:
    """Insert a new incident or update an existing one by incident_id."""
    if not incident.incident_id or not incident.incident_id.strip():
        raise DatabaseError("Incident ID is required.")
    if not incident.title or not incident.title.strip():
        raise DatabaseError("Incident Title is required.")
    if not incident.description or not incident.description.strip():
        raise DatabaseError("Incident Description is required.")

    init_db(db_path)
    now = _utc_now_iso()
    cleaned_id = incident.incident_id.strip()

    try:
        with _connect(db_path) as conn:
            existing = conn.execute(
                "SELECT created_at FROM incidents WHERE incident_id = ?",
                (cleaned_id,),
            ).fetchone()
            created_at = str(existing["created_at"]) if existing else (incident.created_at or now)
            conn.execute(
                """
                INSERT INTO incidents (
                    incident_id, title, description, error_logs, severity, status,
                    root_cause, resolution_steps, resolution_outcome, ai_summary,
                    hindsight_synced, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(incident_id) DO UPDATE SET
                    title = excluded.title,
                    description = excluded.description,
                    error_logs = excluded.error_logs,
                    severity = excluded.severity,
                    status = excluded.status,
                    root_cause = excluded.root_cause,
                    resolution_steps = excluded.resolution_steps,
                    resolution_outcome = excluded.resolution_outcome,
                    ai_summary = excluded.ai_summary,
                    hindsight_synced = excluded.hindsight_synced,
                    updated_at = excluded.updated_at
                """,
                (
                    cleaned_id,
                    incident.title.strip(),
                    incident.description.strip(),
                    incident.error_logs.strip(),
                    incident.severity.strip(),
                    incident.status.strip(),
                    incident.root_cause.strip(),
                    incident.resolution_steps.strip(),
                    incident.resolution_outcome.strip(),
                    incident.ai_summary.strip(),
                    1 if incident.hindsight_synced else 0,
                    created_at,
                    now,
                ),
            )
            conn.commit()
            row = conn.execute(
                "SELECT * FROM incidents WHERE incident_id = ?",
                (cleaned_id,),
            ).fetchone()
            if row is None:
                raise DatabaseError(f"Incident '{cleaned_id}' could not be read back after saving.")
            return _row_to_incident(row)
    except DatabaseError:
        raise
    except sqlite3.Error as exc:
        raise DatabaseError(f"Failed to save incident '{cleaned_id}': {exc}") from exc


def get_incident(incident_id: str, db_path: Path) -> StoredIncident | None:
    """Fetch one incident by ID, or None if it does not exist."""
    init_db(db_path)
    try:
        with _connect(db_path) as conn:
            row = conn.execute(
                "SELECT * FROM incidents WHERE incident_id = ?",
                (incident_id.strip(),),
            ).fetchone()
            return _row_to_incident(row) if row else None
    except sqlite3.Error as exc:
        raise DatabaseError(f"Failed to fetch incident '{incident_id}': {exc}") from exc


def list_incidents(
    db_path: Path,
    severity_filter: str | None = None,
    status_filter: str | None = None,
    search_query: str | None = None,
) -> list[StoredIncident]:
    """List incidents ordered by most recently updated, with optional filters."""
    init_db(db_path)
    clauses: list[str] = []
    params: list[str] = []

    if severity_filter and severity_filter != "All":
        clauses.append("severity = ?")
        params.append(severity_filter)
    if status_filter and status_filter != "All":
        clauses.append("status = ?")
        params.append(status_filter)
    if search_query and search_query.strip():
        like = f"%{search_query.strip()}%"
        clauses.append("(incident_id LIKE ? OR title LIKE ? OR description LIKE ? OR root_cause LIKE ?)")
        params.extend([like, like, like, like])

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"SELECT * FROM incidents {where_sql} ORDER BY updated_at DESC, created_at DESC"

    try:
        with _connect(db_path) as conn:
            rows = conn.execute(sql, params).fetchall()
            return [_row_to_incident(row) for row in rows]
    except sqlite3.Error as exc:
        raise DatabaseError(f"Failed to list incidents: {exc}") from exc


def mark_hindsight_synced(incident_id: str, synced: bool, db_path: Path) -> None:
    """Update whether an incident has been retained in Hindsight."""
    init_db(db_path)
    try:
        with _connect(db_path) as conn:
            conn.execute(
                "UPDATE incidents SET hindsight_synced = ?, updated_at = ? WHERE incident_id = ?",
                (1 if synced else 0, _utc_now_iso(), incident_id.strip()),
            )
            conn.commit()
    except sqlite3.Error as exc:
        raise DatabaseError(f"Failed to update Hindsight sync flag for '{incident_id}': {exc}") from exc


def delete_incident(incident_id: str, db_path: Path) -> bool:
    """Delete an incident record by ID. Returns True if a row was deleted."""
    init_db(db_path)
    try:
        with _connect(db_path) as conn:
            cursor = conn.execute(
                "DELETE FROM incidents WHERE incident_id = ?",
                (incident_id.strip(),),
            )
            conn.commit()
            return cursor.rowcount > 0
    except sqlite3.Error as exc:
        raise DatabaseError(f"Failed to delete incident '{incident_id}': {exc}") from exc


def get_incident_analytics(db_path: Path) -> IncidentAnalytics:
    """Compute exact statistics directly from stored SQLite incident records."""
    incidents = list_incidents(db_path)
    by_severity: dict[str, int] = {sev: 0 for sev in SEVERITY_OPTIONS}
    by_status: dict[str, int] = {st_name: 0 for st_name in STATUS_OPTIONS}
    by_outcome: dict[str, int] = {}

    open_count = 0
    resolved_count = 0
    synced_count = 0

    for item in incidents:
        by_severity[item.severity] = by_severity.get(item.severity, 0) + 1
        by_status[item.status] = by_status.get(item.status, 0) + 1
        outcome_label = item.resolution_outcome or "Pending"
        by_outcome[outcome_label] = by_outcome.get(outcome_label, 0) + 1

        if item.status in ("Open", "Investigating", "Mitigated"):
            open_count += 1
        if item.status in ("Resolved", "Closed"):
            resolved_count += 1
        if item.hindsight_synced:
            synced_count += 1

    return IncidentAnalytics(
        total_incidents=len(incidents),
        open_incidents=open_count,
        resolved_incidents=resolved_count,
        hindsight_synced_count=synced_count,
        by_severity=by_severity,
        by_status=by_status,
        by_outcome=by_outcome,
        recent_incidents=incidents[:10],
    )


def export_incidents_csv(incidents: list[StoredIncident]) -> str:
    """Serialize stored incidents into a CSV string for reporting."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "incident_id",
            "title",
            "severity",
            "status",
            "resolution_outcome",
            "hindsight_synced",
            "root_cause",
            "resolution_steps",
            "created_at",
            "updated_at",
        ]
    )
    for item in incidents:
        writer.writerow(
            [
                item.incident_id,
                item.title,
                item.severity,
                item.status,
                item.resolution_outcome,
                "Yes" if item.hindsight_synced else "No",
                item.root_cause,
                item.resolution_steps,
                item.created_at,
                item.updated_at,
            ]
        )
    return buf.getvalue()


def export_incidents_markdown(analytics: IncidentAnalytics, incidents: list[StoredIncident]) -> str:
    """Build a human-readable Markdown incident summary report from real DB data."""
    lines = [
        "# Incident Response Agent — Analytics & Incident Report",
        "",
        f"- **Total Incidents:** {analytics.total_incidents}",
        f"- **Active (Open / Investigating / Mitigated):** {analytics.open_incidents}",
        f"- **Resolved / Closed:** {analytics.resolved_incidents}",
        f"- **Synced to Hindsight Memory:** {analytics.hindsight_synced_count}",
        "",
        "## Severity Breakdown",
    ]
    for sev, cnt in analytics.by_severity.items():
        lines.append(f"- **{sev}:** {cnt}")

    lines.extend(["", "## Incident Records"])
    if not incidents:
        lines.append("No incident records stored yet.")
    else:
        for item in incidents:
            lines.extend(
                [
                    f"### {item.incident_id} — {item.title}",
                    f"- **Severity:** {item.severity} | **Status:** {item.status} | **Outcome:** {item.resolution_outcome}",
                    f"- **Hindsight Synced:** {'Yes' if item.hindsight_synced else 'No'}",
                    f"- **Description:** {item.description}",
                    f"- **Root Cause:** {item.root_cause or 'Not recorded yet'}",
                    f"- **Resolution Steps:** {item.resolution_steps or 'Not recorded yet'}",
                    "",
                ]
            )
    return "\n".join(lines)
