"""End-to-end verification tests for the Incident Response Agent."""

import json
import os
from pathlib import Path
import tempfile
import unittest

from unittest.mock import MagicMock, patch

from hindsight_client_api.exceptions import ApiException
from hindsight_client_api.models.recall_scores import RecallScores
from streamlit.testing.v1 import AppTest

from ai_engine import (
    GroqAnalysisError,
    IncidentInvestigationRequest,
    _parse_investigation_json,
    _strip_markdown_code_fence,
    check_groq_connection,
    get_groq_status,
    investigate_incident,
)
from database import (
    StoredIncident,
    check_database_connection,
    delete_incident,
    export_incidents_csv,
    export_incidents_markdown,
    get_incident,
    get_incident_analytics,
    list_incidents,
    mark_hindsight_synced,
    upsert_incident,
)
from memory import (
    HindsightMemoryError,
    IncidentRecord,
    RecallOutcome,
    RecalledIncident,
    _extract_top_score,
    build_comparison_rows,
    check_connection,
    extract_successful_resolutions,
    get_hindsight_status,
    recall_similar_incidents,
    reflect_on_incidents,
    retain_incident,
)
from src.config import AppConfig, get_configuration_diagnostics, load_config


class TestConfigurationAndDiagnostics(unittest.TestCase):
    def test_placeholder_keys_are_rejected(self) -> None:
        cfg = AppConfig(
            groq_api_key="your_groq_api_key_here",
            groq_model="llama-3.3-70b-versatile",
            hindsight_base_url="https://api.hindsight.vectorize.io",
            hindsight_api_key="your_hindsight_api_key_here",
            hindsight_bank_id="incident-response-bank",
            incident_db_path=Path("data/incidents.db"),
            env_file_exists=False,
        )
        self.assertFalse(cfg.has_groq_key)
        self.assertFalse(cfg.has_hindsight_api_key)
        self.assertFalse(get_groq_status(cfg).configured)
        self.assertFalse(get_hindsight_status(cfg).configured)

        diagnostics = get_configuration_diagnostics(cfg)
        self.assertEqual(len(diagnostics), 3)

    def test_hindsight_api_url_fallback_supported(self) -> None:
        prev_base = os.environ.pop("HINDSIGHT_BASE_URL", None)
        prev_api = os.environ.get("HINDSIGHT_API_URL")
        os.environ["HINDSIGHT_API_URL"] = "http://localhost:8888"
        try:
            with patch("src.config.ENV_PATH", Path("__nonexistent_test_env__")):
                cfg = load_config()
            self.assertTrue(cfg.has_hindsight_url)
            self.assertEqual(cfg.hindsight_base_url, "http://localhost:8888")
        finally:
            os.environ.pop("HINDSIGHT_API_URL", None)
            if prev_base is not None:
                os.environ["HINDSIGHT_BASE_URL"] = prev_base
            if prev_api is not None:
                os.environ["HINDSIGHT_API_URL"] = prev_api


class TestSQLiteDatabaseAndAnalytics(unittest.TestCase):
    def test_database_crud_analytics_and_exports(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test_incidents.db"

            status = check_database_connection(db_path)
            self.assertTrue(status.connected)
            self.assertEqual(status.record_count, 0)

            created = upsert_incident(
                StoredIncident(
                    incident_id="INC-TEST-001",
                    title="PostgreSQL Pool Timeout",
                    description="Checkout API timing out waiting for DB connections.",
                    error_logs="OperationalError: timeout expired",
                    severity="Critical",
                    status="Investigating",
                    root_cause="Unclosed connections in retry handler",
                    resolution_steps="Increased pool timeout and patched context manager",
                    resolution_outcome="Resolved (Successful)",
                    ai_summary="Pool exhaustion during retry storm.",
                ),
                db_path=db_path,
            )
            self.assertEqual(created.incident_id, "INC-TEST-001")
            self.assertFalse(created.hindsight_synced)

            fetched = get_incident("INC-TEST-001", db_path)
            self.assertIsNotNone(fetched)
            assert fetched is not None
            self.assertEqual(fetched.severity, "Critical")

            mark_hindsight_synced("INC-TEST-001", True, db_path)
            filtered = list_incidents(db_path, severity_filter="Critical", search_query="Pool")
            self.assertEqual(len(filtered), 1)
            self.assertTrue(filtered[0].hindsight_synced)

            analytics = get_incident_analytics(db_path)
            self.assertEqual(analytics.total_incidents, 1)
            self.assertEqual(analytics.open_incidents, 1)
            self.assertEqual(analytics.hindsight_synced_count, 1)
            self.assertEqual(analytics.by_severity["Critical"], 1)

            csv_text = export_incidents_csv(filtered)
            md_text = export_incidents_markdown(analytics, filtered)
            self.assertIn("INC-TEST-001", csv_text)
            self.assertIn("PostgreSQL Pool Timeout", md_text)

            self.assertTrue(delete_incident("INC-TEST-001", db_path))
            self.assertEqual(get_incident_analytics(db_path).total_incidents, 0)


class TestGroqAndHindsightErrorHandling(unittest.TestCase):
    def test_groq_missing_key_and_json_guardrails(self) -> None:
        cfg = AppConfig(
            groq_api_key=None,
            groq_model="llama-3.3-70b-versatile",
            hindsight_base_url=None,
            hindsight_api_key=None,
            hindsight_bank_id="incident-response-bank",
            incident_db_path=Path("data/incidents.db"),
            env_file_exists=False,
        )
        conn_res = check_groq_connection(cfg)
        self.assertFalse(conn_res.connected)

        req = IncidentInvestigationRequest(
            title="DB Connection Timeout",
            description="Checkout service failing on DB acquire",
            error_logs="TimeoutError: connection pool exhausted",
            severity="High",
        )
        with self.assertRaises(GroqAnalysisError):
            investigate_incident(req, config=cfg)

        sample_json = json.dumps(
            {
                "incident_summary": "Checkout service hit DB connection pool exhaustion.",
                "severity_classification": "Critical",
                "severity_rationale": "Blocks all checkout transactions.",
                "historical_evidence_summary": "No prior records.",
                "historical_comparison": "None.",
                "potential_impact": "Checkout outage.",
                "possible_root_causes": [
                    {
                        "hypothesis": "Leaked connections on exception path",
                        "basis": "Historical Evidence",
                        "confidence": "High",
                        "reasoning": "Matches timeout pattern.",
                    }
                ],
                "recommended_troubleshooting_steps": [
                    {
                        "step": "Inspect active connections in pg_stat_activity",
                        "rationale": "Confirm idle-in-transaction sessions.",
                        "evidence_status": "Backed by Historical Evidence",
                    }
                ],
                "preventive_measures": ["Enforce connection pool max lifetime and alerts."],
            }
        )
        report = _parse_investigation_json(
            sample_json,
            model="llama-3.3-70b-versatile",
            used_history=False,
            fallback_severity="High",
        )
        self.assertEqual(report.severity_classification, "Critical")
        self.assertEqual(report.possible_root_causes[0].basis, "New AI Hypothesis")
        self.assertEqual(
            report.recommended_troubleshooting_steps[0].evidence_status,
            "Unverified AI Suggestion",
        )
        self.assertTrue(report.recommended_troubleshooting_steps[0].requires_human_review)
        self.assertEqual(len(report.preventive_measures), 1)
        self.assertIn("No historical incidents were available", report.historical_comparison)

        fenced = f"```json\n{sample_json}\n```"
        self.assertEqual(_strip_markdown_code_fence(fenced), sample_json)
        fenced_report = _parse_investigation_json(fenced, "llama-3.3-70b-versatile", True, "High")
        self.assertEqual(fenced_report.possible_root_causes[0].basis, "Historical Evidence")
        self.assertEqual(
            fenced_report.recommended_troubleshooting_steps[0].evidence_status,
            "Backed by Historical Evidence",
        )

    def test_hindsight_validation_unreachable_and_comparison(self) -> None:
        cfg_down = AppConfig(
            groq_api_key=None,
            groq_model="llama-3.3-70b-versatile",
            hindsight_base_url="http://127.0.0.1:59999",
            hindsight_api_key=None,
            hindsight_bank_id="incident-response-bank",
            incident_db_path=Path("data/incidents.db"),
            env_file_exists=False,
        )
        conn_res = check_connection(cfg_down)
        self.assertFalse(conn_res.connected)

        with self.assertRaises(HindsightMemoryError):
            retain_incident(
                IncidentRecord("", "Title", "Desc", "", "High", "Root", "Steps", "Resolved"),
                config=cfg_down,
            )
        with self.assertRaises(HindsightMemoryError):
            recall_similar_incidents("db pool timeout", config=cfg_down)
        with self.assertRaises(HindsightMemoryError):
            reflect_on_incidents("past db timeouts", config=cfg_down)

        rows = build_comparison_rows(
            current_title="Checkout Timeout",
            current_severity="Critical",
            recall_outcome=RecallOutcome(
                query="timeout",
                bank_id="incident-response-bank",
                results=[
                    RecalledIncident(
                        memory_id="mem-1",
                        text="Previous DB pool leak resolved by closing connections.",
                        memory_type="experience",
                        document_id="INC-2025-099",
                        metadata={"title": "Pool Leak", "severity": "High", "resolution_outcome": "Resolved (Successful)"},
                        score=0.912,
                    )
                ],
            ),
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["Historical Incident ID"], "INC-2025-099")

    def test_extract_top_score_supports_recall_scores_model_and_dict(self) -> None:
        model_scores = RecallScores(final=0.875, reranker=0.82, semantic=0.79, keyword=0.5)
        self.assertAlmostEqual(_extract_top_score(model_scores) or 0.0, 0.875)
        self.assertAlmostEqual(_extract_top_score({"semantic": 0.64}) or 0.0, 0.64)
        self.assertIsNone(_extract_top_score(None))

    def test_check_connection_success_and_rejects_unauthorized_bank_access(self) -> None:
        cfg = AppConfig(
            groq_api_key=None,
            groq_model="openai/gpt-oss-120b",
            hindsight_base_url="https://api.hindsight.vectorize.io",
            hindsight_api_key="test-key-for-unit-test",
            hindsight_bank_id="incident-response-bank",
            incident_db_path=Path("data/incidents.db"),
            env_file_exists=False,
        )
        fake_client = MagicMock()
        fake_client.__enter__.return_value = fake_client
        fake_client.get_version.return_value = MagicMock(api_version="1.2.0")
        fake_client.list_memories.return_value = MagicMock(items=[])

        with patch("memory._build_client", return_value=fake_client):
            ok_res = check_connection(cfg)
        self.assertTrue(ok_res.connected)
        self.assertEqual(ok_res.api_version, "1.2.0")

        fake_client.list_memories.side_effect = ApiException(status=401, reason="Unauthorized")
        with patch("memory._build_client", return_value=fake_client):
            res = check_connection(cfg)

        self.assertFalse(res.connected)
        self.assertIn("authentication failed", res.message.lower())

        fake_client.retain.side_effect = ApiException(
            status=402,
            reason="Payment Required",
            body='{"detail":"Insufficient credits. Please add credits to continue."}',
        )
        with patch("memory._build_client", return_value=fake_client):
            with self.assertRaises(HindsightMemoryError) as ctx:
                retain_incident(
                    IncidentRecord(
                        "INC-402",
                        "Test",
                        "Desc",
                        "",
                        "High",
                        "Root",
                        "Steps",
                        "Resolved (Successful)",
                    ),
                    config=cfg,
                )
        self.assertIn("Insufficient credits", str(ctx.exception))

    def test_retain_incident_stores_all_required_fields(self) -> None:
        cfg = AppConfig(
            groq_api_key=None,
            groq_model="openai/gpt-oss-120b",
            hindsight_base_url="http://localhost:8888",
            hindsight_api_key=None,
            hindsight_bank_id="incident-response-bank",
            incident_db_path=Path("data/incidents.db"),
            env_file_exists=False,
        )
        fake_client = MagicMock()
        fake_client.__enter__.return_value = fake_client
        fake_client.retain.return_value = MagicMock(
            success=True,
            bank_id="incident-response-bank",
            items_count=1,
            var_async=False,
            operation_id=None,
        )
        record = IncidentRecord(
            incident_id="INC-2026-101",
            title="PostgreSQL Pool Exhaustion",
            description="Checkout API timed out acquiring connections.",
            error_logs="QueuePool limit reached",
            severity="Critical",
            root_cause="Unclosed DB sessions in retry loop",
            resolution_steps="Wrapped session in context manager and raised pool_size.",
            resolution_outcome="Resolved (Successful)",
            resolution_status="Resolved",
            previous_incident_history="Similar to INC-2025-099",
        )
        with patch("memory._build_client", return_value=fake_client):
            outcome = retain_incident(record, config=cfg)

        self.assertTrue(outcome.success)
        self.assertEqual(outcome.incident_id, "INC-2026-101")
        kwargs = fake_client.retain.call_args.kwargs
        self.assertEqual(kwargs["bank_id"], "incident-response-bank")
        self.assertEqual(kwargs["document_id"], "INC-2026-101")
        self.assertIn("Severity Classification: Critical", kwargs["content"])
        self.assertIn("Resolution Status: Resolved", kwargs["content"])
        self.assertIn("Previous Incident History: Similar to INC-2025-099", kwargs["content"])
        self.assertEqual(kwargs["metadata"]["resolution_status"], "Resolved")
        self.assertIn("status:resolved", kwargs["tags"])

    def test_recall_similar_incidents_and_successful_resolution_identification(self) -> None:
        cfg = AppConfig(
            groq_api_key=None,
            groq_model="openai/gpt-oss-120b",
            hindsight_base_url="http://localhost:8888",
            hindsight_api_key=None,
            hindsight_bank_id="incident-response-bank",
            incident_db_path=Path("data/incidents.db"),
            env_file_exists=False,
        )
        fake_item_ok = MagicMock(
            id="mem-ok",
            text="Fixed DB pool exhaustion by closing leaked sessions.",
            type="experience",
            context="Incident INC-2025-099",
            document_id="INC-2025-099",
            metadata={
                "incident_id": "INC-2025-099",
                "title": "Pool Leak",
                "severity": "High",
                "resolution_status": "Resolved",
                "resolution_outcome": "Resolved (Successful)",
            },
            tags=["incident", "outcome:resolved_(successful)"],
            occurred_start=None,
            mentioned_at=None,
            chunk_id="chunk-1",
            scores=RecallScores(final=0.93, reranker=0.91, semantic=0.88, keyword=0.7),
        )
        fake_item_fail = MagicMock(
            id="mem-fail",
            text="Restarting pod alone did not resolve DB pool leak.",
            type="experience",
            context="Incident INC-2025-088",
            document_id="INC-2025-088",
            metadata={
                "incident_id": "INC-2025-088",
                "title": "Restart Failed",
                "severity": "High",
                "resolution_status": "Investigating",
                "resolution_outcome": "Unresolved (Failed Attempt)",
            },
            tags=["incident", "outcome:unresolved_(failed_attempt)"],
            occurred_start=None,
            mentioned_at=None,
            chunk_id=None,
            scores=RecallScores(final=0.71, reranker=None, semantic=0.71, keyword=None),
        )
        fake_client = MagicMock()
        fake_client.__enter__.return_value = fake_client
        fake_client.recall.return_value = MagicMock(
            results=[fake_item_ok, fake_item_fail],
            chunks={"chunk-1": MagicMock(text="Full INC-2025-099 record")},
        )

        with patch("memory._build_client", return_value=fake_client):
            recalled = recall_similar_incidents("DB pool timeout", config=cfg)

        self.assertEqual(len(recalled.results), 2)
        self.assertAlmostEqual(recalled.results[0].score or 0.0, 0.93)
        self.assertEqual(recalled.results[0].chunk_text, "Full INC-2025-099 record")

        successful = extract_successful_resolutions(recalled)
        self.assertEqual([s.document_id for s in successful], ["INC-2025-099"])
        cmp_rows = build_comparison_rows("New DB Timeout", "Critical", recalled)
        self.assertEqual(cmp_rows[0]["Resolution Status"], "Resolved")

    def test_groq_investigation_uses_hindsight_memories_when_available(self) -> None:
        cfg = AppConfig(
            groq_api_key="gsk_unit_test_dummy_value",
            groq_model="openai/gpt-oss-120b",
            hindsight_base_url="http://localhost:8888",
            hindsight_api_key=None,
            hindsight_bank_id="incident-response-bank",
            incident_db_path=Path("data/incidents.db"),
            env_file_exists=False,
        )
        recalled = RecallOutcome(
            query="DB timeout",
            bank_id="incident-response-bank",
            results=[
                RecalledIncident(
                    memory_id="mem-ok",
                    text="Closing leaked SQLAlchemy sessions resolved pool exhaustion.",
                    memory_type="experience",
                    document_id="INC-2025-099",
                    metadata={
                        "incident_id": "INC-2025-099",
                        "title": "Pool Leak",
                        "severity": "High",
                        "resolution_status": "Resolved",
                        "resolution_outcome": "Resolved (Successful)",
                    },
                    tags=["incident", "outcome:resolved_(successful)"],
                    score=0.93,
                )
            ],
        )
        fake_response_json = json.dumps(
            {
                "incident_summary": "Checkout API hit DB connection pool exhaustion.",
                "severity_classification": "Critical",
                "severity_rationale": "Blocks customer checkout.",
                "historical_evidence_summary": "Matches INC-2025-099.",
                "historical_comparison": "Same QueuePool exhaustion pattern as INC-2025-099.",
                "potential_impact": "Checkout failures.",
                "possible_root_causes": [
                    {
                        "hypothesis": "Leaked SQLAlchemy sessions",
                        "basis": "Historical Evidence",
                        "confidence": "High",
                        "reasoning": "Directly observed in INC-2025-099.",
                    }
                ],
                "recommended_troubleshooting_steps": [
                    {
                        "step": "Audit session context managers and pool checkout metrics.",
                        "rationale": "Worked in INC-2025-099.",
                        "evidence_status": "Backed by Historical Evidence",
                    }
                ],
                "preventive_measures": ["Alert at 80% pool utilization."],
            }
        )
        fake_groq = MagicMock()
        fake_groq.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content=fake_response_json))]
        )

        req = IncidentInvestigationRequest(
            title="Checkout DB Timeout",
            description="Checkout returning 504 on DB acquire",
            error_logs="QueuePool limit reached",
            severity="High",
        )
        with patch("ai_engine._build_groq_client", return_value=fake_groq):
            report = investigate_incident(req, config=cfg, recall_outcome=recalled)

        sent_user_prompt = fake_groq.chat.completions.create.call_args.kwargs["messages"][1]["content"]
        self.assertIn("INC-2025-099", sent_user_prompt)
        self.assertIn("Verified Successful Historical Resolutions", sent_user_prompt)
        self.assertTrue(report.used_historical_evidence)
        self.assertEqual(report.possible_root_causes[0].basis, "Historical Evidence")
        self.assertEqual(
            report.recommended_troubleshooting_steps[0].evidence_status,
            "Backed by Historical Evidence",
        )


class TestStreamlitEndToEndUI(unittest.TestCase):
    def test_all_pages_and_database_flow(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_db = Path(tmpdir) / "ui_test.db"
            prev_db = os.environ.get("INCIDENT_DB_PATH")
            os.environ["INCIDENT_DB_PATH"] = str(temp_db)
            try:
                app_path = Path(__file__).resolve().parent.parent / "app.py"
                at = AppTest.from_file(str(app_path), default_timeout=45).run()
                self.assertFalse(at.exception)

                pages = list(at.radio[0].options)
                self.assertEqual(
                    pages,
                    [
                        "Overview",
                        "Analyze Incident",
                        "Incident Management",
                        "Incident Memory",
                        "Analytics & Reports",
                        "Environment & Status",
                    ],
                )
                for page in pages:
                    at.radio[0].set_value(page).run()
                    self.assertFalse(at.exception, f"Exception on page {page}: {at.exception}")

                # Empty investigation submission shows validation error without crashing
                at.radio[0].set_value("Analyze Incident").run()
                at.button[0].click().run()
                self.assertFalse(at.exception)
                self.assertTrue(any("description" in e.value.lower() for e in at.error))

                # Submit sample DB timeout incident on Analyze Incident & save to SQLite
                at.text_input[0].set_value("INC-UI-001").run()
                at.text_input[1].set_value("Database Connection Timeout").run()
                at.text_area[0].set_value("Checkout API failing with DB connection timeout").run()
                at.text_area[1].set_value("OperationalError: timeout expired").run()
                # Button index 2 is "Save Incident to Database"
                at.button[2].click().run()
                self.assertFalse(at.exception)
                self.assertTrue(any("INC-UI-001" in s.value for s in at.success))

                # Verify Analytics & Reports reflects the saved DB record
                at.radio[0].set_value("Analytics & Reports").run()
                self.assertFalse(at.exception)
                self.assertEqual(at.metric[0].value, "1")
            finally:
                if prev_db is None:
                    os.environ.pop("INCIDENT_DB_PATH", None)
                else:
                    os.environ["INCIDENT_DB_PATH"] = prev_db


if __name__ == "__main__":
    unittest.main()
