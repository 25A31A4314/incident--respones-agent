"""Frontend view functions for the Incident Response Agent dashboard.

Why keep page views in a separate module?
Grouping each navigation module into its own focused function keeps app.py
clean, readable, and easy to maintain while connecting SQLite persistence,
Hindsight memory, and Groq AI investigation cleanly.
"""

import streamlit as st

from ai_engine import (
    GroqAnalysisError,
    IncidentInvestigationRequest,
    InvestigationReport,
    check_groq_connection,
    get_groq_status,
    investigate_incident,
)
from database import (
    OUTCOME_OPTIONS,
    SEVERITY_OPTIONS,
    STATUS_OPTIONS,
    DatabaseError,
    StoredIncident,
    check_database_connection,
    delete_incident,
    export_incidents_csv,
    export_incidents_markdown,
    generate_incident_id,
    get_incident_analytics,
    list_incidents,
    mark_hindsight_synced,
    upsert_incident,
)
from memory import (
    HindsightMemoryError,
    IncidentRecord,
    RecallOutcome,
    ReflectionOutcome,
    build_comparison_rows,
    check_connection,
    extract_successful_resolutions,
    get_hindsight_status,
    list_stored_incidents,
    recall_similar_incidents,
    reflect_on_incidents,
    retain_incident,
)
from src.config import AppConfig, get_configuration_diagnostics


def _render_memory_insights(
    recall_outcome: RecallOutcome | None = None,
    reflection_outcome: ReflectionOutcome | None = None,
    hindsight_error: str | None = None,
    current_title: str = "",
    current_severity: str = "High",
) -> None:
    """Render recalled historical incidents, comparison table, and Hindsight reflection."""
    st.subheader("Memory Insights & Historical Incident Analysis (Hindsight)")

    if hindsight_error:
        st.warning(
            f"Hindsight memory lookup was unavailable: {hindsight_error} "
            "No historical incidents were invented or substituted."
        )
        return

    if recall_outcome is not None:
        if not recall_outcome.results:
            st.info(
                f"No matching historical incidents were found in bank `{recall_outcome.bank_id}` "
                "for this query yet."
            )
        else:
            st.success(
                f"Recalled {len(recall_outcome.results)} relevant historical record(s) "
                f"from bank `{recall_outcome.bank_id}`."
            )
            successful_matches = extract_successful_resolutions(recall_outcome)
            if successful_matches:
                resolved_ids = [
                    str(m.document_id or (m.metadata or {}).get("incident_id") or m.memory_id[:12])
                    for m in successful_matches
                ]
                st.info(
                    f"Similar incidents with recorded successful resolutions: {', '.join(resolved_ids)}"
                )
            comparison_rows = build_comparison_rows(
                current_title=current_title,
                current_severity=current_severity,
                recall_outcome=recall_outcome,
            )
            if comparison_rows:
                st.markdown("#### Historical Comparison")
                st.dataframe(comparison_rows, use_container_width=True, hide_index=True)

            for idx, item in enumerate(recall_outcome.results, start=1):
                header_bits = [f"#{idx}", item.memory_type.upper()]
                if item.document_id:
                    header_bits.append(f"Incident: {item.document_id}")
                if item.score is not None:
                    header_bits.append(f"Score: {item.score:.3f}")
                with st.expander(" | ".join(header_bits), expanded=(idx == 1)):
                    st.write(item.text)
                    if item.context:
                        st.caption(f"Context: {item.context}")
                    if item.metadata:
                        st.json(item.metadata)
                    if item.tags:
                        st.caption(f"Tags: {', '.join(item.tags)}")
                    if item.chunk_text:
                        st.text_area(
                            "Full Incident Record",
                            value=item.chunk_text,
                            height=160,
                            disabled=True,
                            key=f"chunk_{idx}_{item.memory_id}",
                        )

    if reflection_outcome is not None:
        st.markdown("#### Hindsight Reflection")
        if reflection_outcome.text:
            st.info(reflection_outcome.text)
        else:
            st.info("Hindsight returned an empty reflection for this query.")

        if reflection_outcome.based_on_facts:
            with st.expander("Supporting Historical Facts"):
                for fact in reflection_outcome.based_on_facts:
                    st.write(f"- {fact}")


def _render_investigation_report(report: InvestigationReport) -> None:
    """Render Groq's structured incident investigation cleanly and safely."""
    st.subheader("AI Investigation Report (Groq)")
    st.caption(
        f"Model: `{report.model}` | Grounded in Hindsight evidence: "
        f"`{'Yes' if report.used_historical_evidence else 'No (New Incident Analysis Only)'}`"
    )

    st.warning(report.human_review_notice)

    col_sum, col_sev, col_imp = st.columns([2, 1, 2])
    with col_sum:
        st.markdown("#### Incident Summary")
        st.write(report.incident_summary)
    with col_sev:
        st.markdown("#### Severity Classification")
        st.metric(label="AI Severity", value=report.severity_classification)
        if report.severity_rationale:
            st.caption(report.severity_rationale)
    with col_imp:
        st.markdown("#### Potential Impact")
        st.write(report.potential_impact)

    col_ev, col_cmp = st.columns(2)
    with col_ev:
        st.markdown("#### Historical Evidence Assessment")
        st.info(report.historical_evidence_summary)
    with col_cmp:
        st.markdown("#### Current vs Historical Comparison")
        st.info(report.historical_comparison)

    st.markdown("#### Possible Root Causes")
    if not report.possible_root_causes:
        st.write("No root cause hypotheses were returned.")
    else:
        for idx, cause in enumerate(report.possible_root_causes, start=1):
            badge = "Historical Evidence" if cause.basis == "Historical Evidence" else "New AI Hypothesis"
            with st.expander(
                f"{idx}. [{badge}] {cause.hypothesis} (Confidence: {cause.confidence})",
                expanded=True,
            ):
                st.write(cause.reasoning or "No additional reasoning provided.")

    st.markdown("#### Recommended Troubleshooting & Remediation Steps (Human Review Required)")
    if not report.recommended_troubleshooting_steps:
        st.write("No troubleshooting steps were returned.")
    else:
        for idx, step in enumerate(report.recommended_troubleshooting_steps, start=1):
            ev_label = (
                "Backed by Historical Evidence"
                if step.evidence_status == "Backed by Historical Evidence"
                else "Unverified AI Suggestion"
            )
            st.markdown(f"**Step {idx} — `{ev_label}` | `Human Review Required`**")
            st.write(step.step)
            if step.rationale:
                st.caption(f"Rationale: {step.rationale}")

    st.markdown("#### Preventive Measures")
    if not report.preventive_measures:
        st.write("No preventive measures were returned.")
    else:
        for measure in report.preventive_measures:
            st.write(f"- {measure}")


def render_overview_page(config: AppConfig) -> None:
    """Render the main cybersecurity incident response overview dashboard."""
    st.subheader("System Overview")
    st.write(
        "Unified **Incident Response Agent** combining local SQLite incident tracking, "
        "**Hindsight** persistent memory, and **Groq** AI-assisted troubleshooting."
    )

    db_status = check_database_connection(config.incident_db_path)
    hindsight_cfg = get_hindsight_status(config)
    groq_cfg = get_groq_status(config)
    live_hindsight = st.session_state.get("hindsight_connection_check")
    live_groq = st.session_state.get("groq_connection_check")

    if not hindsight_cfg.configured:
        hindsight_label = "Not Configured"
    elif live_hindsight is not None:
        hindsight_label = "Connected" if live_hindsight.connected else "Connection Error"
    else:
        hindsight_label = "Configured (Untested)"

    if not groq_cfg.configured:
        groq_label = "Not Configured"
    elif live_groq is not None:
        groq_label = "Connected" if live_groq.connected else "Connection Error"
    else:
        groq_label = "Configured (Untested)"

    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric(
            label="Incident Database (SQLite)",
            value="Connected" if db_status.connected else "Error",
        )
    with c2:
        st.metric(label="Hindsight Memory", value=hindsight_label)
    with c3:
        st.metric(label="Groq LLM Engine", value=groq_label)

    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button("Test Database Connection"):
            st.session_state["db_connection_check"] = check_database_connection(config.incident_db_path)
            st.rerun()
        live_db = st.session_state.get("db_connection_check")
        if live_db is not None:
            if live_db.connected:
                st.success(live_db.message)
            else:
                st.error(live_db.message)
    with b2:
        if st.button("Test Hindsight Connection"):
            with st.spinner("Checking live Hindsight API connectivity..."):
                st.session_state["hindsight_connection_check"] = check_connection(config)
            st.rerun()
        if live_hindsight is not None:
            if live_hindsight.connected:
                st.success(live_hindsight.message)
            else:
                st.error(live_hindsight.message)
    with b3:
        if st.button("Test Groq Connection"):
            with st.spinner("Checking live Groq API connectivity..."):
                st.session_state["groq_connection_check"] = check_groq_connection(config)
            st.rerun()
        if live_groq is not None:
            if live_groq.connected:
                st.success(live_groq.message)
            else:
                st.error(live_groq.message)

    diagnostics = get_configuration_diagnostics(config)
    if diagnostics:
        with st.expander("Why are Groq or Hindsight showing Not Configured?", expanded=True):
            for reason in diagnostics:
                st.write(f"- {reason}")
            st.caption("Open `Environment & Status` in the sidebar for exact setup instructions.")

    st.divider()
    st.subheader("Live Incident Statistics (From Database)")
    try:
        analytics = get_incident_analytics(config.incident_db_path)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Incidents", analytics.total_incidents)
        m2.metric("Active Incidents", analytics.open_incidents)
        m3.metric("Resolved / Closed", analytics.resolved_incidents)
        m4.metric("Synced to Hindsight", analytics.hindsight_synced_count)
    except DatabaseError as exc:
        st.error(str(exc))

    st.divider()
    st.subheader("End-to-End Incident Response Workflow")
    st.markdown(
        """
        1. **Analyze Incident** — Submit a live failure; Hindsight recalls matching historical incidents first, and Groq generates a structured investigation with severity classification, root causes, remediation steps, and preventive measures.
        2. **Incident Management** — Track active incidents in SQLite, update root cause and resolution steps, and sync resolved incidents to Hindsight memory.
        3. **Incident Memory (Hindsight)** — Retain structured records, run semantic recall, reflect on patterns, and browse stored bank memories.
        4. **Analytics & Reports** — View live breakdowns from database records and export Markdown or CSV incident reports.
        """
    )


def render_analyze_page(config: AppConfig) -> None:
    """Render incident intake with Hindsight recall, comparison, Groq AI, and DB logging."""
    st.subheader("Analyze Incident & AI Investigation")
    st.caption(
        "Submit an incident to retrieve historical evidence from Hindsight, compare with past failures, "
        "and generate a Groq AI investigation. Recommendations always require human review."
    )

    col_id, col_title, col_sev = st.columns([1.4, 2.6, 1])
    with col_id:
        incident_id = st.text_input(
            "Incident ID (optional)",
            placeholder="Auto-generated if blank",
            key="analyze_incident_id",
        )
    with col_title:
        incident_title = st.text_input(
            "Incident Title",
            placeholder="e.g., Checkout API database connection timeout",
            key="analyze_incident_title",
        )
    with col_sev:
        severity = st.selectbox(
            "Severity",
            options=list(SEVERITY_OPTIONS),
            index=1,
            key="analyze_severity",
        )

    incident_description = st.text_area(
        "Incident Description *",
        placeholder="Describe symptoms, affected services, recent deployments, and user impact...",
        height=130,
        key="analyze_description",
    )
    error_logs = st.text_area(
        "Error Logs",
        placeholder="Paste stack traces, database errors, timeouts, or alert payloads...",
        height=130,
        key="analyze_error_logs",
    )
    retrieve_history = st.checkbox(
        "Retrieve relevant historical incidents from Hindsight before Groq analysis",
        value=True,
        key="analyze_retrieve_history",
    )

    col_investigate, col_recall, col_save = st.columns(3)
    with col_investigate:
        investigate_clicked = st.button(
            "Investigate Incident (Hindsight + Groq)",
            type="primary",
        )
    with col_recall:
        recall_only_clicked = st.button("Recall Only (Hindsight)")
    with col_save:
        save_to_db_clicked = st.button("Save Incident to Database")

    combined_query = "\n".join(
        part
        for part in (
            incident_title.strip(),
            incident_description.strip(),
            error_logs.strip(),
        )
        if part
    )

    if save_to_db_clicked:
        target_id = incident_id.strip() or generate_incident_id()
        target_title = incident_title.strip() or "Untitled Incident"
        stored_report = st.session_state.get("analyze_investigation_report")
        effective_sev = stored_report.severity_classification if stored_report else severity
        ai_summary = stored_report.incident_summary if stored_report else ""
        try:
            saved = upsert_incident(
                StoredIncident(
                    incident_id=target_id,
                    title=target_title,
                    description=incident_description,
                    error_logs=error_logs,
                    severity=effective_sev,
                    status="Investigating",
                    ai_summary=ai_summary,
                ),
                db_path=config.incident_db_path,
            )
            st.success(f"Saved incident `{saved.incident_id}` to local database.")
        except DatabaseError as exc:
            st.error(str(exc))

    if recall_only_clicked:
        with st.spinner("Querying Hindsight memory..."):
            try:
                recall_outcome = recall_similar_incidents(combined_query, config=config)
                reflection_outcome = None
                if recall_outcome.results:
                    reflection_outcome = reflect_on_incidents(
                        query=(
                            "Based on past incidents, what root causes, resolution steps, "
                            f"and unsuccessful attempts are relevant to: {combined_query}"
                        ),
                        config=config,
                    )
                st.session_state["analyze_recall_outcome"] = recall_outcome
                st.session_state["analyze_reflection_outcome"] = reflection_outcome
                st.session_state["analyze_hindsight_error"] = None
            except HindsightMemoryError as exc:
                st.session_state["analyze_recall_outcome"] = None
                st.session_state["analyze_reflection_outcome"] = None
                st.session_state["analyze_hindsight_error"] = str(exc)

    if investigate_clicked:
        request = IncidentInvestigationRequest(
            title=incident_title,
            description=incident_description,
            error_logs=error_logs,
            severity=severity,
        )
        try:
            request.validate()
            validation_ok = True
        except GroqAnalysisError as exc:
            st.error(str(exc))
            validation_ok = False

        if validation_ok:
            recall_outcome = None
            reflection_outcome = None
            hindsight_error = None

            if retrieve_history:
                with st.spinner("Step 1/2: Recalling relevant historical incidents from Hindsight..."):
                    try:
                        recall_outcome = recall_similar_incidents(combined_query, config=config)
                        if recall_outcome.results:
                            reflection_outcome = reflect_on_incidents(
                                query=(
                                    "Summarize relevant past incidents, root causes, and whether "
                                    f"resolutions succeeded or failed for: {combined_query}"
                                ),
                                config=config,
                            )
                    except HindsightMemoryError as exc:
                        hindsight_error = str(exc)

            st.session_state["analyze_recall_outcome"] = recall_outcome
            st.session_state["analyze_reflection_outcome"] = reflection_outcome
            st.session_state["analyze_hindsight_error"] = hindsight_error
            st.session_state["analyze_investigation_report"] = None

            with st.spinner("Step 2/2: Generating Groq AI investigation..."):
                try:
                    report = investigate_incident(
                        request=request,
                        config=config,
                        recall_outcome=recall_outcome,
                        reflection_outcome=reflection_outcome,
                        hindsight_error=hindsight_error,
                    )
                    st.session_state["analyze_investigation_report"] = report
                except GroqAnalysisError as exc:
                    st.error(str(exc))

    stored_recall = st.session_state.get("analyze_recall_outcome")
    stored_reflection = st.session_state.get("analyze_reflection_outcome")
    stored_hindsight_err = st.session_state.get("analyze_hindsight_error")
    stored_report = st.session_state.get("analyze_investigation_report")

    if stored_recall is not None or stored_reflection is not None or stored_hindsight_err is not None:
        st.divider()
        _render_memory_insights(
            recall_outcome=stored_recall,
            reflection_outcome=stored_reflection,
            hindsight_error=stored_hindsight_err,
            current_title=incident_title,
            current_severity=severity,
        )

    if stored_report is not None:
        st.divider()
        _render_investigation_report(stored_report)

        with st.expander("Save & Retain Investigated Incident in Hindsight Memory", expanded=False):
            st.caption(
                "After human review, record the confirmed root cause, remediation steps, "
                "and resolution status into SQLite and Hindsight so future incidents learn from this outcome."
            )
            recalled_ids = [
                str(r.document_id or (r.metadata or {}).get("incident_id") or r.memory_id[:12])
                for r in (stored_recall.results if stored_recall else [])
            ]
            default_history = (
                f"Referenced Hindsight incidents: {', '.join(recalled_ids)}"
                if recalled_ids
                else ""
            )
            default_root_cause = (
                stored_report.possible_root_causes[0].hypothesis
                if stored_report.possible_root_causes
                else ""
            )
            default_steps = "\n".join(
                f"- {step.step}" for step in stored_report.recommended_troubleshooting_steps
            )

            with st.form("analyze_retain_outcome_form"):
                ar1, ar2, ar3 = st.columns(3)
                with ar1:
                    retain_id = st.text_input(
                        "Incident ID *",
                        value=incident_id.strip() or generate_incident_id(),
                        key="analyze_retain_id",
                    )
                with ar2:
                    retain_status = st.selectbox(
                        "Resolution Status *",
                        options=list(STATUS_OPTIONS),
                        index=list(STATUS_OPTIONS).index("Resolved"),
                        key="analyze_retain_status",
                    )
                with ar3:
                    retain_outcome_sel = st.selectbox(
                        "Resolution Outcome *",
                        options=[
                            "Resolved (Successful)",
                            "Partially Resolved",
                            "Mitigated (Temporary)",
                            "Unresolved (Failed Attempt)",
                        ],
                        key="analyze_retain_outcome",
                    )

                retain_root = st.text_input(
                    "Confirmed Root Cause *",
                    value=default_root_cause,
                    key="analyze_retain_root_cause",
                )
                retain_steps = st.text_area(
                    "Confirmed Remediation Actions *",
                    value=default_steps,
                    height=110,
                    key="analyze_retain_steps",
                )
                retain_history = st.text_input(
                    "Previous Incident History (optional)",
                    value=default_history,
                    key="analyze_retain_history",
                )
                retain_submitted = st.form_submit_button(
                    "Save & Retain in Hindsight Memory",
                    type="primary",
                )

            if retain_submitted:
                title_to_save = incident_title.strip() or "Investigated Incident"
                record = IncidentRecord(
                    incident_id=retain_id,
                    title=title_to_save,
                    description=incident_description,
                    error_logs=error_logs,
                    severity=stored_report.severity_classification,
                    root_cause=retain_root,
                    resolution_steps=retain_steps,
                    resolution_outcome=retain_outcome_sel,
                    resolution_status=retain_status,
                    previous_incident_history=retain_history,
                )
                try:
                    mem_res = retain_incident(record, config=config)
                    upsert_incident(
                        StoredIncident(
                            incident_id=record.incident_id.strip(),
                            title=record.title.strip(),
                            description=record.description.strip(),
                            error_logs=record.error_logs.strip(),
                            severity=record.severity.strip(),
                            status=retain_status,
                            root_cause=record.root_cause.strip(),
                            resolution_steps=record.resolution_steps.strip(),
                            resolution_outcome=record.resolution_outcome.strip(),
                            ai_summary=stored_report.incident_summary,
                            hindsight_synced=True,
                        ),
                        db_path=config.incident_db_path,
                    )
                    st.success(
                        f"Retained `{mem_res.incident_id}` in Hindsight bank `{mem_res.bank_id}` "
                        "and synced to SQLite."
                    )
                except (HindsightMemoryError, DatabaseError) as exc:
                    st.error(str(exc))


def render_incident_management_page(config: AppConfig) -> None:
    """Render full CRUD incident management backed by SQLite + Hindsight sync."""
    st.subheader("Incident Management")
    st.caption("Create, track, resolve, and sync operational incidents between SQLite and Hindsight memory.")

    with st.expander("Log New Incident", expanded=False):
        with st.form("create_db_incident_form", clear_on_submit=True):
            c1, c2, c3 = st.columns([1.4, 2.2, 1])
            with c1:
                new_id = st.text_input("Incident ID (blank = auto)", placeholder="e.g., INC-2026-002")
            with c2:
                new_title = st.text_input("Title *", placeholder="e.g., Redis cache eviction spike")
            with c3:
                new_sev = st.selectbox("Severity", options=list(SEVERITY_OPTIONS), index=1)

            c4, c5 = st.columns(2)
            with c4:
                new_status = st.selectbox("Status", options=list(STATUS_OPTIONS), index=0)
            with c5:
                new_outcome = st.selectbox("Resolution Outcome", options=list(OUTCOME_OPTIONS), index=0)

            new_desc = st.text_area("Description *", height=90)
            new_logs = st.text_area("Error Logs", height=80)
            new_root = st.text_input("Root Cause (if known)")
            new_steps = st.text_area("Resolution Steps (if taken)", height=80)
            create_submitted = st.form_submit_button("Create Incident Record", type="primary")

        if create_submitted:
            try:
                saved = upsert_incident(
                    StoredIncident(
                        incident_id=new_id.strip() or generate_incident_id(),
                        title=new_title,
                        description=new_desc,
                        error_logs=new_logs,
                        severity=new_sev,
                        status=new_status,
                        root_cause=new_root,
                        resolution_steps=new_steps,
                        resolution_outcome=new_outcome,
                    ),
                    db_path=config.incident_db_path,
                )
                st.success(f"Created incident `{saved.incident_id}`.")
            except DatabaseError as exc:
                st.error(str(exc))

    st.divider()
    f1, f2, f3 = st.columns([1, 1, 2])
    with f1:
        sev_filter = st.selectbox("Filter Severity", options=["All", *SEVERITY_OPTIONS])
    with f2:
        status_filter = st.selectbox("Filter Status", options=["All", *STATUS_OPTIONS])
    with f3:
        search_q = st.text_input("Search ID, title, description, or root cause", placeholder="Search...")

    try:
        incidents = list_incidents(
            db_path=config.incident_db_path,
            severity_filter=sev_filter,
            status_filter=status_filter,
            search_query=search_q,
        )
    except DatabaseError as exc:
        st.error(str(exc))
        return

    if not incidents:
        st.info("No incident records match the current filters.")
        return

    st.write(f"Showing **{len(incidents)}** incident(s) from `{config.incident_db_path.name}`.")
    for item in incidents:
        sync_badge = "Hindsight Synced" if item.hindsight_synced else "Local Only"
        header = f"{item.incident_id} | [{item.severity}] {item.title} — {item.status} ({sync_badge})"
        with st.expander(header):
            st.write(f"**Description:** {item.description}")
            if item.error_logs:
                st.code(item.error_logs, language="text")
            if item.ai_summary:
                st.info(f"AI Summary: {item.ai_summary}")
            st.caption(f"Created: {item.created_at} | Updated: {item.updated_at}")

            with st.form(f"edit_form_{item.incident_id}"):
                e1, e2 = st.columns(2)
                with e1:
                    upd_status = st.selectbox(
                        "Status",
                        options=list(STATUS_OPTIONS),
                        index=list(STATUS_OPTIONS).index(item.status) if item.status in STATUS_OPTIONS else 0,
                        key=f"st_{item.incident_id}",
                    )
                with e2:
                    upd_outcome = st.selectbox(
                        "Resolution Outcome",
                        options=list(OUTCOME_OPTIONS),
                        index=list(OUTCOME_OPTIONS).index(item.resolution_outcome) if item.resolution_outcome in OUTCOME_OPTIONS else 0,
                        key=f"out_{item.incident_id}",
                    )
                upd_root = st.text_input("Root Cause", value=item.root_cause, key=f"rc_{item.incident_id}")
                upd_steps = st.text_area("Resolution Steps", value=item.resolution_steps, height=80, key=f"rs_{item.incident_id}")
                save_upd = st.form_submit_button("Update Incident")

            if save_upd:
                try:
                    upsert_incident(
                        StoredIncident(
                            incident_id=item.incident_id,
                            title=item.title,
                            description=item.description,
                            error_logs=item.error_logs,
                            severity=item.severity,
                            status=upd_status,
                            root_cause=upd_root,
                            resolution_steps=upd_steps,
                            resolution_outcome=upd_outcome,
                            ai_summary=item.ai_summary,
                            hindsight_synced=item.hindsight_synced,
                        ),
                        db_path=config.incident_db_path,
                    )
                    st.success(f"Updated `{item.incident_id}`.")
                    st.rerun()
                except DatabaseError as exc:
                    st.error(str(exc))

            act1, act2 = st.columns(2)
            with act1:
                if st.button("Retain in Hindsight Memory", key=f"sync_{item.incident_id}"):
                    try:
                        record = IncidentRecord(
                            incident_id=item.incident_id,
                            title=item.title,
                            description=item.description,
                            error_logs=item.error_logs,
                            severity=item.severity,
                            root_cause=item.root_cause,
                            resolution_steps=item.resolution_steps,
                            resolution_outcome=item.resolution_outcome,
                            resolution_status=item.status,
                            previous_incident_history=item.ai_summary,
                        )
                        retain_outcome = retain_incident(record, config=config)
                        mark_hindsight_synced(item.incident_id, True, config.incident_db_path)
                        st.success(
                            f"Retained `{retain_outcome.incident_id}` in Hindsight bank `{retain_outcome.bank_id}`."
                        )
                    except (HindsightMemoryError, DatabaseError) as exc:
                        st.error(str(exc))
            with act2:
                if st.button("Delete Incident", key=f"del_{item.incident_id}"):
                    try:
                        delete_incident(item.incident_id, config.incident_db_path)
                        st.warning(f"Deleted `{item.incident_id}`.")
                        st.rerun()
                    except DatabaseError as exc:
                        st.error(str(exc))


def render_memory_page(config: AppConfig) -> None:
    """Render the Hindsight retain, recall, reflect, and browse workflows."""
    st.subheader("Incident Memory (Hindsight)")

    tab_retain, tab_insights, tab_browse = st.tabs(
        ["Retain Incident", "Memory Insights (Recall & Reflect)", "Stored Memories"]
    )

    with tab_retain:
        st.write("Store a structured incident record into Hindsight persistent memory.")
        with st.form("retain_incident_form", clear_on_submit=False):
            col_a, col_b = st.columns(2)
            with col_a:
                incident_id = st.text_input("Incident ID *", placeholder="e.g., INC-2026-001")
                title = st.text_input("Incident Title *", placeholder="e.g., PostgreSQL connection pool exhaustion")
                severity = st.selectbox("Severity *", options=list(SEVERITY_OPTIONS))
            with col_b:
                resolution_status = st.selectbox(
                    "Resolution Status *",
                    options=list(STATUS_OPTIONS),
                    index=list(STATUS_OPTIONS).index("Resolved"),
                )
                resolution_outcome = st.selectbox(
                    "Resolution Outcome *",
                    options=[
                        "Resolved (Successful)",
                        "Partially Resolved",
                        "Mitigated (Temporary)",
                        "Unresolved (Failed Attempt)",
                    ],
                )
                root_cause = st.text_input(
                    "Root Cause *",
                    placeholder="e.g., Unclosed DB connections in retry loop",
                )

            previous_history = st.text_input(
                "Previous Incident History (optional)",
                placeholder="e.g., Related to INC-2026-000 (similar pool timeout)",
            )

            description = st.text_area(
                "Description *",
                placeholder="Describe what happened, affected services, and user impact...",
                height=100,
            )
            error_logs = st.text_area(
                "Error Logs",
                placeholder="Paste relevant error logs or stack traces...",
                height=110,
            )
            resolution_steps = st.text_area(
                "Resolution Steps *",
                placeholder="List the exact troubleshooting and remediation steps taken...",
                height=100,
            )
            also_save_db = st.checkbox("Also save/update this incident in local SQLite database", value=True)

            submitted = st.form_submit_button("Retain Incident in Hindsight", type="primary")

        if submitted:
            record = IncidentRecord(
                incident_id=incident_id,
                title=title,
                description=description,
                error_logs=error_logs,
                severity=severity,
                root_cause=root_cause,
                resolution_steps=resolution_steps,
                resolution_outcome=resolution_outcome,
                resolution_status=resolution_status,
                previous_incident_history=previous_history,
            )
            with st.spinner("Sending incident record to Hindsight..."):
                try:
                    outcome = retain_incident(record, config=config)
                    st.success(
                        f"Retained incident `{outcome.incident_id}` in bank `{outcome.bank_id}` "
                        f"(items stored: {outcome.items_count})."
                    )
                    if outcome.is_async and outcome.operation_id:
                        st.caption(f"Async operation ID: `{outcome.operation_id}`")
                    if also_save_db:
                        upsert_incident(
                            StoredIncident(
                                incident_id=record.incident_id.strip(),
                                title=record.title.strip(),
                                description=record.description.strip(),
                                error_logs=record.error_logs.strip(),
                                severity=record.severity.strip(),
                                status=resolution_status,
                                root_cause=record.root_cause.strip(),
                                resolution_steps=record.resolution_steps.strip(),
                                resolution_outcome=record.resolution_outcome.strip(),
                                hindsight_synced=True,
                            ),
                            db_path=config.incident_db_path,
                        )
                        st.caption("Also saved to local SQLite incident database.")
                except (HindsightMemoryError, DatabaseError) as exc:
                    st.error(str(exc))

    with tab_insights:
        st.write("Search historical incidents with Hindsight `recall` and synthesize patterns with `reflect`.")
        query_text = st.text_area(
            "Incident Description or Search Query",
            placeholder="e.g., timeout connecting to PostgreSQL pool under high traffic",
            height=90,
            key="memory_insights_query",
        )
        budget = st.selectbox("Recall Budget", options=["low", "mid", "high"], index=1)

        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            do_recall = st.button("Recall Historical Incidents", type="primary")
        with col_btn2:
            do_reflect = st.button("Reflect on Past Incidents")

        if do_recall:
            with st.spinner("Recalling historical incidents from Hindsight..."):
                try:
                    recall_outcome = recall_similar_incidents(query_text, config=config, budget=budget)
                    st.session_state["memory_recall_outcome"] = recall_outcome
                except HindsightMemoryError as exc:
                    st.error(str(exc))

        if do_reflect:
            with st.spinner("Reflecting across Hindsight memory bank..."):
                try:
                    reflection_outcome = reflect_on_incidents(query_text, config=config, budget=budget)
                    st.session_state["memory_reflection_outcome"] = reflection_outcome
                except HindsightMemoryError as exc:
                    st.error(str(exc))

        _render_memory_insights(
            st.session_state.get("memory_recall_outcome"),
            st.session_state.get("memory_reflection_outcome"),
        )

    with tab_browse:
        st.write("Verify persisted memories stored in your Hindsight bank across sessions.")
        if st.button("Load Stored Memories"):
            with st.spinner("Fetching stored memories from Hindsight..."):
                try:
                    items = list_stored_incidents(config=config)
                    st.session_state["stored_memory_items"] = items
                except HindsightMemoryError as exc:
                    st.error(str(exc))

        stored_items = st.session_state.get("stored_memory_items")
        if stored_items is not None:
            if not stored_items:
                st.info("No memories found in this Hindsight bank yet.")
            else:
                st.success(f"Loaded {len(stored_items)} memory unit(s) from Hindsight.")
                for item in stored_items:
                    label = f"[{item.memory_type}] {item.document_id or item.memory_id[:12]}"
                    with st.expander(label):
                        st.write(item.text)
                        if item.context:
                            st.caption(f"Context: {item.context}")
                        if item.tags:
                            st.caption(f"Tags: {', '.join(item.tags)}")
                        if item.created_at:
                            st.caption(f"Date: {item.created_at}")


def render_analytics_page(config: AppConfig) -> None:
    """Render live incident statistics and downloadable reports from SQLite."""
    st.subheader("Analytics & Reports")
    st.caption("All metrics below are computed strictly from real stored SQLite incident records.")

    try:
        analytics = get_incident_analytics(config.incident_db_path)
        incidents = list_incidents(config.incident_db_path)
    except DatabaseError as exc:
        st.error(str(exc))
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Incidents", analytics.total_incidents)
    c2.metric("Active Incidents", analytics.open_incidents)
    c3.metric("Resolved / Closed", analytics.resolved_incidents)
    c4.metric("Synced to Hindsight", analytics.hindsight_synced_count)

    if analytics.total_incidents == 0:
        st.info(
            "No incident records are stored yet. Log an incident in `Incident Management` "
            "or save an investigation from `Analyze Incident` to populate live analytics."
        )
        return

    ch1, ch2 = st.columns(2)
    with ch1:
        st.markdown("#### Incidents by Severity")
        st.bar_chart(analytics.by_severity)
    with ch2:
        st.markdown("#### Incidents by Status")
        st.bar_chart(analytics.by_status)

    st.markdown("#### Resolution Outcomes")
    st.bar_chart(analytics.by_outcome)

    st.divider()
    st.markdown("#### Export Incident Reports")
    md_report = export_incidents_markdown(analytics, incidents)
    csv_report = export_incidents_csv(incidents)

    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            label="Download Markdown Report (.md)",
            data=md_report,
            file_name="incident_report.md",
            mime="text/markdown",
        )
    with dl2:
        st.download_button(
            label="Download CSV Export (.csv)",
            data=csv_report,
            file_name="incidents_export.csv",
            mime="text/csv",
        )


def render_settings_page(config: AppConfig) -> None:
    """Display safe, non-secret environment configuration checks and setup steps."""
    st.subheader("Environment & Configuration Status")
    st.write(
        "API keys and endpoints are read strictly from environment variables "
        "(or a local `.env` file) and are never hardcoded or displayed."
    )

    env_status = "Detected" if config.env_file_exists else "Not Found (copy .env.example to .env)"
    groq_status = "Configured" if config.has_groq_key else "Not Set"
    hindsight_url_status = config.hindsight_base_url if config.has_hindsight_url else "Not Set"
    hindsight_key_status = "Configured" if config.has_hindsight_api_key else "Not Set"

    st.markdown(
        f"""
        - **Local `.env` file:** `{env_status}`
        - **`GROQ_API_KEY`:** `{groq_status}`
        - **`GROQ_MODEL`:** `{config.groq_model}`
        - **`HINDSIGHT_BASE_URL`:** `{hindsight_url_status}`
        - **`HINDSIGHT_API_KEY`:** `{hindsight_key_status}`
        - **`HINDSIGHT_BANK_ID`:** `{config.hindsight_bank_id}`
        - **`INCIDENT_DB_PATH`:** `{config.incident_db_path}`
        """
    )

    diagnostics = get_configuration_diagnostics(config)
    if diagnostics:
        st.warning("Configuration items needed:")
        for reason in diagnostics:
            st.write(f"- {reason}")
    else:
        st.success("All required environment variables are configured.")

    with st.expander("Manual Setup Instructions"):
        st.markdown(
            """
            1. Copy `.env.example` to `.env` in the project root folder:
               `Copy-Item .env.example .env`
            2. Obtain a **Groq API Key** from `https://console.groq.com/keys` and set `GROQ_API_KEY=...`.
            3. Configure **Hindsight Memory**:
               - For Hindsight Cloud: set `HINDSIGHT_BASE_URL=https://api.hindsight.vectorize.io` and `HINDSIGHT_API_KEY=...`.
               - For a local Hindsight server: set `HINDSIGHT_BASE_URL=http://localhost:8888`.
            4. Save `.env` and refresh the page (settings reload automatically).
            """
        )
