"""Main Streamlit entrypoint for the Incident Response Agent."""

import streamlit as st

from ai_engine import get_groq_status
from database import check_database_connection
from memory import get_hindsight_status
from src.config import load_config
from src.ui_views import (
    render_analytics_page,
    render_analyze_page,
    render_incident_management_page,
    render_memory_page,
    render_overview_page,
    render_settings_page,
)

PAGES = (
    "Overview",
    "Analyze Incident",
    "Incident Management",
    "Incident Memory",
    "Analytics & Reports",
    "Environment & Status",
)


def apply_custom_dark_styling() -> None:
    """Apply subtle dark-theme cybersecurity layout polish on top of .streamlit/config.toml."""
    st.markdown(
        """
        <style>
            .block-container {
                padding-top: 2rem;
                padding-bottom: 2rem;
            }
            .agent-badge {
                display: inline-block;
                padding: 0.25rem 0.65rem;
                border-radius: 999px;
                background-color: #1E293B;
                border: 1px solid #334155;
                color: #38BDF8;
                font-size: 0.8rem;
                font-weight: 600;
                margin-bottom: 0.5rem;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """Configure page layout, render navigation, and display the selected view."""
    st.set_page_config(
        page_title="Incident Response Agent",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    apply_custom_dark_styling()

    # Load environment configuration safely
    try:
        config = load_config()
    except Exception as exc:
        st.error(f"Failed to load application configuration: {exc}")
        st.stop()

    # Main Dashboard Heading
    st.markdown('<span class="agent-badge">HackwithHyderabad 4.0</span>', unsafe_allow_html=True)
    st.title("Incident Response Agent")
    st.caption(
        "AI-powered cybersecurity & SRE troubleshooting assistant backed by SQLite tracking, Hindsight memory, and Groq analysis."
    )
    st.divider()

    # Sidebar Navigation & Honest Integration Statuses
    with st.sidebar:
        st.header("Navigation")
        selected_page = st.radio(
            label="Go to",
            options=PAGES,
            label_visibility="collapsed",
        )
        st.divider()
        st.caption("System Status")
        db_status = check_database_connection(config.incident_db_path)
        st.write(f"• Database: {'Connected' if db_status.connected else 'Error'}")

        live_hindsight = st.session_state.get("hindsight_connection_check")
        if not get_hindsight_status(config).configured:
            hindsight_sidebar = "Not configured"
        elif live_hindsight is not None:
            hindsight_sidebar = "Connected" if live_hindsight.connected else "Connection error"
        else:
            hindsight_sidebar = "Configured (untested)"
        st.write(f"• Hindsight Memory: {hindsight_sidebar}")

        live_groq = st.session_state.get("groq_connection_check")
        if not get_groq_status(config).configured:
            groq_sidebar = "Not configured"
        elif live_groq is not None:
            groq_sidebar = "Connected" if live_groq.connected else "Connection error"
        else:
            groq_sidebar = "Configured (untested)"
        st.write(f"• Groq API: {groq_sidebar}")

    # Route to selected page with error protection
    try:
        if selected_page == "Overview":
            render_overview_page(config)
        elif selected_page == "Analyze Incident":
            render_analyze_page(config)
        elif selected_page == "Incident Management":
            render_incident_management_page(config)
        elif selected_page == "Incident Memory":
            render_memory_page(config)
        elif selected_page == "Analytics & Reports":
            render_analytics_page(config)
        elif selected_page == "Environment & Status":
            render_settings_page(config)
    except Exception as exc:
        st.error(f"An unexpected error occurred while rendering '{selected_page}': {exc}")


if __name__ == "__main__":
    main()
