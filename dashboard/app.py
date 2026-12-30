import os

import httpx
import plotly.express as px
import streamlit as st

API_URL = os.getenv("FRAML_API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="FRAML Compliance & Fraud Intelligence",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ AI-Powered Financial Fraud Detection & AML Compliance Console")
st.caption("Unified FRAML Risk Intelligence | Real-Time Scoring | Network Graphs | Explainable AI | SAR Workflow")

try:
    with httpx.Client(timeout=5.0) as client:
        stats = client.get(f"{API_URL}/api/v1/transactions/stats").json()
        gov = client.get(f"{API_URL}/api/v1/compliance/governance").json()
        audit = client.get(f"{API_URL}/api/v1/compliance/audit?limit=10").json()
except Exception as exc:
    st.error(f"Unable to connect to FRAML API at `{API_URL}`. Start it with: `uvicorn src.api.main:app --port 8000`")
    st.code(str(exc))
    st.stop()

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Transactions Screened", stats.get("total_screened", 0))
c2.metric("Alerts Escalated", stats.get("total_alerts_created", 0))
c3.metric("Open Cases", stats.get("open_cases", 0))
c4.metric("False Positives Suppressed", stats.get("total_suppressed", 0))
c5.metric(
    "Audit Chain Integrity",
    "VALID" if audit.get("chain_integrity_valid") else "BROKEN",
)

st.divider()

col_left, col_right = st.columns(2)
with col_left:
    st.subheader("Alert Priority Distribution")
    p_counts = stats.get("priority_counts", {})
    if any(p_counts.values()):
        fig = px.bar(
            x=list(p_counts.keys()),
            y=list(p_counts.values()),
            color=list(p_counts.keys()),
            labels={"x": "Priority Tier", "y": "Count"},
            color_discrete_map={
                "LOW": "#2ecc71",
                "MEDIUM": "#f39c12",
                "HIGH": "#e67e22",
                "CRITICAL": "#e74c3c",
            },
        )
        fig.update_layout(showlegend=False, height=340)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No transactions screened yet. Run `python scripts/run_stream_simulation.py` or use Page 1.")

with col_right:
    st.subheader("Champion Model & Continuous Learning Governance")
    reg = gov.get("model_registry", {}).get("models", {}).get("fraud_xgboost", {})
    fb = gov.get("feedback_stats", {})
    st.json(
        {
            "champion_version": reg.get("version", "v1.0.0"),
            "champion_metrics": reg.get("metrics", {}),
            "avg_realtime_latency_ms": reg.get("avg_realtime_latency_ms", "N/A"),
            "graph_nodes_active": stats.get("graph_nodes", 0),
            "graph_edges_active": stats.get("graph_edges", 0),
            "analyst_feedback_collected": fb,
        }
    )
