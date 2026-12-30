import os

import httpx
import pandas as pd
import plotly.express as px
import streamlit as st

API_URL = os.getenv("FRAML_API_URL", "http://localhost:8000")

st.set_page_config(page_title="Case Investigation & XAI", layout="wide")
st.title("🔍 Case Investigation, SHAP Explainability & Continuous Learning Feedback")

with httpx.Client(timeout=10.0) as client:
    cases = client.get(f"{API_URL}/api/v1/alerts", params={"limit": 100}).json()

if not cases:
    st.info("No compliance cases available yet.")
    st.stop()

case_options = {
    f"{c['case_id']} | {c['priority']} | {c['sender_id']} (${c['amount']:,.2f}) [{c['status']}]": c["case_id"]
    for c in cases
}
selected_label = st.selectbox("Select Case to Investigate", list(case_options.keys()))
case_id = case_options[selected_label]

with httpx.Client(timeout=10.0) as client:
    case = client.get(f"{API_URL}/api/v1/alerts/{case_id}").json()

st.markdown(f"### {case['executive_summary']}")
st.info(case["audit_justification"])

col1, col2 = st.columns(2)
xai = case.get("xai_payload", {})

with col1:
    st.subheader("Unified FRAML Component Breakdown")
    scores = xai.get("component_scores", {})
    if scores:
        fig_comp = px.bar(
            x=list(scores.values()),
            y=list(scores.keys()),
            orientation="h",
            range_x=[0, 1],
            labels={"x": "Risk Score (0-1)", "y": "Signal"},
        )
        fig_comp.update_layout(height=320)
        st.plotly_chart(fig_comp, use_container_width=True)

with col2:
    st.subheader("Local SHAP Top Fraud Risk Drivers")
    shap_drivers = xai.get("shap_top_drivers", [])
    if shap_drivers:
        df_shap = pd.DataFrame(shap_drivers)
        fig_shap = px.bar(
            df_shap,
            x="shap_value",
            y="label",
            orientation="h",
            color="impact_direction",
            labels={"shap_value": "SHAP Impact (log-odds)", "label": "Feature"},
        )
        fig_shap.update_layout(height=320)
        st.plotly_chart(fig_shap, use_container_width=True)
    else:
        st.info("Alert driven primarily by AML / Graph / Sanctions rules.")

st.subheader("Triggered Risk Drivers & Mitigating Context")
for b in xai.get("risk_drivers_bullets", []):
    st.write(f"- {b}")
for m in xai.get("mitigating_factors_bullets", []):
    st.write(f"- {m}")

st.divider()
st.subheader("Submit Investigator Disposition (Feeds Objective 7 Continuous Learning)")
with st.form("disposition_form"):
    new_status = st.selectbox(
        "Disposition",
        ["INVESTIGATING", "CONFIRMED_FRAUD", "CONFIRMED_AML", "FALSE_POSITIVE", "CLOSED"],
    )
    analyst_id = st.text_input("Analyst ID", value="officer.kamau")
    notes = st.text_area("Investigation Notes", value="Reviewed XAI drivers and customer history.")
    submit_fb = st.form_submit_button("Save Disposition & Record Feedback")

if submit_fb:
    with httpx.Client(timeout=10.0) as client:
        resp = client.post(
            f"{API_URL}/api/v1/alerts/{case_id}/feedback",
            json={"status": new_status, "analyst_id": analyst_id, "notes": notes},
        )
        resp.raise_for_status()
        out = resp.json()
    st.success(f"Case `{case_id}` updated to `{out['case']['status']}`.")
    if out.get("feedback_recorded"):
        st.caption(f"Training feedback captured: `{out['feedback_recorded']['feedback_id']}`")
