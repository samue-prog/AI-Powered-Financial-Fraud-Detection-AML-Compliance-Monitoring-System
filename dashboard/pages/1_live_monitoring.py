import os
import uuid
from datetime import datetime, timezone

import httpx
import pandas as pd
import streamlit as st

API_URL = os.getenv("FRAML_API_URL", "http://localhost:8000")

st.set_page_config(page_title="Live Monitoring", layout="wide")
st.title("📡 Live FRAML Transaction Monitoring & Alert Queue")

with st.expander("Simulate / Score a Single Live Transaction", expanded=False):
    with st.form("live_tx_form"):
        c1, c2, c3, c4 = st.columns(4)
        sender_id = c1.text_input("Sender ID", "CUST-0001")
        receiver_id = c2.text_input("Receiver ID", "WL-001")
        receiver_name = c3.text_input("Receiver Name", "Viktor P. Volkov")
        amount = c4.number_input("Amount (USD)", min_value=1.0, value=9400.0)

        c5, c6, c7, c8 = st.columns(4)
        country = c5.selectbox("Country", ["US", "KE", "GB", "KY", "VG", "PA"], index=3)
        channel = c6.selectbox("Channel", ["wire", "web", "mobile_app", "card_pos"])
        is_new_device = c7.checkbox("Unrecognized Device", value=True)
        pwd_reset = c8.checkbox("Recent Password Reset", value=True)

        submitted = st.form_submit_button("Score Transaction Now")

    if submitted:
        payload = {
            "transaction_id": f"TX-UI-{uuid.uuid4().hex[:8].upper()}",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "sender_id": sender_id,
            "receiver_id": receiver_id,
            "receiver_name": receiver_name,
            "amount": float(amount),
            "currency": "USD",
            "channel": channel,
            "merchant_category": "wire_transfer",
            "country": country,
            "device_id": "DEV-UI-NEW" if is_new_device else "DEV-KNOWN",
            "ip_address": "102.44.18.9",
            "lat": 19.313 if country == "KY" else 40.712,
            "lon": -81.254 if country == "KY" else -74.006,
            "is_new_device": is_new_device,
            "password_reset_recently": pwd_reset,
        }
        with httpx.Client(timeout=10.0) as client:
            res = client.post(f"{API_URL}/api/v1/transactions/score", json=payload).json()
        st.success(
            f"Result: **{res['priority']}** | Score: `{res['adjusted_framl_score']}` | "
            f"Action: `{res['recommended_action']}` | Case: `{res.get('case_id')}` | "
            f"Latency: `{res['latency_ms']} ms`"
        )
        st.json(res["component_scores"])

st.subheader("Prioritized Compliance Alert Queue")
f1, f2 = st.columns(2)
priority_filter = f1.selectbox("Filter Priority", ["ALL", "CRITICAL", "HIGH", "MEDIUM"])
status_filter = f2.selectbox(
    "Filter Status",
    ["ALL", "OPEN", "INVESTIGATING", "CONFIRMED_FRAUD", "CONFIRMED_AML", "FALSE_POSITIVE", "SAR_FILED"],
)

params = {"limit": 100}
if priority_filter != "ALL":
    params["priority"] = priority_filter
if status_filter != "ALL":
    params["status"] = status_filter

with httpx.Client(timeout=10.0) as client:
    cases = client.get(f"{API_URL}/api/v1/alerts", params=params).json()

if cases:
    df = pd.DataFrame(cases)[
        [
            "case_id",
            "transaction_id",
            "sender_id",
            "receiver_id",
            "amount",
            "priority",
            "adjusted_framl_score",
            "recommended_action",
            "status",
            "created_at",
        ]
    ]
    st.dataframe(df, use_container_width=True, hide_index=True)
else:
    st.info("No alerts matching the selected filters.")
