import os

import httpx
import pandas as pd
import streamlit as st

API_URL = os.getenv("FRAML_API_URL", "http://localhost:8000")

st.set_page_config(page_title="Compliance & SAR", layout="wide")
st.title("📑 KYC/CDD Screening, SAR Generator & Audit Trail")

tab_sar, tab_kyc, tab_audit = st.tabs(
    ["SAR Report Generator", "KYC / Sanctions Screening", "Tamper-Evident Audit Trail"]
)

with tab_sar:
    with httpx.Client(timeout=10.0) as client:
        cases = client.get(f"{API_URL}/api/v1/alerts", params={"limit": 100}).json()

    if not cases:
        st.info("No cases available for SAR generation.")
    else:
        case_ids = [c["case_id"] for c in cases]
        sel_case = st.selectbox("Select Case ID", case_ids)
        officer_id = st.text_input("Compliance Officer ID", value="mlro.wanjiku")
        mark_filed = st.checkbox("Mark Case as SAR_FILED", value=False)

        if st.button("Generate SAR Draft"):
            with httpx.Client(timeout=10.0) as client:
                res = client.post(
                    f"{API_URL}/api/v1/compliance/sar/{sel_case}",
                    json={"analyst_id": officer_id, "mark_filed": mark_filed},
                ).json()
            st.markdown(res["markdown"])
            st.download_button(
                "Download SAR (.md)",
                data=res["markdown"],
                file_name=f"{res['sar']['sar_id']}.md",
                mime="text/markdown",
            )

with tab_kyc:
    with st.form("kyc_screen_form"):
        c1, c2, c3 = st.columns(3)
        cid = c1.text_input("Customer ID", "CUST-SCREEN-01")
        cname = c2.text_input("Full Name", "Tariq Al Mansor")
        ccountry = c3.text_input("Country Code", "AE")

        c4, c5, c6 = st.columns(3)
        cage = c4.number_input("Account Age (Days)", min_value=1, value=45)
        ckyc = c5.selectbox("Onboarding KYC Tier", ["LOW", "MEDIUM", "HIGH"], index=2)
        cpep = c6.checkbox("Politically Exposed Person (PEP)", value=True)

        run_screen = st.form_submit_button("Run KYC/CDD & Sanctions Screening")

    if run_screen:
        with httpx.Client(timeout=10.0) as client:
            res = client.post(
                f"{API_URL}/api/v1/compliance/screen",
                json={
                    "customer_id": cid,
                    "full_name": cname,
                    "country": ccountry,
                    "account_age_days": int(cage),
                    "kyc_tier": ckyc,
                    "is_pep": cpep,
                },
            ).json()
        st.json(res)

with tab_audit:
    with httpx.Client(timeout=10.0) as client:
        audit_res = client.get(f"{API_URL}/api/v1/compliance/audit", params={"limit": 100}).json()

    st.metric(
        "SHA-256 Hash Chain Verification",
        "VERIFIED INTACT" if audit_res.get("chain_integrity_valid") else "TAMPER ALERT",
    )
    if audit_res.get("logs"):
        st.dataframe(pd.DataFrame(audit_res["logs"]), use_container_width=True, hide_index=True)
