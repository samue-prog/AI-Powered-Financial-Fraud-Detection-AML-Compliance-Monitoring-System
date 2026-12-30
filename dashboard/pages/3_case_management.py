import os

import httpx
import pandas as pd
import plotly.express as px
import streamlit as st

API_URL = os.getenv("FRAML_API_URL", "http://localhost:8000")

st.set_page_config(page_title="Case Management Dashboard", layout="wide")
st.title("🗂️ Case Management Dashboard")
st.caption(
    "Filter by numbered detection rules (1–14) or category, assign analysts/case managers, "
    "and alter case statuses (NEW → UNDER_INVESTIGATION → GENUINE / FRAUD / AML / SAR_FILED / CLOSED)."
)

try:
    with httpx.Client(timeout=10.0) as client:
        summary = client.get(f"{API_URL}/api/v1/alerts/summary").json()
        rules_data = client.get(f"{API_URL}/api/v1/compliance/rules").json()
        active_analysts = client.get(f"{API_URL}/api/v1/analysts", params={"active_only": True}).json()
        all_analysts = client.get(f"{API_URL}/api/v1/analysts", params={"active_only": False}).json()
except httpx.RequestError:
    st.error(
        f"Unable to connect to FRAML API at `{API_URL}`. "
        "Start it with `uvicorn src.api.main:app --port 8000`."
    )
    st.stop()

analyst_display_map = {
    f"{a['analyst_id']} — {a['full_name']} ({a['role']})": a["analyst_id"]
    for a in active_analysts
}
analyst_labels = list(analyst_display_map.keys()) or ["analyst.kamau — Daniel Kamau (ANALYST)"]
if not analyst_display_map:
    analyst_display_map = {"analyst.kamau — Daniel Kamau (ANALYST)": "analyst.kamau"}

enriched_cases = rules_data.get("enriched_cases", [])
rules_catalog = rules_data.get("rules_catalog", [])
category_summary = rules_data.get("category_summary", {})
cases_by_category = rules_data.get("cases_by_category", {})
cases_by_rule = rules_data.get("cases_by_rule", {})

# Build numbered rule lookup (1..14)
rule_ids = ["ALL"] + [r["rule_id"] for r in rules_catalog]
rule_lookup = {r["rule_id"]: (idx + 1, r) for idx, r in enumerate(rules_catalog)}


def _format_rule_option(rid: str) -> str:
    if rid == "ALL":
        return f"ALL Rules ({len(enriched_cases)} cases)"
    num, r = rule_lookup[rid]
    return f"{num}. [{r['category']}] {r['rule_name']} ({r['flagged_case_count']} cases)"


# Session state for switching straight from a numbered rule -> Case Manager
if "cm_view" not in st.session_state:
    st.session_state["cm_view"] = "Case Queue & Lifecycle Triage"
if "cm_rule_filter" not in st.session_state:
    st.session_state["cm_rule_filter"] = "ALL"
if "cm_cat_filter" not in st.session_state:
    st.session_state["cm_cat_filter"] = "ALL"


def _open_rule_in_case_manager(rid: str) -> None:
    st.session_state["cm_cat_filter"] = "ALL"
    st.session_state["cm_rule_filter"] = rid
    st.session_state["cm_view"] = "Case Queue & Lifecycle Triage"


view_mode_nav = st.radio(
    "Workspace View",
    [
        "Case Queue & Lifecycle Triage",
        "Rules Looked Into (1–14) & Cases by Category",
        "Admin: Analysts & Case Managers",
    ],
    horizontal=True,
    key="cm_view",
    label_visibility="collapsed",
)

st.divider()

if view_mode_nav == "Case Queue & Lifecycle Triage":
    by_status = summary.get("by_status", {})

    k1, k2, k3, k4, k5, k6, k7 = st.columns([1, 1, 1.4, 1, 1, 1, 1.4])
    k1.metric("Total Cases", summary.get("total_cases", 0))
    k2.metric("NEW", by_status.get("NEW", 0))
    k3.metric("INVESTIGATING", by_status.get("UNDER_INVESTIGATION", 0))
    k4.metric("FRAUD", by_status.get("FRAUD", 0))
    k5.metric("AML", by_status.get("AML", 0))
    k6.metric("GENUINE", by_status.get("GENUINE", 0))
    k7.metric("Exposure", f"${summary.get('active_exposure_usd', 0):,.0f}")

    st.divider()

    # Row 1 filters: Numbered Rule Dropdown (1..14) + Category
    col_r1, col_r2 = st.columns([2, 1])
    selected_rule_id = col_r1.selectbox(
        "Filter by Rule (1–14)",
        rule_ids,
        format_func=_format_rule_option,
        key="cm_rule_filter",
    )
    category_filter = col_r2.selectbox(
        "Filter by Category",
        ["ALL"] + list(cases_by_category.keys()),
        key="cm_cat_filter",
    )

    if selected_rule_id != "ALL":
        num, r_meta = rule_lookup[selected_rule_id]
        st.info(
            f"**Rule {num}: {r_meta['rule_name']}** (`{selected_rule_id}`) | "
            f"**Threshold:** {r_meta['threshold_summary']} — {r_meta['description']}"
        )

    # Row 2 filters: Status, Priority, Search
    col_f1, col_f2, col_f3 = st.columns([1, 1, 2])
    status_filter = col_f1.selectbox(
        "Filter by Status",
        ["ALL", "NEW", "UNDER_INVESTIGATION", "GENUINE", "FRAUD", "AML", "SAR_FILED", "CLOSED"],
    )
    priority_filter = col_f2.selectbox("Filter by Priority", ["ALL", "CRITICAL", "HIGH", "MEDIUM"])
    search_query = col_f3.text_input("Search (Case ID, Customer ID, Tx ID, Analyst)", value="")

    filtered_cases = enriched_cases
    if selected_rule_id != "ALL":
        filtered_cases = [c for c in filtered_cases if selected_rule_id in c.get("triggered_rules", [])]
    if category_filter != "ALL":
        filtered_cases = [c for c in filtered_cases if category_filter in c.get("categories", [])]
    if status_filter != "ALL":
        filtered_cases = [c for c in filtered_cases if c["status"] == status_filter]
    if priority_filter != "ALL":
        filtered_cases = [c for c in filtered_cases if c["priority"] == priority_filter]
    if search_query.strip():
        q = search_query.strip().lower()
        filtered_cases = [
            c for c in filtered_cases
            if q in c["case_id"].lower()
            or q in c["sender_id"].lower()
            or q in c["receiver_id"].lower()
            or q in c["transaction_id"].lower()
            or (c.get("assigned_to") and q in c["assigned_to"].lower())
        ]

    col_queue, col_actions = st.columns([2, 1])

    with col_queue:
        st.subheader(f"Case Queue ({len(filtered_cases)} matching)")
        if filtered_cases:
            df = pd.DataFrame(filtered_cases)
            df["rules_triggered"] = df["triggered_rules"].apply(lambda r: ", ".join(r) if r else "COMPOSITE")
            display_cols = [
                "case_id",
                "primary_category",
                "rules_triggered",
                "status",
                "priority",
                "sender_id",
                "amount",
                "adjusted_framl_score",
                "assigned_to",
            ]
            st.dataframe(df[display_cols], use_container_width=True, hide_index=True, height=380)
        else:
            st.info("No cases found for the selected rule/filters.")

        if any(by_status.values()):
            fig = px.bar(
                x=list(by_status.keys()),
                y=list(by_status.values()),
                color=list(by_status.keys()),
                labels={"x": "Case Lifecycle Status", "y": "Cases"},
                title="Cases by Lifecycle Status",
            )
            fig.update_layout(showlegend=False, height=280)
            st.plotly_chart(fig, use_container_width=True)

    with col_actions:
        st.subheader("Alter Case Status & Assignment")
        if not filtered_cases:
            st.info("Select a rule or filter with active cases to manage.")
        else:
            case_labels = {
                f"{c['case_id']} [{c['status']}] ({c['primary_category']})": c for c in filtered_cases
            }
            chosen_label = st.selectbox("Select Case", list(case_labels.keys()))
            selected_case = case_labels[chosen_label]
            cid = selected_case["case_id"]

            st.markdown(
                f"**Current Status:** `{selected_case['status']}` | **Category:** `{selected_case['primary_category']}`  \n"
                f"**Entity:** `{selected_case['sender_id']}` → `{selected_case['receiver_id']}`  \n"
                f"**Amount:** `${selected_case['amount']:,.2f}` | **FRAML:** `{selected_case['adjusted_framl_score']:.2f}`"
            )

            current_assignee = selected_case.get("assigned_to")
            default_a_idx = 0
            for idx, lbl in enumerate(analyst_labels):
                if analyst_display_map[lbl] == current_assignee:
                    default_a_idx = idx
                    break

            if selected_case["status"] == "NEW":
                claim_lbl = st.selectbox(
                    "Claim For Analyst / Case Manager",
                    analyst_labels,
                    index=default_a_idx,
                    key="claim_sel",
                )
                if st.button("🔎 Pick Up & Mark UNDER_INVESTIGATION", use_container_width=True):
                    claim_id = analyst_display_map[claim_lbl]
                    with httpx.Client(timeout=10.0) as client:
                        client.patch(
                            f"{API_URL}/api/v1/alerts/{cid}/status",
                            json={
                                "status": "UNDER_INVESTIGATION",
                                "analyst_id": claim_id,
                                "notes": f"Claimed from triage queue by {claim_id}.",
                            },
                        ).raise_for_status()
                    st.success(f"{cid} moved from NEW → UNDER_INVESTIGATION ({claim_id})")
                    st.rerun()

            st.markdown("---")
            with st.form("case_mgmt_update_form"):
                lifecycle_options = [
                    "NEW",
                    "UNDER_INVESTIGATION",
                    "GENUINE",
                    "FRAUD",
                    "AML",
                    "SAR_FILED",
                    "CLOSED",
                ]
                default_idx = lifecycle_options.index(selected_case["status"]) if selected_case["status"] in lifecycle_options else 0
                new_status = st.selectbox("Change Status To", lifecycle_options, index=default_idx)
                selected_analyst_lbl = st.selectbox(
                    "Assign To Analyst / Case Manager",
                    analyst_labels,
                    index=default_a_idx,
                )
                notes = st.text_area(
                    "Triage / Status Change Notes",
                    value=selected_case.get("disposition_notes") or "",
                    placeholder="Reason for status change (logged to audit trail)...",
                )
                submit_btn = st.form_submit_button("Update Case Status", use_container_width=True)

            if submit_btn:
                assignee_id = analyst_display_map[selected_analyst_lbl]
                with httpx.Client(timeout=10.0) as client:
                    resp = client.patch(
                        f"{API_URL}/api/v1/alerts/{cid}/status",
                        json={"status": new_status, "analyst_id": assignee_id, "notes": notes},
                    )
                    resp.raise_for_status()
                    out = resp.json()
                st.success(f"Case `{cid}` updated to **`{out['case']['status']}`** (Assigned: `{assignee_id}`)!")
                st.rerun()

elif view_mode_nav == "Rules Looked Into (1–14) & Cases by Category":
    st.subheader("All Detection Rules Looked Into (1–14) & Flagged Case Grouping")

    cat_cols = st.columns(max(1, len(category_summary)))
    for idx, (cat_name, c_stats) in enumerate(category_summary.items()):
        cat_cols[idx].metric(
            cat_name,
            f"{c_stats['count']} cases",
            delta=f"${c_stats['exposure_usd']:,.0f} exposure",
        )

    c_chart1, c_chart2 = st.columns(2)
    with c_chart1:
        if category_summary:
            fig_cat = px.bar(
                x=list(category_summary.keys()),
                y=[v["count"] for v in category_summary.values()],
                color=list(category_summary.keys()),
                labels={"x": "Rule Category", "y": "Flagged Cases"},
                title="Flagged Cases Grouped by Category",
            )
            fig_cat.update_layout(showlegend=False, height=320)
            st.plotly_chart(fig_cat, use_container_width=True)

    with c_chart2:
        active_rules = [r for r in rules_catalog if r["flagged_case_count"] > 0]
        if active_rules:
            df_ar = pd.DataFrame(active_rules)
            fig_rule = px.bar(
                df_ar,
                x="flagged_case_count",
                y="rule_name",
                color="category",
                orientation="h",
                labels={"flagged_case_count": "Flagged Cases", "rule_name": "Triggered Rule"},
                title="Flagged Cases by Specific Rule",
            )
            fig_rule.update_layout(height=320)
            st.plotly_chart(fig_rule, use_container_width=True)

    st.subheader("Numbered Rule Directory (Click any rule below to open in Case Manager)")
    for idx, r in enumerate(rules_catalog, start=1):
        rid = r["rule_id"]
        clist = cases_by_rule.get(rid, [])
        with st.expander(
            f"Rule {idx}. [{r['category']}] {r['rule_name']} (`{rid}`) — {len(clist)} case(s) | ${r['flagged_exposure_usd']:,.0f}",
            expanded=len(clist) > 0,
        ):
            top_l, top_r = st.columns([3, 1])
            top_l.caption(f"**Threshold:** {r['threshold_summary']}  \n{r['description']}")
            top_r.button(
                f"Open Rule {idx} in Case Manager →",
                key=f"open_rule_btn_{rid}",
                on_click=_open_rule_in_case_manager,
                args=(rid,),
                use_container_width=True,
            )
            if clist:
                df_r = pd.DataFrame(clist)
                st.dataframe(
                    df_r[
                        [
                            "case_id",
                            "status",
                            "priority",
                            "sender_id",
                            "receiver_id",
                            "amount",
                            "adjusted_framl_score",
                            "assigned_to",
                        ]
                    ],
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.caption("0 cases triggered by this rule so far.")

else:
    st.subheader("Admin: Analysts & Case Managers Directory")
    col_dir, col_add = st.columns([2, 1])

    with col_dir:
        st.markdown(f"**Registered Team Members ({len(all_analysts)})**")
        if all_analysts:
            st.dataframe(
                pd.DataFrame(all_analysts)[
                    ["analyst_id", "full_name", "role", "department", "is_active", "created_at"]
                ],
                use_container_width=True,
                hide_index=True,
            )

        if all_analysts:
            st.markdown("#### Activate / Deactivate Team Member")
            t_col1, t_col2, t_col3 = st.columns([2, 1, 1])
            target_id = t_col1.selectbox(
                "Select Member",
                [a["analyst_id"] for a in all_analysts],
                key="toggle_member_id",
            )
            desired_state = t_col2.selectbox("Status", ["Active", "Inactive"], key="toggle_state")
            if t_col3.button("Apply Status", use_container_width=True):
                with httpx.Client(timeout=10.0) as client:
                    client.patch(
                        f"{API_URL}/api/v1/analysts/{target_id}/active",
                        json={"is_active": desired_state == "Active", "admin_actor": "admin.mutua"},
                    ).raise_for_status()
                st.success(f"`{target_id}` set to {desired_state}.")
                st.rerun()

    with col_add:
        st.markdown("#### Add New Analyst / Case Manager")
        with st.form("add_analyst_form"):
            new_aid = st.text_input("Analyst ID", placeholder="e.g. analyst.nyambura")
            new_name = st.text_input("Full Name", placeholder="e.g. Sharon Nyambura")
            new_role = st.selectbox(
                "Role",
                ["ANALYST", "CASE_MANAGER", "COMPLIANCE_OFFICER", "ADMIN"],
            )
            new_dept = st.text_input("Department", value="AML & Fraud Operations")
            admin_id = st.text_input("Admin Actor ID", value="admin.mutua")
            add_btn = st.form_submit_button("Add Team Member", use_container_width=True)

        if add_btn:
            try:
                with httpx.Client(timeout=10.0) as client:
                    resp = client.post(
                        f"{API_URL}/api/v1/analysts",
                        json={
                            "analyst_id": new_aid,
                            "full_name": new_name,
                            "role": new_role,
                            "department": new_dept,
                            "admin_actor": admin_id,
                        },
                    )
                    if resp.status_code >= 400:
                        st.error(resp.json().get("detail", "Failed to add analyst"))
                    else:
                        created = resp.json()
                        st.success(f"Added `{created['analyst_id']}` ({created['role']}) to directory!")
                        st.rerun()
            except httpx.RequestError as exc:
                st.error(f"Request error: {exc}")
