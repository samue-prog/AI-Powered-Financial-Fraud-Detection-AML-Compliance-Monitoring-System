from datetime import datetime, timezone

from fastapi.testclient import TestClient

from src.api.main import FRAMLOrchestrator, app


def test_full_framl_api_e2e_lifecycle(tmp_path):
    db_url = f"sqlite:///{tmp_path / 'api_e2e.db'}"

    with TestClient(app) as client:
        # Inject isolated orchestrator using tmp_path DB
        app.state.framl = FRAMLOrchestrator(db_url=db_url)

        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "healthy"

        # 1. Score a suspicious sanctions + ATO + high-risk jurisdiction transaction
        tx_payload = {
            "transaction_id": "TX-E2E-001",
            "timestamp": datetime(2026, 4, 1, 10, 0, tzinfo=timezone.utc).isoformat(),
            "sender_id": "CUST-E2E-1",
            "receiver_id": "WL-001",
            "receiver_name": "Viktor P. Volkov",
            "amount": 9500.0,
            "currency": "USD",
            "channel": "wire",
            "merchant_category": "wire_transfer",
            "country": "KY",
            "device_id": "DEV-NEW-E2E",
            "ip_address": "102.10.20.30",
            "lat": 19.313,
            "lon": -81.254,
            "is_new_device": True,
            "password_reset_recently": True,
        }
        score_resp = client.post("/api/v1/transactions/score", json=tx_payload)
        assert score_resp.status_code == 200
        scored = score_resp.json()
        assert scored["should_alert"] is True
        assert scored["priority"] == "CRITICAL"
        assert scored["case_id"] is not None
        assert scored["narrative"] is not None
        case_id = scored["case_id"]

        # 2. List & fetch case
        alerts_resp = client.get("/api/v1/alerts")
        assert alerts_resp.status_code == 200
        assert any(c["case_id"] == case_id for c in alerts_resp.json())

        # 3. Submit investigator disposition & continuous learning feedback
        fb_resp = client.post(
            f"/api/v1/alerts/{case_id}/feedback",
            json={
                "status": "CONFIRMED_AML",
                "analyst_id": "officer.e2e",
                "notes": "Confirmed OFAC watchlist transfer.",
            },
        )
        assert fb_resp.status_code == 200
        assert fb_resp.json()["case"]["status"] == "CONFIRMED_AML"
        assert fb_resp.json()["feedback_recorded"] is not None

        # 4. Generate SAR draft
        sar_resp = client.post(
            f"/api/v1/compliance/sar/{case_id}",
            json={"analyst_id": "mlro.e2e", "mark_filed": True},
        )
        assert sar_resp.status_code == 200
        assert sar_resp.json()["sar"]["status"] == "FILED"
        assert "Part IV: Investigation & Explainable AI (XAI) Narrative" in sar_resp.json()["markdown"]

        # 5. Verify Network Graph & Audit Chain Integrity
        net_resp = client.get("/api/v1/transactions/network/CUST-E2E-1")
        assert net_resp.status_code == 200
        assert len(net_resp.json()["nodes"]) == 2

        audit_resp = client.get("/api/v1/compliance/audit")
        assert audit_resp.status_code == 200
        assert audit_resp.json()["chain_integrity_valid"] is True
