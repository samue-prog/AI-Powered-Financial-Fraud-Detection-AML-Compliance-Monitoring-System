from datetime import datetime, timedelta, timezone

from src.aml_monitoring.graph_analyzer import AMLGraphAnalyzer
from src.aml_monitoring.sanctions_screening import SanctionsScreener
from src.aml_monitoring.typology_detector import AMLTypologyDetector
from src.ingestion.schema_validator import TransactionEvent


def _make_tx(
    tx_id: str,
    sender: str,
    receiver: str,
    amount: float,
    ts: datetime,
    receiver_name: str = "Normal User",
    country: str = "US",
    device_id: str = "DEV-1",
) -> TransactionEvent:
    return TransactionEvent(
        transaction_id=tx_id,
        timestamp=ts,
        sender_id=sender,
        receiver_id=receiver,
        receiver_name=receiver_name,
        amount=amount,
        currency="USD",
        channel="wire",
        merchant_category="wire_transfer",
        country=country,
        device_id=device_id,
        lat=40.7128,
        lon=-74.0060,
    )


def test_fuzzy_sanctions_screening():
    screener = SanctionsScreener()
    hit = screener.screen_entity("Viktor P. Volkov", country="KY")
    assert hit.is_hit is True
    assert hit.similarity_score >= 85.0
    assert hit.high_risk_jurisdiction is True

    clean = screener.screen_entity("Alice Johnson", country="US")
    assert clean.is_hit is False
    assert clean.sanctions_score == 0.0


def test_structuring_and_layering_detection():
    detector = AMLTypologyDetector()
    t0 = datetime(2026, 1, 10, 10, 0, tzinfo=timezone.utc)

    for i in range(2):
        res = detector.evaluate_and_update(
            _make_tx(f"TX-S{i}", "CUST-A", f"CUST-R{i}", 9200.0, t0 + timedelta(hours=i * 4))
        )
        assert "STRUCTURING" not in res.triggered_typologies

    res3 = detector.evaluate_and_update(
        _make_tx("TX-S3", "CUST-A", "CUST-R3", 9500.0, t0 + timedelta(hours=8))
    )
    assert "STRUCTURING" in res3.triggered_typologies

    detector.evaluate_and_update(_make_tx("TX-L1", "CUST-ORIGIN", "CUST-B", 10000.0, t0))
    res_layer = detector.evaluate_and_update(
        _make_tx("TX-L2", "CUST-B", "CUST-DEST", 9200.0, t0 + timedelta(minutes=20))
    )
    assert "RAPID_LAYERING" in res_layer.triggered_typologies


def test_circular_mule_ring_and_shared_device():
    analyzer = AMLGraphAnalyzer()
    t0 = datetime(2026, 1, 10, 10, 0, tzinfo=timezone.utc)

    analyzer.analyze_transaction(_make_tx("TX-C1", "ACC-A", "ACC-B", 6000.0, t0, device_id="DEV-SHARED"))
    analyzer.analyze_transaction(
        _make_tx("TX-C2", "ACC-B", "ACC-C", 5800.0, t0 + timedelta(hours=2), device_id="DEV-SHARED")
    )
    res = analyzer.analyze_transaction(
        _make_tx("TX-C3", "ACC-C", "ACC-A", 5600.0, t0 + timedelta(hours=4), device_id="DEV-C")
    )

    assert res.cycle_detected is True
    assert len(res.cycles) >= 1
    assert res.graph_network_score >= 0.65

    sub = analyzer.get_entity_subgraph("ACC-A", radius=2)
    assert len(sub["nodes"]) == 3
    assert len(sub["edges"]) == 3
