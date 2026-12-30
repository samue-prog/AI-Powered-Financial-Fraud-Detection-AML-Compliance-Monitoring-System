import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from config.settings import settings

SEED = 42
rng = np.random.default_rng(SEED)

FIRST_NAMES = [
    "James", "Mary", "John", "Patricia", "Amina", "David", "Grace", "Daniel",
    "Sophia", "Brian", "Faith", "Kevin", "Olivia", "Samuel", "Esther", "Liam",
]
LAST_NAMES = [
    "Kamau", "Ochieng", "Mwangi", "Wanjiku", "Smith", "Johnson", "Patel",
    "Hassan", "Otieno", "Kiprop", "Kimani", "Njoroge", "Chen", "Garcia",
]
COUNTRIES = ["KE", "US", "GB", "DE", "SG", "AE", "NG", "ZA"]
HIGH_RISK_COUNTRIES = ["KY", "VG", "PA"]
MERCHANT_CATEGORIES = [
    "groceries", "utilities", "retail", "travel", "crypto_exchange",
    "wire_transfer", "p2p_transfer", "electronics", "gaming",
]
CHANNELS = ["mobile_app", "web", "card_pos", "wire"]

COUNTRY_COORDS = {
    "KE": (-1.286, 36.817),
    "US": (40.712, -74.006),
    "GB": (51.507, -0.127),
    "DE": (52.520, 13.405),
    "SG": (1.352, 103.819),
    "AE": (25.204, 55.270),
    "NG": (6.524, 3.379),
    "ZA": (-26.204, 28.047),
    "KY": (19.313, -81.254),
    "VG": (18.420, -64.640),
    "PA": (8.982, -79.519),
}


def generate_customers(n_customers: int = 500) -> pd.DataFrame:
    rows = []
    for i in range(n_customers):
        cid = f"CUST-{i + 1:04d}"
        country = str(rng.choice(COUNTRIES, p=[0.30, 0.20, 0.15, 0.10, 0.08, 0.07, 0.05, 0.05]))
        lat, lon = COUNTRY_COORDS[country]
        kyc_tier = str(rng.choice(["LOW", "MEDIUM", "HIGH"], p=[0.65, 0.25, 0.10]))
        rows.append(
            {
                "customer_id": cid,
                "full_name": f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}",
                "country": country,
                "account_age_days": int(rng.integers(15, 2500)),
                "avg_monthly_spend": round(float(rng.uniform(400, 12000)), 2),
                "kyc_tier": kyc_tier,
                "is_pep": bool(rng.random() < 0.03),
                "registered_device_id": f"DEV-{uuid.uuid5(uuid.NAMESPACE_DNS, cid).hex[:8]}",
                "home_lat": round(lat + float(rng.normal(0, 0.05)), 4),
                "home_lon": round(lon + float(rng.normal(0, 0.05)), 4),
            }
        )
    return pd.DataFrame(rows)


def make_tx(
    timestamp: datetime,
    sender: Dict,
    receiver_id: str,
    receiver_name: str,
    amount: float,
    channel: str,
    merchant_category: str,
    country: str,
    device_id: str,
    is_new_device: bool,
    password_reset_recently: bool,
    is_fraud: int,
    is_aml: int,
    pattern_type: str,
) -> Dict:
    base_lat, base_lon = COUNTRY_COORDS.get(country, (0.0, 0.0))
    return {
        "transaction_id": f"TX-{uuid.uuid4().hex[:12].upper()}",
        "timestamp": timestamp.isoformat(),
        "sender_id": sender["customer_id"],
        "receiver_id": receiver_id,
        "receiver_name": receiver_name,
        "amount": round(float(amount), 2),
        "currency": "USD",
        "channel": channel,
        "merchant_category": merchant_category,
        "country": country,
        "device_id": device_id,
        "ip_address": f"102.{int(rng.integers(10, 240))}.{int(rng.integers(0, 255))}.{int(rng.integers(1, 254))}",
        "lat": round(base_lat + float(rng.normal(0, 0.08)), 4),
        "lon": round(base_lon + float(rng.normal(0, 0.08)), 4),
        "is_new_device": bool(is_new_device),
        "password_reset_recently": bool(password_reset_recently),
        "is_fraud": int(is_fraud),
        "is_aml": int(is_aml),
        "pattern_type": pattern_type,
    }


def generate_transactions(customers_df: pd.DataFrame, n_normal: int = 13500) -> pd.DataFrame:
    customers = customers_df.to_dict("records")
    cust_map = {c["customer_id"]: c for c in customers}
    start_time = datetime.now(timezone.utc) - timedelta(days=30)
    txs: List[Dict] = []

    # 1. Normal background transactions
    for _ in range(n_normal):
        sender = customers[int(rng.integers(0, len(customers)))]
        receiver = customers[int(rng.integers(0, len(customers)))]
        while receiver["customer_id"] == sender["customer_id"]:
            receiver = customers[int(rng.integers(0, len(customers)))]

        tx_time = start_time + timedelta(seconds=int(rng.integers(0, 30 * 86400)))
        baseline = max(25.0, sender["avg_monthly_spend"] / 25.0)
        amount = np.clip(rng.lognormal(mean=np.log(baseline), sigma=0.65), 5.0, 4500.0)
        txs.append(
            make_tx(
                timestamp=tx_time,
                sender=sender,
                receiver_id=receiver["customer_id"],
                receiver_name=receiver["full_name"],
                amount=amount,
                channel=str(rng.choice(CHANNELS, p=[0.45, 0.25, 0.25, 0.05])),
                merchant_category=str(rng.choice(MERCHANT_CATEGORIES[:6])),
                country=sender["country"],
                device_id=sender["registered_device_id"],
                is_new_device=bool(rng.random() < 0.02),
                password_reset_recently=False,
                is_fraud=0,
                is_aml=0,
                pattern_type="normal",
            )
        )

    # 2. Card / Payment Fraud spikes (high amount + unfamiliar merchant + rapid burst)
    for _ in range(280):
        sender = customers[int(rng.integers(0, len(customers)))]
        burst_start = start_time + timedelta(seconds=int(rng.integers(0, 29 * 86400)))
        burst_count = int(rng.integers(2, 4))
        foreign_country = str(rng.choice(COUNTRIES))
        for k in range(burst_count):
            txs.append(
                make_tx(
                    timestamp=burst_start + timedelta(minutes=k * int(rng.integers(2, 12))),
                    sender=sender,
                    receiver_id=f"MERCH-{int(rng.integers(100, 999))}",
                    receiver_name="Global Digital Store",
                    amount=float(rng.uniform(1800, 9500)),
                    channel="web",
                    merchant_category=str(rng.choice(["electronics", "crypto_exchange", "gaming"])),
                    country=foreign_country,
                    device_id=f"DEV-UNK-{uuid.uuid4().hex[:6]}",
                    is_new_device=True,
                    password_reset_recently=False,
                    is_fraud=1,
                    is_aml=0,
                    pattern_type="card_fraud",
                )
            )

    # 3. Account Takeover (ATO): password reset + unseen device + rapid drain
    for _ in range(180):
        sender = customers[int(rng.integers(0, len(customers)))]
        receiver = customers[int(rng.integers(0, len(customers)))]
        ato_time = start_time + timedelta(seconds=int(rng.integers(0, 29 * 86400)))
        txs.append(
            make_tx(
                timestamp=ato_time,
                sender=sender,
                receiver_id=receiver["customer_id"],
                receiver_name=receiver["full_name"],
                amount=float(rng.uniform(3000, 14000)),
                channel="mobile_app",
                merchant_category="wire_transfer",
                country=str(rng.choice(COUNTRIES)),
                device_id=f"DEV-ATO-{uuid.uuid4().hex[:6]}",
                is_new_device=True,
                password_reset_recently=True,
                is_fraud=1,
                is_aml=0,
                pattern_type="account_takeover",
            )
        )

    # 4. AML Structuring / Smurfing: multiple deposits just below $10,000 inside 48h
    for _ in range(55):
        sender = customers[int(rng.integers(0, len(customers)))]
        receiver = customers[int(rng.integers(0, len(customers)))]
        while receiver["customer_id"] == sender["customer_id"]:
            receiver = customers[int(rng.integers(0, len(customers)))]
        base_t = start_time + timedelta(seconds=int(rng.integers(0, 27 * 86400)))
        n_splits = int(rng.integers(3, 6))
        for k in range(n_splits):
            txs.append(
                make_tx(
                    timestamp=base_t + timedelta(hours=k * int(rng.integers(2, 9))),
                    sender=sender,
                    receiver_id=receiver["customer_id"],
                    receiver_name=receiver["full_name"],
                    amount=float(rng.uniform(8300, 9850)),
                    channel="wire",
                    merchant_category="p2p_transfer",
                    country=sender["country"],
                    device_id=sender["registered_device_id"],
                    is_new_device=False,
                    password_reset_recently=False,
                    is_fraud=0,
                    is_aml=1,
                    pattern_type="aml_structuring",
                )
            )

    # 5. AML Rapid Layering (pass-through within 60 mins)
    for _ in range(70):
        origin, mule, dest = rng.choice(customers, size=3, replace=False)
        t0 = start_time + timedelta(seconds=int(rng.integers(0, 28 * 86400)))
        inbound_amt = float(rng.uniform(5000, 25000))
        txs.append(
            make_tx(
                timestamp=t0,
                sender=origin,
                receiver_id=mule["customer_id"],
                receiver_name=mule["full_name"],
                amount=inbound_amt,
                channel="wire",
                merchant_category="wire_transfer",
                country=origin["country"],
                device_id=origin["registered_device_id"],
                is_new_device=False,
                password_reset_recently=False,
                is_fraud=0,
                is_aml=1,
                pattern_type="aml_layering",
            )
        )
        txs.append(
            make_tx(
                timestamp=t0 + timedelta(minutes=int(rng.integers(8, 45))),
                sender=mule,
                receiver_id=dest["customer_id"],
                receiver_name=dest["full_name"],
                amount=inbound_amt * float(rng.uniform(0.88, 0.98)),
                channel="wire",
                merchant_category="wire_transfer",
                country=str(rng.choice(HIGH_RISK_COUNTRIES)),
                device_id=mule["registered_device_id"],
                is_new_device=False,
                password_reset_recently=False,
                is_fraud=0,
                is_aml=1,
                pattern_type="aml_layering",
            )
        )

    # 6. AML Circular Mule Rings (A -> B -> C -> A)
    for _ in range(40):
        ring_members = list(rng.choice(customers, size=int(rng.integers(3, 5)), replace=False))
        t_ring = start_time + timedelta(seconds=int(rng.integers(0, 27 * 86400)))
        ring_amount = float(rng.uniform(4000, 18000))
        for idx in range(len(ring_members)):
            src_c = ring_members[idx]
            dst_c = ring_members[(idx + 1) % len(ring_members)]
            txs.append(
                make_tx(
                    timestamp=t_ring + timedelta(hours=idx * 3),
                    sender=src_c,
                    receiver_id=dst_c["customer_id"],
                    receiver_name=dst_c["full_name"],
                    amount=ring_amount * float(rng.uniform(0.94, 0.99)),
                    channel="wire",
                    merchant_category="p2p_transfer",
                    country=src_c["country"],
                    device_id=src_c["registered_device_id"],
                    is_new_device=False,
                    password_reset_recently=False,
                    is_fraud=0,
                    is_aml=1,
                    pattern_type="aml_circular_mule",
                )
            )

    # 7. Watchlist / Sanctions fuzzy hits (subtle variations for rapidfuzz testing)
    sanctioned_names = [
        ("WL-001", "Viktor P. Volkov"),
        ("WL-002", "Aurelia Offshore Holding"),
        ("WL-003", "Tariq Al Mansor"),
        ("WL-004", "Nexon Meridian Tradng"),
        ("WL-005", "Elena Rostova Kessler"),
    ]
    for _ in range(30):
        sender = customers[int(rng.integers(0, len(customers)))]
        wl_id, wl_name = sanctioned_names[int(rng.integers(0, len(sanctioned_names)))]
        txs.append(
            make_tx(
                timestamp=start_time + timedelta(seconds=int(rng.integers(0, 29 * 86400))),
                sender=sender,
                receiver_id=wl_id,
                receiver_name=wl_name,
                amount=float(rng.uniform(2500, 19000)),
                channel="wire",
                merchant_category="wire_transfer",
                country=str(rng.choice(HIGH_RISK_COUNTRIES)),
                device_id=sender["registered_device_id"],
                is_new_device=False,
                password_reset_recently=False,
                is_fraud=0,
                is_aml=1,
                pattern_type="sanctions_hit",
            )
        )

    df = pd.DataFrame(txs)
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def main() -> None:
    out_dir: Path = settings.DATA_SYNTHETIC_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    customers_df = generate_customers(n_customers=500)
    transactions_df = generate_transactions(customers_df, n_normal=13500)

    customers_path = out_dir / "customers.csv"
    transactions_path = out_dir / "transactions.csv"

    customers_df.to_csv(customers_path, index=False)
    transactions_df.to_csv(transactions_path, index=False)

    print(f"Saved {len(customers_df)} customers -> {customers_path}")
    print(f"Saved {len(transactions_df)} transactions -> {transactions_path}")
    print("\nPattern breakdown:")
    print(transactions_df["pattern_type"].value_counts().to_string())


if __name__ == "__main__":
    main()
