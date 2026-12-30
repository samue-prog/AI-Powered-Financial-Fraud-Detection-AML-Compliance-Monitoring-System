import argparse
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
        cid = f"CUST-{i + 1:05d}"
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


def _vectorized_normal_transactions(
    customers_df: pd.DataFrame,
    n_normal: int,
    start_time: datetime,
) -> pd.DataFrame:
    n_cust = len(customers_df)
    sender_idx = rng.integers(0, n_cust, size=n_normal)
    offset = rng.integers(1, n_cust, size=n_normal)
    receiver_idx = (sender_idx + offset) % n_cust

    c_ids = customers_df["customer_id"].to_numpy()
    c_names = customers_df["full_name"].to_numpy()
    c_countries = customers_df["country"].to_numpy()
    c_devices = customers_df["registered_device_id"].to_numpy()
    c_spend = customers_df["avg_monthly_spend"].to_numpy()
    c_lats = customers_df["home_lat"].to_numpy()
    c_lons = customers_df["home_lon"].to_numpy()

    sec_offsets = rng.integers(0, 30 * 86400, size=n_normal)
    base_ts = int(start_time.timestamp())
    timestamps = pd.to_datetime(base_ts + sec_offsets, unit="s", utc=True).strftime(
        "%Y-%m-%dT%H:%M:%S+00:00"
    )

    baselines = np.maximum(25.0, c_spend[sender_idx] / 25.0)
    amounts = np.round(
        np.clip(rng.lognormal(mean=np.log(baselines), sigma=0.65), 5.0, 4500.0), 2
    )

    tx_ids = [f"TX-{i:010d}N" for i in range(n_normal)]
    channels = rng.choice(CHANNELS, size=n_normal, p=[0.45, 0.25, 0.25, 0.05])
    merchants = rng.choice(MERCHANT_CATEGORIES[:6], size=n_normal)
    ip_b = rng.integers(10, 240, size=n_normal)
    ip_c = rng.integers(0, 255, size=n_normal)
    ip_d = rng.integers(1, 254, size=n_normal)
    ips = [f"102.{b}.{c}.{d}" for b, c, d in zip(ip_b, ip_c, ip_d)]

    return pd.DataFrame(
        {
            "transaction_id": tx_ids,
            "timestamp": timestamps,
            "sender_id": c_ids[sender_idx],
            "receiver_id": c_ids[receiver_idx],
            "receiver_name": c_names[receiver_idx],
            "amount": amounts,
            "currency": "USD",
            "channel": channels,
            "merchant_category": merchants,
            "country": c_countries[sender_idx],
            "device_id": c_devices[sender_idx],
            "ip_address": ips,
            "lat": np.round(c_lats[sender_idx] + rng.normal(0, 0.05, size=n_normal), 4),
            "lon": np.round(c_lons[sender_idx] + rng.normal(0, 0.05, size=n_normal), 4),
            "is_new_device": rng.random(size=n_normal) < 0.02,
            "password_reset_recently": np.zeros(n_normal, dtype=bool),
            "is_fraud": np.zeros(n_normal, dtype=int),
            "is_aml": np.zeros(n_normal, dtype=int),
            "pattern_type": "normal",
        }
    )


def generate_transactions(customers_df: pd.DataFrame, total_target: int = 15000) -> pd.DataFrame:
    customers = customers_df.to_dict("records")
    start_time = datetime.now(timezone.utc) - timedelta(days=30)
    scale = max(1.0, total_target / 15000.0)
    txs: List[Dict] = []

    # 1. Card / Payment Fraud spikes
    for _ in range(int(280 * scale)):
        sender = customers[int(rng.integers(0, len(customers)))]
        burst_start = start_time + timedelta(seconds=int(rng.integers(0, 29 * 86400)))
        foreign_country = str(rng.choice(COUNTRIES))
        for k in range(int(rng.integers(2, 4))):
            txs.append(
                make_tx(
                    burst_start + timedelta(minutes=k * int(rng.integers(2, 12))),
                    sender,
                    f"MERCH-{int(rng.integers(100, 999))}",
                    "Global Digital Store",
                    float(rng.uniform(1800, 9500)),
                    "web",
                    str(rng.choice(["electronics", "crypto_exchange", "gaming"])),
                    foreign_country,
                    f"DEV-UNK-{uuid.uuid4().hex[:6]}",
                    True,
                    False,
                    1,
                    0,
                    "card_fraud",
                )
            )

    # 2. Account Takeover (ATO)
    for _ in range(int(180 * scale)):
        sender = customers[int(rng.integers(0, len(customers)))]
        receiver = customers[int(rng.integers(0, len(customers)))]
        txs.append(
            make_tx(
                start_time + timedelta(seconds=int(rng.integers(0, 29 * 86400))),
                sender,
                receiver["customer_id"],
                receiver["full_name"],
                float(rng.uniform(3000, 14000)),
                "mobile_app",
                "wire_transfer",
                str(rng.choice(COUNTRIES)),
                f"DEV-ATO-{uuid.uuid4().hex[:6]}",
                True,
                True,
                1,
                0,
                "account_takeover",
            )
        )

    # 3. AML Structuring / Smurfing
    for _ in range(int(55 * scale)):
        sender, receiver = rng.choice(customers, size=2, replace=False)
        base_t = start_time + timedelta(seconds=int(rng.integers(0, 27 * 86400)))
        for k in range(int(rng.integers(3, 6))):
            txs.append(
                make_tx(
                    base_t + timedelta(hours=k * int(rng.integers(2, 9))),
                    sender,
                    receiver["customer_id"],
                    receiver["full_name"],
                    float(rng.uniform(8300, 9850)),
                    "wire",
                    "p2p_transfer",
                    sender["country"],
                    sender["registered_device_id"],
                    False,
                    False,
                    0,
                    1,
                    "aml_structuring",
                )
            )

    # 4. AML Rapid Layering
    for _ in range(int(70 * scale)):
        origin, mule, dest = rng.choice(customers, size=3, replace=False)
        t0 = start_time + timedelta(seconds=int(rng.integers(0, 28 * 86400)))
        inbound_amt = float(rng.uniform(5000, 25000))
        txs.append(
            make_tx(
                t0, origin, mule["customer_id"], mule["full_name"],
                inbound_amt, "wire", "wire_transfer", origin["country"],
                origin["registered_device_id"], False, False, 0, 1, "aml_layering",
            )
        )
        txs.append(
            make_tx(
                t0 + timedelta(minutes=int(rng.integers(8, 45))),
                mule, dest["customer_id"], dest["full_name"],
                inbound_amt * float(rng.uniform(0.88, 0.98)), "wire", "wire_transfer",
                str(rng.choice(HIGH_RISK_COUNTRIES)), mule["registered_device_id"],
                False, False, 0, 1, "aml_layering",
            )
        )

    # 5. AML Circular Mule Rings
    for _ in range(int(40 * scale)):
        ring = list(rng.choice(customers, size=int(rng.integers(3, 5)), replace=False))
        t_ring = start_time + timedelta(seconds=int(rng.integers(0, 27 * 86400)))
        ring_amt = float(rng.uniform(4000, 18000))
        for idx in range(len(ring)):
            src_c, dst_c = ring[idx], ring[(idx + 1) % len(ring)]
            txs.append(
                make_tx(
                    t_ring + timedelta(hours=idx * 3), src_c, dst_c["customer_id"], dst_c["full_name"],
                    ring_amt * float(rng.uniform(0.94, 0.99)), "wire", "p2p_transfer",
                    src_c["country"], src_c["registered_device_id"],
                    False, False, 0, 1, "aml_circular_mule",
                )
            )

    # 6. AML Scatter-Gather Dispersion (new pattern)
    for _ in range(int(35 * scale)):
        hub = customers[int(rng.integers(0, len(customers)))]
        mules = list(rng.choice(customers, size=6, replace=False))
        t_sg = start_time + timedelta(seconds=int(rng.integers(0, 28 * 86400)))
        for idx, m in enumerate(mules):
            if m["customer_id"] == hub["customer_id"]:
                continue
            txs.append(
                make_tx(
                    t_sg + timedelta(minutes=idx * 25), hub, m["customer_id"], m["full_name"],
                    float(rng.uniform(2200, 4800)), "wire", "p2p_transfer",
                    hub["country"], hub["registered_device_id"],
                    False, False, 0, 1, "aml_scatter_gather",
                )
            )

    # 7. AML Round-Amount Splitting (new pattern)
    for _ in range(int(35 * scale)):
        sender, receiver = rng.choice(customers, size=2, replace=False)
        t_rd = start_time + timedelta(seconds=int(rng.integers(0, 28 * 86400)))
        for k in range(3):
            txs.append(
                make_tx(
                    t_rd + timedelta(hours=k * 2), sender, receiver["customer_id"], receiver["full_name"],
                    float(rng.choice([2500.0, 3000.0, 4500.0, 5000.0])), "wire", "wire_transfer",
                    sender["country"], sender["registered_device_id"],
                    False, False, 0, 1, "aml_round_splitting",
                )
            )

    # 8. AML Cross-Border Hopping (new pattern)
    for _ in range(int(30 * scale)):
        sender, receiver = rng.choice(customers, size=2, replace=False)
        t_cb = start_time + timedelta(seconds=int(rng.integers(0, 28 * 86400)))
        hops = list(rng.choice(COUNTRIES, size=3, replace=False))
        for idx, ctry in enumerate(hops):
            txs.append(
                make_tx(
                    t_cb + timedelta(hours=idx * 2), sender, receiver["customer_id"], receiver["full_name"],
                    float(rng.uniform(1500, 6000)), "web", "wire_transfer",
                    str(ctry), sender["registered_device_id"],
                    False, False, 0, 1, "aml_cross_border_hop",
                )
            )

    # 9. Watchlist / Sanctions fuzzy hits
    sanctioned_names = [
        ("WL-001", "Viktor P. Volkov"),
        ("WL-002", "Aurelia Offshore Holding"),
        ("WL-003", "Tariq Al Mansor"),
        ("WL-004", "Nexon Meridian Tradng"),
        ("WL-005", "Elena Rostova Kessler"),
    ]
    for _ in range(int(30 * scale)):
        sender = customers[int(rng.integers(0, len(customers)))]
        wl_id, wl_name = sanctioned_names[int(rng.integers(0, len(sanctioned_names)))]
        txs.append(
            make_tx(
                start_time + timedelta(seconds=int(rng.integers(0, 29 * 86400))),
                sender, wl_id, wl_name, float(rng.uniform(2500, 19000)),
                "wire", "wire_transfer", str(rng.choice(HIGH_RISK_COUNTRIES)),
                sender["registered_device_id"], False, False, 0, 1, "sanctions_hit",
            )
        )

    threats_df = pd.DataFrame(txs)
    n_normal = max(1000, total_target - len(threats_df))
    normal_df = _vectorized_normal_transactions(customers_df, n_normal, start_time)

    df = pd.concat([normal_df, threats_df], ignore_index=True)
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic FRAML datasets")
    parser.add_argument("--n-transactions", type=int, default=15000, help="Total transactions to generate")
    parser.add_argument("--n-customers", type=int, default=500, help="Total customer profiles")
    parser.add_argument("--output-dir", type=Path, default=settings.DATA_SYNTHETIC_DIR, help="Output folder")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    customers_df = generate_customers(n_customers=args.n_customers)
    transactions_df = generate_transactions(customers_df, total_target=args.n_transactions)

    customers_path = args.output_dir / "customers.csv"
    transactions_path = args.output_dir / "transactions.csv"

    customers_df.to_csv(customers_path, index=False)
    transactions_df.to_csv(transactions_path, index=False)

    print(f"Saved {len(customers_df)} customers -> {customers_path}")
    print(f"Saved {len(transactions_df)} transactions -> {transactions_path}")
    print("\nPattern breakdown:")
    print(transactions_df["pattern_type"].value_counts().to_string())


if __name__ == "__main__":
    main()
