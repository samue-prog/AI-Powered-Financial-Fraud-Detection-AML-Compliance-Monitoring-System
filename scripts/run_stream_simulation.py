import argparse
import time

import httpx
import pandas as pd

from config.settings import settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate live FRAML transaction stream")
    parser.add_argument("--api-url", default="http://localhost:8000", help="FastAPI base URL")
    parser.add_argument("--limit", type=int, default=120, help="Number of events to stream")
    parser.add_argument("--delay", type=float, default=0.05, help="Delay between requests (seconds)")
    args = parser.parse_args()

    tx_df = pd.read_csv(settings.DATA_SYNTHETIC_DIR / "transactions.csv").sort_values("timestamp")

    # Select a balanced demo batch: normal + all threat typologies in chronological order
    normal_sample = tx_df[tx_df["pattern_type"] == "normal"].head(max(10, args.limit // 2))
    threat_sample = tx_df[tx_df["pattern_type"] != "normal"].head(max(10, args.limit - len(normal_sample)))
    stream_df = pd.concat([normal_sample, threat_sample]).sort_values("timestamp").reset_index(drop=True)

    print(f"Streaming {len(stream_df)} transactions -> {args.api_url}/api/v1/transactions/score\n")

    with httpx.Client(timeout=15.0) as client:
        for idx, row in enumerate(stream_df.to_dict("records"), start=1):
            payload = {
                "transaction_id": row["transaction_id"],
                "timestamp": row["timestamp"],
                "sender_id": row["sender_id"],
                "receiver_id": row["receiver_id"],
                "receiver_name": row["receiver_name"],
                "amount": float(row["amount"]),
                "currency": row["currency"],
                "channel": row["channel"],
                "merchant_category": row["merchant_category"],
                "country": row["country"],
                "device_id": row["device_id"],
                "ip_address": row["ip_address"],
                "lat": float(row["lat"]),
                "lon": float(row["lon"]),
                "is_new_device": bool(row["is_new_device"]),
                "password_reset_recently": bool(row["password_reset_recently"]),
            }
            resp = client.post(f"{args.api_url}/api/v1/transactions/score", json=payload)
            resp.raise_for_status()
            res = resp.json()

            flag = "ALERT" if res["should_alert"] else "OK"
            print(
                f"[{idx:03d}/{len(stream_df)}] {res['transaction_id']} | "
                f"Actual={row['pattern_type']:<18} | {flag:<5} [{res['priority']:<8}] "
                f"Score={res['adjusted_framl_score']:.2f} | {res['latency_ms']}ms"
            )
            if args.delay > 0:
                time.sleep(args.delay)

    print("\nStream simulation complete.")


if __name__ == "__main__":
    main()
