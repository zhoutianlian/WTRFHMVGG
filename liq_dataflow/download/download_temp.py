
import requests
import pandas as pd
from datetime import datetime, timedelta, timezone

API_KEY = "2RAtHHvw9MTt8KKQZVoxYizVgPZ"

def get_glassnode_price_10m(
    asset: str = "BTC",
    days: int = 7,  # how many days back you want
) -> pd.DataFrame:
    url = "https://api.glassnode.com/v1/metrics/market/price_usd_close"

    end = datetime.now(timezone.utc)
    start = end - timedelta(days=days)

    params = {
        "api_key": API_KEY,
        "a": asset,                             # asset id (BTC, ETH, etc.)
        "u": int(end.timestamp()),              # until (unix)
        "i": "10m",                             # 10-minute frequency
        "timestamp_format": "unix",             # default, just explicit
    }

    r = requests.get(url, params=params)
    r.raise_for_status()
    data = r.json()

    # Glassnode returns [{"t": unix_ts, "v": value}, ...]
    df = pd.DataFrame(data)
    df["t"] = pd.to_datetime(df["t"], unit="s", utc=True)
    df = df.rename(columns={"t": "timestamp", "v": "price_usd"})
    df = df.set_index("timestamp").sort_index()

    return df

if __name__ == "__main__":
    df_price_10m = get_glassnode_price_10m("BTC", days=30)
    print(df_price_10m.head())
    df_price_10m.to_csv('data/price_10m.csv')