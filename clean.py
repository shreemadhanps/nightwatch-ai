import pandas as pd

raw = pd.read_csv("data/orders.csv", low_memory=False)
stores = pd.read_csv("data/stores.csv")

# 1. UTC rows end with "Z". Add 5h30m to turn them into IST.
is_utc = raw["created_at"].str.endswith("Z")
time = pd.to_datetime(raw["created_at"].str.replace("T", " ").str.rstrip("Z"))
raw["time_ist"] = time.where(~is_utc, time + pd.Timedelta(hours=5, minutes=30))

# 2. Remove duplicate rows, then test orders.
df = raw.drop_duplicates(["order_id", "status"])
duplicates = len(raw) - len(df)
df = df[~df["is_test"]]

# 3. Take the correct city name from the stores file.
df = df.drop(columns="city").merge(stores[["store_id", "city"]], on="store_id")

# 4. Keep delivered orders and mark night orders (00:00 to 03:59 IST).
orders = df[df["status"] == "DELIVERED"].copy()
orders["is_night"] = orders["time_ist"].dt.hour < 4
orders["since_launch"] = orders["time_ist"] >= "2026-09-28"
orders.to_csv("data/clean_orders.csv", index=False)

live = orders[orders["since_launch"]]
print("UTC rows:", is_utc.sum())
print("Duplicates removed:", duplicates)
print("Delivered orders:", len(orders))
print("Cities:", orders["city"].nunique())
print("Night share %:", round(live["is_night"].mean() * 100, 2))
