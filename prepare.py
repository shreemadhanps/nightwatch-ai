"""Builds the small files the dashboard needs, in app_data/."""
import json
import os
import shutil
import pandas as pd

LAUNCH = pd.Timestamp("2026-09-28")
START = pd.Timestamp("2026-08-03")

raw = pd.read_csv("data/orders.csv", low_memory=False)
stores = pd.read_csv("data/stores.csv")
users = pd.read_csv("data/experiment_assignment.csv").merge(pd.read_csv("data/customers.csv"), on="customer_id")
rider = pd.read_csv("data/cost_rider_by_hour.csv").set_index("hour")["rider_cost_per_order"]
cost = json.load(open("data/cost_sheet.json"))

# Same cleaning rules as answers.py
is_utc = raw["created_at"].str.endswith("Z")
t = pd.to_datetime(raw["created_at"].str.replace("T", " ").str.rstrip("Z"))
raw["time_ist"] = t.where(~is_utc, t + pd.Timedelta(hours=5, minutes=30))
df = raw.drop_duplicates(["order_id", "status"])
df = df[~df["is_test"]].drop(columns="city").merge(stores[["store_id", "city"]], on="store_id")

o = df[df["status"] == "DELIVERED"].copy()
ref = df[df["status"] == "REFUNDED"].copy()
ref["order_id"] = ref["order_id"].str.replace("-R", "", regex=False)
o["refund"] = o["order_id"].map(ref.groupby("order_id")["gmv"].sum().abs()).fillna(0)

o = o[o["time_ist"] >= LAUNCH].copy()
o["hour"] = o["time_ist"].dt.hour
o["night"] = o["hour"] < 4
o["week"] = (o["time_ist"] - START).dt.days // 7 + 1
o["on_time"] = o["delivered_minutes"] <= o["promised_minutes"]
o["margin"] = (cost["gross_margin_on_goods"] * (o["gmv"] - o["discount"]) + o["delivery_fee"]
               - o["hour"].map(rider) - cost["packaging_cost_per_order"])
o = o.merge(users[["customer_id", "experiment_group"]], on="customer_id")

os.makedirs("app_data", exist_ok=True)
cols = ["customer_id", "city", "store_id", "week", "night", "experiment_group", "gmv", "refund", "margin", "on_time"]
o[cols].round(2).to_csv("app_data/orders_live.csv", index=False)

# Night results by city and experiment group, for the simulator
night = o[o["night"]]
g = users.groupby(["city", "experiment_group"]).size().rename("users").to_frame()
g["night_orders"] = night.groupby(["city", "experiment_group"]).size()
g["night_margin"] = night.groupby(["city", "experiment_group"])["margin"].sum()
g.reset_index().to_csv("app_data/groups.csv", index=False)
stores.to_csv("app_data/stores.csv", index=False)
# Claim results from claims.py
for name in ["claim_tests.csv", "claim_verdicts.csv"]:
    shutil.copy(name, "app_data/" + name)

print("Saved app_data/:", len(o), "orders")
