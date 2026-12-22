import json
import pandas as pd

LAUNCH = pd.Timestamp("2026-09-28")

# ---------- Load ----------
raw = pd.read_csv("data/orders.csv", low_memory=False)
stores = pd.read_csv("data/stores.csv")
groups = pd.read_csv("data/experiment_assignment.csv")
riders_cost = pd.read_csv("data/cost_rider_by_hour.csv")
cost = json.load(open("data/cost_sheet.json"))

# ---------- Clean (same steps as clean.py) ----------
is_utc = raw["created_at"].str.endswith("Z")
time = pd.to_datetime(raw["created_at"].str.replace("T", " ").str.rstrip("Z"))
raw["time_ist"] = time.where(~is_utc, time + pd.Timedelta(hours=5, minutes=30))

df = raw.drop_duplicates(["order_id", "status"])
duplicates = len(raw) - len(df)
df = df[~df["is_test"]]
df = df.drop(columns="city").merge(stores[["store_id", "city"]], on="store_id")

orders = df[df["status"] == "DELIVERED"].copy()

# Refund rows are "O123-R" with negative GMV. Link each to its original order.
refunds = df[df["status"] == "REFUNDED"].copy()
refunds["order_id"] = refunds["order_id"].str.replace("-R", "", regex=False)
refund_amount = refunds.groupby("order_id")["gmv"].sum().abs()
orders["refund"] = orders["order_id"].map(refund_amount).fillna(0)

orders["hour"] = orders["time_ist"].dt.hour
orders["is_night"] = orders["hour"] < 4
orders["date"] = orders["time_ist"].dt.normalize()
live = orders[orders["time_ist"] >= LAUNCH].copy()
night = live[live["is_night"]]
day = live[~live["is_night"]]

# ---------- Contribution margin ----------
rider = riders_cost.set_index("hour")["rider_cost_per_order"]
live["net_revenue"] = cost["gross_margin_on_goods"] * (live["gmv"] - live["discount"]) + live["delivery_fee"]
live["margin"] = live["net_revenue"] - live["hour"].map(rider) - cost["packaging_cost_per_order"]

night_stores = stores[stores["night_enabled"]]
nights = len(pd.date_range(LAUNCH, live["date"].max()))
store_cost_total = len(night_stores) * nights * cost["night_store_cost_per_store_per_night_inr"]

night_m = live[live["is_night"]]
day_m = live[~live["is_night"]]

# ---------- Answers ----------
print("Q1  Delivered orders:", len(orders))

print("Q2  Net GMV by city since launch (ranked):")
net = (live.groupby("city")["gmv"].sum() - live.groupby("city")["refund"].sum()).sort_values(ascending=False)
for rank, (city, value) in enumerate(net.items(), 1):
    print(f"      {rank}. {city}: Rs {value:,.2f}")

print(f"Q3  Night share: {len(night) / len(live) * 100:.2f}%")
print(f"Q4  Avg order value: night Rs {night['gmv'].mean():.2f}, day Rs {day['gmv'].mean():.2f}")

on_time = lambda x: (x["delivered_minutes"] <= x["promised_minutes"]).mean() * 100
print(f"Q5  On-time: night {on_time(night):.2f}%, day {on_time(day):.2f}%")

night_cm = (night_m["margin"].sum() - store_cost_total) / len(night_m)
print(f"Q6  Margin per order: night Rs {night_cm:.2f}, day Rs {day_m['margin'].mean():.2f}")
print(f"      ({len(night_stores)} night stores x {nights} nights x Rs 2,300 = Rs {store_cost_total:,.0f})")

print("Q7  Margin per night order by city:")
per_city_cost = night_stores.groupby("city").size() * nights * cost["night_store_cost_per_store_per_night_inr"]
city_cm = (night_m.groupby("city")["margin"].sum() - per_city_cost) / night_m.groupby("city").size()
for city, value in city_cm.sort_values().items():
    print(f"      {city}: Rs {value:.2f}")
print("      Most negative:", city_cm.idxmin())

per_customer = night.groupby("customer_id").size()
print(f"Q8  Night repeat rate: {(per_customer >= 2).mean() * 100:.2f}% of {len(per_customer)} customers")

refund_rate = lambda x: x["refund"].sum() / x["gmv"].sum() * 100
print(f"Q9  Refund rate: night {refund_rate(night):.2f}%, day {refund_rate(day):.2f}%")
print("Q10 Duplicates removed:", duplicates)
print("Q11 Raw rows in UTC:", is_utc.sum())

per_user = night.groupby("customer_id").size()
groups["night_orders"] = groups["customer_id"].map(per_user).fillna(0)
avg = groups.groupby("experiment_group")["night_orders"].mean()
lift = (avg["free_delivery"] / avg["control"] - 1) * 100
print(f"Q12 Night orders per user: free {avg['free_delivery']:.4f}, control {avg['control']:.4f}, lift {lift:+.2f}%")
