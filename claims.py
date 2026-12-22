"""NightWatch AI - claim tests.
Each claim is tested several ways (3 time periods x 3 choices).
Verdict: PASS if it holds in >= 85% of tests, HOLD if >= 40%, else BLOCK."""
import json
import numpy as np
import pandas as pd

LAUNCH = pd.Timestamp("2026-09-28")
START = pd.Timestamp("2026-08-03")
STORE_COST = 2300
PERIODS = {"all 8 weeks": (9, 16), "first 4 weeks": (9, 12), "last 4 weeks": (13, 16)}
REFUND_RULES = {"ignore refunds": 0.0, "lose margin on refunds": 0.22, "lose full refund": 1.0}

# ---------- Load and clean (same rules as answers.py) ----------
raw = pd.read_csv("data/orders.csv", low_memory=False)
stores = pd.read_csv("data/stores.csv")
users = pd.read_csv("data/experiment_assignment.csv").merge(pd.read_csv("data/customers.csv"), on="customer_id")
rider = pd.read_csv("data/cost_rider_by_hour.csv").set_index("hour")["rider_cost_per_order"]
cost = json.load(open("data/cost_sheet.json"))

is_utc = raw["created_at"].str.endswith("Z")
t = pd.to_datetime(raw["created_at"].str.replace("T", " ").str.rstrip("Z"))
raw["time_ist"] = t.where(~is_utc, t + pd.Timedelta(hours=5, minutes=30))
df = raw.drop_duplicates(["order_id", "status"])
df = df[~df["is_test"]].drop(columns="city").merge(stores[["store_id", "city"]], on="store_id")

o = df[df["status"] == "DELIVERED"].copy()
ref = df[df["status"] == "REFUNDED"].copy()
ref["order_id"] = ref["order_id"].str.replace("-R", "", regex=False)
o["refund"] = o["order_id"].map(ref.groupby("order_id")["gmv"].sum().abs()).fillna(0)

o = o[o["time_ist"] >= LAUNCH]
o["hour"] = o["time_ist"].dt.hour
o["night"] = o["hour"] < 4
o["week"] = (o["time_ist"] - START).dt.days // 7 + 1
o["margin"] = (cost["gross_margin_on_goods"] * (o["gmv"] - o["discount"]) + o["delivery_fee"]
               - o["hour"].map(rider) - cost["packaging_cost_per_order"])

users = users.set_index("customer_id")
free = (users["experiment_group"] == "free_delivery").values
night_stores = stores[stores["night_enabled"]].groupby("city").size()


def per_user(rows, value):
    """Total of `value` for each assigned user (0 if they had no orders)."""
    return rows.groupby("customer_id")[value].sum().reindex(users.index).fillna(0).values


def lift(values):
    """Free group vs control: % change and z-score."""
    a, b = values[free], values[~free]
    diff = a.mean() - b.mean()
    z = diff / np.sqrt(a.var() / len(a) + b.var() / len(b))
    return diff / b.mean() * 100, z


# ---------- Run every test ----------
tests = []
for period, (w1, w2) in PERIODS.items():
    rows = o[o["week"].between(w1, w2)].assign(n=1)
    night = rows[rows["night"]]
    nights = (w2 - w1 + 1) * 7

    for rule, share in REFUND_RULES.items():
        n = night.assign(v=night["margin"] - share * night["refund"])
        store_cost = night_stores * nights * STORE_COST
        city_total = n.groupby("city")["v"].sum() - store_cost
        value = per_user(n, "v")
        how = f"{period}, {rule}"

        tests.append(("CFO", "Night delivery loses money", how, city_total.sum(), city_total.sum() < 0))
        worst = (city_total / n.groupby("city").size()).idxmin()
        tests.append(("CFO", "Hyderabad loses most per night order", how, worst, worst == "Hyderabad"))
        for city in ["Bengaluru", "Mumbai"]:
            in_city = (users["city"] == city).values
            paid = value[in_city & ~free].mean() * in_city.sum() - store_cost[city]
            tests.append(("Growth", f"{city} makes money with a Rs 25 fee", how, round(paid), paid > 0))
        change, _ = lift(value)
        tests.append(("Growth", "Free delivery raises night profit", how, f"{change:+.1f}%", change > 0))

    day = rows[~rows["night"]]
    for metric in ["n", "gmv", "margin"]:
        change, z = lift(per_user(day, metric))
        tests.append(("Growth", "Free delivery builds a day-time habit", f"{period}, day {metric}",
                      f"{change:+.1f}% (z={z:.1f})", z > 1.96))

for week in range(9, 17):
    change, z = lift(per_user(o[o["night"] & (o["week"] == week)].assign(n=1), "n"))
    tests.append(("Growth", "Free delivery keeps lifting night orders", f"week {week}",
                  f"{change:+.1f}% (z={z:.1f})", z > 1.96))

tests = pd.DataFrame(tests, columns=["side", "claim", "test", "result", "holds"])
tests.to_csv("claim_tests.csv", index=False)

# ---------- Verdicts ----------
summary = tests.groupby(["side", "claim"], sort=False)["holds"].agg(passed="sum", total="count").reset_index()
share = summary["passed"] / summary["total"]
summary["verdict"] = np.select([share >= 0.85, share >= 0.40], ["PASS", "HOLD"], "BLOCK")
summary.to_csv("claim_verdicts.csv", index=False)

for _, s in summary.iterrows():
    print(f"[{s['verdict']:5}] {s['passed']}/{s['total']}  {s['side']}: {s['claim']}")
    failed = tests[(tests["claim"] == s["claim"]) & ~tests["holds"]]
    if 0 < len(failed) < s["total"]:
        print("         fails when:", "; ".join(failed["test"]))
