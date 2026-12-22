"""NightWatch AI dashboard. Run: streamlit run app.py"""
import pandas as pd
import plotly.express as px
import streamlit as st

STORE_COST = 2300
st.set_page_config(page_title="NightWatch AI", page_icon="🌙", layout="wide")


@st.cache_data
def load():
    orders = pd.read_csv("app_data/orders_live.csv")
    return (orders, pd.read_csv("app_data/groups.csv"), pd.read_csv("app_data/stores.csv"),
            pd.read_csv("app_data/claim_verdicts.csv"), pd.read_csv("app_data/claim_tests.csv"))


orders, groups, stores, verdicts, tests = load()
night_stores = stores[stores["night_enabled"]].groupby("city").size()

st.title("🌙 NightWatch AI")
st.caption("AI Debates. Data Investigates. Simulation Estimates. Evidence Decides.  "
           "Zippto midnight delivery, 28 Sep to 22 Nov 2026.")

# ---------- Filters ----------
st.sidebar.header("Filters")
cities = st.sidebar.multiselect("City", sorted(orders["city"].unique()), default=sorted(orders["city"].unique()))
weeks = st.sidebar.slider("Week (launch = week 9)", 9, 16, (9, 16))
if not cities:
    st.warning("Pick at least one city.")
    st.stop()

view = orders[orders["city"].isin(cities) & orders["week"].between(*weeks)]
night = view[view["night"]]
day = view[~view["night"]]
nights = (weeks[1] - weeks[0] + 1) * 7
store_cost = night_stores.reindex(cities).fillna(0).sum() * nights * STORE_COST

tab1, tab2, tab3 = st.tabs(["📊 Overview", "⚖️ Claim Court", "🧮 What-if simulator"])

# ---------- Overview ----------
with tab1:
    night_profit = night["margin"].sum() - store_cost
    a, b, c, d = st.columns(4)
    a.metric("Night share of orders", f"{len(night) / len(view) * 100:.1f}%")
    b.metric("Night profit after store cost", f"Rs {night_profit:,.0f}")
    c.metric("Margin per night order", f"Rs {night_profit / max(len(night), 1):.2f}")
    d.metric("Margin per day order", f"Rs {day['margin'].mean():.2f}")

    left, right = st.columns(2)
    by_city = night.groupby("city").agg(orders=("margin", "size"), margin=("margin", "sum")).reset_index()
    by_city["per_order"] = (by_city["margin"] - by_city["city"].map(night_stores) * nights * STORE_COST) / by_city["orders"]
    left.plotly_chart(px.bar(by_city, x="city", y="per_order", title="Margin per night order, after store cost (Rs)",
                             labels={"per_order": "Rs per order", "city": ""}), width="stretch")

    users = groups[groups["city"].isin(cities)].groupby("experiment_group")["users"].sum()
    weekly = night.groupby(["week", "experiment_group"]).size().rename("orders").reset_index()
    weekly["per_1000_users"] = weekly["orders"] / weekly["experiment_group"].map(users) * 1000
    right.plotly_chart(px.line(weekly, x="week", y="per_1000_users", color="experiment_group", markers=True,
                               title="Night orders per 1,000 users: free delivery vs control",
                               labels={"per_1000_users": "Orders per 1,000 users", "experiment_group": "Group"}),
                       width="stretch")
    st.caption("The free-delivery boost fades: by week 16 the two lines meet.")

# ---------- Claim Court ----------
with tab2:
    st.subheader("Every claim is tested several ways before it reaches the CFO")
    st.write("Tests vary the time period (all 8 weeks, first 4, last 4) and how refunds are costed. "
             "**PASS** = holds in 85%+ of tests, **HOLD** = 40 to 84%, **BLOCK** = under 40%.")
    icon = {"PASS": "🟢", "HOLD": "🟡", "BLOCK": "🔴"}
    for _, v in verdicts.iterrows():
        with st.expander(f"{icon[v['verdict']]} {v['verdict']}  {v['passed']}/{v['total']}  "
                         f"{v['side']}: {v['claim']}"):
            rows = tests[tests["claim"] == v["claim"]][["test", "result", "holds"]]
            st.dataframe(rows, hide_index=True, width="stretch")
    st.caption("Claim Court uses all cities and weeks; the filters do not change it.")

# ---------- Simulator ----------
with tab3:
    st.subheader("What if Zippto changes the night setup? (8 weeks)")
    st.warning("These are estimates. Only Rs 0 and Rs 25 fees were tested, and store cuts assume "
               "customers keep ordering from the remaining stores.")
    s1, s2, s3, s4 = st.columns(4)
    city = s1.selectbox("City", sorted(groups["city"].unique()))
    fee = s2.radio("Night delivery fee", ["Rs 25 (paid)", "Rs 0 (free)"])
    n_stores = s3.slider("Night stores open", 0, 4, 4)
    keep = s4.slider("Orders kept (%)", 50, 100, 100)

    g = groups[groups["city"] == city].set_index("experiment_group")
    grp = "control" if fee.startswith("Rs 25") else "free_delivery"
    total_users = g["users"].sum()
    est_orders = g.loc[grp, "night_orders"] / g.loc[grp, "users"] * total_users * keep / 100 if n_stores else 0
    est_margin = g.loc[grp, "night_margin"] / g.loc[grp, "users"] * total_users * keep / 100 if n_stores else 0
    est_cost = n_stores * 56 * STORE_COST
    result = est_margin - est_cost

    m1, m2, m3 = st.columns(3)
    m1.metric("Estimated night orders", f"{est_orders:,.0f}")
    m2.metric("Store cost", f"Rs {est_cost:,.0f}")
    m3.metric("Estimated profit / loss", f"Rs {result:,.0f}")
    if result > 0:
        st.success(f"{city} makes money in this setup.")
    else:
        st.error(f"{city} loses money in this setup.")
