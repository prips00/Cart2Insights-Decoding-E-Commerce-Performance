import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from scipy import stats
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import URL

st.set_page_config(page_title="Olist E-commerce Dashboard", page_icon="🛒", layout="wide")

# ----------------------------------------------------------------------------
# 1. DATABASE CONNECTION  (credentials live in .streamlit/secrets.toml)
# ----------------------------------------------------------------------------
@st.cache_resource
def get_engine():
    c = st.secrets["mysql"]
    url = URL.create(
        drivername="mysql+pymysql",
        username=c["username"],
        password=c["password"],
        host=c["host"],
        port=int(c["port"]),
        database=c["database"],
    )
    return create_engine(url, pool_pre_ping=True)


@st.cache_data(show_spinner="Loading table…", ttl=3600)
def load(_engine, table):
    with _engine.connect() as conn:
        return pd.read_sql(text(f"SELECT * FROM `{table}`"), conn)


def detect_tables(tables):
    """Guess which MySQL table is which Olist dataset from its name."""
    rules = {
        "category": lambda n: "translation" in n or "categor" in n,
        "geolocation": lambda n: "geo" in n,
        "customers": lambda n: "customer" in n,
        "sellers": lambda n: "seller" in n,
        "items": lambda n: "item" in n,
        "payments": lambda n: "payment" in n,
        "reviews": lambda n: "review" in n,
        "products": lambda n: "product" in n and "categor" not in n and "translation" not in n,
        "orders": lambda n: "order" in n and not any(x in n for x in ("item", "payment", "review", "product")),
    }
    out = {}
    for key, rule in rules.items():
        matches = [t for t in tables if rule(t.lower())]
        matches.sort(key=lambda t: "clean" not in t.lower())  # prefer cleaned tables
        out[key] = matches[0] if matches else None
    return out


engine = get_engine()
try:
    all_tables = inspect(engine).get_table_names()
except Exception as e:
    st.error(f"Could not connect to MySQL: {e}")
    st.stop()

detected = detect_tables(all_tables)
NONE = "— none —"
st.sidebar.title("🛒 Olist Dashboard")
with st.sidebar.expander("Table mapping (fix if wrong)"):
    T = {}
    for key, guess in detected.items():
        opts = [NONE] + all_tables
        T[key] = st.selectbox(key, opts, index=opts.index(guess) if guess else 0)
        T[key] = None if T[key] == NONE else T[key]

required = ["orders", "customers", "items", "payments", "reviews"]
missing_req = [k for k in required if not T[k]]
if missing_req:
    st.error(f"Please map these tables in the sidebar: {missing_req}. Tables found: {all_tables}")
    st.stop()

# ----------------------------------------------------------------------------
# 2. FEATURE ENGINEERING  (notebook 3)
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner="Building order-level features…")
def build_features(_engine, t):
    o = load(_engine, t["orders"]).copy()
    date_cols = [
        "order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date",
        "order_delivered_customer_date", "order_estimated_delivery_date",
    ]
    for c in date_cols:
        o[c] = pd.to_datetime(o[c], errors="coerce")

    day = 86400
    o["delivery_days"] = (o.order_delivered_customer_date - o.order_purchase_timestamp).dt.total_seconds() / day
    o["estimated_days"] = (o.order_estimated_delivery_date - o.order_purchase_timestamp).dt.total_seconds() / day
    o["delay_days"] = (o.order_delivered_customer_date - o.order_estimated_delivery_date).dt.total_seconds() / day
    o["approval_hours"] = (o.order_approved_at - o.order_purchase_timestamp).dt.total_seconds() / 3600
    o["is_late"] = np.where(o.delay_days.notna(), (o.delay_days > 0).astype(float), np.nan)
    o["purchase_month"] = o.order_purchase_timestamp.dt.to_period("M").dt.to_timestamp()
    o["purchase_dow"] = o.order_purchase_timestamp.dt.day_name()
    o["purchase_hour"] = o.order_purchase_timestamp.dt.hour

    items = load(_engine, t["items"]).groupby("order_id").agg(
        items_count=("order_item_id", "count"),
        items_value=("price", "sum"),
        freight_value=("freight_value", "sum"),
        sellers_count=("seller_id", "nunique"),
    ).reset_index()

    pay = load(_engine, t["payments"]).sort_values("payment_sequential").groupby("order_id").agg(
        payment_value=("payment_value", "sum"),
        installments=("payment_installments", "max"),
        payment_type=("payment_type", "first"),
    ).reset_index()

    rev = load(_engine, t["reviews"]).groupby("order_id").agg(review_score=("review_score", "mean")).reset_index()
    cust = load(_engine, t["customers"])[["customer_id", "customer_unique_id", "customer_city", "customer_state"]]

    df = (o.merge(cust, on="customer_id", how="left")
            .merge(items, on="order_id", how="left")
            .merge(pay, on="order_id", how="left")
            .merge(rev, on="order_id", how="left"))
    df["order_total"] = df.items_value.fillna(0) + df.freight_value.fillna(0)
    df["freight_ratio"] = df.freight_value / df.items_value.replace(0, np.nan)
    return df


features = build_features(engine, T)

# ----------------------------------------------------------------------------
# Global sidebar filters (apply to Feature Eng / EDA / Stats tabs)
# ----------------------------------------------------------------------------
st.sidebar.markdown("### Filters")
dmin = features.order_purchase_timestamp.min().date()
dmax = features.order_purchase_timestamp.max().date()
date_range = st.sidebar.date_input("Purchase date", (dmin, dmax), min_value=dmin, max_value=dmax)
states = sorted(features.customer_state.dropna().unique())
sel_states = st.sidebar.multiselect("Customer state", states, default=states)

df = features[features.customer_state.isin(sel_states)]
if len(date_range) == 2:
    start, end = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1]) + pd.Timedelta(days=1)
    df = df[(df.order_purchase_timestamp >= start) & (df.order_purchase_timestamp < end)]

# ----------------------------------------------------------------------------
# TABS
# ----------------------------------------------------------------------------
st.title("Olist E-commerce Analytics Dashboard")
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1 · Data Understanding", "2 · Data Cleaning", "3 · Feature Engineering", "4 · EDA", "5 · Statistical Analysis",
])

# ---------------------------- TAB 1 ----------------------------------------
with tab1:
    st.subheader("Dataset overview")
    rows = []
    for key, tbl in T.items():
        if tbl:
            d = load(engine, tbl)
            rows.append({"dataset": key, "table": tbl, "rows": len(d), "columns": d.shape[1],
                         "missing cells": int(d.isna().sum().sum())})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.subheader("Explore a dataset")
    choice = st.selectbox("Dataset", [k for k, v in T.items() if v])
    d = load(engine, T[choice])
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", f"{d.shape[0]:,}")
    c2.metric("Columns", d.shape[1])
    c3.metric("Duplicate rows", f"{d.duplicated().sum():,}")

    st.markdown("**Head**")
    st.dataframe(d.head(10), use_container_width=True)
    left, right = st.columns(2)
    with left:
        st.markdown("**Data types & missing values**")
        info = pd.DataFrame({"dtype": d.dtypes.astype(str), "missing": d.isna().sum(),
                             "missing %": (d.isna().mean() * 100).round(2), "unique": d.nunique()})
        st.dataframe(info, use_container_width=True)
    with right:
        st.markdown("**Summary statistics**")
        st.dataframe(d.describe(include="all").T, use_container_width=True)

    cat_cols = [c for c in d.columns if d[c].dtype == "object" and d[c].nunique() <= 50]
    if cat_cols:
        col = st.selectbox("Value counts for column", cat_cols)
        vc = d[col].value_counts().reset_index()
        vc.columns = [col, "count"]
        st.plotly_chart(px.bar(vc, x=col, y="count"), use_container_width=True)

# ---------------------------- TAB 2 ----------------------------------------
with tab2:
    st.subheader("Cleaning steps applied")
    st.markdown("""
| Dataset | Step | Reason |
|---|---|---|
| Geolocation | Dropped `geolocation_lat`, `geolocation_lng` | Coordinates not needed for the analysis |
| Geolocation | Normalised `geolocation_city` to plain ASCII (accents removed) | Consistent city names for joins/grouping |
| Products | Dropped `product_name_lenght` | Not used in the analysis |
""")
    st.subheader("Verification against the database")
    checks = []
    if T["geolocation"]:
        g = load(engine, T["geolocation"])
        checks.append(("Geolocation: lat/lng removed", not {"geolocation_lat", "geolocation_lng"} & set(g.columns)))
        if "geolocation_city" in g:
            non_ascii = g.geolocation_city.dropna().map(lambda s: not s.isascii()).sum()
            checks.append((f"Geolocation: non-ASCII city names remaining = {non_ascii:,}", non_ascii == 0))
    if T["products"]:
        p = load(engine, T["products"])
        checks.append(("Products: product_name_lenght removed", "product_name_lenght" not in p.columns))
    for label, ok in checks:
        st.write(("✅ " if ok else "❌ ") + label)

    if T["products"]:
        st.markdown("**Remaining missing values in products**")
        m = p.isna().sum()
        st.dataframe(m[m > 0].rename("missing").to_frame(), use_container_width=True)
    if T["geolocation"]:
        st.markdown("**Geolocation sample (cleaned)**")
        st.dataframe(g.head(10), use_container_width=True)

# ---------------------------- TAB 3 ----------------------------------------
with tab3:
    st.subheader("Engineered order-level features")
    st.markdown("""
Built by joining orders, customers, items, payments and reviews:
`delivery_days`, `estimated_days`, `delay_days`, `is_late`, `approval_hours`, `purchase_month`,
`purchase_dow`, `purchase_hour`, `items_count`, `items_value`, `freight_value`, `sellers_count`,
`payment_value`, `installments`, `payment_type`, `review_score`, `order_total`, `freight_ratio`.
""")
    st.dataframe(df.head(50), use_container_width=True)
    feat_cols = ["delivery_days", "delay_days", "approval_hours", "order_total", "freight_ratio", "review_score"]
    st.dataframe(df[feat_cols].describe().T, use_container_width=True)
    st.download_button("⬇️ Download features (CSV)", df.to_csv(index=False).encode("utf-8"),
                       "order_features.csv", "text/csv")

# ---------------------------- TAB 4 ----------------------------------------
with tab4:
    delivered = df[df.order_status == "delivered"]
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Orders", f"{len(df):,}")
    k2.metric("Revenue", f"R$ {df.order_total.sum():,.0f}")
    k3.metric("Avg order value", f"R$ {df.order_total.mean():,.2f}")
    k4.metric("Avg review", f"{df.review_score.mean():.2f} ⭐")
    k5.metric("Late deliveries", f"{delivered.is_late.mean() * 100:.1f}%")

    monthly = df.groupby("purchase_month").agg(orders=("order_id", "count"), revenue=("order_total", "sum")).reset_index()
    a, b = st.columns(2)
    a.plotly_chart(px.line(monthly, x="purchase_month", y="orders", markers=True, title="Orders per month"),
                   use_container_width=True)
    b.plotly_chart(px.bar(monthly, x="purchase_month", y="revenue", title="Revenue per month"),
                   use_container_width=True)

    a, b = st.columns(2)
    status = df.order_status.value_counts().reset_index()
    status.columns = ["order_status", "count"]
    a.plotly_chart(px.bar(status, x="order_status", y="count", title="Orders by status", log_y=True),
                   use_container_width=True)
    pt = df.payment_type.value_counts().reset_index()
    pt.columns = ["payment_type", "count"]
    b.plotly_chart(px.pie(pt, names="payment_type", values="count", hole=0.4, title="Payment types"),
                   use_container_width=True)

    a, b = st.columns(2)
    st_cnt = df.customer_state.value_counts().head(15).reset_index()
    st_cnt.columns = ["state", "orders"]
    a.plotly_chart(px.bar(st_cnt, x="state", y="orders", title="Top 15 states by orders"), use_container_width=True)
    rs = df.review_score.round().value_counts().sort_index().reset_index()
    rs.columns = ["score", "count"]
    b.plotly_chart(px.bar(rs, x="score", y="count", title="Review score distribution"), use_container_width=True)

    a, b = st.columns(2)
    a.plotly_chart(px.histogram(delivered.dropna(subset=["delivery_days"]).query("delivery_days < 60"),
                                x="delivery_days", nbins=50, title="Delivery time (days)"), use_container_width=True)
    hm = df.groupby(["purchase_dow", "purchase_hour"]).size().reset_index(name="orders")
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    hm["purchase_dow"] = pd.Categorical(hm.purchase_dow, order, ordered=True)
    b.plotly_chart(px.density_heatmap(hm.sort_values("purchase_dow"), x="purchase_hour", y="purchase_dow",
                                      z="orders", title="Orders by weekday & hour"), use_container_width=True)

    if T["products"] and T["category"]:
        st.subheader("Top product categories by sales")
        it = load(engine, T["items"])
        it = it[it.order_id.isin(df.order_id)]
        prod = load(engine, T["products"])[["product_id", "product_category_name"]]
        cat = load(engine, T["category"])
        cat = cat[[cat.columns[0], cat.columns[1]]]
        cat.columns = ["product_category_name", "category_en"]
        m = it.merge(prod, on="product_id", how="left").merge(cat, on="product_category_name", how="left")
        m["category_en"] = m.category_en.fillna(m.product_category_name).fillna("unknown")
        top = m.groupby("category_en").agg(revenue=("price", "sum"), items=("order_id", "count")).reset_index()
        top = top.sort_values("revenue", ascending=False).head(15)
        st.plotly_chart(px.bar(top, x="revenue", y="category_en", orientation="h", hover_data=["items"])
                        .update_yaxes(autorange="reversed"), use_container_width=True)

# ---------------------------- TAB 5 ----------------------------------------
with tab5:
    st.subheader("Correlation matrix")
    num_cols = ["delivery_days", "delay_days", "approval_hours", "items_count", "items_value", "freight_value",
                "payment_value", "installments", "review_score"]
    corr = df[num_cols].corr(method="spearman")
    st.plotly_chart(px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                              title="Spearman correlation"), use_container_width=True)

    alpha = 0.05

    def verdict(p):
        return "✅ Statistically significant" if p < alpha else "❌ Not significant"

    st.subheader("Hypothesis tests (α = 0.05)")

    # Test 1: late vs on-time review score
    d1 = df.dropna(subset=["review_score", "is_late"])
    late, ontime = d1[d1.is_late == 1].review_score, d1[d1.is_late == 0].review_score
    if len(late) > 1 and len(ontime) > 1:
        u, p1 = stats.mannwhitneyu(late, ontime, alternative="two-sided")
        st.markdown("**1. Do late deliveries get different review scores?** (Mann-Whitney U)")
        c1, c2, c3 = st.columns(3)
        c1.metric("Mean score – late", f"{late.mean():.2f}")
        c2.metric("Mean score – on time", f"{ontime.mean():.2f}")
        c3.metric("p-value", f"{p1:.2e}")
        st.write(verdict(p1))
        st.plotly_chart(px.box(d1.assign(delivery=np.where(d1.is_late == 1, "Late", "On time")),
                               x="delivery", y="review_score"), use_container_width=True)

    # Test 2: delivery_days vs review_score
    d2 = df.dropna(subset=["delivery_days", "review_score"])
    if len(d2) > 2:
        rho, p2 = stats.spearmanr(d2.delivery_days, d2.review_score)
        st.markdown("**2. Is delivery time related to review score?** (Spearman correlation)")
        c1, c2 = st.columns(2)
        c1.metric("Spearman ρ", f"{rho:.3f}")
        c2.metric("p-value", f"{p2:.2e}")
        st.write(verdict(p2))

    # Test 3: order value across payment types
    d3 = df.dropna(subset=["payment_type", "order_total"])
    groups = [g.order_total.values for _, g in d3.groupby("payment_type") if len(g) > 5]
    if len(groups) >= 2:
        h, p3 = stats.kruskal(*groups)
        st.markdown("**3. Does order value differ by payment type?** (Kruskal-Wallis)")
        c1, c2 = st.columns(2)
        c1.metric("H statistic", f"{h:.1f}")
        c2.metric("p-value", f"{p3:.2e}")
        st.write(verdict(p3))
        st.dataframe(d3.groupby("payment_type").order_total.describe(), use_container_width=True)

    # Outliers
    st.subheader("Outlier check (IQR rule)")
    col = st.selectbox("Variable", ["order_total", "items_value", "freight_value", "delivery_days"])
    s = df[col].dropna()
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    out = ((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()
    st.write(f"**{out:,}** outliers ({out / len(s) * 100:.1f}%) outside "
             f"[{q1 - 1.5 * iqr:,.2f}, {q3 + 1.5 * iqr:,.2f}]")
    st.plotly_chart(px.box(s, y=col), use_container_width=True)