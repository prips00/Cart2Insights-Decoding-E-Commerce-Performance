import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import ttest_ind, f_oneway, chi2_contingency

#Color Palette
PURPLE = "#9B7EDE"
LIGHT_PURPLE = "#D9CCF5"
PEACH = "#FFB38A"
LIGHT_PEACH = "#FFE8DA"
INK = "#3B2F4F"

PALETTE = [LIGHT_PURPLE, PEACH]
HEAT_CMAP = LinearSegmentedColormap.from_list("peach_purple", ["#FFF3EA", PEACH, PURPLE])

sns.set_theme(style="whitegrid", rc={
    "figure.facecolor": "#FBF8FF",
    "axes.facecolor": "#FFFFFF",
    "axes.edgecolor": LIGHT_PURPLE,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "grid.color": "#EFE8FA",
})

st.set_page_config(page_title="Statistical Analysis Dashboard", layout="wide")
st.markdown(
    f"""
    <style>
    /* page + sidebar backgrounds (works even without config.toml) */
    .stApp {{ background-color: #FBF8FF; color: {INK}; }}
    [data-testid="stHeader"] {{ background: #FBF8FF; }}
    [data-testid="stSidebar"] {{ background-color: {LIGHT_PEACH}; }}
    .stApp p, .stApp label, .stApp span, .stApp li {{ color: {INK}; }}
    /* widgets */
    div[data-baseweb="select"] > div {{ background-color: #FFFFFF; border-color: {LIGHT_PURPLE}; }}
    div[data-baseweb="slider"] [role="slider"] {{ background-color: {PURPLE}; }}
    .stButton > button {{ background-color: {PURPLE}; color: white; border: none; border-radius: 10px; }}
    [data-testid="stFileUploader"] section {{ background-color: #FFFFFF; border: 1px dashed {PEACH}; }}
    h1 {{ color: {PURPLE}; }}
    h2, h3 {{ color: {INK}; }}
    /* metric cards */
    div[data-testid="stMetric"] {{
        background: linear-gradient(135deg, {LIGHT_PURPLE} 0%, {LIGHT_PEACH} 100%);
        border-radius: 14px;
        padding: 14px 16px;
        border: 1px solid {LIGHT_PURPLE};
    }}
    /* tabs */
    button[data-baseweb="tab"][aria-selected="true"] {{
        color: {PURPLE};
        border-bottom: 3px solid {PEACH};
    }}
    /* dataframes */
    div[data-testid="stDataFrame"] {{
        border: 1px solid {LIGHT_PURPLE};
        border-radius: 10px;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("📊 Statistical Analysis Dashboard")

# Data loading here
st.sidebar.header("Data")
st.sidebar.caption("Upload the CSVs, or leave empty to read them from the app folder.")

FILES = {
    "customer": "customer_features.csv",
    "orders": "order_features.csv",
    "seller": "seller_features.csv",
}


@st.cache_data
def load(uploaded, default_path):
    if uploaded is not None:
        return pd.read_csv(uploaded)
    return pd.read_csv(default_path)


data = {}
for key, path in FILES.items():
    up = st.sidebar.file_uploader(f"{key}_features.csv", type="csv", key=key)
    try:
        data[key] = load(up, path)
    except FileNotFoundError:
        st.sidebar.error(f"{path} not found")

if len(data) < 3:
    st.info("Place the three CSV files next to app.py, or upload them in the sidebar.")
    st.stop()

customer, orders, seller = data["customer"], data["orders"], data["seller"]
alpha = st.sidebar.slider("Significance level (α)", 0.01, 0.10, 0.05, 0.01)


def verdict(p):
    if pd.isna(p):
        return "Cannot compute"
    return "Significant" if p < alpha else "Not significant"


def fmt_p(p):
    if pd.isna(p):
        return "NaN"
    if p == 0:
        return "< 1e-300 (≈ 0)"
    return f"{p:.3e}"


tab_overview, tab_t, tab_anova, tab_chi, tab_summary = st.tabs(
    ["Overview", "T-Test", "ANOVA", "Chi-Square", "Summary"]
)

# -------------------------------------------------------------------- Overview
with tab_overview:
    c1, c2, c3 = st.columns(3)
    c1.metric("Customers", f"{len(customer):,}")
    c2.metric("Orders", f"{len(orders):,}")
    c3.metric("Sellers", f"{len(seller):,}")

    choice = st.selectbox("Preview dataset", list(data.keys()))
    st.dataframe(data[choice].head(100), use_container_width=True)
    st.write("Summary statistics")
    st.dataframe(data[choice].describe(include="all").T, use_container_width=True)

# ----------------------------------------------------------------------- T-test
with tab_t:
    st.subheader("Welch's T-test: Delivery Status vs Order Value")
    d = orders[["delivery_status", "total_order_value"]].dropna().copy()
    d["delivery_status"] = d["delivery_status"].astype(str).str.strip().str.lower()

    levels = sorted(d["delivery_status"].unique())
    st.caption(f"Values found in delivery_status: {levels}")

    def guess(words):
        return next((i for i, v in enumerate(levels) if any(w in v for w in words)), 0)

    g1, g2 = st.columns(2)
    delayed_label = g1.selectbox("Group 1 (delayed)", levels, index=guess(["delay", "late"]))
    ontime_label = g2.selectbox(
        "Group 2 (on time)", levels, index=guess(["on time", "on-time", "ontime", "early"])
    )

    delayed = d.loc[d["delivery_status"] == delayed_label, "total_order_value"]
    on_time = d.loc[d["delivery_status"] == ontime_label, "total_order_value"]

    if len(delayed) < 2 or len(on_time) < 2:
        st.warning("Each group needs at least 2 rows. Pick different delivery_status values above.")
        t_stat, p_t = float("nan"), float("nan")
    else:
        t_stat, p_t = ttest_ind(delayed, on_time, equal_var=False)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Delayed orders", f"{len(delayed):,}")
    c2.metric("On-time orders", f"{len(on_time):,}")
    c3.metric("Delayed avg value", f"{delayed.mean():.2f}")
    c4.metric("On-time avg value", f"{on_time.mean():.2f}")
    st.write(f"**T-statistic:** {t_stat:.4f} | **P-value:** {fmt_p(p_t)} → **{verdict(p_t)}**")

    plot_df = d[d["delivery_status"].isin([delayed_label, ontime_label])]
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.boxplot(data=plot_df, x="delivery_status", y="total_order_value", ax=ax,
                palette=PALETTE, hue="delivery_status", legend=False)
    ax.set_title("Order Value by Delivery Status")
    ax.set_xlabel("Delivery Status")
    ax.set_ylabel("Total Order Value")
    st.pyplot(fig)

# ------------------------------------------------------------------------ ANOVA
with tab_anova:
    st.subheader("One-way ANOVA: Customer Type vs Total Spending")
    a = customer[["repeat_customer", "customer_total_spending"]].dropna()
    one_time = a.loc[a["repeat_customer"] == 0, "customer_total_spending"]
    repeat = a.loc[a["repeat_customer"] == 1, "customer_total_spending"]

    f_stat, p_a = f_oneway(one_time, repeat)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("One-time customers", f"{len(one_time):,}")
    c2.metric("Repeat customers", f"{len(repeat):,}")
    c3.metric("One-time avg spend", f"{one_time.mean():.2f}")
    c4.metric("Repeat avg spend", f"{repeat.mean():.2f}")
    st.write(f"**F-statistic:** {f_stat:.4f} | **P-value:** {fmt_p(p_a)} → **{verdict(p_a)}**")

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.boxplot(data=a, x="repeat_customer", y="customer_total_spending", ax=ax,
                palette=PALETTE, hue="repeat_customer", legend=False)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["One-time Customer", "Repeat Customer"])
    ax.set_title("Customer Spending by Customer Type")
    ax.set_xlabel("Customer Type")
    ax.set_ylabel("Total Spending")
    st.pyplot(fig)

# ------------------------------------------------------------------- Chi-square
with tab_chi:
    st.subheader("Chi-Square: Delivery Status vs Order Status")
    ch = orders[["delivery_status", "order_status"]].dropna()
    table = pd.crosstab(ch["delivery_status"], ch["order_status"])

    chi2, p_c, dof, _ = chi2_contingency(table)
    st.write(
        f"**Chi² statistic:** {chi2:.4f} | **DoF:** {dof} | "
        f"**P-value:** {fmt_p(p_c)} → **{verdict(p_c)}**"
    )
    st.write("Contingency table")
    st.dataframe(table, use_container_width=True)

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.heatmap(table, annot=True, fmt="d", cmap=HEAT_CMAP, ax=ax)
    ax.set_title("Delivery Status vs Order Status")
    ax.set_xlabel("Order Status")
    ax.set_ylabel("Delivery Status")
    st.pyplot(fig)

# ---------------------------------------------------------------------- Summary
with tab_summary:
    st.subheader("Comparison of Tests")
    summary = pd.DataFrame(
        {
            "Statistical Test": ["Independent T-Test", "One-Way ANOVA", "Chi-Square Test"],
            "Research Question": [
                "Does order value differ by delivery status?",
                "Does spending differ by customer type?",
                "Are delivery status and order status associated?",
            ],
            "P-Value": [p_t, p_a, p_c],
        }
    )
    summary["Conclusion"] = summary["P-Value"].apply(verdict)
    summary["P-Value"] = summary["P-Value"].apply(fmt_p)  # display-friendly text
    st.dataframe(summary, use_container_width=True, hide_index=True)

    if pd.isna(p_t):
        st.warning(
            "The T-test p-value is NaN, so it can't be judged. Open the T-Test tab and choose "
            "the correct delivery_status values for the two groups."
        )
    st.caption(
        "A p-value shown as ≈ 0 means it is smaller than floating-point precision can store; "
        "it is still very strongly significant."
    )