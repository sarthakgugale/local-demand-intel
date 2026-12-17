"""Local Market Demand Intelligence - run with:  streamlit run app.py"""
import os
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import analysis as A
from data_gen import generate

st.set_page_config(page_title="Local Market Demand Intelligence", page_icon="📍", layout="wide")
DATA_PATH = os.path.join("data", "orders.csv")

ACTION_COLORS = {"STOCK NOW": "#16a34a", "LOCAL FAVOURITE": "#2563eb", "TOP SELLER - KEEP STOCKED": "#0891b2",
                 "EMERGING - TEST SMALL": "#d97706", "STEADY": "#94a3b8", "COOLING - AVOID OVERSTOCK": "#dc2626"}
ACTION_HELP = {
    "STOCK NOW": "High demand AND growing - stock up first.",
    "LOCAL FAVOURITE": "People in your taluka buy this much more than the district average.",
    "TOP SELLER - KEEP STOCKED": "Consistently one of the biggest sellers here.",
    "EMERGING - TEST SMALL": "Fast growth from a smaller base - try a small batch.",
    "STEADY": "Normal demand - no special action.",
    "COOLING - AVOID OVERSTOCK": "Online demand is falling - avoid heavy stock."}


@st.cache_data(show_spinner="Loading orders...")
def load_sample() -> pd.DataFrame:
    if os.path.exists(DATA_PATH):
        raw = pd.read_csv(DATA_PATH)
    else:
        os.makedirs("data", exist_ok=True)
        raw = generate()
        raw.to_csv(DATA_PATH, index=False)
    return A.clean_orders(raw)


def mapping_ui(raw: pd.DataFrame) -> dict:
    guess = A.auto_map(list(raw.columns))
    opts = ["(none)"] + list(raw.columns)
    m = {}
    with st.sidebar.expander("Match your file's columns", expanded=True):
        st.caption("Check each match. * = required. Leave location as (none) if your file has no area column.")
        for f, label in A.FIELDS:
            g = guess.get(f)
            m[f] = st.selectbox(label, opts, index=opts.index(g) if g in opts else 0, key=f"map_{f}_{upload.name}")
    return m


# ---------------------------------------------------------------- sidebar
st.sidebar.title("📍 Select your area")
upload = st.sidebar.file_uploader("Use your own orders CSV (optional)", type=["csv"])
try:
    if upload:
        raw = pd.read_csv(upload)
        mapping = mapping_ui(raw)
        df = A.clean_orders(A.apply_mapping(raw, mapping))
        if mapping.get("district") in (None, "(none)") or mapping.get("taluka") in (None, "(none)"):
            st.sidebar.info("No district/taluka column matched, so results cover your WHOLE file, not one taluka.")
    else:
        df = load_sample()
except Exception as e:  # friendly message instead of a stack trace
    st.sidebar.error(f"Could not use that file: {e}")
    st.stop()

districts = sorted(df["district"].unique())
default_d = districts.index("Ahilyanagar") if "Ahilyanagar" in districts else 0
district = st.sidebar.selectbox("District", districts, index=default_d)
talukas = sorted(df.loc[df["district"] == district, "taluka"].unique())
default_t = talukas.index("Rahata") if "Rahata" in talukas else 0
taluka = st.sidebar.selectbox("Taluka", talukas, index=default_t)

dmin, dmax = df["order_date"].min().date(), df["order_date"].max().date()
rng = st.sidebar.date_input("Period", value=(dmin, dmax), min_value=dmin, max_value=dmax)
start, end = (rng[0], rng[1]) if isinstance(rng, (tuple, list)) and len(rng) == 2 else (dmin, dmax)

area_all = A.area_slice(df, district, taluka)
cats = sorted(area_all["category"].unique())
sel_cats = st.sidebar.multiselect("Categories (blank = all)", cats)

if not upload:
    st.sidebar.warning("Showing SAMPLE (synthetic) data. Upload real order data to get real insights.")

# ---------------------------------------------------------------- data for this view
area = A.date_filter(area_all, start, end)
if sel_cats:
    area = area[area["category"].isin(sel_cats)]
if area.empty:
    st.title("📍 Local Market Demand Intelligence")
    st.warning("No online orders for this selection. Try a wider period or other categories.")
    st.stop()

ptab = A.product_table(df, district, taluka, start, end)
if sel_cats:
    ptab = ptab[ptab["category"].isin(sel_cats)].reset_index(drop=True)

st.title(f"📍 What is {taluka} buying online?")
st.caption(f"{taluka} taluka, {district} district  |  {start:%d %b %Y} to {end:%d %b %Y}  |  "
           "Online buyers only - aggregated, no personal data shown")

k = A.kpis(area)
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Online orders", f"{k['orders']:,}")
c2.metric("Unique buyers", f"{k['buyers']:,}")
c3.metric("Avg order value", f"₹{k['aov']:,.0f}")
c4.metric("Cash-on-delivery", f"{k['cod'] * 100:.0f}%")
c5.metric("Top category", k["top_category"])

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["🛒 What to stock", "🔎 Product explorer", "📦 Category & price", "📈 Trends", "🗺️ Compare talukas"])

# ---------------------------------------------------------------- tab 1
with tab1:
    st.subheader("Top opportunities for a shop in " + taluka)
    top = ptab.head(3)
    cols = st.columns(3)
    for col, (_, r) in zip(cols, top.iterrows()):
        with col:
            st.markdown(f"### {r['product']}")
            st.caption(r["category"])
            st.metric("Demand score", f"{r['demand_score']:.0f} / 100")
            st.write(f"**{r['action']}**")
            st.write(f"{r['orders']:,} orders  |  avg price ₹{r['avg_price']:,.0f}")
            st.write(f"{r['local_index']:.1f}x the district average  |  momentum {r['growth'] * 100:+.0f}%")
            st.caption(ACTION_HELP[r["action"]])

    top10 = ptab.head(12)
    fig = px.bar(top10, x="demand_score", y="product", orientation="h", color="action",
                 color_discrete_map=ACTION_COLORS, hover_data={"orders": True, "local_index": ":.2f", "growth": ":.0%"},
                 labels={"demand_score": "Demand score (0-100)", "product": ""})
    fig.update_layout(yaxis=dict(autorange="reversed"), height=460, legend_title_text="Suggested action")
    st.plotly_chart(fig)

    out = ptab[["product", "category", "orders", "units", "avg_price", "local_index", "growth", "demand_score", "action"]]
    st.download_button("⬇️ Download this report (CSV)", out.to_csv(index=False).encode("utf-8"),
                       file_name=f"demand_{district}_{taluka}.csv".replace(" ", "_"), mime="text/csv")
    with st.expander("How is the demand score calculated?"):
        st.markdown(
            "- **50%** - sales volume rank in your taluka\n"
            f"- **25%** - momentum: last {A.MOMENTUM_DAYS} days vs the {A.MOMENTUM_DAYS} days before\n"
            "- **25%** - local index: your taluka's share of the product ÷ district's share (above 1 = locally popular)\n\n"
            "Momentum is set to 0 when there are too few orders to trust it.")

# ---------------------------------------------------------------- tab 2
with tab2:
    st.subheader("All products ranked")
    f = st.multiselect("Filter by suggested action", list(ACTION_COLORS), key="act")
    view = ptab if not f else ptab[ptab["action"].isin(f)]
    show = pd.DataFrame({
        "Product": view["product"], "Category": view["category"], "Orders": view["orders"],
        "Avg price (₹)": view["avg_price"].round(0), "Local index (x)": view["local_index"].round(2),
        "Momentum (%)": (view["growth"] * 100).round(0), "Demand score": view["demand_score"],
        "Action": view["action"]})
    st.dataframe(show, hide_index=True,
                 column_config={"Demand score": st.column_config.ProgressColumn("Demand score", min_value=0, max_value=100, format="%.0f")})

# ---------------------------------------------------------------- tab 3
with tab3:
    left, right = st.columns(2)
    with left:
        st.subheader("Category share")
        ct = A.category_table(area)
        st.plotly_chart(px.pie(ct, names="category", values="orders", hole=0.45))
    with right:
        st.subheader("Price bands people pay")
        pb = A.price_bands(area)
        st.plotly_chart(px.bar(pb, x="price_band", y="orders", labels={"price_band": "Price (₹)"}))
    l2, r2 = st.columns(2)
    with l2:
        st.subheader("Payment mode")
        st.plotly_chart(px.pie(A.payment_mix(area), names="payment_mode", values="orders", hole=0.45))
    with r2:
        st.subheader("Reading this")
        best_band = pb.loc[pb["orders"].idxmax(), "price_band"]
        st.write(f"Most online orders here are in the **₹{best_band}** band, so stock around that price.")
        if k["cod"] >= 0.30:
            st.write(f"**{k['cod'] * 100:.0f}%** pay cash on delivery - trust and local availability matter here. "
                     "A shop that offers instant pickup/demo has an edge.")

# ---------------------------------------------------------------- tab 4
with tab4:
    st.subheader("Monthly demand trend")
    default_p = ptab["product"].head(3).tolist()
    chosen = st.multiselect("Products", sorted(area["product"].unique()), default=default_p)
    if chosen:
        tr = A.monthly_trend(area, chosen)
        st.plotly_chart(px.line(tr, x="month", y="orders", color="product", markers=True,
                                labels={"month": "", "orders": "Orders"}))
    st.subheader("Rising vs cooling")
    movers = ptab[(ptab["recent"] + ptab["prior"]) >= A.MIN_VOLUME].sort_values("growth", ascending=False)
    a1, a2 = st.columns(2)
    a1.markdown("**Rising**")
    a1.dataframe(movers.head(5).assign(**{"Momentum %": (movers.head(5)["growth"] * 100).round(0)})[["product", "Momentum %"]], hide_index=True)
    a2.markdown("**Cooling**")
    tail = movers.tail(5).sort_values("growth")
    a2.dataframe(tail.assign(**{"Momentum %": (tail["growth"] * 100).round(0)})[["product", "Momentum %"]], hide_index=True)

# ---------------------------------------------------------------- tab 5
with tab5:
    st.subheader(f"Where in {district} is a product most popular?")
    prod = st.selectbox("Product", sorted(df.loc[df["district"] == district, "product"].unique()),
                        index=0 if ptab.empty else sorted(df.loc[df["district"] == district, "product"].unique()).index(ptab.iloc[0]["product"]))
    cmp_ = A.taluka_compare(df, district, start, end, prod)
    cmp_["Your taluka"] = np.where(cmp_["taluka"] == taluka, "Selected", "Other")
    st.plotly_chart(px.bar(cmp_, x="taluka", y="share_pct", color="Your taluka",
                           color_discrete_map={"Selected": "#16a34a", "Other": "#94a3b8"},
                           labels={"share_pct": f"% of local orders that are {prod}", "taluka": ""}))
