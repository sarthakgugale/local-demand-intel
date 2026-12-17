"""Pure-pandas analysis layer (no UI). Every number shown in the app comes from here."""
import numpy as np
import pandas as pd

REQUIRED = ["order_date", "district", "taluka", "category", "product", "price", "quantity"]
OPTIONAL = {"brand": "Unknown", "payment_mode": "Unknown", "buyer_id": None}
MOMENTUM_DAYS = 60
MIN_VOLUME = 8  # minimum orders in the compared windows before growth is trusted


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Validate + normalise an orders table. Raises ValueError with a friendly message."""
    df = df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(missing)}")
    for c, default in OPTIONAL.items():
        if c not in df.columns:
            df[c] = default if default is not None else np.arange(len(df)).astype(str)
    df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce", dayfirst=True)
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce").fillna(1).clip(lower=1)
    for c in ["district", "taluka", "category", "product", "brand", "payment_mode"]:
        df[c] = df[c].astype(str).str.strip()
    df = df.dropna(subset=["order_date", "price"])
    df = df[df["price"] > 0]
    if df.empty:
        raise ValueError("No valid rows after cleaning (check dates and prices).")
    df["revenue"] = df["price"] * df["quantity"]
    df["month"] = df["order_date"].dt.to_period("M").dt.to_timestamp()
    return df.reset_index(drop=True)


def area_slice(df, district, taluka):
    return df[(df["district"] == district) & (df["taluka"] == taluka)]


def date_filter(d, start, end):
    return d[(d["order_date"] >= pd.Timestamp(start)) & (d["order_date"] <= pd.Timestamp(end) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1))]


def kpis(a: pd.DataFrame) -> dict:
    if a.empty:
        return dict(orders=0, buyers=0, revenue=0.0, aov=0.0, cod=0.0, top_category="-", top_product="-")
    return dict(
        orders=len(a), buyers=a["buyer_id"].nunique(), revenue=float(a["revenue"].sum()),
        aov=float(a["revenue"].sum() / len(a)),
        cod=float((a["payment_mode"].str.upper() == "COD").mean()),
        top_category=a["category"].value_counts().idxmax(), top_product=a["product"].value_counts().idxmax())


def _momentum(full_area: pd.DataFrame) -> pd.DataFrame:
    """Recent 60 days vs the 60 days before it, measured from the latest order date in the data."""
    if full_area.empty:
        return pd.DataFrame(columns=["product", "recent", "prior", "growth"])
    end = full_area["order_date"].max()
    r0 = end - pd.Timedelta(days=MOMENTUM_DAYS)
    p0 = r0 - pd.Timedelta(days=MOMENTUM_DAYS)
    rec = full_area[full_area["order_date"] > r0].groupby("product").size().rename("recent")
    pri = full_area[(full_area["order_date"] > p0) & (full_area["order_date"] <= r0)].groupby("product").size().rename("prior")
    m = pd.concat([rec, pri], axis=1).fillna(0).reset_index().rename(columns={"index": "product"})
    ok = (m["recent"] + m["prior"]) >= MIN_VOLUME
    m["growth"] = np.where(ok, (m["recent"] - m["prior"]) / m["prior"].clip(lower=1), 0.0)
    return m


def product_table(df, district, taluka, start, end) -> pd.DataFrame:
    """Per-product demand intelligence for the chosen taluka."""
    full_area = area_slice(df, district, taluka)
    a = date_filter(full_area, start, end)
    if a.empty:
        return pd.DataFrame()
    ref = date_filter(df[df["district"] == district], start, end)  # whole district = benchmark
    g = a.groupby(["product", "category"]).agg(
        orders=("product", "size"), units=("quantity", "sum"), revenue=("revenue", "sum"),
        avg_price=("price", "mean"), buyers=("buyer_id", "nunique")).reset_index()
    g["share"] = g["orders"] / g["orders"].sum()
    rshare = (ref.groupby("product").size() / len(ref)).rename("district_share")
    g = g.merge(rshare, left_on="product", right_index=True, how="left")
    g["local_index"] = (g["share"] / g["district_share"]).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    g = g.merge(_momentum(full_area)[["product", "recent", "prior", "growth"]], on="product", how="left").fillna({"recent": 0, "prior": 0, "growth": 0})
    vol = g["orders"].rank(pct=True)
    gro = ((g["growth"] + 0.5) / 1.5).clip(0, 1)
    idx = ((g["local_index"] - 0.5) / 1.5).clip(0, 1)
    g["demand_score"] = (100 * (0.5 * vol + 0.25 * gro + 0.25 * idx)).round(1)
    g["action"] = g.apply(_action, axis=1)
    return g.sort_values("demand_score", ascending=False).reset_index(drop=True)


def _action(r):
    if r["demand_score"] >= 65 and r["growth"] >= 0.10:
        return "STOCK NOW"
    if r["local_index"] >= 1.4 and r["growth"] >= -0.05:
        return "LOCAL FAVOURITE"
    if r["demand_score"] >= 60 and r["growth"] > -0.20:
        return "TOP SELLER - KEEP STOCKED"
    if r["growth"] >= 0.30 and r["orders"] >= MIN_VOLUME:
        return "EMERGING - TEST SMALL"
    if r["growth"] <= -0.20:
        return "COOLING - AVOID OVERSTOCK"
    return "STEADY"


def category_table(a):
    if a.empty:
        return pd.DataFrame(columns=["category", "orders", "share"])
    c = a.groupby("category").agg(orders=("category", "size"), revenue=("revenue", "sum")).reset_index()
    c["share"] = c["orders"] / c["orders"].sum()
    return c.sort_values("orders", ascending=False)


def monthly_trend(a, products):
    t = a[a["product"].isin(products)].groupby(["month", "product"]).size().rename("orders").reset_index()
    return t


def price_bands(a):
    bins = [0, 500, 1000, 2000, 5000, 15000, 30000, np.inf]
    labels = ["<500", "500-1k", "1k-2k", "2k-5k", "5k-15k", "15k-30k", "30k+"]
    b = pd.cut(a["price"], bins=bins, labels=labels, right=False)
    return b.value_counts().reindex(labels).fillna(0).rename_axis("price_band").reset_index(name="orders")


def payment_mix(a):
    return a["payment_mode"].value_counts().rename_axis("payment_mode").reset_index(name="orders")


def taluka_compare(df, district, start, end, product):
    """Where in the district is a product hottest? (orders per 1000 district orders in that taluka)"""
    d = date_filter(df[df["district"] == district], start, end)
    tot = d.groupby("taluka").size().rename("total")
    p = d[d["product"] == product].groupby("taluka").size().rename("product_orders")
    x = pd.concat([tot, p], axis=1).fillna(0).reset_index()
    x["share_pct"] = 100 * x["product_orders"] / x["total"]
    return x.sort_values("share_pct", ascending=False)


# ------------------------------------------------------------------ column matching for any CSV
FIELDS = [("order_date", "Order date *"), ("product", "Product name *"), ("price", "Price *"),
          ("district", "District (or city)"), ("taluka", "Taluka (or area / pincode)"),
          ("category", "Category"), ("quantity", "Quantity"), ("brand", "Brand"),
          ("payment_mode", "Payment mode"), ("buyer_id", "Buyer / customer id")]
_SYN = {
    "order_date": ["order_date", "date", "orderdate", "purchase_date", "order_placed_date", "ordered_on", "order_time"],
    "product": ["product", "product_name", "item", "item_name", "title", "name"],
    "price": ["price", "selling_price", "sale_price", "unit_price", "mrp", "amount", "discounted_price"],
    "district": ["district", "dist", "city", "city_name"],
    "taluka": ["taluka", "tehsil", "area", "locality", "pincode", "pin_code", "zip", "zipcode"],
    "category": ["category", "product_category", "department", "sub_category"],
    "quantity": ["quantity", "qty", "units", "units_sold"],
    "brand": ["brand", "brand_name"],
    "payment_mode": ["payment_mode", "payment_method", "payment_type", "payment"],
    "buyer_id": ["buyer_id", "customer_id", "user_id", "customer"],
}


def _norm(c):
    return str(c).strip().lower().replace(" ", "_").replace("-", "_")


def auto_map(columns):
    """Guess which of the user's columns matches each field."""
    norm = {_norm(c): c for c in columns}
    guess = {}
    for f, syns in _SYN.items():
        hit = next((norm[s] for s in syns if s in norm), None)
        if hit is None:
            hit = next((orig for n, orig in norm.items() if any(s in n for s in syns)), None)
        guess[f] = hit
    return guess


def apply_mapping(raw: pd.DataFrame, mapping: dict) -> pd.DataFrame:
    """Rename chosen columns into the standard layout; fill sensible defaults for missing optional ones."""
    need = [f for f in ("order_date", "product", "price") if mapping.get(f) in (None, "(none)")]
    if need:
        raise ValueError("Please choose a column for: " + ", ".join(need))
    out = pd.DataFrame(index=raw.index)
    for f, _ in FIELDS:
        src = mapping.get(f)
        if src and src != "(none)" and src in raw.columns:
            out[f] = raw[src]
    out["price"] = pd.to_numeric(out["price"].astype(str).str.replace(r"[^0-9.\-]", "", regex=True), errors="coerce")
    for f, default in [("district", "All"), ("taluka", "All"), ("category", "Uncategorised"), ("quantity", 1)]:
        if f not in out.columns:
            out[f] = default
    return out
