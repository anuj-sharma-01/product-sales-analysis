"""
analytics.py
Core analytical functions: RFM segmentation, linear regression forecast, cohort retention.
"""

import numpy as np
import pandas as pd


# ── CURRENCY ──────────────────────────────────────────────────────────────────
def fmt_inr(v: float) -> str:
    """Format a number as Indian Rupees with Lakh/Crore suffixes."""
    if abs(v) >= 1e7:
        return f"₹{v/1e7:.2f} Cr"
    if abs(v) >= 1e5:
        return f"₹{v/1e5:.1f} L"
    if abs(v) >= 1e3:
        return f"₹{v/1e3:.0f} K"
    return f"₹{v:,.0f}"


# ── KPIs ──────────────────────────────────────────────────────────────────────
def compute_kpis(df: pd.DataFrame) -> dict:
    total_rev   = df["revenue"].sum()
    total_prof  = df["profit"].sum()
    n_orders    = len(df)
    aov         = total_rev / n_orders if n_orders else 0
    n_customers = df["customer_id"].nunique()
    orders_per  = df.groupby("customer_id").size()
    repeat_rate = (orders_per > 1).mean() * 100
    avg_margin  = df["margin_pct"].mean() * 100 if len(df) else 0

    years = sorted(df["year"].unique())
    yoy   = None
    if len(years) >= 2:
        r_last = df[df["year"] == years[-1]]["revenue"].sum()
        r_prev = df[df["year"] == years[-2]]["revenue"].sum()
        yoy    = (r_last - r_prev) / r_prev * 100 if r_prev else None

    return dict(
        total_rev=total_rev, total_prof=total_prof, n_orders=n_orders,
        aov=aov, n_customers=n_customers, repeat_rate=repeat_rate,
        avg_margin=avg_margin, yoy=yoy,
        margin_rate=total_prof / total_rev * 100 if total_rev else 0,
    )


# ── RFM ───────────────────────────────────────────────────────────────────────
def compute_rfm(df: pd.DataFrame) -> pd.DataFrame:
    snapshot = df["date"].max() + pd.Timedelta(days=1)
    rfm = df.groupby("customer_id").agg(
        recency  =("date",          lambda d: (snapshot - d.max()).days),
        frequency=("customer_id",   "count"),
        monetary =("revenue",       "sum"),
    ).reset_index()

    # Quintile scores
    rfm["R"] = pd.qcut(rfm["recency"],   5, labels=[5,4,3,2,1], duplicates="drop").astype(int)
    rfm["F"] = pd.qcut(rfm["frequency"].rank(method="first"), 5, labels=[1,2,3,4,5]).astype(int)
    rfm["M"] = pd.qcut(rfm["monetary"],  5, labels=[1,2,3,4,5], duplicates="drop").astype(int)
    rfm["rfm_score"] = rfm["R"] + rfm["F"] + rfm["M"]

    def assign_segment(row):
        r, f, m, s = row.R, row.F, row.M, row.rfm_score
        if r >= 4 and f >= 4 and m >= 4: return "Champions"
        if r >= 4 and s >= 10:            return "Loyal"
        if r >= 4 and f <= 2:             return "New Customers"
        if r <= 2 and s >= 9:             return "At Risk"
        if r <= 2 and s < 9:              return "Lost"
        return "Needs Attention"

    rfm["segment"] = rfm.apply(assign_segment, axis=1)
    return rfm


SEG_COLORS = {
    "Champions":      "#10B981",
    "Loyal":          "#06B6D4",
    "New Customers":  "#7C3AED",
    "Needs Attention":"#F59E0B",
    "At Risk":        "#F97316",
    "Lost":           "#FB7185",
}
SEG_ORDER = ["Champions","Loyal","New Customers","Needs Attention","At Risk","Lost"]


# ── LINEAR REGRESSION FORECAST ───────────────────────────────────────────────
def linear_regression(xs: np.ndarray, ys: np.ndarray):
    n  = len(xs)
    mx, my = xs.mean(), ys.mean()
    m  = np.sum((xs - mx) * (ys - my)) / (np.sum((xs - mx) ** 2) + 1e-10)
    b  = my - m * mx
    pred = m * xs + b
    residuals = ys - pred
    std = residuals.std()
    ss_tot = ((ys - my) ** 2).sum()
    ss_res = (residuals ** 2).sum()
    r2  = 1 - ss_res / (ss_tot + 1e-10)
    mae = np.abs(residuals).mean()
    rmse = np.sqrt((residuals ** 2).mean())
    return dict(m=m, b=b, std=std, r2=r2, mae=mae, rmse=rmse)


def compute_forecast(df: pd.DataFrame, periods: int = 6):
    years = sorted(df["year"].unique())
    monthly = []
    for yr in years:
        for mo in range(1, 13):
            rev = df[(df["year"] == yr) & (df["month"] == mo)]["revenue"].sum()
            monthly.append({"year": yr, "month": mo, "revenue": rev,
                            "label": pd.Timestamp(yr, mo, 1).strftime("%b %Y")})
    monthly_df = pd.DataFrame(monthly)

    xs = np.arange(len(monthly_df), dtype=float)
    ys = monthly_df["revenue"].values.astype(float)
    reg = linear_regression(xs, ys)
    m, b, std = reg["m"], reg["b"], reg["std"]

    # Generate future months
    last = pd.Timestamp(monthly_df.iloc[-1]["year"], monthly_df.iloc[-1]["month"], 1)
    future = []
    for i in range(1, periods + 1):
        dt  = last + pd.DateOffset(months=i)
        idx = len(monthly_df) + i - 1
        val = max(0, m * idx + b)
        future.append({
            "label": dt.strftime("%b %Y"),
            "value": val,
            "lo":    max(0, val - 1.5 * std),
            "hi":    val + 1.5 * std,
        })

    monthly_df["fitted"]  = m * xs + b
    return monthly_df, pd.DataFrame(future), reg


# ── COHORT RETENTION ─────────────────────────────────────────────────────────
def compute_cohort(df: pd.DataFrame, n_cohorts: int = 12, n_periods: int = 12):
    df = df.copy()
    df["period_key"] = df["year"] * 100 + df["month"]

    # First purchase month per customer
    first = df.groupby("customer_id")["period_key"].min().rename("cohort_key")
    df    = df.join(first, on="customer_id")

    cohort_keys = sorted(df["cohort_key"].unique())[:n_cohorts]
    results = []
    for ck in cohort_keys:
        cohort_custs = set(df[df["cohort_key"] == ck]["customer_id"])
        base_yr, base_mo = ck // 100, ck % 100
        row = {"cohort": pd.Timestamp(base_yr, base_mo, 1).strftime("%b %Y"),
               "size": len(cohort_custs)}
        for p in range(n_periods):
            total_mo = (base_mo - 1 + p)
            t_mo = total_mo % 12 + 1
            t_yr = base_yr + total_mo // 12
            t_key = t_yr * 100 + t_mo
            active = df[(df["period_key"] == t_key) & (df["customer_id"].isin(cohort_custs))]["customer_id"].nunique()
            row[f"M{p}"] = round(active / len(cohort_custs) * 100, 1) if cohort_custs else 0
        results.append(row)

    cohort_df = pd.DataFrame(results).set_index("cohort")
    size_series = cohort_df.pop("size")
    return cohort_df, size_series
