"""
Product Sales Analysis Dashboard
Built with: Python · Streamlit · Plotly · Pandas · NumPy
Run: streamlit run app.py
"""

import io
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from generate_data import generate_data
from analytics import (
    compute_kpis, compute_rfm, compute_forecast, compute_cohort,
    fmt_inr, SEG_COLORS, SEG_ORDER, linear_regression,
)

# ── PAGE CONFIG ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Product Sales Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── GLOBAL CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

[data-testid="stAppViewContainer"] { background: #070B14; }
[data-testid="stSidebar"]          { background: #0D1526; border-right: 1px solid rgba(255,255,255,0.06); }
[data-testid="stSidebar"] * { color: #94A3B8 !important; }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 { color: #F1F5F9 !important; }

div[data-testid="metric-container"] {
    background: #111D32;
    border: 1px solid rgba(99,102,241,0.15);
    border-radius: 12px;
    padding: 18px 20px 14px !important;
}
div[data-testid="metric-container"] label { color: #475569 !important; font-size: 11px !important; text-transform: uppercase; letter-spacing: 0.07em; }
div[data-testid="metric-container"] [data-testid="stMetricValue"] { color: #F1F5F9 !important; font-family: 'JetBrains Mono', monospace !important; font-size: 22px !important; font-weight: 600 !important; }
div[data-testid="metric-container"] [data-testid="stMetricDelta"] { font-size: 12px !important; }

h1 { font-family: 'Space Grotesk', sans-serif !important; color: #F1F5F9 !important; }
h2 { font-family: 'Space Grotesk', sans-serif !important; color: #F1F5F9 !important; font-size: 20px !important; }
h3 { font-family: 'Space Grotesk', sans-serif !important; color: #94A3B8 !important; font-size: 14px !important; text-transform: uppercase; letter-spacing: 0.06em; }

.stDataFrame { background: #111D32 !important; border-radius: 10px; }
.stDataFrame thead tr th { background: #162038 !important; color: #94A3B8 !important; font-size: 11px !important; text-transform: uppercase; }

.stAlert { background: #111D32 !important; }
p, li { color: #94A3B8; }

.seg-card {
    background: #111D32;
    border: 1px solid rgba(99,102,241,0.15);
    border-radius: 10px;
    padding: 16px;
    margin-bottom: 10px;
}
.seg-card-title { font-family: 'Space Grotesk', sans-serif; font-weight: 600; font-size: 15px; color: #F1F5F9; }
.seg-card-stat  { font-family: 'JetBrains Mono', monospace; font-size: 12px; color: #94A3B8; margin-top: 6px; }

.section-desc { font-size: 13px; color: #64748B; margin-bottom: 20px; line-height: 1.6; }
.divider { border-top: 1px solid rgba(255,255,255,0.06); margin: 24px 0; }
</style>
""", unsafe_allow_html=True)

# ── PLOTLY DARK TEMPLATE ──────────────────────────────────────────────────────
def dark_fig(fig, height=350):
    fig.update_layout(
        paper_bgcolor="#111D32",
        plot_bgcolor="#111D32",
        font=dict(color="#94A3B8", family="Inter, sans-serif", size=12),
        height=height,
        margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="rgba(255,255,255,0.06)"),
        xaxis=dict(gridcolor="#1E293B", linecolor="#1E293B", tickfont=dict(family="JetBrains Mono", size=10)),
        yaxis=dict(gridcolor="#1E293B", linecolor="#1E293B", tickfont=dict(family="JetBrains Mono", size=10)),
    )
    return fig

PALETTE = ["#7C3AED","#06B6D4","#10B981","#F59E0B","#FB7185","#8B5CF6","#0EA5E9","#34D399","#FCD34D","#F97316"]

# ── DATA LOAD ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_default_data():
    return generate_data()

def parse_uploaded_csv(file) -> pd.DataFrame | None:
    try:
        df = pd.read_csv(file)
        df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
        col_map = {}
        for target, candidates in {
            "date":     ["date","order_date","sale_date","transaction_date"],
            "revenue":  ["revenue","sales","amount","total","price"],
            "product_name":["product_name","product","item","sku_name"],
            "category": ["category","category_name","dept"],
            "qty":      ["quantity","qty","units"],
            "customer_id":["customer_id","customer","cust_id","user_id"],
            "region":   ["region","zone","area","territory"],
            "profit":   ["profit","gross_profit"],
        }.items():
            found = next((c for c in candidates if c in df.columns), None)
            if found: col_map[found] = target
        df = df.rename(columns=col_map)
        if "date" not in df.columns or "revenue" not in df.columns:
            st.error("❌ CSV must contain at least `date` and `revenue` columns.")
            return None
        df["date"]    = pd.to_datetime(df["date"], errors="coerce")
        df["revenue"] = pd.to_numeric(df["revenue"], errors="coerce").fillna(0)
        df = df.dropna(subset=["date"])
        df["year"]       = df["date"].dt.year
        df["month"]      = df["date"].dt.month
        df["month_name"] = df["date"].dt.strftime("%b")
        df["day_of_week"]= df["date"].dt.day_name()
        if "profit"      not in df.columns: df["profit"]    = df["revenue"] * 0.25
        if "margin_pct"  not in df.columns: df["margin_pct"]= 0.25
        if "category"    not in df.columns: df["category"]  = "Uncategorised"
        if "region"      not in df.columns: df["region"]    = "Unknown"
        if "customer_id" not in df.columns: df["customer_id"]= "C0001"
        if "product_name"not in df.columns: df["product_name"]="Unknown Product"
        if "city"        not in df.columns: df["city"]      = df["region"]
        if "qty"         not in df.columns: df["qty"]       = 1
        return df.reset_index(drop=True)
    except Exception as e:
        st.error(f"❌ Parse error: {e}")
        return None

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📊 Product Sales Analysis")
    st.markdown("*Analytics Dashboard v2.0*")
    st.markdown("---")

    # Upload
    st.markdown("### 📂 Upload Data")
    uploaded = st.file_uploader("Drop a CSV file", type=["csv"], label_visibility="collapsed")
    if "df_main" not in st.session_state:
        st.session_state.df_main = load_default_data()
    if uploaded:
        parsed = parse_uploaded_csv(uploaded)
        if parsed is not None:
            st.session_state.df_main = parsed
            st.success(f"✅ {len(parsed):,} rows loaded!")

    st.markdown("---")
    st.markdown("### 🔍 Filters")

    df_all = st.session_state.df_main
    years_avail = sorted(df_all["year"].unique())
    sel_years = st.multiselect("Year", years_avail, default=years_avail)

    cats_avail = sorted(df_all["category"].unique())
    sel_cats = st.multiselect("Category", cats_avail, default=cats_avail)

    regs_avail = sorted(df_all["region"].unique())
    sel_regs = st.multiselect("Region", regs_avail, default=regs_avail)

    st.markdown("---")
    st.markdown("### 🧭 Navigate")
    section = st.radio("Section", [
        "📊 Overview",
        "📈 Trends",
        "📦 Products",
        "👥 Customers & RFM",
        "🔮 Forecast",
        "🔲 Cohort Analysis",
    ], label_visibility="collapsed")

    st.markdown("---")
    st.markdown("### ⬇️ Export")
    df_all_f = df_all[
        df_all["year"].isin(sel_years) &
        df_all["category"].isin(sel_cats) &
        df_all["region"].isin(sel_regs)
    ]
    csv_bytes = df_all_f.to_csv(index=False).encode()
    st.download_button("Export filtered CSV", csv_bytes, "datapulse_export.csv", "text/csv", use_container_width=True)

    st.markdown("---")
    st.caption(f"**Rows:** {len(df_all_f):,}  \n**Customers:** {df_all_f['customer_id'].nunique():,}  \n**Period:** {df_all_f['year'].min()} – {df_all_f['year'].max()}")

# ── FILTERED DATA ─────────────────────────────────────────────────────────────
df = df_all_f.copy()
if df.empty:
    st.warning("No data matches the current filters. Adjust the sidebar filters.")
    st.stop()

# ════════════════════════════════════════════════════════════════════════════════
# SECTION 1 — OVERVIEW
# ════════════════════════════════════════════════════════════════════════════════
if section == "📊 Overview":
    st.title("📊 Sales Overview")
    st.markdown('<p class="section-desc">Real-time snapshot of key performance metrics. Adjust the sidebar filters to drill into specific years, categories, or regions.</p>', unsafe_allow_html=True)

    kpis = compute_kpis(df)
    yoy_str = f"{kpis['yoy']:+.1f}%" if kpis["yoy"] is not None else "—"

    c1,c2,c3,c4,c5,c6 = st.columns(6)
    c1.metric("Total Revenue",    fmt_inr(kpis["total_rev"]),    yoy_str)
    c2.metric("Total Profit",     fmt_inr(kpis["total_prof"]),   f"{kpis['margin_rate']:.1f}% margin")
    c3.metric("Total Orders",     f"{kpis['n_orders']:,}")
    c4.metric("Avg. Order Value", fmt_inr(kpis["aov"]))
    c5.metric("Customers",        f"{kpis['n_customers']:,}")
    c6.metric("Repeat Rate",      f"{kpis['repeat_rate']:.1f}%")

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # Monthly revenue trend
    st.markdown("### Revenue Trend")
    yrs = sorted(df["year"].unique())
    monthly_by_yr = df.groupby(["year","month"])["revenue"].sum().reset_index()
    monthly_by_yr["month_label"] = monthly_by_yr["month"].apply(lambda m: pd.Timestamp(2000, m, 1).strftime("%b"))

    fig = go.Figure()
    for i, yr in enumerate(yrs):
        sub = monthly_by_yr[monthly_by_yr["year"] == yr]
        fig.add_trace(go.Scatter(
            x=sub["month_label"], y=sub["revenue"],
            name=str(yr), mode="lines+markers",
            line=dict(color=PALETTE[i], width=2.5),
            marker=dict(size=5),
        ))
    fig.update_yaxes(tickprefix="₹", tickformat=",.0f")
    fig.update_layout(title=None, hovermode="x unified")
    st.plotly_chart(dark_fig(fig, 300), use_container_width=True)

    col1, col2 = st.columns([3, 2])

    with col1:
        # Seasonality heatmap
        st.markdown("### Seasonal Intensity Heatmap")
        pivot = df.groupby(["year","month"])["revenue"].sum().unstack(1)
        pivot_idx = pivot.div(pivot.max(axis=1), axis=0) * 100
        pivot_idx.columns = [pd.Timestamp(2000, m, 1).strftime("%b") for m in pivot_idx.columns]
        fig_hm = px.imshow(
            pivot_idx, text_auto=".0f",
            color_continuous_scale=[[0,"#111D32"],[0.3,"#3730A3"],[0.7,"#7C3AED"],[1,"#C4B5FD"]],
            aspect="auto", zmin=0, zmax=100,
        )
        fig_hm.update_coloraxes(showscale=False)
        fig_hm.update_traces(textfont_size=10)
        st.plotly_chart(dark_fig(fig_hm, 240), use_container_width=True)

    with col2:
        # Revenue by region
        st.markdown("### Revenue by Region")
        reg_rev = df.groupby("region")["revenue"].sum().sort_values(ascending=True).reset_index()
        fig_r = px.bar(reg_rev, x="revenue", y="region", orientation="h",
                       color="revenue", color_continuous_scale=["#3730A3","#7C3AED","#C4B5FD"])
        fig_r.update_coloraxes(showscale=False)
        fig_r.update_xaxes(tickprefix="₹", tickformat=",.0f")
        st.plotly_chart(dark_fig(fig_r, 240), use_container_width=True)

    # Revenue by category (treemap)
    st.markdown("### Revenue by Category — Treemap")
    cat_rev = df.groupby("category")["revenue"].sum().reset_index()
    fig_tree = px.treemap(cat_rev, path=["category"], values="revenue",
                          color="revenue", color_continuous_scale=["#1E1B4B","#7C3AED","#C4B5FD"])
    fig_tree.update_coloraxes(showscale=False)
    fig_tree.update_traces(texttemplate="<b>%{label}</b><br>₹%{value:,.0f}")
    st.plotly_chart(dark_fig(fig_tree, 320), use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════════
# SECTION 2 — TRENDS
# ════════════════════════════════════════════════════════════════════════════════
elif section == "📈 Trends":
    st.title("📈 Sales Trends & Seasonality")
    st.markdown('<p class="section-desc">Deep-dive into temporal patterns — year-over-year growth, day-of-week behaviour, moving averages, and stacked category mix over time.</p>', unsafe_allow_html=True)

    yrs = sorted(df["year"].unique())
    MONTHS = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Year-over-Year Comparison")
        monthly = df.groupby(["year","month"])["revenue"].sum().reset_index()
        monthly["mon"] = monthly["month"].apply(lambda m: MONTHS[m-1])
        fig = px.bar(monthly, x="mon", y="revenue", color="year", barmode="group",
                     category_orders={"mon": MONTHS},
                     color_discrete_sequence=PALETTE[:len(yrs)])
        fig.update_yaxes(tickprefix="₹", tickformat=",.0f")
        st.plotly_chart(dark_fig(fig, 320), use_container_width=True)

    with col2:
        st.markdown("### Day-of-Week Revenue Pattern")
        dow_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
        dow = df.groupby("day_of_week")["revenue"].mean().reindex(dow_order).reset_index()
        colors_dow = ["#7C3AED" if d in ["Saturday","Sunday"] else "#3730A3" for d in dow["day_of_week"]]
        fig = px.bar(dow, x="day_of_week", y="revenue", color="day_of_week",
                     color_discrete_sequence=colors_dow)
        fig.update_layout(showlegend=False)
        fig.update_yaxes(tickprefix="₹", tickformat=",.0f")
        st.plotly_chart(dark_fig(fig, 320), use_container_width=True)

    # Moving average
    st.markdown("### Revenue with 3-Month Moving Average")
    all_monthly = []
    for yr in yrs:
        for mo in range(1, 13):
            rev = df[(df["year"]==yr) & (df["month"]==mo)]["revenue"].sum()
            all_monthly.append({"label": f"{MONTHS[mo-1]} {yr}", "revenue": rev, "idx": len(all_monthly)})
    ma_df = pd.DataFrame(all_monthly)
    ma_df["MA3"] = ma_df["revenue"].rolling(3).mean()
    fig = go.Figure()
    fig.add_trace(go.Bar(x=ma_df["label"], y=ma_df["revenue"], name="Monthly", marker_color="rgba(124,58,237,0.4)"))
    fig.add_trace(go.Scatter(x=ma_df["label"], y=ma_df["MA3"], name="3-Month MA",
                             line=dict(color="#F59E0B", width=2.5), mode="lines"))
    fig.update_yaxes(tickprefix="₹", tickformat=",.0f")
    st.plotly_chart(dark_fig(fig, 300), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Stacked Category Revenue Over Time")
        cats = sorted(df["category"].unique())
        stacked = []
        for yr in yrs:
            for mo in range(1, 13):
                for cat in cats:
                    rev = df[(df["year"]==yr) & (df["month"]==mo) & (df["category"]==cat)]["revenue"].sum()
                    stacked.append({"label": f"{MONTHS[mo-1]} {yr}", "category": cat, "revenue": rev})
        stacked_df = pd.DataFrame(stacked)
        fig = px.area(stacked_df, x="label", y="revenue", color="category",
                      color_discrete_sequence=PALETTE)
        fig.update_yaxes(tickprefix="₹", tickformat=",.0f")
        st.plotly_chart(dark_fig(fig, 300), use_container_width=True)

    with col2:
        st.markdown("### Monthly Order Volume")
        vol = []
        for yr in yrs:
            for mo in range(1, 13):
                cnt = len(df[(df["year"]==yr) & (df["month"]==mo)])
                vol.append({"label": f"{MONTHS[mo-1]} {yr}", "orders": cnt})
        vol_df = pd.DataFrame(vol)
        fig = px.bar(vol_df, x="label", y="orders", color_discrete_sequence=["#06B6D4"])
        st.plotly_chart(dark_fig(fig, 300), use_container_width=True)

    # Growth rate
    st.markdown("### Annual Growth Rate")
    ann = df.groupby("year")["revenue"].sum().reset_index()
    ann["growth"] = ann["revenue"].pct_change() * 100
    ann_g = ann.dropna(subset=["growth"])
    fig = px.bar(ann_g, x="year", y="growth",
                 color="growth",
                 color_continuous_scale=["#FB7185","#F59E0B","#10B981"],
                 text=ann_g["growth"].apply(lambda v: f"{v:+.1f}%"))
    fig.update_coloraxes(showscale=False)
    fig.update_traces(textposition="outside")
    fig.update_yaxes(ticksuffix="%")
    st.plotly_chart(dark_fig(fig, 260), use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════════
# SECTION 3 — PRODUCTS
# ════════════════════════════════════════════════════════════════════════════════
elif section == "📦 Products":
    st.title("📦 Product & Category Performance")
    st.markdown('<p class="section-desc">Analyse revenue contribution, gross margin, and category mix to identify your highest-leverage products and most profitable segments.</p>', unsafe_allow_html=True)

    cat_perf = df.groupby("category").agg(
        revenue=("revenue","sum"),
        profit=("profit","sum"),
        orders=("customer_id","count"),
    ).reset_index()
    cat_perf["margin_pct"] = cat_perf["profit"] / cat_perf["revenue"] * 100
    cat_perf["rev_share"]  = cat_perf["revenue"] / cat_perf["revenue"].sum() * 100
    cat_perf = cat_perf.sort_values("revenue", ascending=False)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Revenue by Category")
        fig = px.bar(cat_perf.sort_values("revenue"), x="revenue", y="category", orientation="h",
                     color="revenue", color_continuous_scale=["#3730A3","#7C3AED","#C4B5FD"],
                     text=cat_perf.sort_values("revenue")["revenue"].apply(fmt_inr))
        fig.update_coloraxes(showscale=False)
        fig.update_traces(textposition="outside")
        fig.update_xaxes(tickprefix="₹", tickformat=",.0f")
        st.plotly_chart(dark_fig(fig, 350), use_container_width=True)

    with col2:
        st.markdown("### Gross Margin % by Category")
        cat_m = cat_perf.sort_values("margin_pct")
        colors = ["#10B981" if m > 35 else "#F59E0B" if m > 22 else "#FB7185" for m in cat_m["margin_pct"]]
        fig = px.bar(cat_m, x="margin_pct", y="category", orientation="h",
                     color="category", color_discrete_sequence=colors,
                     text=cat_m["margin_pct"].apply(lambda v: f"{v:.1f}%"))
        fig.update_coloraxes(showscale=False)
        fig.update_layout(showlegend=False)
        fig.update_xaxes(ticksuffix="%")
        st.plotly_chart(dark_fig(fig, 350), use_container_width=True)

    col1, col2 = st.columns([2, 3])
    with col1:
        st.markdown("### Revenue Share")
        fig = px.pie(cat_perf, values="revenue", names="category",
                     color_discrete_sequence=PALETTE, hole=0.55)
        fig.update_traces(textposition="outside", textinfo="label+percent")
        st.plotly_chart(dark_fig(fig, 360), use_container_width=True)

    with col2:
        st.markdown("### Category Summary Table")
        display = cat_perf.copy()
        display["revenue"]    = display["revenue"].apply(fmt_inr)
        display["profit"]     = display["profit"].apply(fmt_inr)
        display["margin_pct"] = display["margin_pct"].apply(lambda v: f"{v:.1f}%")
        display["rev_share"]  = display["rev_share"].apply(lambda v: f"{v:.1f}%")
        display.columns       = ["Category","Revenue","Profit","Orders","Margin %","Rev Share"]
        st.dataframe(display.reset_index(drop=True), use_container_width=True, height=360)

    # Top 15 products
    st.markdown("### Top 15 Products by Revenue")
    prod_rev = df.groupby(["product_name","category"]).agg(
        revenue=("revenue","sum"), orders=("customer_id","count")
    ).reset_index().sort_values("revenue", ascending=False).head(15)
    prod_rev["rev_share"] = prod_rev["revenue"] / df["revenue"].sum() * 100
    fig = px.bar(prod_rev, x="revenue", y="product_name", color="category",
                 orientation="h", color_discrete_sequence=PALETTE,
                 hover_data={"orders": True, "rev_share": ":.2f"})
    fig.update_xaxes(tickprefix="₹", tickformat=",.0f")
    fig.update_layout(yaxis=dict(categoryorder="total ascending"))
    st.plotly_chart(dark_fig(fig, 440), use_container_width=True)

    # Revenue vs Margin scatter (bubble chart)
    st.markdown("### Revenue vs Margin — Bubble Chart")
    bubble = df.groupby("category").agg(
        revenue=("revenue","sum"),
        margin=("margin_pct","mean"),
        orders=("customer_id","count")
    ).reset_index()
    fig = px.scatter(bubble, x="revenue", y="margin", size="orders", color="category",
                     text="category", color_discrete_sequence=PALETTE,
                     size_max=60, labels={"revenue":"Revenue","margin":"Avg Margin","orders":"Orders"})
    fig.update_traces(textposition="top center")
    fig.update_xaxes(tickprefix="₹", tickformat=",.0f")
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(dark_fig(fig, 360), use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════════
# SECTION 4 — CUSTOMERS & RFM
# ════════════════════════════════════════════════════════════════════════════════
elif section == "👥 Customers & RFM":
    st.title("👥 Customer Intelligence & RFM")
    st.markdown('<p class="section-desc">RFM (Recency · Frequency · Monetary) segmentation identifies behavioural archetypes in your customer base — enabling targeted retention and acquisition strategies.</p>', unsafe_allow_html=True)

    rfm = compute_rfm(df)
    seg_stats = rfm.groupby("segment").agg(
        customers=("customer_id","count"),
        avg_recency=("recency","mean"),
        avg_frequency=("frequency","mean"),
        avg_monetary=("monetary","mean"),
        total_revenue=("monetary","sum"),
    ).reindex([s for s in SEG_ORDER if s in rfm["segment"].unique()]).reset_index()
    total_rev = seg_stats["total_revenue"].sum()
    seg_stats["pct_customers"] = seg_stats["customers"] / seg_stats["customers"].sum() * 100
    seg_stats["pct_revenue"]   = seg_stats["total_revenue"] / total_rev * 100

    # Segment cards
    cols = st.columns(3)
    for i, row in seg_stats.iterrows():
        col = cols[i % 3]
        color = SEG_COLORS.get(row["segment"], "#7C3AED")
        col.markdown(f"""
        <div class="seg-card" style="border-left: 3px solid {color};">
            <div class="seg-card-title">{row['segment']}</div>
            <div class="seg-card-stat">👥 {int(row['customers']):,} customers &nbsp;·&nbsp; {row['pct_customers']:.1f}% of base</div>
            <div class="seg-card-stat">💰 {fmt_inr(row['total_revenue'])} &nbsp;·&nbsp; {row['pct_revenue']:.1f}% revenue share</div>
            <div class="seg-card-stat">📅 Avg recency: {row['avg_recency']:.0f}d &nbsp;·&nbsp; Avg spend: {fmt_inr(row['avg_monetary'])}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### RFM Scatter — Recency vs. Total Spend")
        fig = px.scatter(rfm, x="recency", y="monetary", color="segment",
                         color_discrete_map=SEG_COLORS, opacity=0.7,
                         labels={"recency":"Days Since Last Purchase","monetary":"Total Spend (₹)","segment":"Segment"},
                         hover_data={"customer_id":True, "frequency":True})
        fig.update_yaxes(tickprefix="₹", tickformat=",.0f")
        st.plotly_chart(dark_fig(fig, 360), use_container_width=True)

    with col2:
        st.markdown("### Segment Revenue Share")
        fig = px.pie(seg_stats, values="total_revenue", names="segment",
                     color="segment", color_discrete_map=SEG_COLORS, hole=0.6)
        fig.update_traces(textposition="outside", textinfo="label+percent")
        st.plotly_chart(dark_fig(fig, 360), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Customer Frequency Distribution")
        freq_dist = rfm["frequency"].clip(upper=15).value_counts().sort_index().reset_index()
        freq_dist.columns = ["orders","customers"]
        fig = px.bar(freq_dist, x="orders", y="customers", color_discrete_sequence=["#7C3AED"])
        fig.update_xaxes(title="Number of Orders")
        fig.update_yaxes(title="Number of Customers")
        st.plotly_chart(dark_fig(fig, 300), use_container_width=True)

    with col2:
        st.markdown("### RFM Score Distribution")
        fig = px.histogram(rfm, x="rfm_score", color="segment", nbins=12,
                           color_discrete_map=SEG_COLORS,
                           labels={"rfm_score":"RFM Score (3–15)"})
        st.plotly_chart(dark_fig(fig, 300), use_container_width=True)

    # Top 10 customers table
    st.markdown("### Top 10 Customers by Lifetime Value")
    top_custs = rfm.sort_values("monetary", ascending=False).head(10)[["customer_id","segment","recency","frequency","monetary"]].copy()
    top_custs["monetary"] = top_custs["monetary"].apply(fmt_inr)
    top_custs.columns = ["Customer ID","Segment","Recency (days)","Orders","Total Spend"]
    st.dataframe(top_custs.reset_index(drop=True), use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════════
# SECTION 5 — FORECAST
# ════════════════════════════════════════════════════════════════════════════════
elif section == "🔮 Forecast":
    st.title("🔮 Revenue Forecast")
    st.markdown('<p class="section-desc">Linear regression on monthly revenue with ±1.5σ confidence bands. The model projects the next 6 months based on observed historical trend.</p>', unsafe_allow_html=True)

    monthly_df, forecast_df, reg = compute_forecast(df, periods=6)

    # Forecast metric cards
    col1,col2,col3,col4 = st.columns(4)
    col1.metric("R² Score",      f"{reg['r2']:.4f}", "Model fit")
    col2.metric("MAE",           fmt_inr(reg['mae']), "Mean abs. error")
    col3.metric("RMSE",          fmt_inr(reg['rmse']), "Root mean sq. error")
    col4.metric("Monthly Trend", fmt_inr(reg['m']) + "/mo", f"{'↑' if reg['m']>=0 else '↓'} per month")

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # Next 3 month cards
    st.markdown("### Next 3-Month Forecast")
    c1, c2, c3 = st.columns(3)
    for col, (_, row) in zip([c1,c2,c3], forecast_df.head(3).iterrows()):
        col.metric(
            row["label"],
            fmt_inr(row["value"]),
            f"Range: {fmt_inr(row['lo'])} – {fmt_inr(row['hi'])}"
        )

    # Main forecast chart
    st.markdown("### Historical + Forecasted Revenue")
    fig = go.Figure()

    # Confidence band (forecast)
    fig.add_trace(go.Scatter(
        x=list(forecast_df["label"]) + list(forecast_df["label"][::-1]),
        y=list(forecast_df["hi"])    + list(forecast_df["lo"][::-1]),
        fill="toself", fillcolor="rgba(124,58,237,0.12)",
        line=dict(color="rgba(0,0,0,0)"), name="Confidence Band", showlegend=True,
    ))

    # Actual
    fig.add_trace(go.Scatter(
        x=monthly_df["label"], y=monthly_df["revenue"],
        name="Actual", mode="lines+markers",
        line=dict(color="#7C3AED", width=2.5), marker=dict(size=4),
    ))

    # Forecast
    bridge_x = [monthly_df["label"].iloc[-1], forecast_df["label"].iloc[0]]
    bridge_y = [monthly_df["revenue"].iloc[-1], forecast_df["value"].iloc[0]]
    fig.add_trace(go.Scatter(x=bridge_x, y=bridge_y, showlegend=False,
                             line=dict(color="#F59E0B", width=2, dash="dot")))
    fig.add_trace(go.Scatter(
        x=forecast_df["label"], y=forecast_df["value"],
        name="Forecast", mode="lines+markers",
        line=dict(color="#F59E0B", width=2.5, dash="dot"),
        marker=dict(size=6, color="#F59E0B"),
    ))
    fig.update_yaxes(tickprefix="₹", tickformat=",.0f")
    fig.update_layout(hovermode="x unified")
    st.plotly_chart(dark_fig(fig, 360), use_container_width=True)

    # Category-level forecast
    st.markdown("### Category-Level Forecast (Next Quarter)")
    cats = sorted(df["category"].unique())
    yrs = sorted(df["year"].unique())
    cat_fcst = []
    for cat in cats:
        cat_monthly = []
        for yr in yrs:
            for mo in range(1, 13):
                rev = df[(df["year"]==yr) & (df["month"]==mo) & (df["category"]==cat)]["revenue"].sum()
                cat_monthly.append(rev)
        xs = np.arange(len(cat_monthly), dtype=float)
        ys = np.array(cat_monthly, dtype=float)
        reg_c = linear_regression(xs, ys)
        n = len(cat_monthly)
        next_q = sum(max(0, reg_c["m"]*(n+i)+reg_c["b"]) for i in range(3))
        cat_fcst.append({"category": cat, "next_quarter": next_q})
    cat_fcst_df = pd.DataFrame(cat_fcst).sort_values("next_quarter", ascending=True)
    fig = px.bar(cat_fcst_df, x="next_quarter", y="category", orientation="h",
                 color="next_quarter", color_continuous_scale=["#3730A3","#7C3AED","#C4B5FD"],
                 text=cat_fcst_df["next_quarter"].apply(fmt_inr))
    fig.update_coloraxes(showscale=False)
    fig.update_traces(textposition="outside")
    fig.update_xaxes(tickprefix="₹", tickformat=",.0f")
    st.plotly_chart(dark_fig(fig, 320), use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════════
# SECTION 6 — COHORT ANALYSIS
# ════════════════════════════════════════════════════════════════════════════════
elif section == "🔲 Cohort Analysis":
    st.title("🔲 Cohort & Retention Analysis")
    st.markdown('<p class="section-desc">Track how customer cohorts (grouped by first purchase month) retain over time. Darker cells = higher retention. Reveals churn patterns and lifetime value trajectories.</p>', unsafe_allow_html=True)

    cohort_df, size_series = compute_cohort(df, n_cohorts=12, n_periods=12)
    period_cols = [c for c in cohort_df.columns if c.startswith("M")]

    # Heatmap
    st.markdown("### Customer Retention Matrix (%)")
    matrix = cohort_df[period_cols].values.astype(float)
    matrix[matrix == 0] = np.nan
    fig = px.imshow(
        matrix, x=period_cols, y=cohort_df.index.tolist(),
        color_continuous_scale=[[0,"#0D1526"],[0.3,"#1E3A5F"],[0.6,"#06B6D4"],[1,"#ECFEFF"]],
        text_auto=".0f", aspect="auto", zmin=0, zmax=100,
    )
    fig.update_coloraxes(colorbar_title="Retention %")
    fig.update_traces(textfont_size=10)
    st.plotly_chart(dark_fig(fig, 380), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Cohort Size by Acquisition Month")
        size_df = size_series.reset_index()
        size_df.columns = ["cohort","customers"]
        fig = px.bar(size_df, x="cohort", y="customers", color_discrete_sequence=["#06B6D4"])
        fig.update_layout(xaxis_tickangle=45)
        st.plotly_chart(dark_fig(fig, 300), use_container_width=True)

    with col2:
        st.markdown("### Month-0 vs Month-3 Retention")
        m0 = cohort_df["M0"].values if "M0" in cohort_df.columns else np.zeros(len(cohort_df))
        m3 = cohort_df["M3"].values if "M3" in cohort_df.columns else np.zeros(len(cohort_df))
        compare = pd.DataFrame({"cohort": cohort_df.index, "M0": m0, "M3": m3}).melt(id_vars="cohort", var_name="Period", value_name="Retention %")
        fig = px.bar(compare, x="cohort", y="Retention %", color="Period", barmode="group",
                     color_discrete_sequence=["#7C3AED","#06B6D4"])
        fig.update_layout(xaxis_tickangle=45)
        st.plotly_chart(dark_fig(fig, 300), use_container_width=True)

    # Average retention curve
    st.markdown("### Average Retention Curve (All Cohorts)")
    avg_ret = cohort_df[period_cols].mean()
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=avg_ret.index, y=avg_ret.values,
        mode="lines+markers", fill="tozeroy",
        fillcolor="rgba(6,182,212,0.1)",
        line=dict(color="#06B6D4", width=2.5),
        marker=dict(size=6, color="#06B6D4"),
    ))
    fig.update_yaxes(ticksuffix="%", range=[0, 105])
    fig.update_xaxes(title="Months After Acquisition")
    st.plotly_chart(dark_fig(fig, 280), use_container_width=True)
