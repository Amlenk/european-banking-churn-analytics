"""Streamlit dashboard — Customer Segmentation & Churn Pattern Analytics in European Banking.

Run:  streamlit run app.py   (run `python run_pipeline.py` first to build outputs/ and artifacts/)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import analytics, modeling
from src.data_prep import (
    AGE_GROUPS, BALANCE_SEGMENTS, ROOT, SEGMENT_DIMENSIONS, TARGET, TENURE_GROUPS,
    VALID_GENDERS, VALID_GEOGRAPHIES, prepare,
)

st.set_page_config(page_title="EU Bank Churn Analytics", page_icon="📉", layout="wide")

# ---- palette (validated categorical order; text stays neutral) ------------- #
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
STATUS_COLORS = {"Retained": BLUE, "Churned": ORANGE}
GEO_COLORS = {"France": BLUE, "Spain": AQUA, "Germany": ORANGE}
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
GRID = "rgba(128,128,128,0.15)"


def style(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        template="plotly_white", height=height, margin=dict(l=10, r=10, t=90, b=10), title=dict(y=0.97, yanchor="top"),
        font=dict(size=13), legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0, title=None),
        hoverlabel=dict(font_size=12), bargap=0.25,
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def pct(x, nd=1):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:.{nd}f}%"


def eur(x):
    if x is None or np.isnan(x):
        return "—"
    return f"€{x / 1e6:,.1f}M" if abs(x) >= 1e6 else f"€{x:,.0f}"


# ---- data loading ---------------------------------------------------------- #
@st.cache_data(show_spinner="Loading prepared data …")
def load_data() -> tuple[pd.DataFrame, dict | None, pd.DataFrame | None]:
    df, _ = prepare()
    df = df.reset_index(drop=True)
    df["row_id"] = np.arange(len(df))
    df["Status"] = np.where(df[TARGET] == 1, "Churned", "Retained")
    oof_path = ROOT / "artifacts" / "oof_predictions.parquet"
    shap_path = ROOT / "artifacts" / "shap_values.parquet"
    ms_path = ROOT / "artifacts" / "model_summary.json"
    model_summary, shap_df = None, None
    if oof_path.exists():
        oof = pd.read_parquet(oof_path)
        df = df.merge(oof[["row_id", "oof_proba_calibrated"]], on="row_id", how="left")
        df = df.rename(columns={"oof_proba_calibrated": "ChurnRisk"})
    if ms_path.exists():
        model_summary = json.loads(ms_path.read_text())
    if shap_path.exists():
        shap_df = pd.read_parquet(shap_path)
    return df, model_summary, shap_df


full, model_summary, shap_df = load_data()
OVERALL_RATE = full[TARGET].mean()

# ---- sidebar filters ------------------------------------------------------- #
st.sidebar.title("Filters")
st.sidebar.caption("All KPIs and charts update with these selections.")


def ms(label, options, fmt=str):
    return st.sidebar.multiselect(label, options, default=options, format_func=fmt)


f_geo = ms("Geography", VALID_GEOGRAPHIES)
f_gender = ms("Gender", VALID_GENDERS)
f_age = ms("Age group", AGE_GROUPS)
f_bal = ms("Balance segment", BALANCE_SEGMENTS)
f_ten = ms("Tenure group", TENURE_GROUPS)
f_act = ms("Active member", [1, 0], lambda v: "Active" if v == 1 else "Inactive")
f_prod = ms("Number of products", [1, 2, 3, 4])

mask = (
    full["Geography"].isin(f_geo) & full["Gender"].isin(f_gender) & full["AgeGroup"].isin(f_age)
    & full["BalanceSegment"].isin(f_bal) & full["TenureGroup"].isin(f_ten)
    & full["IsActiveMember"].isin(f_act) & full["NumOfProducts"].isin(f_prod)
)
df = full[mask]
st.sidebar.markdown(f"**{len(df):,}** of {len(full):,} customers selected")

st.title("Customer Segmentation & Churn Pattern Analytics")
st.caption("European retail banking · 10,000 customers · France, Spain, Germany")

if df.empty:
    st.warning("No customers match the current filters. Widen the selection in the sidebar.")
    st.stop()

# ---- KPI row --------------------------------------------------------------- #
k = analytics.overall_kpis(df)
hv = analytics.high_value_kpis(df)
gri = k["churn_rate"] / OVERALL_RATE if OVERALL_RATE else np.nan
edi = analytics.engagement_drop(df)

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Overall churn rate", pct(k["churn_rate"]),
          delta=(f"{(k['churn_rate'] - OVERALL_RATE) * 100:+.1f} pp vs bank"
                 if abs(k["churn_rate"] - OVERALL_RATE) >= 0.0005 else None), delta_color="inverse")
c2.metric("Balance at risk", eur(k["balance_at_risk_eur"]), help="Sum of balances held by churned customers")
c2.caption(f"{pct(k['balance_at_risk_pct'])} of selected deposits")
c3.metric("High-value churn ratio", "—" if hv["high_value_churn_ratio"] is None else f"{hv['high_value_churn_ratio']:.2f}×",
          help="Churn rate of top-quartile balances ÷ churn rate of the selection")
c4.metric("Geographic risk index", f"{gri:.2f}×", help="Selection churn rate ÷ bank-wide churn rate (1.00 = bank average)")
c5.metric("Engagement drop indicator", "—" if np.isnan(edi) else f"{edi:.2f}×",
          help="Inactive-member churn rate ÷ active-member churn rate")

tabs = st.tabs([
    "1 · Executive summary", "2 · Geography & demographics", "3 · Age, tenure & engagement",
    "4 · High-value explorer", "5 · Predictive risk & ROI",
])

# =========================================================================== #
# Tab 1 — Executive summary
# =========================================================================== #
with tabs[0]:
    left, right = st.columns([1, 1])
    with left:
        st.subheader("Churned vs retained profile")
        cols = ["Age", "CreditScore", "Tenure", "Balance", "EstimatedSalary", "NumOfProducts",
                "IsActiveMember", "HasCrCard", "BalanceToSalaryRatio"]
        prof = df.groupby("Status")[cols].mean().T.reindex(columns=["Retained", "Churned"])
        prof["Δ (churned − retained)"] = prof["Churned"] - prof["Retained"]
        st.dataframe(prof.style.format("{:,.2f}"), width="stretch")
        fig = px.histogram(df, x="Age", color="Status", barmode="overlay", nbins=40, opacity=0.65,
                           color_discrete_map=STATUS_COLORS, category_orders={"Status": ["Retained", "Churned"]},
                           title="Age distribution by status")
        st.plotly_chart(style(fig, 320), width="stretch")
    with right:
        st.subheader("Segment contribution")
        dim = st.radio("Dimension", list(SEGMENT_DIMENSIONS), horizontal=True, key="t1dim")
        t = analytics.segment_table(df, dim, SEGMENT_DIMENSIONS[dim], OVERALL_RATE).reset_index()
        long = t.melt(id_vars=dim, value_vars=["size_share", "churn_contribution_share"],
                      var_name="Measure", value_name="Share")
        long["Measure"] = long["Measure"].map({"size_share": "Share of customers",
                                               "churn_contribution_share": "Share of churners"})
        fig = px.bar(long, x=dim, y="Share", color="Measure", barmode="group", text_auto=".0%",
                     color_discrete_map={"Share of customers": BLUE, "Share of churners": ORANGE},
                     title="Over-represented segments: churner share > customer share")
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(style(fig), width="stretch")
        show = t[[dim, "customers", "churned", "churn_rate", "lift_vs_overall", "churned_balance_eur"]]
        st.dataframe(show.style.format({"churn_rate": "{:.1%}", "lift_vs_overall": "{:.2f}×",
                                        "churned_balance_eur": "€{:,.0f}"}),
                     width="stretch", hide_index=True)

# =========================================================================== #
# Tab 2 — Geography & demographics
# =========================================================================== #
with tabs[1]:
    g = analytics.segment_table(df, "Geography", [x for x in VALID_GEOGRAPHIES if x in f_geo], OVERALL_RATE).reset_index()
    a, b = st.columns(2)
    with a:
        fig = px.choropleth(g, locations="Geography", locationmode="country names", color="churn_rate",
                            scope="europe", color_continuous_scale=SEQ_BLUE,
                            hover_data={"churn_rate": ":.1%", "lift_vs_overall": ":.2f", "customers": ":,"},
                            title="Churn rate by country")
        fig.update_geos(fitbounds="locations", visible=True, showcountries=True, countrycolor="#bbbbbb")
        fig.update_coloraxes(colorbar_tickformat=".0%", colorbar_title=None)
        st.plotly_chart(style(fig), width="stretch")
    with b:
        g["label"] = g.apply(lambda r: f"{r.churn_rate:.1%} · GRI {r.lift_vs_overall:.2f}", axis=1)
        fig = px.bar(g, x="Geography", y="churn_rate", color="Geography", text="label",
                     color_discrete_map=GEO_COLORS, title="Geographic risk index (vs bank average)")
        fig.add_hline(y=OVERALL_RATE, line_dash="dot", line_color="#666",
                      annotation_text=f"Bank avg {OVERALL_RATE:.1%}", annotation_position="top left")
        fig.update_yaxes(tickformat=".0%", title="Churn rate")
        fig.update_layout(showlegend=False)
        st.plotly_chart(style(fig), width="stretch")

    a, b = st.columns(2)
    with a:
        rate, cnt = analytics.geo_age_matrix(df)
        text = rate.map(lambda v: "" if pd.isna(v) else f"{v:.0%}")
        fig = go.Figure(go.Heatmap(
            z=rate.values, x=rate.columns, y=rate.index, colorscale=SEQ_BLUE, text=text.values,
            texttemplate="%{text}", customdata=cnt.values, xgap=2, ygap=2,
            hovertemplate="%{y} · %{x}<br>Churn rate %{z:.1%}<br>Customers %{customdata:,}<extra></extra>",
            colorbar=dict(tickformat=".0%"),
        ))
        fig.update_layout(title="Geography × age group churn rate")
        st.plotly_chart(style(fig), width="stretch")
    with b:
        gg = df.groupby(["Geography", "Gender"], observed=True)[TARGET].mean().reset_index()
        fig = px.bar(gg, x="Geography", y=TARGET, color="Gender", barmode="group", text_auto=".1%",
                     color_discrete_map={"Female": ORANGE, "Male": BLUE},
                     category_orders={"Geography": VALID_GEOGRAPHIES}, title="Gender churn gap by country")
        fig.update_yaxes(tickformat=".0%", title="Churn rate")
        st.plotly_chart(style(fig), width="stretch")

    st.subheader("Financial stability vs churn")
    fs = df.pivot_table(index="CreditScoreBand", columns="BalanceSegment", values=TARGET, aggfunc="mean",
                        observed=True).reindex(index=SEGMENT_DIMENSIONS["CreditScoreBand"], columns=BALANCE_SEGMENTS)
    fig = go.Figure(go.Heatmap(z=fs.values, x=fs.columns, y=fs.index, colorscale=SEQ_BLUE, xgap=2, ygap=2,
                               text=fs.map(lambda v: "" if pd.isna(v) else f"{v:.0%}").values,
                               texttemplate="%{text}", colorbar=dict(tickformat=".0%"),
                               hovertemplate="Credit %{y} · %{x}<br>Churn %{z:.1%}<extra></extra>"))
    fig.update_layout(title="Credit score band × balance segment")
    st.plotly_chart(style(fig, 300), width="stretch")

# =========================================================================== #
# Tab 3 — Age, tenure & engagement
# =========================================================================== #
with tabs[2]:
    a, b = st.columns(2)
    with a:
        d = df.assign(AgeBin=(df["Age"] // 5) * 5)
        life = d.groupby("AgeBin")[TARGET].agg(["mean", "size"]).reset_index()
        life = life[life["size"] >= 20]
        fig = px.line(life, x="AgeBin", y="mean", markers=True, hover_data={"size": ":,"},
                      title="Lifecycle: churn rate by age (5-year bins, n ≥ 20)")
        fig.update_traces(line_color=BLUE, line_width=2, marker_size=8)
        fig.update_yaxes(tickformat=".0%", title="Churn rate")
        fig.update_xaxes(title="Age (bin start)")
        st.plotly_chart(style(fig), width="stretch")
    with b:
        tl = df.assign(Engagement=np.where(df.IsActiveMember == 1, "Active", "Inactive")) \
               .groupby(["Tenure", "Engagement"])[TARGET].mean().reset_index()
        fig = px.line(tl, x="Tenure", y=TARGET, color="Engagement", markers=True,
                      color_discrete_map={"Active": BLUE, "Inactive": ORANGE},
                      title="Tenure curve: churn rate by years with bank")
        fig.update_traces(line_width=2, marker_size=8)
        fig.update_yaxes(tickformat=".0%", title="Churn rate")
        st.plotly_chart(style(fig), width="stretch")

    a, b = st.columns(2)
    with a:
        p = df.groupby("NumOfProducts")[TARGET].agg(["mean", "size"]).reset_index()
        p["label"] = p.apply(lambda r: f"{r['mean']:.0%} (n={int(r['size']):,})", axis=1)
        fig = px.bar(p, x="NumOfProducts", y="mean", text="label", title="Product cliff: churn rate by product count")
        fig.update_traces(marker_color=BLUE)
        fig.update_yaxes(tickformat=".0%", title="Churn rate")
        fig.update_xaxes(dtick=1, title="Number of products")
        st.plotly_chart(style(fig), width="stretch")
    with b:
        eng = analytics.engagement_drop_breakdown(df)["by_age_group"]
        rows = [{"AgeGroup": ag, "Engagement": lab, "rate": v[key]}
                for ag, v in eng.items() for lab, key in [("Active", "active_churn_rate"), ("Inactive", "inactive_churn_rate")]
                if v[key] is not None]
        e = pd.DataFrame(rows)
        if not e.empty:
            fig = px.bar(e, x="AgeGroup", y="rate", color="Engagement", barmode="group", text_auto=".0%",
                         color_discrete_map={"Active": BLUE, "Inactive": ORANGE},
                         category_orders={"AgeGroup": AGE_GROUPS}, title="Active vs inactive churn by age group")
            fig.update_yaxes(tickformat=".0%", title="Churn rate")
            st.plotly_chart(style(fig), width="stretch")
        edi_tbl = pd.DataFrame(eng).T[["engagement_drop_indicator", "gap_pp"]]
        st.dataframe(edi_tbl.rename(columns={"engagement_drop_indicator": "Drop indicator (×)", "gap_pp": "Gap (pp)"})
                     .style.format("{:.2f}", na_rep="—"), width="stretch")

# =========================================================================== #
# Tab 4 — High-value explorer
# =========================================================================== #
with tabs[3]:
    p75 = full["Balance"].quantile(0.75)
    st.caption(f"High-value = balance ≥ €{p75:,.0f} (bank-wide 75th percentile).")
    a, b = st.columns([3, 2])
    with a:
        sc = df[df["Balance"] > 0]
        fig = px.scatter(sc, x="EstimatedSalary", y="Balance", color="Status", opacity=0.55,
                         color_discrete_map=STATUS_COLORS, render_mode="webgl",
                         category_orders={"Status": ["Retained", "Churned"]},
                         hover_data={"Age": True, "Geography": True, "NumOfProducts": True},
                         title="Balance vs salary (non-zero balances)")
        fig.add_hline(y=p75, line_dash="dot", line_color="#666", annotation_text="High-value line", annotation_position="top left")
        fig.update_traces(marker=dict(size=6, line=dict(width=0)))
        st.plotly_chart(style(fig, 440), width="stretch")
    with b:
        hvdf = df[df["HighValueFlag"] == 1]
        st.metric("High-value customers in selection", f"{len(hvdf):,}")
        st.metric("High-value churn rate", pct(hvdf[TARGET].mean() if len(hvdf) else np.nan))
        st.metric("High-value balance lost", eur(hvdf.loc[hvdf[TARGET] == 1, "Balance"].sum()))
        sb = analytics.salary_vs_balance(full)
        st.markdown(
            f"**Salary vs balance signal (bank-wide).** Churn spread across salary quartiles is "
            f"{sb['salary_quartile_rate_spread_pp']:.1f} pp versus {sb['balance_segment_rate_spread_pp']:.1f} pp across "
            f"balance segments — balance, not income, separates churners."
        )

    st.subheader("At-risk high-balance accounts")
    if "ChurnRisk" not in df:
        st.info("Run `python run_pipeline.py` to add model risk scores.")
    else:
        c1, c2 = st.columns(2)
        min_risk = c1.slider("Minimum churn risk (calibrated, out-of-fold)", 0.0, 1.0, 0.5, 0.05)
        status = c2.radio("Show", ["Still active (retainable)", "All"], horizontal=True)
        tbl = df[(df["HighValueFlag"] == 1) & (df["ChurnRisk"] >= min_risk)]
        if status.startswith("Still"):
            tbl = tbl[tbl[TARGET] == 0]
        tbl = tbl.assign(ExpectedBalanceAtRisk=tbl["ChurnRisk"] * tbl["Balance"]) \
                 .sort_values("ExpectedBalanceAtRisk", ascending=False)
        cols = ["row_id", "Geography", "Gender", "Age", "Tenure", "NumOfProducts", "IsActiveMember",
                "CreditScore", "Balance", "EstimatedSalary", "ChurnRisk", "ExpectedBalanceAtRisk", "Status"]
        st.caption(f"{len(tbl):,} accounts · expected balance at risk {eur(tbl['ExpectedBalanceAtRisk'].sum())}")
        st.dataframe(tbl[cols].style.format({"Balance": "€{:,.0f}", "EstimatedSalary": "€{:,.0f}",
                                             "ChurnRisk": "{:.1%}", "ExpectedBalanceAtRisk": "€{:,.0f}"}),
                     width="stretch", hide_index=True, height=380)
        st.download_button("Download table (CSV)", tbl[cols].to_csv(index=False), "high_value_at_risk.csv", "text/csv")

# =========================================================================== #
# Tab 5 — Predictive risk & ROI
# =========================================================================== #
with tabs[4]:
    if model_summary is None or shap_df is None or "ChurnRisk" not in df:
        st.info("Model artifacts not found. Run `python run_pipeline.py`.")
    else:
        cvp = model_summary["cv"]["calibrated_oof_pooled"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("PR-AUC (OOF)", f"{cvp['pr_auc']:.3f}", help=f"Baseline (prevalence) = {model_summary['cv']['prevalence_baseline_pr_auc']:.3f}")
        m2.metric("ROC-AUC (OOF)", f"{cvp['roc_auc']:.3f}")
        m3.metric("Brier score (OOF)", f"{cvp['brier']:.3f}")
        m4.metric("Validation", "Stratified 5-fold", help="LightGBM + isotonic calibration fitted inside each training fold")

        a, b = st.columns(2)
        sv = shap_df.loc[df.index]
        with a:
            imp = sv.abs().mean().sort_values().tail(12).reset_index()
            imp.columns = ["Feature", "Mean |SHAP|"]
            fig = px.bar(imp, x="Mean |SHAP|", y="Feature", orientation="h",
                         title="Top churn drivers (mean |SHAP|, log-odds) — current selection")
            fig.update_traces(marker_color=BLUE)
            st.plotly_chart(style(fig, 420), width="stretch")
        with b:
            feat = st.selectbox("Dependence view", list(imp["Feature"][::-1]), index=0)
            xvals = modeling.build_feature_matrix(df)[feat]
            dep = pd.DataFrame({feat: xvals.values, "SHAP": sv[feat].values, "Status": df["Status"].values})
            fig = px.scatter(dep, x=feat, y="SHAP", color="Status", opacity=0.5, render_mode="webgl",
                             color_discrete_map=STATUS_COLORS, category_orders={"Status": ["Retained", "Churned"]},
                             title=f"SHAP dependence: {feat}")
            fig.add_hline(y=0, line_color="#999", line_width=1)
            fig.update_traces(marker=dict(size=6))
            st.plotly_chart(style(fig, 420), width="stretch")

        sdim = st.radio("Segment-level SHAP", list(SEGMENT_DIMENSIONS), horizontal=True, key="sdim")
        seg = sv.abs().groupby(df[sdim].values).mean()
        seg = seg.reindex([x for x in SEGMENT_DIMENSIONS[sdim] if x in seg.index])
        top = sv.abs().mean().sort_values(ascending=False).head(8).index
        fig = go.Figure(go.Heatmap(z=seg[top].values, x=list(top), y=seg.index, colorscale=SEQ_BLUE, xgap=2, ygap=2,
                                   text=np.round(seg[top].values, 2), texttemplate="%{text}",
                                   hovertemplate="%{y} · %{x}<br>mean |SHAP| %{z:.3f}<extra></extra>"))
        fig.update_layout(title=f"Driver strength by {sdim}")
        st.plotly_chart(style(fig, 300), width="stretch")

        st.subheader("Retention campaign ROI simulator")
        st.caption("Back-tested on out-of-fold calibrated probabilities for the filtered customers. "
                   "Every customer above the threshold receives one offer; a share of the true churners reached is saved.")
        s1, s2, s3 = st.columns(3)
        cost = s1.slider("Offer cost per customer (€)", 0, 500, 50, 5)
        save = s2.slider("Assumed save rate", 0.05, 0.80, 0.30, 0.05, format="%.2f")
        rev = s3.slider("Deposit revenue rate (annual margin)", 0.005, 0.05, 0.02, 0.005, format="%.3f")
        curve = modeling.retention_curve(df[TARGET], df["ChurnRisk"], df["Balance"], cost, save, rev)
        best = curve.loc[curve["net_saved_revenue_eur"].idxmax()]
        r1, r2, r3, r4, r5 = st.columns(5)
        r1.metric("Optimal threshold", f"{best.threshold:.2f}")
        r2.metric("Customers targeted", f"{int(best.n_targeted):,}")
        r3.metric("Projected saved balance", eur(best.saved_balance_eur))
        r4.metric("Campaign cost", eur(best.campaign_cost_eur))
        r5.metric("Net saved revenue", eur(best.net_saved_revenue_eur))
        fig = px.line(curve, x="threshold", y="net_saved_revenue_eur",
                      title="Net saved deposit revenue by targeting threshold")
        fig.update_traces(line_color=BLUE, line_width=2)
        fig.add_vline(x=best.threshold, line_dash="dot", line_color=ORANGE,
                      annotation_text=f"Optimum {best.threshold:.2f}")
        fig.add_hline(y=0, line_color="#999", line_width=1)
        fig.update_yaxes(tickprefix="€", title="Net saved revenue")
        fig.update_xaxes(title="Probability threshold")
        st.plotly_chart(style(fig, 360), width="stretch")
        with st.expander("Threshold table"):
            st.dataframe(curve.style.format({c: "€{:,.0f}" for c in curve.columns if c.endswith("_eur")}
                                            | {"recall": "{:.1%}", "precision": "{:.1%}"}),
                         width="stretch", hide_index=True)
