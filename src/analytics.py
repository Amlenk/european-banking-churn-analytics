"""KPI computation and export of outputs/metrics_summary.json.

All KPI functions take a prepared DataFrame (from ``data_prep.prepare``) so the
Streamlit app can reuse them on filtered subsets.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.data_prep import (
    AGE_GROUPS, ROOT, SEGMENT_DIMENSIONS, TARGET, VALID_GEOGRAPHIES, prepare,
)

logger = logging.getLogger(__name__)
OUTPUT_DIR = ROOT / "outputs"


def _safe_div(a: float, b: float) -> float:
    return float(a) / float(b) if b else float("nan")


def _r(x, nd: int = 6):
    if x is None:
        return None
    x = float(x)
    return None if np.isnan(x) else round(x, nd)


# --------------------------------------------------------------------------- #
# Core KPIs
# --------------------------------------------------------------------------- #
def overall_kpis(df: pd.DataFrame) -> dict:
    churned = df[df[TARGET] == 1]
    total_bal = df["Balance"].sum()
    churn_bal = churned["Balance"].sum()
    return {
        "n_customers": int(len(df)),
        "n_churned": int(len(churned)),
        "n_retained": int(len(df) - len(churned)),
        "churn_rate": _r(_safe_div(len(churned), len(df))),
        "total_balance_eur": _r(total_bal, 2),
        "balance_at_risk_eur": _r(churn_bal, 2),
        "balance_at_risk_pct": _r(_safe_div(churn_bal, total_bal)),
        "avg_balance_churned_eur": _r(churned["Balance"].mean(), 2),
        "avg_balance_retained_eur": _r(df.loc[df[TARGET] == 0, "Balance"].mean(), 2),
    }


def segment_table(df: pd.DataFrame, dim: str, order: list | None = None,
                  baseline_rate: float | None = None) -> pd.DataFrame:
    """Size, share, churn rate, contribution share, lift and balance at risk per segment."""
    baseline_rate = df[TARGET].mean() if baseline_rate is None else baseline_rate
    total_churn = df[TARGET].sum()
    total_churn_bal = df.loc[df[TARGET] == 1, "Balance"].sum()
    g = df.groupby(dim, observed=True)
    t = pd.DataFrame({
        "customers": g.size(),
        "churned": g[TARGET].sum(),
        "churned_balance_eur": g.apply(lambda x: x.loc[x[TARGET] == 1, "Balance"].sum(), include_groups=False),
    })
    t["size_share"] = t["customers"] / len(df)
    t["churn_rate"] = t["churned"] / t["customers"]
    t["churn_contribution_share"] = t["churned"] / total_churn if total_churn else np.nan
    t["churned_balance_share"] = t["churned_balance_eur"] / total_churn_bal if total_churn_bal else np.nan
    t["lift_vs_overall"] = t["churn_rate"] / baseline_rate if baseline_rate else np.nan
    if order is not None:
        t = t.reindex([o for o in order if o in t.index])
    return t


def table_to_records(t: pd.DataFrame) -> dict:
    out = {}
    for idx, row in t.iterrows():
        out[str(idx)] = {k: (int(v) if k in ("customers", "churned") else _r(v)) for k, v in row.items()}
    return out


def high_value_kpis(df: pd.DataFrame) -> dict:
    overall = df[TARGET].mean()
    hv = df[df["HighValueFlag"] == 1]
    nhv = df[df["HighValueFlag"] == 0]
    churned = df[df[TARGET] == 1]
    hv_rate = hv[TARGET].mean() if len(hv) else np.nan
    nhv_rate = nhv[TARGET].mean() if len(nhv) else np.nan
    return {
        "definition": "HighValueFlag = Balance >= 75th percentile of full dataset",
        "n_high_value": int(len(hv)),
        "high_value_churn_rate": _r(hv_rate),
        "non_high_value_churn_rate": _r(nhv_rate),
        "high_value_churn_ratio": _r(_safe_div(hv_rate, overall)),
        "high_value_vs_rest_rate_ratio": _r(_safe_div(hv_rate, nhv_rate)),
        "high_value_share_of_churners": _r(_safe_div(churned["HighValueFlag"].sum(), len(churned))),
        "high_value_share_of_churned_balance": _r(_safe_div(
            churned.loc[churned["HighValueFlag"] == 1, "Balance"].sum(), churned["Balance"].sum())),
    }


def salary_vs_balance(df: pd.DataFrame) -> dict:
    """Contrast churn behaviour along the salary axis vs the balance axis."""
    d = df.copy()
    d["SalaryQuartile"] = pd.qcut(d["EstimatedSalary"], 4, labels=["Q1", "Q2", "Q3", "Q4"])
    sal = d.groupby("SalaryQuartile", observed=True)[TARGET].mean()
    bal = d.groupby("BalanceSegment", observed=True)[TARGET].mean().reindex(SEGMENT_DIMENSIONS["BalanceSegment"])
    churned, retained = d[d[TARGET] == 1], d[d[TARGET] == 0]
    return {
        "churn_rate_by_salary_quartile": {k: _r(v) for k, v in sal.items()},
        "salary_quartile_rate_spread_pp": _r((sal.max() - sal.min()) * 100, 3),
        "churn_rate_by_balance_segment": {k: _r(v) for k, v in bal.items()},
        "balance_segment_rate_spread_pp": _r((bal.max() - bal.min()) * 100, 3),
        "median_salary_churned_eur": _r(churned["EstimatedSalary"].median(), 2),
        "median_salary_retained_eur": _r(retained["EstimatedSalary"].median(), 2),
        "median_balance_churned_eur": _r(churned["Balance"].median(), 2),
        "median_balance_retained_eur": _r(retained["Balance"].median(), 2),
        "median_balance_to_salary_churned": _r(churned["BalanceToSalaryRatio"].median()),
        "median_balance_to_salary_retained": _r(retained["BalanceToSalaryRatio"].median()),
    }


def geographic_risk_index(df: pd.DataFrame, baseline_rate: float | None = None) -> dict:
    t = segment_table(df, "Geography", VALID_GEOGRAPHIES, baseline_rate)
    return {
        geo: {
            "churn_rate": _r(r.churn_rate),
            "geographic_risk_index": _r(r.lift_vs_overall),
            "customer_share": _r(r.size_share),
            "share_of_churners": _r(r.churn_contribution_share),
            "share_of_churned_balance": _r(r.churned_balance_share),
            "churned_balance_eur": _r(r.churned_balance_eur, 2),
        }
        for geo, r in t.iterrows()
    }


def engagement_drop(df: pd.DataFrame) -> float:
    """Churn lift of inactive vs active members (inactive rate / active rate)."""
    act = df.loc[df["IsActiveMember"] == 1, TARGET]
    ina = df.loc[df["IsActiveMember"] == 0, TARGET]
    if len(act) == 0 or len(ina) == 0:
        return float("nan")
    return _safe_div(ina.mean(), act.mean())


def engagement_drop_breakdown(df: pd.DataFrame) -> dict:
    def block(sub):
        a = sub.loc[sub["IsActiveMember"] == 1, TARGET]
        i = sub.loc[sub["IsActiveMember"] == 0, TARGET]
        return {
            "active_churn_rate": _r(a.mean() if len(a) else np.nan),
            "inactive_churn_rate": _r(i.mean() if len(i) else np.nan),
            "engagement_drop_indicator": _r(engagement_drop(sub)),
            "gap_pp": _r(((i.mean() - a.mean()) * 100) if len(a) and len(i) else np.nan, 3),
        }
    return {
        "overall": block(df),
        "by_geography": {g: block(df[df["Geography"] == g]) for g in VALID_GEOGRAPHIES},
        "by_age_group": {a: block(df[df["AgeGroup"] == a]) for a in AGE_GROUPS},
    }


def geo_age_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rate = df.pivot_table(index="Geography", columns="AgeGroup", values=TARGET, aggfunc="mean", observed=True)
    cnt = df.pivot_table(index="Geography", columns="AgeGroup", values=TARGET, aggfunc="size", observed=True)
    rate = rate.reindex(index=VALID_GEOGRAPHIES, columns=AGE_GROUPS)
    cnt = cnt.reindex(index=VALID_GEOGRAPHIES, columns=AGE_GROUPS)
    return rate, cnt


def demographic_analysis(df: pd.DataFrame) -> dict:
    gender = segment_table(df, "Gender", ["Female", "Male"])
    rate, cnt = geo_age_matrix(df)
    fs = df.pivot_table(index="CreditScoreBand", columns="BalanceSegment", values=TARGET,
                        aggfunc="mean", observed=True).reindex(
        index=SEGMENT_DIMENSIONS["CreditScoreBand"], columns=SEGMENT_DIMENSIONS["BalanceSegment"])
    gender_geo = df.pivot_table(index="Geography", columns="Gender", values=TARGET,
                                aggfunc="mean", observed=True).reindex(VALID_GEOGRAPHIES)
    return {
        "gender": table_to_records(gender),
        "gender_gap_pp_female_minus_male": _r((gender.loc["Female", "churn_rate"] - gender.loc["Male", "churn_rate"]) * 100, 3),
        "gender_by_geography_churn_rate": {g: {k: _r(v) for k, v in r.items()} for g, r in gender_geo.iterrows()},
        "geography_x_age": {
            "churn_rate": {g: {a: _r(v) for a, v in r.items()} for g, r in rate.iterrows()},
            "customers": {g: {a: int(v) for a, v in r.items()} for g, r in cnt.iterrows()},
            "peak_cell": {
                "geography": str(rate.stack().idxmax()[0]),
                "age_group": str(rate.stack().idxmax()[1]),
                "churn_rate": _r(rate.stack().max()),
            },
        },
        "financial_stability": {
            "credit_band_x_balance_segment_churn_rate": {b: {s: _r(v) for s, v in r.items()} for b, r in fs.iterrows()},
            "has_credit_card": table_to_records(segment_table(df, "HasCrCard", [0, 1])),
            "num_of_products": table_to_records(segment_table(df, "NumOfProducts", [1, 2, 3, 4])),
        },
    }


# --------------------------------------------------------------------------- #
# Statistical tests
# --------------------------------------------------------------------------- #
CATEGORICAL_TESTS = ["Geography", "Gender", "AgeGroup", "CreditScoreBand", "TenureGroup",
                     "BalanceSegment", "NumOfProducts", "IsActiveMember", "HasCrCard", "HighValueFlag"]
CONTINUOUS_TESTS = ["CreditScore", "Age", "Tenure", "Balance", "EstimatedSalary",
                    "BalanceToSalaryRatio", "ProductsPerTenure"]


def chi_square_tests(df: pd.DataFrame, alpha: float = 0.05) -> dict:
    out = {}
    for col in CATEGORICAL_TESTS:
        ct = pd.crosstab(df[col], df[TARGET])
        chi2, p, dof, expected = stats.chi2_contingency(ct)
        n = ct.values.sum()
        cramers_v = np.sqrt(chi2 / (n * (min(ct.shape) - 1)))
        out[col] = {
            "chi2": _r(chi2, 4), "dof": int(dof), "p_value": float(f"{p:.3e}"),
            "cramers_v": _r(cramers_v, 4), "significant": bool(p < alpha),
            "min_expected_count": _r(expected.min(), 2),
        }
    return out


def mann_whitney_tests(df: pd.DataFrame, alpha: float = 0.05) -> dict:
    out = {}
    c, r = df[df[TARGET] == 1], df[df[TARGET] == 0]
    for col in CONTINUOUS_TESTS:
        u, p = stats.mannwhitneyu(c[col], r[col], alternative="two-sided")
        # rank-biserial correlation: >0 means churners tend to have higher values
        rbc = 2 * u / (len(c) * len(r)) - 1
        out[col] = {
            "U": _r(u, 1), "p_value": float(f"{p:.3e}"), "rank_biserial": _r(rbc, 4),
            "median_churned": _r(c[col].median(), 4), "median_retained": _r(r[col].median(), 4),
            "significant": bool(p < alpha),
        }
    return out


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def build_metrics_summary(df: pd.DataFrame, meta: dict) -> dict:
    overall = overall_kpis(df)
    base = df[TARGET].mean()
    segments = {dim: table_to_records(segment_table(df, dim, order, base))
                for dim, order in SEGMENT_DIMENSIONS.items()}
    return {
        "dataset": {
            "n_rows": meta["n_rows"],
            "dropped_columns": meta["dropped_columns"],
            "thresholds": {k: _r(v, 2) for k, v in meta["thresholds"].items()},
            "segment_rules": meta["segment_rules"],
        },
        "overall": overall,
        "segments": segments,
        "high_value": high_value_kpis(df),
        "salary_vs_balance": salary_vs_balance(df),
        "geographic_risk_index": geographic_risk_index(df, base),
        "engagement_drop": engagement_drop_breakdown(df),
        "demographics": demographic_analysis(df),
        "statistical_tests": {
            "chi_square": chi_square_tests(df),
            "mann_whitney_u": mann_whitney_tests(df),
        },
    }


def run(output_path: Path | None = None) -> dict:
    df, meta = prepare()
    summary = build_metrics_summary(df, meta)
    output_path = output_path or OUTPUT_DIR / "metrics_summary.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2))
    df.to_parquet(OUTPUT_DIR / "prepared_data.parquet", index=False)
    logger.info("Wrote %s", output_path)
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    run()
