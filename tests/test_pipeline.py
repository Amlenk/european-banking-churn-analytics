"""Pytest checks: schema validation, leakage controls, KPI math sanity."""
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold

from src import analytics, data_prep, modeling
from src.data_prep import TARGET, SchemaValidationError

SMALL_PARAMS = {**modeling.LGBM_PARAMS, "n_estimators": 40}


@pytest.fixture(scope="module")
def raw():
    return data_prep.load_raw()


@pytest.fixture(scope="module")
def prepared():
    df, meta = data_prep.prepare()
    return df, meta


# ------------------------------------------------------------------ schema --
def test_raw_schema_passes(raw):
    assert data_prep.validate_schema(raw) is raw


@pytest.mark.parametrize("col", ["Exited", "Geography", "Balance"])
def test_missing_column_rejected(raw, col):
    with pytest.raises(SchemaValidationError, match="Missing"):
        data_prep.validate_schema(raw.drop(columns=[col]))


@pytest.mark.parametrize("col", ["HasCrCard", "IsActiveMember", "Exited"])
def test_non_binary_rejected(raw, col):
    bad = raw.copy()
    bad.loc[0, col] = 2
    with pytest.raises(SchemaValidationError, match="non-binary"):
        data_prep.validate_schema(bad)


def test_single_class_target_rejected(raw):
    bad = raw.copy()
    bad[TARGET] = 0
    with pytest.raises(SchemaValidationError, match="single class"):
        data_prep.validate_schema(bad)


def test_bad_geography_and_nulls_rejected(raw):
    bad = raw.copy()
    bad.loc[0, "Geography"] = "Italy"
    with pytest.raises(SchemaValidationError, match="Geography"):
        data_prep.validate_schema(bad)
    bad = raw.copy()
    bad.loc[0, "Age"] = np.nan
    with pytest.raises(SchemaValidationError, match="Null"):
        data_prep.validate_schema(bad)


def test_dropped_columns(prepared):
    df, meta = prepared
    assert set(meta["dropped_columns"]) == {"Year", "CustomerId", "Surname"}
    assert "zero variance" in meta["dropped_columns"]["Year"]
    assert not {"Year", "CustomerId", "Surname"} & set(df.columns)
    assert len(df) == 10_000


# -------------------------------------------------------------- segments ---
def test_segment_boundaries():
    age = pd.Series([18, 29, 30, 45, 46, 60, 61, 92])
    assert list(data_prep.age_group(age)) == ["<30", "<30", "30-45", "30-45", "46-60", "46-60", "60+", "60+"]
    cs = pd.Series([350, 579, 580, 739, 740, 850])
    assert list(data_prep.credit_score_band(cs)) == ["Low", "Low", "Medium", "Medium", "High", "High"]
    ten = pd.Series([0, 2, 3, 6, 7, 10])
    assert list(data_prep.tenure_group(ten)) == ["New", "New", "Mid-term", "Mid-term", "Long-term", "Long-term"]
    bal = pd.Series([0.0, 10.0, 20.0, 30.0])
    seg, med = data_prep.balance_segment(bal)
    assert med == 20.0
    assert list(seg) == ["Zero-balance", "Low-balance", "Low-balance", "High-balance"]


def test_all_rows_segmented(prepared):
    df, _ = prepared
    for dim, levels in data_prep.SEGMENT_DIMENSIONS.items():
        assert set(df[dim].unique()) <= set(levels), dim
        assert df[dim].notna().all()


def test_engineered_features(prepared):
    df, meta = prepared
    p75 = meta["thresholds"]["balance_p75_full_dataset"]
    assert np.allclose(df["BalanceToSalaryRatio"], df["Balance"] / df["EstimatedSalary"])
    assert np.allclose(df["ProductsPerTenure"], df["NumOfProducts"] / (df["Tenure"] + 1))
    assert (df["IsZeroBalance"] == (df["Balance"] == 0)).all()
    assert (df["HighValueFlag"] == (df["Balance"] >= p75)).all()
    assert np.isfinite(df[["BalanceToSalaryRatio", "ProductsPerTenure"]]).all().all()


# --------------------------------------------------------------- leakage ---
def test_feature_matrix_excludes_forbidden(prepared):
    df, _ = prepared
    X = modeling.build_feature_matrix(df)
    assert not set(X.columns) & data_prep.FORBIDDEN_MODEL_COLUMNS
    assert TARGET not in X.columns
    # no feature may be a near-copy of the target
    corr = X.corrwith(df[TARGET].astype(float)).abs()
    assert corr.max() < 0.5


def test_features_are_rowwise(prepared):
    """Features for a row must not depend on which other rows are present."""
    df, _ = prepared
    full = modeling.build_feature_matrix(df)
    sub_idx = df.sample(500, random_state=0).index
    sub = modeling.build_feature_matrix(df.loc[sub_idx])
    pd.testing.assert_frame_equal(full.loc[sub_idx], sub)


def test_oof_predictions_only_use_training_fold(prepared):
    """Re-fit fold 0 on its training rows only and reproduce the OOF scores exactly."""
    df, _ = prepared
    d = df.sample(2000, random_state=1).reset_index(drop=True)
    X, y = modeling.build_feature_matrix(d), d[TARGET]
    cv = modeling.cross_validate(X, y, params=SMALL_PARAMS)
    tr, te = next(StratifiedKFold(5, shuffle=True, random_state=modeling.SEED).split(X, y))
    assert set(tr).isdisjoint(te)
    refit = modeling._make_calibrated(SMALL_PARAMS).fit(X.iloc[tr], y.iloc[tr])
    np.testing.assert_allclose(refit.predict_proba(X.iloc[te])[:, 1], cv["oof_calibrated"][te])
    # Scrambling held-out labels must not change held-out predictions
    y2 = y.copy()
    y2.iloc[te] = 1 - y2.iloc[te]
    refit2 = modeling._make_calibrated(SMALL_PARAMS).fit(X.iloc[tr], y2.iloc[tr])
    np.testing.assert_allclose(refit2.predict_proba(X.iloc[te])[:, 1], cv["oof_calibrated"][te])


# ---------------------------------------------------------------- KPI math --
def test_overall_kpis(prepared):
    df, _ = prepared
    k = analytics.overall_kpis(df)
    assert k["n_churned"] + k["n_retained"] == k["n_customers"] == 10_000
    assert k["churn_rate"] == pytest.approx(df[TARGET].mean(), abs=1e-6)
    assert 0 < k["balance_at_risk_eur"] <= k["total_balance_eur"]
    assert k["balance_at_risk_pct"] == pytest.approx(k["balance_at_risk_eur"] / k["total_balance_eur"], abs=1e-6)


@pytest.mark.parametrize("dim", list(data_prep.SEGMENT_DIMENSIONS))
def test_segment_shares_sum_to_one(prepared, dim):
    df, _ = prepared
    t = analytics.segment_table(df, dim)
    assert t["size_share"].sum() == pytest.approx(1.0)
    assert t["churn_contribution_share"].sum() == pytest.approx(1.0)
    assert t["customers"].sum() == len(df)
    # size-weighted average of segment churn rates == overall rate
    assert (t["size_share"] * t["churn_rate"]).sum() == pytest.approx(df[TARGET].mean())


def test_geographic_risk_index_weighted_mean_is_one(prepared):
    df, _ = prepared
    gri = analytics.geographic_risk_index(df)
    assert sum(v["customer_share"] * v["geographic_risk_index"] for v in gri.values()) == pytest.approx(1.0, abs=1e-5)
    assert sum(v["share_of_churned_balance"] for v in gri.values()) == pytest.approx(1.0, abs=1e-5)


def test_engagement_drop_and_high_value(prepared):
    df, _ = prepared
    a = df.loc[df.IsActiveMember == 1, TARGET].mean()
    i = df.loc[df.IsActiveMember == 0, TARGET].mean()
    assert analytics.engagement_drop(df) == pytest.approx(i / a)
    assert np.isnan(analytics.engagement_drop(df[df.IsActiveMember == 1]))
    hv = analytics.high_value_kpis(df)
    assert hv["high_value_churn_ratio"] == pytest.approx(hv["high_value_churn_rate"] / df[TARGET].mean(), abs=1e-5)


def test_statistical_tests_wellformed(prepared):
    df, _ = prepared
    chi = analytics.chi_square_tests(df)
    mw = analytics.mann_whitney_tests(df)
    for r in list(chi.values()) + list(mw.values()):
        assert 0 <= r["p_value"] <= 1
    assert chi["Geography"]["significant"] and mw["Age"]["significant"]


# ---------------------------------------------------------- thresholding ---
def test_retention_economics_hand_calc():
    y = np.array([1, 1, 0, 0])
    p = np.array([0.9, 0.6, 0.7, 0.1])
    bal = np.array([100_000, 50_000, 80_000, 10_000])
    c = modeling.retention_curve(y, p, bal, offer_cost=100, save_rate=0.5, revenue_rate=0.02, grid=[0.5, 0.8])
    r = c.set_index("threshold")
    # t=0.5 -> targets rows 0,1,2 ; churners reached 0,1 ; saved = 0.5*150k = 75k ; rev = 1500 ; cost = 300
    assert r.loc[0.5, "saved_balance_eur"] == pytest.approx(75_000)
    assert r.loc[0.5, "net_saved_revenue_eur"] == pytest.approx(1_200)
    # t=0.8 -> targets row 0 ; saved = 50k ; rev = 1000 ; cost = 100
    assert r.loc[0.8, "net_saved_revenue_eur"] == pytest.approx(900)
    best = modeling.optimal_threshold(y, p, bal, 100, 0.5, 0.02, grid=[0.5, 0.8])
    assert best["threshold"] == 0.5


def test_metrics_summary_json_complete():
    path = analytics.OUTPUT_DIR / "metrics_summary.json"
    assert path.exists(), "run `python run_pipeline.py` first"
    ms = json.loads(path.read_text())
    for key in ["overall", "segments", "high_value", "salary_vs_balance", "geographic_risk_index",
                "engagement_drop", "demographics", "statistical_tests", "model"]:
        assert key in ms
    assert set(ms["segments"]) == set(data_prep.SEGMENT_DIMENSIONS)
    cv = ms["model"]["cv"]["calibrated_oof_pooled"]
    assert cv["roc_auc"] > 0.80 and cv["pr_auc"] > ms["model"]["cv"]["prevalence_baseline_pr_auc"]
