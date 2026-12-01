"""Leakage-free churn model: LightGBM + isotonic calibration, SHAP, cost-sensitive thresholding.

Leakage controls
----------------
* Features restricted to ``data_prep.MODEL_SAFE_FEATURES`` (raw + row-wise engineered).
  Target, identifiers, constant ``Year`` and dataset-quantile features
  (``HighValueFlag``, ``BalanceSegment``) are never seen by the model.
* Encoding is a fixed one-hot with a hard-coded category list (no fitted encoder).
* Evaluation uses stratified 5-fold out-of-fold (OOF) predictions; the isotonic
  calibrator is fitted with an *inner* 3-fold CV on the outer training fold only.
* Business thresholding is back-tested on OOF probabilities, never on in-sample fits.
"""
from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.data_prep import (
    FORBIDDEN_MODEL_COLUMNS, MODEL_CATEGORICAL_FEATURES, MODEL_NUMERIC_FEATURES,
    ROOT, SEGMENT_DIMENSIONS, TARGET, VALID_GENDERS, VALID_GEOGRAPHIES, prepare,
)

logger = logging.getLogger(__name__)
ARTIFACT_DIR = ROOT / "artifacts"
OUTPUT_DIR = ROOT / "outputs"
SEED = 42
N_SPLITS = 5

LGBM_PARAMS = dict(
    n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=40,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
    random_state=SEED, n_jobs=1, verbose=-1,
)


# --------------------------------------------------------------------------- #
# Features
# --------------------------------------------------------------------------- #
def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Deterministic, row-wise feature matrix (no fitted state -> no leakage)."""
    X = df[MODEL_NUMERIC_FEATURES].astype(float).copy()
    for geo in VALID_GEOGRAPHIES:
        X[f"Geography_{geo}"] = (df["Geography"] == geo).astype(float)
    X["Gender_Male"] = (df["Gender"] == VALID_GENDERS[1]).astype(float)
    leaked = FORBIDDEN_MODEL_COLUMNS & set(X.columns)
    assert not leaked, f"Forbidden columns in feature matrix: {leaked}"
    return X


def _make_calibrated(params: dict | None = None) -> CalibratedClassifierCV:
    return CalibratedClassifierCV(LGBMClassifier(**(params or LGBM_PARAMS)), method="isotonic", cv=3)


# --------------------------------------------------------------------------- #
# Cross-validation
# --------------------------------------------------------------------------- #
def cross_validate(X: pd.DataFrame, y: pd.Series, n_splits: int = N_SPLITS,
                   params: dict | None = None, seed: int = SEED) -> dict:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_raw = np.zeros(len(y))
    oof_cal = np.zeros(len(y))
    folds = []
    for k, (tr, te) in enumerate(skf.split(X, y)):
        assert set(tr).isdisjoint(te)
        raw = LGBMClassifier(**(params or LGBM_PARAMS)).fit(X.iloc[tr], y.iloc[tr])
        cal = _make_calibrated(params).fit(X.iloc[tr], y.iloc[tr])
        oof_raw[te] = raw.predict_proba(X.iloc[te])[:, 1]
        oof_cal[te] = cal.predict_proba(X.iloc[te])[:, 1]
        yt = y.iloc[te]
        folds.append({
            "fold": k, "n_test": int(len(te)),
            "pr_auc": float(average_precision_score(yt, oof_cal[te])),
            "roc_auc": float(roc_auc_score(yt, oof_cal[te])),
            "brier": float(brier_score_loss(yt, oof_cal[te])),
        })
    return {"oof_raw": oof_raw, "oof_calibrated": oof_cal, "folds": folds}


def summarize_cv(y: pd.Series, cv: dict) -> dict:
    f = pd.DataFrame(cv["folds"])
    def pooled(p):
        return {
            "pr_auc": round(float(average_precision_score(y, p)), 4),
            "roc_auc": round(float(roc_auc_score(y, p)), 4),
            "brier": round(float(brier_score_loss(y, p)), 4),
        }
    return {
        "scheme": f"Stratified {N_SPLITS}-fold CV, isotonic calibration (inner 3-fold) per outer fold",
        "prevalence_baseline_pr_auc": round(float(y.mean()), 4),
        "calibrated_oof_pooled": pooled(cv["oof_calibrated"]),
        "uncalibrated_oof_pooled": pooled(cv["oof_raw"]),
        "calibrated_fold_mean_std": {
            m: {"mean": round(float(f[m].mean()), 4), "std": round(float(f[m].std(ddof=1)), 4)}
            for m in ("pr_auc", "roc_auc", "brier")
        },
        "folds": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in cv["folds"]],
    }


# --------------------------------------------------------------------------- #
# Cost-sensitive thresholding
# --------------------------------------------------------------------------- #
def retention_curve(y_true, proba, balance, offer_cost: float, save_rate: float,
                    revenue_rate: float = 0.02, grid=None) -> pd.DataFrame:
    """Back-test a retention campaign across probability thresholds.

    For threshold t, every customer with p >= t receives an offer costing
    ``offer_cost`` EUR. A fraction ``save_rate`` of *actual* churners reached are
    retained, preserving their balance. Saved deposit revenue = saved balance x
    ``revenue_rate`` (annual net interest margin earned on deposits).
    net = saved revenue - campaign cost.
    """
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    balance = np.asarray(balance, dtype=float)
    grid = np.round(np.arange(0.01, 1.0, 0.01), 2) if grid is None else np.asarray(grid)
    rows = []
    for t in grid:
        tgt = proba >= t
        hit = tgt & (y_true == 1)
        saved_bal = save_rate * balance[hit].sum()
        revenue = saved_bal * revenue_rate
        cost = offer_cost * tgt.sum()
        rows.append({
            "threshold": float(t), "n_targeted": int(tgt.sum()), "churners_reached": int(hit.sum()),
            "recall": float(hit.sum() / max(y_true.sum(), 1)),
            "precision": float(hit.sum() / tgt.sum()) if tgt.sum() else np.nan,
            "saved_balance_eur": float(saved_bal), "saved_revenue_eur": float(revenue),
            "campaign_cost_eur": float(cost), "net_saved_revenue_eur": float(revenue - cost),
        })
    return pd.DataFrame(rows)


def optimal_threshold(y_true, proba, balance, offer_cost: float, save_rate: float,
                      revenue_rate: float = 0.02, grid=None) -> dict:
    """Return the threshold that maximises net saved deposit revenue (plus its economics)."""
    curve = retention_curve(y_true, proba, balance, offer_cost, save_rate, revenue_rate, grid)
    best = curve.loc[curve["net_saved_revenue_eur"].idxmax()].to_dict()
    best["offer_cost_eur"] = offer_cost
    best["save_rate"] = save_rate
    best["revenue_rate"] = revenue_rate
    return best


# --------------------------------------------------------------------------- #
# SHAP
# --------------------------------------------------------------------------- #
def shap_importance(model: LGBMClassifier, X: pd.DataFrame, df: pd.DataFrame) -> dict:
    """Global and segment-level mean |SHAP| (log-odds scale) from TreeExplainer."""
    explainer = shap.TreeExplainer(model)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*shap values output has changed.*")
        sv = explainer.shap_values(X)
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    abs_sv = pd.DataFrame(np.abs(sv), columns=X.columns, index=X.index)
    signed = pd.DataFrame(sv, columns=X.columns, index=X.index)
    global_imp = abs_sv.mean().sort_values(ascending=False)
    segment = {}
    for dim, order in SEGMENT_DIMENSIONS.items():
        g = abs_sv.groupby(df[dim].values).mean()
        segment[dim] = {lvl: {f: round(float(v), 5) for f, v in g.loc[lvl].sort_values(ascending=False).items()}
                        for lvl in order if lvl in g.index}
    return {
        "global_mean_abs_shap": {k: round(float(v), 5) for k, v in global_imp.items()},
        "global_mean_signed_shap": {k: round(float(signed[k].mean()), 5) for k in global_imp.index},
        "segment_mean_abs_shap": segment,
        "shap_values": signed,
        "expected_value": float(np.ravel(explainer.expected_value)[-1]),
    }


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run(offer_cost: float = 50.0, save_rate: float = 0.30, revenue_rate: float = 0.02) -> dict:
    df, _ = prepare()
    X, y = build_feature_matrix(df), df[TARGET].astype(int)

    logger.info("Running stratified %d-fold CV ...", N_SPLITS)
    cv = cross_validate(X, y)
    cv_summary = summarize_cv(y, cv)
    logger.info("OOF calibrated: %s", cv_summary["calibrated_oof_pooled"])

    # Final artifacts trained on all rows (for scoring new data / SHAP).
    final_cal = _make_calibrated().fit(X, y)
    final_raw = LGBMClassifier(**LGBM_PARAMS).fit(X, y)
    shap_res = shap_importance(final_raw, X, df)

    best = optimal_threshold(y, cv["oof_calibrated"], df["Balance"], offer_cost, save_rate, revenue_rate)
    curve = retention_curve(y, cv["oof_calibrated"], df["Balance"], offer_cost, save_rate, revenue_rate)

    ARTIFACT_DIR.mkdir(exist_ok=True)
    joblib.dump(final_cal, ARTIFACT_DIR / "lgbm_isotonic_calibrated.joblib")
    joblib.dump(final_raw, ARTIFACT_DIR / "lgbm_base.joblib")
    pd.DataFrame({
        "row_id": np.arange(len(df)), "y_true": y.values,
        "oof_proba_calibrated": cv["oof_calibrated"], "oof_proba_raw": cv["oof_raw"],
    }).to_parquet(ARTIFACT_DIR / "oof_predictions.parquet", index=False)
    shap_res["shap_values"].to_parquet(ARTIFACT_DIR / "shap_values.parquet", index=False)
    curve.to_csv(ARTIFACT_DIR / "retention_curve_default.csv", index=False)

    model_summary = {
        "features": list(X.columns),
        "excluded_columns": sorted(FORBIDDEN_MODEL_COLUMNS),
        "lgbm_params": LGBM_PARAMS,
        "cv": cv_summary,
        "shap": {
            "note": "TreeExplainer on base LightGBM refit on all rows; log-odds scale. Isotonic "
                    "calibration is monotone, so feature rankings carry over to calibrated scores.",
            "expected_value_log_odds": round(shap_res["expected_value"], 5),
            "global_mean_abs_shap": shap_res["global_mean_abs_shap"],
            "global_mean_signed_shap": shap_res["global_mean_signed_shap"],
            "segment_mean_abs_shap": shap_res["segment_mean_abs_shap"],
        },
        "retention_threshold_default": {
            "assumptions": {"offer_cost_eur": offer_cost, "save_rate": save_rate,
                            "deposit_revenue_rate": revenue_rate,
                            "evaluation": "back-test on out-of-fold calibrated probabilities"},
            **{k: (int(v) if k in ("n_targeted", "churners_reached") else round(float(v), 4))
               for k, v in best.items() if k not in ("offer_cost_eur", "save_rate", "revenue_rate")},
        },
    }
    (ARTIFACT_DIR / "model_summary.json").write_text(json.dumps(model_summary, indent=2))

    # Merge into the shared metrics summary so the paper cites one file.
    ms_path = OUTPUT_DIR / "metrics_summary.json"
    if ms_path.exists():
        ms = json.loads(ms_path.read_text())
        ms["model"] = {k: v for k, v in model_summary.items() if k != "lgbm_params"}
        ms_path.write_text(json.dumps(ms, indent=2))
    return model_summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    run()
