from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Any
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

FEATURES = [
    "cvss", "kev", "exploit_maturity", "internet_exposed",
    "asset_criticality", "threat_confidence", "business_impact",
    "compensating_controls", "age_days", "patch_available"
]

WEIGHTS = {
    "cvss": 0.12,
    "kev": 0.18,
    "exploit_maturity": 0.13,
    "internet_exposed": 0.12,
    "asset_criticality": 0.13,
    "threat_confidence": 0.10,
    "business_impact": 0.10,
    "compensating_controls": 0.04,
    "age_days": 0.04,
    "patch_available": 0.04,
}

def _clip01(x):
    return np.clip(np.asarray(x, dtype=float), 0, 1)

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize input fields. Numeric inputs are expected on documented scales."""
    out = df.copy()
    defaults = {
        "cvss": 0.0, "kev": 0, "exploit_maturity": 0.0,
        "internet_exposed": 0, "asset_criticality": 0.0,
        "threat_confidence": 0.0, "business_impact": 0.0,
        "compensating_controls": 0.0, "age_days": 0,
        "patch_available": 0
    }
    for col, default in defaults.items():
        if col not in out:
            out[col] = default
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(default)

    out["cvss"] = out["cvss"].clip(0, 10) / 10
    for c in ["kev", "internet_exposed", "patch_available"]:
        out[c] = out[c].clip(0, 1)
    for c in ["exploit_maturity", "asset_criticality", "threat_confidence",
              "business_impact", "compensating_controls"]:
        out[c] = out[c].clip(0, 1)
    out["age_days"] = (out["age_days"].clip(0, 365) / 365)
    return out[FEATURES]

def baseline_risk_score(features: pd.DataFrame) -> pd.Series:
    """Transparent weighted score, 0-100. Controls reduce risk; patch availability raises actionability."""
    x = features.copy()
    x["compensating_controls"] = 1 - x["compensating_controls"]
    raw = sum(x[c] * w for c, w in WEIGHTS.items()) / sum(WEIGHTS.values())
    # Small actionability boost when a patch exists; no patch does not erase risk.
    raw = np.clip(raw + 0.035 * features["patch_available"], 0, 1)
    return (raw * 100).round(1)

def priority_from_score(score: float) -> str:
    if score >= 75:
        return "Critical"
    if score >= 55:
        return "High"
    if score >= 30:
        return "Medium"
    return "Low"

def reason_codes(row: pd.Series) -> list[str]:
    reasons = []
    if row.get("kev", 0) >= 1: reasons.append("Listed in a known-exploited vulnerability catalog")
    if row.get("internet_exposed", 0) >= 1: reasons.append("Internet-facing asset")
    if row.get("cvss", 0) >= 9: reasons.append("Critical CVSS severity")
    if row.get("asset_criticality", 0) >= .8: reasons.append("High-criticality asset")
    if row.get("exploit_maturity", 0) >= .7: reasons.append("Mature or readily available exploit")
    if row.get("threat_confidence", 0) >= .8: reasons.append("High-confidence threat intelligence")
    if row.get("compensating_controls", 0) >= .7: reasons.append("Strong compensating controls reduce residual risk")
    if row.get("patch_available", 0) >= 1: reasons.append("Remediation patch is available")
    return reasons or ["No single dominant risk signal; review contextual evidence"]

def make_demo_training_data(n=1600, seed=42):
    """Synthetic data for wiring/demo only. Never represents production ground truth."""
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({
        "cvss": rng.uniform(0, 10, n),
        "kev": rng.binomial(1, .18, n),
        "exploit_maturity": rng.beta(1.8, 2.4, n),
        "internet_exposed": rng.binomial(1, .35, n),
        "asset_criticality": rng.beta(2.2, 1.8, n),
        "threat_confidence": rng.beta(2, 2, n),
        "business_impact": rng.beta(2, 1.8, n),
        "compensating_controls": rng.beta(2, 2, n),
        "age_days": rng.integers(0, 366, n),
        "patch_available": rng.binomial(1, .7, n)
    })
    f = engineer_features(d)
    scores = baseline_risk_score(f).to_numpy()
    # Add modest label noise to avoid pretending the score is a perfect oracle.
    noise = rng.normal(0, 7, n)
    y_score = np.clip(scores + noise, 0, 100)
    labels = np.where(y_score >= 75, "Critical",
             np.where(y_score >= 55, "High",
             np.where(y_score >= 30, "Medium", "Low")))
    return f, labels

def train_model(seed=42):
    from sklearn.model_selection import train_test_split
    X, y = make_demo_training_data(seed=seed)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=.25, random_state=seed, stratify=y
    )
    base = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("rf", RandomForestClassifier(
            n_estimators=350, max_depth=9, min_samples_leaf=4,
            class_weight="balanced", random_state=seed, n_jobs=-1
        ))
    ])
    base.fit(X_train, y_train)
    return base, X_test, y_test

def score_actions(raw_df: pd.DataFrame, model=None) -> pd.DataFrame:
    f = engineer_features(raw_df)
    out = raw_df.copy().reset_index(drop=True)
    out["risk_score"] = baseline_risk_score(f).values
    out["rule_priority"] = out["risk_score"].map(priority_from_score)
    if model is not None:
        probs = model.predict_proba(f)
        out["ml_priority"] = model.classes_[np.argmax(probs, axis=1)]
        out["ml_confidence"] = probs.max(axis=1).round(3)
        out["ml_uncertainty"] = (1 - probs.max(axis=1)).round(3)
    else:
        out["ml_priority"] = out["rule_priority"]
        out["ml_confidence"] = np.nan
        out["ml_uncertainty"] = np.nan
    out["reasons"] = [
        "; ".join(reason_codes(row)) for _, row in f.iterrows()
    ]
    out["recommended_action"] = out.apply(
        lambda r: "Expedite patch / mitigation" if r["risk_score"] >= 75
        else ("Schedule remediation and validate exposure" if r["risk_score"] >= 55
        else ("Investigate and monitor" if r["risk_score"] >= 30
        else "Track through routine hygiene")), axis=1
    )
    out["analyst_status"] = "Pending review"
    return out.sort_values(["risk_score", "ml_confidence"], ascending=[False, False]).reset_index(drop=True)
