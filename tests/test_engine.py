import pandas as pd
from engine import engineer_features, baseline_risk_score, priority_from_score, score_actions

def test_score_bounds():
    df = pd.DataFrame([{"cvss": 10, "kev": 1, "internet_exposed": 1,
                        "asset_criticality": 1, "threat_confidence": 1,
                        "business_impact": 1, "exploit_maturity": 1,
                        "compensating_controls": 0, "age_days": 365,
                        "patch_available": 1}])
    f = engineer_features(df)
    score = baseline_risk_score(f).iloc[0]
    assert 0 <= score <= 100
    assert priority_from_score(score) == "Critical"

def test_missing_fields_are_handled():
    f = engineer_features(pd.DataFrame([{"cvss": 5}]))
    assert len(f.columns) == 10
    assert f.isna().sum().sum() == 0
