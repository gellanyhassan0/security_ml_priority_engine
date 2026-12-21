# Cybersecurity ML Priority Engine

https://security-ml-priority-enginee.streamlit.app/

A runnable Python + Streamlit prototype for ranking vulnerability and security-response actions.

## What it does

- Accepts normalized vulnerability / alert records as CSV.
- Engineers bounded features.
- Calculates a transparent 0–100 baseline risk score.
- Trains a Random Forest priority classifier.
- Produces priority classes, confidence proxy, reason codes, and recommended next actions.
- Provides a Streamlit analyst dashboard with CSV export and human review fields.

**Safety:** This is decision support only. It does not execute patches, block IPs, isolate endpoints, or make changes to production systems.

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
python train.py
streamlit run app.py
```

The dashboard works without a pre-trained artifact; it trains a demo model at startup if `priority_model.joblib` is absent.

## Deploy to Streamlit Community Cloud

Deploy this repository from [Streamlit Community Cloud](https://share.streamlit.io/):

1. Sign in with GitHub and choose **Create app**.
2. Select `gellanyhassan0/security_ml_priority_engine`, branch `main`, and `app.py`.
3. Choose **Deploy**. Community Cloud installs dependencies from `requirements.txt`.

The repository must be pushed to GitHub before Cloud can deploy it. The app uses synthetic demonstration training data if `priority_model.joblib` is absent.

## Input schema and feature engineering

| Field | Scale | Meaning |
|---|---:|---|
| cvss | 0–10 | CVSS base score |
| kev | 0/1 | Listed in known-exploited catalog |
| exploit_maturity | 0–1 | Evidence/maturity of exploit availability |
| internet_exposed | 0/1 | Asset is externally reachable |
| asset_criticality | 0–1 | Business/service criticality |
| threat_confidence | 0–1 | Confidence in associated threat intel |
| business_impact | 0–1 | Potential operational / financial impact |
| compensating_controls | 0–1 | Strength of controls that reduce residual risk |
| age_days | 0–365 | Finding age |
| patch_available | 0/1 | Remediation patch or vendor fix exists |

Missing fields are defaulted to zero in this prototype. For production, missing/unknown should be represented explicitly and handled with a documented policy; zero must not silently mean “safe.”

## Scoring

The baseline score is a weighted, interpretable score from 0 to 100. KEV status, exploit maturity, exposure, asset criticality, threat confidence, and business impact contribute positively. Compensating controls reduce residual risk. Patch availability modestly increases actionability; it does not reduce the underlying risk.

Priority bands:
- Critical: >=75
- High: 55–74.9
- Medium: 30–54.9
- Low: <30

Weights and thresholds are starting assumptions. A security governance group should approve and tune them against its risk appetite and response SLAs.

## Machine learning

`train.py` creates a Random Forest classifier using **synthetic demonstration data** generated from the baseline score with added noise. This validates plumbing and provides a runnable example, but it is not a trained production cybersecurity model.

For deployment:
1. Collect historical findings with analyst-approved priority labels and timestamps.
2. Define the target label consistently (e.g. urgency tier or action-within-SLA).
3. Prevent leakage: only use information available at decision time.
4. Split by time and, where possible, by asset / business unit.
5. Compare against the rules baseline and simple models.
6. Calibrate probabilities and validate them on a later time period.
7. Monitor precision/recall by class, especially Critical/High recall, false-negative rate, calibration, and drift.

## Explainability

- Reason codes explain major individual risk signals.
- Random Forest feature importance is a global model explanation, not a causal explanation or a per-record attribution.
- For production, add SHAP or another validated local explanation method and retain feature values, model version, score, and analyst override rationale in an immutable audit record.

## Evaluation plan

Use:
- Critical/High recall and false-negative rate as safety-sensitive measures.
- Precision and analyst workload / alert volume to measure operational burden.
- Macro-F1 and per-class confusion matrix for overall class performance.
- PR-AUC for rare urgent events.
- Brier score / calibration curves if probabilities are used.
- Time-based holdout, drift checks, and subgroup evaluation across asset classes.

Do not deploy based only on accuracy. Define acceptance thresholds with security operations and risk owners.

## Suggested production architecture

Collectors / connectors -> message queue -> normalized finding store -> feature service -> risk rules + versioned ML model -> analyst queue -> approved SOAR integration.

Use RBAC, encryption, secrets management, model registry, versioned feature definitions, audit logs, retention controls, and a rollback path. Keep automated containment disabled until separately tested and explicitly approved.

## Files

- `engine.py`: feature engineering, score, training, ranking.
- `app.py`: Streamlit dashboard.
- `train.py`: model training and report.
- `evaluate.py`: evaluation example.
- `data/sample_findings.csv`: sample input.
