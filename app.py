import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from engine import score_actions, train_model, FEATURES, WEIGHTS

st.set_page_config(page_title="Security ML Priority Engine", page_icon="🛡️", layout="wide")
st.title("🛡️ Cybersecurity ML Priority Engine")
st.caption("Risk-based action ranking • Explainable ML • Human-in-the-loop review")

@st.cache_resource
def get_model():
    path = Path("priority_model.joblib")
    if path.exists():
        model = joblib.load(path)
    else:
        model = train_model()[0]
    model.named_steps["rf"].set_params(n_jobs=1)
    return model

model = get_model()

@st.cache_data(show_spinner=False)
def get_scored_data(data, _model):
    return score_actions(data, _model)

demo = pd.DataFrame([
    {"action_id":"VULN-001","asset":"Internet-facing VPN gateway","finding":"Known exploited edge-device vulnerability","cvss":9.8,"kev":1,"exploit_maturity":0.95,"internet_exposed":1,"asset_criticality":0.95,"threat_confidence":0.95,"business_impact":0.95,"compensating_controls":0.15,"age_days":18,"patch_available":1},
    {"action_id":"VULN-002","asset":"Payment application","finding":"Critical library vulnerability","cvss":9.1,"kev":0,"exploit_maturity":0.65,"internet_exposed":1,"asset_criticality":1.0,"threat_confidence":0.72,"business_impact":0.95,"compensating_controls":0.25,"age_days":40,"patch_available":1},
    {"action_id":"ALERT-003","asset":"Employee workstation","finding":"Suspicious PowerShell execution","cvss":6.2,"kev":0,"exploit_maturity":0.45,"internet_exposed":0,"asset_criticality":0.45,"threat_confidence":0.82,"business_impact":0.5,"compensating_controls":0.55,"age_days":1,"patch_available":0},
    {"action_id":"VULN-004","asset":"Internal test server","finding":"Moderate outdated package","cvss":5.4,"kev":0,"exploit_maturity":0.15,"internet_exposed":0,"asset_criticality":0.25,"threat_confidence":0.3,"business_impact":0.25,"compensating_controls":0.8,"age_days":120,"patch_available":1},
])
if "data" not in st.session_state:
    st.session_state.data = demo.copy()

with st.sidebar:
    st.header("Data controls")
    uploaded = st.file_uploader("Upload findings CSV", type=["csv"])
    if uploaded:
        try:
            st.session_state.data = pd.read_csv(uploaded)
            st.success("CSV loaded")
        except Exception as e:
            st.error(f"Could not read CSV: {e}")
    if st.button("Restore demo data"):
        st.session_state.data = demo.copy()
    st.caption("Required feature columns are listed in the README. Missing fields receive conservative defaults; verify before use.")

raw = st.session_state.data.copy()
scored = get_scored_data(raw, model)

c1,c2,c3,c4 = st.columns(4)
c1.metric("Findings / actions", len(scored))
c2.metric("Critical", int((scored.risk_score >= 75).sum()))
c3.metric("High", int(((scored.risk_score >= 55)&(scored.risk_score < 75)).sum()))
c4.metric("Mean risk score", f"{scored.risk_score.mean():.1f}/100")

st.subheader("Prioritized action queue")
show_cols = [c for c in ["action_id","asset","finding","risk_score","rule_priority","ml_priority","ml_confidence","recommended_action","analyst_status"] if c in scored]
st.dataframe(scored[show_cols], use_container_width=True, hide_index=True)

left,right = st.columns([1.15,1])
with left:
    st.subheader("Inspect an action")
    options = scored["action_id"].astype(str).tolist() if "action_id" in scored else [str(i) for i in scored.index]
    selected = st.selectbox("Select finding", options)
    row = scored.iloc[options.index(selected)]
    st.markdown(f"**Asset:** {row.get('asset','Unknown')}")
    st.markdown(f"**Finding:** {row.get('finding','Unknown')}")
    st.metric("Transparent risk score", f"{row['risk_score']}/100", str(row["rule_priority"]))
    st.markdown("**Why it was ranked this way**")
    for reason in str(row["reasons"]).split("; "):
        st.write("• " + reason)
    st.info(str(row["recommended_action"]))
with right:
    st.subheader("Model explanation")
    rf = model.named_steps["rf"] if hasattr(model, "named_steps") else None
    if rf is not None:
        imp = pd.Series(rf.feature_importances_, index=FEATURES).sort_values()
        st.bar_chart(imp)
        st.caption("Global feature importance from synthetic demo training; not a per-record causal explanation.")
    st.write("ML priority:", row.get("ml_priority","N/A"))
    st.write("Model confidence:", row.get("ml_confidence","N/A"))
    st.write("Uncertainty proxy:", row.get("ml_uncertainty","N/A"))

st.subheader("Human-in-the-loop decision")
status_options = ["Pending review","Approved","Deferred","Rejected","Escalated"]
current = str(row.get("analyst_status","Pending review"))
new_status = st.selectbox("Analyst decision", status_options, index=status_options.index(current) if current in status_options else 0)
note = st.text_input("Analyst rationale / feedback", key="feedback_"+str(selected))
if st.button("Save analyst decision"):
    idx = options.index(selected)
    st.session_state.data.loc[st.session_state.data.index[idx], "analyst_status"] = new_status
    st.success("Decision saved in this dashboard session. Export to persist it.")
    st.session_state.data.loc[st.session_state.data.index[idx], "analyst_feedback"] = note

csv = scored.to_csv(index=False).encode("utf-8")
st.download_button("Download ranked action queue (CSV)", csv, "security_priority_queue.csv", "text/csv")
st.caption("Decision support only. No automatic blocking, patching, isolation, or other production action is performed.")
