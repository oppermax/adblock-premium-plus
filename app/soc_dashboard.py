"""Fake SOC dashboard (Phase 5 delivery + feedback).

Run from the project root, after notebook 05 has produced the files in outputs/intel/:
    streamlit run app/soc_dashboard.py
"""

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.feedback import allowlist, load_feedback, record_feedback, retune_threshold  # noqa: E402
from src.intel_products import INTEL_DIR, PRODUCT_CARDS, read_jsonl  # noqa: E402

PDF_ID, TRK_ID = "domain2_pdf_malware", "domain1_tracker_radar"
SEV_ICON = {"high": "🔴", "medium": "🟠", "low": "🟡"}

st.set_page_config(page_title="adblock-premium-plus SOC", layout="wide")
st.title("adblock-premium-plus · Security Operations Dashboard")


def meta(domain_id):
    return json.loads((ROOT / "outputs" / "models" / domain_id / "selected_model_meta.json").read_text())


alerts = read_jsonl(INTEL_DIR / "pdf_alerts.jsonl")
trk_path = INTEL_DIR / "tracker_decisions.csv"
if not alerts or not trk_path.exists():
    st.error("No products found in outputs/intel/. Run notebooks/05_production_and_dissemination.ipynb first.")
    st.stop()
decisions = pd.read_csv(trk_path)
fb_all = load_feedback()

# ---------------- sidebar: feedback loop
with st.sidebar:
    st.header("Feedback loop")
    for dom, label in [(PDF_ID, "PDF malware"), (TRK_ID, "Trackers")]:
        fb, m = load_feedback(dom), meta(dom)
        st.subheader(label)
        st.write(f"Verdicts collected: **{len(fb)}** · current threshold **{m['threshold']}**")
        r = retune_threshold(fb, m["cost_fp"], m["cost_fn"], m["threshold"], min_items=10)
        st.caption(f"Suggested threshold: **{r['new']}** — {r['reason']}")
    st.divider()
    st.caption("Verdicts are stored in outputs/intel/feedback.csv")

tab_pdf, tab_trk = st.tabs(["📄 PDF malware alerts", "🌐 Tracker blocklist"])

# ---------------- PDF alerts
with tab_pdf:
    card = PRODUCT_CARDS[PDF_ID]
    st.caption(f"Consumer: {card['consumer']} · Level: {card['level']}")
    df = pd.DataFrame(alerts)
    reviewed = set(load_feedback(PDF_ID)["item_id"].astype(str))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Open alerts", int((~df["sha256"].isin(reviewed)).sum()))
    c2.metric("High", int((df["severity"] == "high").sum()))
    c3.metric("Medium", int((df["severity"] == "medium").sum()))
    c4.metric("Low", int((df["severity"] == "low").sum()))

    sev = st.multiselect("Severity", ["high", "medium", "low"], default=["medium", "low"])
    hide_done = st.checkbox("Hide reviewed alerts", value=True)
    view = df[df["severity"].isin(sev)]
    if hide_done:
        view = view[~view["sha256"].isin(reviewed)]
    st.write(f"Showing {min(len(view), 30)} of {len(view)} alerts")

    for a in view.head(30).to_dict("records"):
        with st.expander(f"{SEV_ICON[a['severity']]} {a['alert_id']} · {a['sha256'][:20]}… · score {a['score']}"):
            left, right = st.columns([3, 2])
            with left:
                st.markdown(f"**Confidence:** {a['confidence']}")
                st.markdown("**Why the model flagged it:**")
                st.table(pd.DataFrame(a["reasons"]))
                st.markdown(
                    "**MITRE ATT&CK:** " + ", ".join(f"`{t['id']}` {t['name']}" for t in a["attack_techniques"])
                )
                st.markdown(f"**Action:** {a['recommended_action']}")
            with right:
                st.markdown("**Known limitations**")
                for lim in a["limitations"]:
                    st.markdown(f"- {lim}")
                b1, b2 = st.columns(2)
                if b1.button("✅ Confirmed malicious", key=a["alert_id"] + "_tp"):
                    record_feedback(PDF_ID, a["sha256"], a["score"], 1)
                    st.rerun()
                if b2.button("❌ False alarm", key=a["alert_id"] + "_fp"):
                    record_feedback(PDF_ID, a["sha256"], a["score"], 0)
                    st.rerun()

# ---------------- Trackers
with tab_trk:
    card = PRODUCT_CARDS[TRK_ID]
    st.caption(f"Consumer: {card['consumer']} · Level: {card['level']}")
    allow = set(allowlist(load_feedback(TRK_ID)))
    blocked = decisions[decisions["block"] & ~decisions["domain"].isin(allow)]
    c1, c2, c3 = st.columns(3)
    c1.metric("Domains analysed", len(decisions))
    c2.metric("On blocklist", len(blocked))
    c3.metric("Allowlisted (site broken)", len(allow))

    query = st.text_input("Search a domain")
    view = blocked if not query else blocked[blocked["domain"].str.contains(query, case=False, regex=False)]
    st.dataframe(view.head(200), width="stretch", hide_index=True)

    def score_of(domain):
        return float(decisions.loc[decisions["domain"] == domain, "score"].iloc[0])

    reviewed = set(load_feedback(TRK_ID)["item_id"].astype(str))
    left, right = st.columns(2)

    # Review a blocked domain: both answers are possible (needed to re-tune the threshold)
    with left:
        st.subheader("Review a blocked domain")
        to_review = blocked[~blocked["domain"].isin(reviewed)]["domain"].head(500).tolist()
        dom = st.selectbox("Blocked domain", [""] + to_review, key="review_blocked")
        b1, b2 = st.columns(2)
        if dom and b1.button("✅ Confirmed tracker", key="trk_tp"):
            record_feedback(TRK_ID, dom, score_of(dom), 1, source="analyst_review")
            st.rerun()
        if dom and b2.button("❌ Breaks a site → allowlist", key="trk_fp"):
            record_feedback(TRK_ID, dom, score_of(dom), 0, source="user_report")
            st.rerun()
        st.caption("Allowlisted domains are skipped in the next blocklist (re-run notebook 05 to regenerate it).")

    # Audit a domain that was NOT blocked: the only way to discover trackers the model missed
    with right:
        st.subheader("Audit a non-blocked domain")
        not_blocked = decisions[~decisions["block"] & ~decisions["domain"].isin(reviewed)]
        dom2 = st.selectbox(
            "Domain the model let through", [""] + not_blocked["domain"].head(500).tolist(), key="audit"
        )
        b3, b4 = st.columns(2)
        if dom2 and b3.button("🚨 Missed tracker", key="trk_fn"):
            record_feedback(TRK_ID, dom2, score_of(dom2), 1, source="random_audit")
            st.rerun()
        if dom2 and b4.button("✅ Correctly allowed", key="trk_tn"):
            record_feedback(TRK_ID, dom2, score_of(dom2), 0, source="random_audit")
            st.rerun()

    bl = INTEL_DIR / "tracker_blocklist.txt"
    if bl.exists():
        st.download_button("Download blocklist (uBlock format)", bl.read_text(), file_name="tracker_blocklist.txt")
