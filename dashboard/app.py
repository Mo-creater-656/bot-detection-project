import streamlit as st
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

st.set_page_config(page_title="Bot Detection Dashboard", layout="wide")

# ---------- Load data ----------
@st.cache_data
def load_data():
    trust_df = pd.read_csv("data/trust_scores.csv")
    unified_df = pd.read_csv("data/unified_feature_matrix.csv")
    shap_df = pd.read_csv("data/shap_top_features.csv")
    merged = trust_df.merge(unified_df, on="user_id")
    return trust_df, unified_df, shap_df, merged

trust_df, unified_df, shap_df, merged = load_data()

TIER_COLOR = {"Legitimate": "#02C39A", "Suspicious": "#D98E04", "Malicious": "#C1443C"}

# ---------- Header ----------
st.title("🛡️ Multi-Dimensional Bot Detection Dashboard")
st.caption("Behavioral, Linguistic, Interaction & Metadata signals fused into a single, explainable Trust Score.")

# ---------- Top stat cards ----------
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Accounts", f"{len(trust_df):,}")
col2.metric("Legitimate", f"{(trust_df['tier'] == 'Legitimate').sum():,}")
col3.metric("Suspicious", f"{(trust_df['tier'] == 'Suspicious').sum():,}")
col4.metric("Malicious", f"{(trust_df['tier'] == 'Malicious').sum():,}")

st.divider()

# ---------- Tier distribution + SHAP side by side ----------
left, right = st.columns(2)

with left:
    st.subheader("Trust Tier Distribution")
    tier_counts = trust_df['tier'].value_counts().reindex(["Legitimate", "Suspicious", "Malicious"])
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(tier_counts.index, tier_counts.values,
           color=[TIER_COLOR[t] for t in tier_counts.index])
    ax.set_ylabel("Number of users")
    for i, v in enumerate(tier_counts.values):
        ax.text(i, v + 20, str(v), ha='center', fontweight='bold')
    st.pyplot(fig)

with right:
    st.subheader("Top Features Driving Predictions (SHAP)")
    shap_sorted = shap_df.sort_values("mean_abs_shap_value")
    fig2, ax2 = plt.subplots(figsize=(5, 4))
    ax2.barh(shap_sorted['feature'], shap_sorted['mean_abs_shap_value'], color="#028090")
    ax2.set_xlabel("Mean |SHAP value|")
    st.pyplot(fig2)

st.divider()

# ---------- Single profile lookup ----------
st.subheader("🔍 Look Up a Profile")
user_ids = trust_df['user_id'].tolist()
selected_user = st.selectbox("Select a user_id", user_ids)

if selected_user:
    row = merged[merged['user_id'] == selected_user].iloc[0]
    score = row['trust_score']
    tier = row['tier']

    c1, c2 = st.columns([1, 2])
    with c1:
        st.metric("Trust Score", f"{score:.3f}")
        st.markdown(
            f"<span style='background-color:{TIER_COLOR[tier]};color:white;"
            f"padding:6px 14px;border-radius:20px;font-weight:bold;'>{tier}</span>",
            unsafe_allow_html=True
        )

    with c2:
        st.markdown("**Why this score?** (top contributing signals)")
        explain_feats = ["account_age_days", "posts_per_day", "scam_keyword_count",
                          "metadata_score", "follower_following_ratio"]
        for feat in explain_feats:
            if feat in row:
                st.write(f"- **{feat}**: {row[feat]:.3f}" if isinstance(row[feat], float) else f"- **{feat}**: {row[feat]}")

st.divider()

# ---------- Full table (filterable) ----------
st.subheader("📋 All Accounts")
tier_filter = st.multiselect("Filter by tier", ["Legitimate", "Suspicious", "Malicious"],
                              default=["Legitimate", "Suspicious", "Malicious"])
filtered = trust_df[trust_df['tier'].isin(tier_filter)]
st.dataframe(filtered.sort_values("trust_score"), use_container_width=True, height=350)