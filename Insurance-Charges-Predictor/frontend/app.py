import streamlit as st
import requests
import json

# ── Config ───────────────────────────────────────────────────────────────────
API_BASE = "http://localhost:8000"

st.set_page_config(
    page_title="Insurance Charges Predictor",
    page_icon="🏥",
    layout="wide",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.4rem;
        font-weight: 700;
        color: #1f4e79;
        text-align: center;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .result-box {
        background: linear-gradient(135deg, #1f4e79, #2e75b6);
        color: white;
        border-radius: 12px;
        padding: 2rem;
        text-align: center;
    }
    .result-amount {
        font-size: 3rem;
        font-weight: 800;
    }
    .risk-badge {
        display: inline-block;
        padding: 0.3rem 1.2rem;
        border-radius: 20px;
        font-weight: 600;
        font-size: 1.1rem;
        margin-top: 0.8rem;
    }
    .risk-Low        { background: #28a745; color: white; }
    .risk-Medium     { background: #ffc107; color: #333; }
    .risk-High       { background: #fd7e14; color: white; }
    .risk-Very\ High { background: #dc3545; color: white; }
    .metric-card {
        background: #f8f9fa;
        border-left: 4px solid #2e75b6;
        border-radius: 6px;
        padding: 0.8rem 1rem;
        margin-bottom: 0.6rem;
    }
</style>
""", unsafe_allow_html=True)


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<p class="main-header">🏥 Insurance Charges Predictor</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Estimate your annual medical insurance cost using a Linear Regression model</p>', unsafe_allow_html=True)


# ── Sidebar — Model Info ──────────────────────────────────────────────────────
with st.sidebar:
    st.header("📊 Model Information")
    try:
        resp = requests.get(f"{API_BASE}/health", timeout=5)
        if resp.status_code == 200:
            info = resp.json()
            st.success("✅ API Connected")
            st.metric("Model R² Score", f"{info['r2_score']:.4f}")
            st.markdown("**Features used:**")
            for f in info["features"]:
                st.markdown(f"• `{f}`")
        else:
            st.error("API returned an error")
    except Exception:
        st.error("❌ Cannot reach API. Make sure FastAPI is running on port 8000.")
        st.code("uvicorn backend.main:app --reload", language="bash")

    st.divider()
    st.markdown("**Risk Level Guide**")
    st.markdown("🟢 **Low** — < $8,000")
    st.markdown("🟡 **Medium** — $8,000 – $20,000")
    st.markdown("🟠 **High** — $20,000 – $40,000")
    st.markdown("🔴 **Very High** — > $40,000")


# ── Main Form ─────────────────────────────────────────────────────────────────
col_form, col_result = st.columns([1, 1], gap="large")

with col_form:
    st.subheader("Enter Patient Details")

    age = st.slider("🎂 Age", min_value=18, max_value=100, value=35, step=1)

    sex = st.radio("⚥ Sex", ["Male", "Female"], horizontal=True)
    is_female = 1 if sex == "Female" else 0

    bmi = st.number_input("⚖️ BMI (Body Mass Index)", min_value=10.0, max_value=60.0,
                          value=27.5, step=0.1, format="%.1f")

    # BMI interpretation hint
    if bmi < 18.5:
        st.caption("🔵 Underweight")
    elif bmi < 25:
        st.caption("🟢 Normal weight")
    elif bmi < 30:
        st.caption("🟡 Overweight")
    else:
        st.caption("🔴 Obese (BMI ≥ 30)")

    children = st.selectbox("👶 Number of Dependent Children", options=list(range(0, 11)), index=0)

    smoker = st.radio("🚬 Smoking Status", ["Non-Smoker", "Smoker"], horizontal=True)
    is_smoker = 1 if smoker == "Smoker" else 0

    region = st.selectbox("🌍 Region", ["Other (NW / SW / NE)", "Southeast"])
    region_southeast = 1 if region == "Southeast" else 0

    st.divider()
    predict_btn = st.button("🔮 Predict Insurance Charges", type="primary", use_container_width=True)


# ── Prediction Result ─────────────────────────────────────────────────────────
with col_result:
    st.subheader("Prediction Result")

    if predict_btn:
        payload = {
            "age": age,
            "is_female": is_female,
            "bmi": round(bmi, 2),
            "children": children,
            "is_smoker": is_smoker,
            "region_southeast": region_southeast,
        }

        with st.spinner("Calculating..."):
            try:
                r = requests.post(f"{API_BASE}/predict", json=payload, timeout=10)
                if r.status_code == 200:
                    data = r.json()
                    charge = data["predicted_charges"]
                    risk   = data["risk_level"]

                    # Result card
                    st.markdown(f"""
                    <div class="result-box">
                        <div style="font-size:1rem;opacity:0.85">Estimated Annual Insurance Cost</div>
                        <div class="result-amount">${charge:,.0f}</div>
                        <div>
                            <span class="risk-badge risk-{risk}">{risk} Risk</span>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    st.markdown("#### 📋 Input Summary")
                    summary_items = {
                        "Age": age,
                        "Sex": sex,
                        "BMI": f"{bmi:.1f}",
                        "Children": children,
                        "Smoker": smoker,
                        "Region": region,
                    }
                    for label, val in summary_items.items():
                        st.markdown(
                            f'<div class="metric-card"><b>{label}:</b> {val}</div>',
                            unsafe_allow_html=True,
                        )

                    st.caption(f"Model R² = {data['model_r2']:.4f}")

                else:
                    st.error(f"Prediction failed (HTTP {r.status_code}): {r.text}")

            except requests.exceptions.ConnectionError:
                st.error("Cannot connect to API. Is the FastAPI server running?")
            except Exception as e:
                st.error(f"Unexpected error: {e}")

    else:
        st.info("👈 Fill in the form and click **Predict** to see the estimated charges.")
        st.markdown("""
        **How it works:**
        1. Fill in your personal health details on the left
        2. Click the **Predict** button
        3. The app sends your data to a FastAPI backend
        4. A Linear Regression model returns the estimated annual charges
        """)
