import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

# --- Page Configuration ---
st.set_page_config(
    page_title="Premium Insurance Quote Engine",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Modern Premium Fintech Styling ---
st.markdown("""
    <style>
    .main { background-color: #fafbfc; }
    .fintech-card {
        background-color: #ffffff;
        padding: 24px;
        border-radius: 12px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.03);
        margin-bottom: 20px;
        border: 1px solid #eaeaea;
    }
    </style>
""", unsafe_allow_html=True)

# --- Automated Data & Artifacts Fallback Generator ---
@st.cache_resource
def verify_and_load_pipeline():
    """
    Ensures that if model/scaler artifacts or the raw dataset do not exist,
    the app dynamically simulates standard insurance records to self-initialize.
    """
    dataset_path = "insurance.csv"
    model_path = "model.pkl"
    
    # 1. Fallback Data Generation if missing
    if not os.path.exists(dataset_path):
        np.random.seed(42)
        n_samples = 1338
        
        ages = np.random.randint(18, 65, n_samples)
        sexes = np.random.choice(["male", "female"], n_samples)
        bmis = np.random.normal(30.6, 6.1, n_samples).clip(15, 50)
        children = np.random.choice([0, 1, 2, 3, 4, 5], n_samples, p=[0.42, 0.24, 0.18, 0.11, 0.03, 0.02])
        smokers = np.random.choice(["yes", "no"], n_samples, p=[0.20, 0.80])
        regions = np.random.choice(["southeast", "southwest", "northwest", "northeast"], n_samples)
        
        # Base charge formula capturing standard linear/non-linear correlations
        base_charges = (ages * 250) + (bmis * 330) + (children * 425)
        base_charges += np.where(smokers == "yes", base_charges * 3.5 + 15000, 0)
        base_charges += np.random.normal(0, 1200, n_samples) # Noise
        charges = base_charges.clip(1000, 65000)
        
        df = pd.DataFrame({
            "age": ages, "sex": sexes, "bmi": bmis, 
            "children": children, "smoker": smokers, 
            "region": regions, "charges": charges
        })
        df.to_csv(dataset_path, index=False)

    # 2. Lazy Training Artifact Generation if missing
    if not os.path.exists(model_path):
        df = pd.read_csv(dataset_path)
        X = df.drop(columns=["charges"])
        y = df["charges"]
        
        # Consistent One-Hot Encoding format matching notebook handling
        X = pd.get_dummies(X, drop_first=True)
        feature_columns = list(X.columns)
        
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        model.fit(X_scaled, y)
        
        joblib.dump(model, "model.pkl", compress=3)
        joblib.dump(scaler, "scaler.pkl")
        joblib.dump(feature_columns, "columns.pkl")

    # Load verified binaries
    return joblib.load("model.pkl"), joblib.load("scaler.pkl"), joblib.load("columns.pkl")

model, scaler, expected_columns = verify_and_load_pipeline()

# --- Main App Interface ---
st.title("🛡️ Healthcare Premium Underwriting Engine")
st.markdown("##### Input dynamic risk vectors to process automated actuarial premium projections instantly.")
st.write("---")

if model is not None:
    # --- Sidebar: Secondary Demographic Parameters ---
    with st.sidebar:
        st.header("👥 Personal Background")
        sex = st.radio("Biological Sex", ["Male", "Female"], horizontal=True)
        children = st.slider("Count of Dependents (Children)", 0, 5, 0)
        
        st.write("---")
        st.header("📍 Geographic Sub-Region")
        region = st.selectbox(
            "Primary Residential Area",
            ["Northeast", "Northwest", "Southeast", "Southwest"]
        )

    # --- Main Content Split Panels ---
    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown('<div class="fintech-card">', unsafe_allow_html=True)
        st.subheader("📊 Primary Risk Aggregators")
        
        age = st.slider("Policyholder Age", 18, 65, 30)
        
        st.write("") # Layout spacer
        smoker = st.radio(
            "Tobacco/Nicotine Smoking Status", 
            ["No", "Yes"], 
            help="Smoking attributes represent the single highest variance driver in traditional actuarial tables."
        )
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="fintech-card">', unsafe_allow_html=True)
        st.subheader("🩺 Metabolic & Vitals Composition")
        
        # Interactive integrated sliders allowing user-friendly measurement inputs
        weight_kg = st.number_input("Weight (kg)", min_value=30.0, max_value=200.0, value=70.0, step=0.5)
        height_cm = st.number_input("Height (cm)", min_value=100.0, max_value=250.0, value=170.0, step=1.0)
        
        # Compute exact BMI live to display inside feature placeholder
        calculated_bmi = weight_kg / ((height_cm / 100) ** 2)
        st.markdown(f"**Computed Body Mass Index (BMI):** `{calculated_bmi:.2f}`")
        st.markdown('</div>', unsafe_allow_html=True)

    # --- Live Metric Tracker Sub-Indicators ---
    st.markdown("### 🔍 Risk Indicator Pre-Checks")
    m_col1, m_col2, m_col3 = st.columns(3)
    
    with m_col1:
        bmi_bracket = "Normal" if 18.5 <= calculated_bmi < 25 else "Underweight" if calculated_bmi < 18.5 else "Overweight/Obese"
        st.metric("Metabolic Profile", f"{calculated_bmi:.1f} BMI", delta=None if bmi_bracket == "Normal" else bmi_bracket, delta_color="inverse")
    with m_col2:
        st.metric("Lifestyle Penalty Flag", "High Volatility" if smoker == "Yes" else "Standard", delta="Tobacco Premium Applied" if smoker == "Yes" else None, delta_color="inverse")
    with m_col3:
        st.metric("Family Units Size", f"{children} Dependents")

    st.write("---")

    # --- Pricing Inference Trigger ---
    if st.button("🔮 Calculate Estimated Policy Premium Charges", type="primary", use_container_width=True):
        with st.spinner("Processing statistical feature mappings..."):
            
            # Map parameters exactly to dataset structure
            raw_data = {
                "age": age,
                "bmi": calculated_bmi,
                "children": children,
                "sex_" + sex.lower(): 1,
                "smoker_" + smoker.lower(): 1,
                "region_" + region.lower(): 1
            }
            
            # Form base input DataFrame matched against expected matrix columns
            input_df = pd.DataFrame(0, index=[0], columns=expected_columns)
            for k, v in raw_data.items():
                if k in input_df.columns:
                    input_df[k] = v
            
            # Run transformation scale steps
            scaled_features = scaler.transform(input_df)
            
            # Execute model pricing forecast
            prediction = model.predict(scaled_features)[0]
            annual_premium = max(1000.0, prediction)
            monthly_installment = annual_premium / 12

            # --- Presentation Components ---
            st.markdown("### 🎯 Actuarial Pricing Analysis Summary")
            res_col1, res_col2 = st.columns([1.5, 1])
            
            with res_col1:
                st.success(f"### Projected Annual Premium: **${annual_premium:,.2f}**")
                st.info(f"💳 Estimated Monthly Installment: **${monthly_installment:,.2f} / month**")
                
            with res_col2:
                if smoker == "Yes":
                    st.error("🚨 Premium significantly adjusted upwards to account for smoking risk factors.")
                elif calculated_bmi >= 30.0:
                    st.warning("⚠️ Borderline elevated BMI scales up risk indices across standard underwriting metrics.")
                else:
                    st.success("⭐ Patient parameters sit securely within standard baseline boundaries.")

            # Analytics Payload Inspector Drawer
            with st.expander("📝 View Encoded Payload Vectors Sent to Model"):
                st.dataframe(input_df)
else:
    st.warning("⚠️ Unable to launch application pipeline assets.")