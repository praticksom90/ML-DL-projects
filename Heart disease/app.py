import streamlit as st
import pandas as pd
import joblib

# --- Page Configuration ---
st.set_page_config(
    page_title="Cardiovascular Risk Assessment",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom Styling ---
st.markdown("""
    <style>
    .main { background-color: #fcfcfc; }
    .metric-container {
        background-color: #ffffff;
        padding: 20px;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
        border-left: 5px solid #2471a3;
    }
    </style>
""", unsafe_allow_html=True)

# --- Dynamic Resource Loading ---
@st.cache_resource
def load_medical_models():
    try:
        model = joblib.load("knn_heart_model.pkl")
        scaler = joblib.load("heart_scaler.pkl")
        expected_columns = joblib.load("heart_columns.pkl")
        return model, scaler, expected_columns
    except Exception as e:
        st.error(f"Error loading diagnostic pipeline assets: {e}")
        return None, None, None

model, scaler, expected_columns = load_medical_models()

# --- Header ---
st.title("❤️ Clinical Heart Disease Risk Calculator")
st.markdown("Enter patient physiological metrics and clinical test results below to evaluate cardiac health risks.")
st.write("---")

if model is not None:
    # --- Sidebar: Demographics & Lifestyle ---
    with st.sidebar:
        st.header("👤 Patient Profile")
        age = st.slider("Age", 18, 100, 40, help="Patient's current age in years.")
        sex = st.radio("Biological Sex", ["M", "F"], horizontal=True)
        
        st.write("---")
        st.header("🏃‍♂️ Clinical Exercise Factors")
        exercise_angina = st.selectbox(
            "Exercise-Induced Angina", 
            ["N", "Y"],
            help="Does the patient experience chest pain during exercise?"
        )
        oldpeak = st.slider(
            "Oldpeak (ST Depression)", 
            0.0, 6.0, 1.0, 
            step=0.1,
            help="ST depression induced by exercise relative to rest."
        )

    # --- Main Content Split: Vitals vs Diagnostics ---
    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.subheader("🩸 Patient Vitals")
        resting_bp = st.number_input(
            "Resting Blood Pressure (mm Hg)", 
            min_value=80, max_value=200, value=120, step=1
        )
        cholesterol = st.number_input(
            "Serum Cholesterol (mg/dL)", 
            min_value=100, max_value=600, value=200, step=1
        )
        fasting_bs = st.selectbox(
            "Fasting Blood Sugar > 120 mg/dL", 
            [0, 1], 
            format_func=lambda x: "Yes (True)" if x == 1 else "No (False)"
        )

    with col2:
        st.subheader("📊 Diagnostic Electrocardiogram")
        chest_pain = st.selectbox(
            "Chest Pain Type", 
            ["ASY", "ATA", "NAP", "TA"],
            help="ASY: Asymptomatic, ATA: Atypical Angina, NAP: Non-Anginal Pain, TA: Typical Angina"
        )
        resting_ecg = st.selectbox(
            "Resting ECG Results", 
            ["Normal", "ST", "LVH"],
            help="ST: ST-T wave abnormality, LVH: Left ventricular hypertrophy"
        )
        st_slope = st.selectbox(
            "Peak Exercise ST Segment Slope", 
            ["Up", "Flat", "Down"]
        )

    st.write("---")

    # --- Prediction Button & Pipeline Logic ---
    if st.button("🔍 Run Diagnostic Risk Assessment", use_container_width=True):
        with st.spinner("Processing clinical features..."):
            
            # 1. Initialize empty base DataFrame template mapping to model structure
            input_df = pd.DataFrame(0, index=[0], columns=expected_columns)
            
            # 2. Assign continuous metrics
            input_df['Age'] = age
            input_df['RestingBP'] = resting_bp
            input_df['Cholesterol'] = cholesterol
            input_df['FastingBS'] = fasting_bs
            input_df['Oldpeak'] = oldpeak
            
            # 3. Dynamic binary flag mapping
            for col in [f'Sex_{sex}', f'ChestPainType_{chest_pain}', f'RestingECG_{resting_ecg}', f'ExerciseAngina_{exercise_angina}', f'ST_Slope_{st_slope}']:
                if col in input_df.columns:
                    input_df[col] = 1

            # 4. Standardize inputs via training scaler
            scaled_input = scaler.transform(input_df)

            # 5. Execute ML model prediction
            prediction = model.predict(scaled_input)[0]

            # --- Multi-Tier Risk Evaluation Logic ---
            st.markdown("### 📋 Diagnostic Assessment Outcome")
            
            if prediction == 1:
                st.error("### ⚠️ Recommendation: High Risk of Heart Disease Detected")
                st.markdown(
                    """> **Clinical Advisory Notice:** The input physiological parameters closely align with historical indicators of structural cardiac conditions. Consider coordinating comprehensive medical profiling with a qualified physician."""
                )
            else:
                # Dynamic Borderline Conditions Rule checking for Medium Risk tiering
                is_borderline_bp = resting_bp >= 140
                is_borderline_chol = cholesterol >= 240
                is_borderline_ecg = resting_ecg in ["ST", "LVH"]
                is_high_oldpeak = oldpeak >= 2.0

                if is_borderline_bp or is_borderline_chol or is_borderline_ecg or is_high_oldpeak:
                    st.warning("### 🟨 Recommendation: Medium (Borderline) Risk Profile Detected")
                    st.markdown("""> **Clinical Observation:** While the core model classifies this tracking baseline as lower overall critical risk, specific vital sub-indicators (such as elevated blood pressure, borderline cholesterol spikes, or abnormal ECG readings) fall outside optimal ranges. Monitoring and lifestyle adjustments are advised.""")
                    
                    # Small contextual sub-alerts showing exactly what triggered the medium risk
                    st.write("**Risk contributors identified:**")
                    if is_borderline_bp: st.caption("• Elevated resting blood pressure (≥ 140 mm Hg)")
                    if is_borderline_chol: st.caption("• Elevated cholesterol levels (≥ 240 mg/dL)")
                    if is_borderline_ecg: st.caption(f"• Non-baseline resting ECG results ({resting_ecg})")
                    if is_high_oldpeak: st.caption("• Higher ST Depression measurements (≥ 2.0)")
                else:
                    st.success("### ✅ Recommendation: Low Risk of Heart Disease Detected")
                    st.markdown(
                        """> **Patient Metric Notice:** The submitted diagnostics sit securely within normal ranges. Encourage continuous standard preventive lifestyle choices."""
                    )

            # --- Technical Inspections Expander ---
            with st.expander("🔬 Technical Assessment Metrics (View Model Input)"):
                st.dataframe(input_df)
else:
    st.warning("⚠️ Critical Configuration Missing: Check that 'knn_heart_model.pkl', 'heart_scaler.pkl', and 'heart_columns.pkl' exist in the app directory.")