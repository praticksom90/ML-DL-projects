import streamlit as st
import pickle
import pandas as pd

# --- Page Configuration ---
st.set_page_config(
    page_title="AI Smart Health Kiosk", 
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- Clean Custom CSS Styling ---
st.markdown("""
    <style>
    .main { background-color: #fafbfc; }
    .kiosk-card {
        background-color: #ffffff;
        padding: 24px;
        border-radius: 12px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.04);
        margin-bottom: 20px;
        border: 1px solid #eaeaea;
    }
    </style>
""", unsafe_allow_html=True)

# --- Optimized Model Loader ---
@st.cache_resource
def load_model():
    try:
        with open('health_model.pkl', 'rb') as f:
            model = pickle.load(f)
        return model
    except FileNotFoundError:
        return None

# --- Main Application ---
def main():
    # Header Section
    st.title("🏥 AI Smart Health Kiosk")
    st.markdown("##### Touch or input your vitals below for an instantaneous automated health risk triage assessment.")
    st.write("---")
    
    # --- Live Metric Tracker (Pre-Assessment Feedback) ---
    st.markdown("### 📊 Real-Time Vital Signs Status")
    
    # Setup layout split for inputs
    col1, col2 = st.columns(2, gap="large")
    
    with col1:
        st.markdown('<div class="kiosk-card">', unsafe_allow_html=True)
        st.subheader("📋 Demographic & Physical Factors")
        
        age = st.slider(
            "Patient Age (Years)", 
            min_value=1, max_value=120, value=25,
            help="Input current age for baseline metabolic categorization."
        )
        
        temperature = st.number_input(
            "Core Body Temperature (°F)", 
            min_value=95.0, max_value=106.0, value=98.6, step=0.1,
            help="Standard physiological baseline range sits around 97.0°F - 99.0°F."
        )
        
        heart_rate = st.number_input(
            "Resting Heart Rate (BPM)", 
            min_value=40, max_value=200, value=75, step=1,
            help="Standard resting baseline range sits between 60 - 100 beats per minute."
        )
        st.markdown('</div>', unsafe_allow_html=True)
        
    with col2:
        st.markdown('<div class="kiosk-card">', unsafe_allow_html=True)
        st.subheader("🩺 Oxygenation & Symptoms")
        
        spo2 = st.slider(
            "Blood Oxygen Saturation (SpO2 %)", 
            min_value=70, max_value=100, value=98,
            help="Standard healthy arterial oxygenation levels sit between 95% - 100%."
        )
        
        st.write("") # Spacing alignment
        
        num_symptoms = st.number_input(
            "Count of Co-occurring Symptoms", 
            min_value=0, max_value=10, value=0, step=1,
            help="Specify total concurrent secondary symptoms currently experienced (e.g., cough, headache, fatigue)."
        )
        st.markdown('</div>', unsafe_allow_html=True)

    # --- Live Flag Calculations ---
    m_col1, m_col2, m_col3 = st.columns(3)
    with m_col1:
        temp_status = "Normal" if 97.0 <= temperature <= 99.1 else "Fever / Abnormal"
        st.metric("Temperature Profile", f"{temperature} °F", delta=None if temp_status == "Normal" else "Atypical")
    with m_col2:
        hr_status = "Normal" if 60 <= heart_rate <= 100 else "Bradycardia" if heart_rate < 60 else "Tachycardia"
        st.metric("Pulse Assessment", f"{heart_rate} BPM", delta=None if hr_status == "Normal" else hr_status, delta_color="inverse")
    with m_col3:
        spo2_status = "Healthy" if spo2 >= 95 else "Hypoxia Warning"
        st.metric("Oxygen Level", f"{spo2} %", delta=None if spo2_status == "Healthy" else "Low Saturation", delta_color="inverse")

    st.write("---")
    
    # --- Prediction Execution Trigger ---
    if st.button("🔮 Run Smart Kiosk Diagnostic Analysis", type="primary", use_container_width=True):
        model = load_model()
        
        if model is not None:
            with st.spinner("Processing physiological multi-vectors..."):
                
                # Align input vectors with model schema
                input_data = pd.DataFrame({
                    'age': [age],
                    'temperature': [temperature],
                    'heart_rate': [heart_rate],
                    'spo2': [spo2],
                    'num_symptoms': [num_symptoms]
                })
                
                prediction = model.predict(input_data)[0]
                prediction = str(prediction).upper().strip()
                
                st.subheader("📊 Kiosk Automated Screening Result")
                
                # --- Multi-Tier Response Components ---
                if prediction == "LOW":
                    st.success("### 🟢 RISK PROFILE: LOW")
                    st.markdown("""
                    **System Diagnostic Report:** Your recorded vital baselines match completely normal physiological boundaries. No active abnormalities flags triggered.
                    
                    * **Preventative Directives:**
                        * Maintain standard continuous personal hydration targets.
                        * Ensure balanced, consistent lifestyle monitoring and physical routines.
                    """)
                    
                elif prediction == "MODERATE":
                    st.warning("### 🟡 RISK PROFILE: MODERATE")
                    st.markdown("""
                    **System Diagnostic Report:** Borderline indicators or early acute changes identified. Vitals demonstrate out-of-bounds variations requiring observation.
                    
                    * **Clinical Precautionary Directives:**
                        * Initiate localized monitoring log intervals for symptoms over the next 24 hours.
                        * Minimize extraneous physical overexertion or fatigue exposure.
                        * Consider consulting a medical professional if symptom counts escalate.
                    """)
                    
                else:  # HIGH
                    st.error("### 🔴 RISK PROFILE: CRITICAL / HIGH")
                    st.markdown("""
                    **System Diagnostic Report:** Severe clinical parameter divergence identified. Multiple vital sign indexes point to accelerated systematic distress.
                    
                    * **Immediate Action Directives:**
                        * **Seek immediate professional evaluation or emergency care access.**
                        * Do not remain isolated; communicate your present location and state to family or healthcare staff.
                        * Avoid any supplementary physical stresses.
                    """)
                
                # Entered metrics data summaries inside clean UI drawer
                with st.expander("📝 View Raw Diagnostic Input Payload"):
                    st.dataframe(input_data)
        else:
            st.error("❌ App Error: 'health_model.pkl' could not be resolved or found. Please verify asset directory placement.")

    # Footer Section
    st.write("---")
    st.caption("⚠️ **Disclaimers:** This interface serves strictly as an initial AI statistical screening utility and does not constitute formal medical diagnosis.")
    st.caption("💡 Always cross-reference systematic indications with professional therapeutic observations from human experts.")

if __name__ == "__main__":
    main()