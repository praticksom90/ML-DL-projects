import streamlit as st
import pandas as pd
import joblib
import numpy as np

# --- Page Configuration ---
st.set_page_config(
    page_title="Ford Valuation Dashboard", 
    page_icon="🚗", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom Styling ---
st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .metric-card {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        margin-bottom: 20px;
    }
    </style>
""", unsafe_allow_html=True)

# --- Asset Loading Optimization ---
@st.cache_resource
def load_artifacts():
    try:
        model = joblib.load("ford_price_model.pkl")
        scaler = joblib.load("ford_scaler.pkl")
        columns = joblib.load("ford_columns.pkl")
        return model, scaler, columns
    except Exception as e:
        st.error(f"Error loading model artifacts: {e}")
        return None, None, None

model, scaler, columns = load_artifacts()

# --- App Title & Header ---
st.title(" Ford Valuation Dashboard")
st.markdown("Predict market value and explore feature impacts using machine learning.")
st.write("---")

if model is not None:
    # --- Sidebar: Secondary Specifications ---
    with st.sidebar:
        st.header("⚙️ Specifications")
        
        transmission = st.selectbox(
            "Transmission Type",
            ["Automatic", "Manual", "Semi-Auto"],
            help="Select the vehicle's transmission configuration."
        )
        
        fuelType = st.selectbox(
            "Fuel Type",
            ["Diesel", "Electric", "Hybrid", "Other", "Petrol"]
        )
        
        engineSize = st.slider(
            "Engine Size (Liters)", 
            min_value=0.0, max_value=10.0, value=1.5, step=0.1,
            help="Total volume of the cylinders in the engine."
        )

    # --- Main Layout: Two Column Input Form ---
    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.subheader("📋 Primary Details")
        
        model_name = st.selectbox(
            "Car Model",
            [
                "B-MAX", "C-MAX", "EcoSport", "Edge", "Escort", "Fiesta", "Focus",
                "Fusion", "Galaxy", "Grand C-MAX", "Grand Tourneo Connect", "KA",
                "Ka+", "Kuga", "Mondeo", "Mustang", "Puma", "S-MAX", "Streetka",
                "Tourneo Connect", "Tourneo Custom", "Transit Tourneo"
            ]
        )
        
        year = st.slider("Manufacturing Year", 1996, 2023, 2018)
        mileage = st.number_input("Odometer Mileage (mi)", min_value=0, max_value=300000, value=30000, step=1000)

    with col2:
        st.subheader("📊 Efficiency & Taxation")
        
        tax = st.number_input("Annual Road Tax (£)", min_value=0, max_value=1000, value=150, step=10)
        mpg = st.slider("Fuel Efficiency (MPG)", min_value=0.0, max_value=250.0, value=45.0, step=0.5)

    st.write("---")

    # --- Live Metric Insights Layout ---
    calculated_age = max(1, 2026 - year)
    calculated_mileage_per_year = mileage / calculated_age

    m_col1, m_col2, m_col3 = st.columns(3)
    with m_col1:
        st.metric(label="Vehicle Age", value=f"{calculated_age} Years")
    with m_col2:
        st.metric(label="Estimated Annual Usage", value=f"{calculated_mileage_per_year:,.0f} mi/yr")
    with m_col3:
        efficiency_status = "High Efficiency" if mpg > 55 else "Standard Efficiency" if mpg > 35 else "High Consumption"
        st.metric(label="Efficiency Profile", value=efficiency_status)

    st.write("---")

    # --- Prediction Execution Trigger ---
    if st.button("🔮 Calculate Estimated Market Value", use_container_width=True):
        with st.spinner("Processing technical configurations..."):
            
            # 1. Structure Initial Dataframe
            input_df = pd.DataFrame([{
                "year": year,
                "mileage": mileage,
                "tax": tax,
                "mpg": mpg,
                "engineSize": engineSize,
                "model": model_name,
                "transmission": transmission,
                "fuelType": fuelType
            }])

            # 2. Replicate Custom Feature Engineering
            input_df["car_age"] = calculated_age
            input_df["mileage_per_year"] = calculated_mileage_per_year
            input_df["tax_per_engine"] = input_df["tax"] / (input_df["engineSize"] + 0.1)

            # 3. Categorical Encodings
            input_df = pd.get_dummies(
                input_df,
                columns=["model", "transmission", "fuelType"],
                drop_first=True
            )

            # 4. Feature Space Alignment with training columns
            input_df = input_df.reindex(columns=columns, fill_value=0)

            # 5. Continuous Variable Transformation
            num_cols = [
                "year", "mileage", "tax", "mpg", "engineSize",
                "car_age", "mileage_per_year", "tax_per_engine"
            ]
            input_df[num_cols] = scaler.transform(input_df[num_cols])

            # 6. Model Valuation Evaluation
            prediction = model.predict(input_df)[0]
            
            # Boundary protection against massive outlier inputs causing sub-zero returns
            final_price = max(0, prediction)

            st.balloons()
            
            st.markdown("### 🎯 Valuation Result")
            res_col1, res_col2 = st.columns([1.5, 1])
            
            with res_col1:
                st.success(f"### Estimated Price: **£{final_price:,.2f}**")
                st.caption("Note: This valuation is an approximation computed via Random Forest analysis against historical trends.")
            
            with res_col2:
                if mileage > 80000:
                    st.info("💡 High mileage significantly influences this asset's valuation bracket.")
                elif year > 2020:
                    st.info("⭐ Premium applied due to low vehicle age and modern specifications.")

            # --- Technical Inspections Expander ---
            with st.expander("🛠️ View Scaled Features & Model Inputs"):
                st.dataframe(input_df)
else:
    st.warning("⚠️ Application failed to initialize. Please ensure model binary assets reside in the correct path.")