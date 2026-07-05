import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --- Page Configuration ---
st.set_page_config(
    page_title="California Housing Valuation Kiosk",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Modern Custom UI Styling ---
st.markdown("""
    <style>
    .main { background-color: #fcfcfc; }
    .kiosk-card {
        background-color: #ffffff;
        padding: 22px;
        border-radius: 12px;
        box-shadow: 0 4px 10px rgba(0,0,0,0.03);
        margin-bottom: 18px;
        border: 1px solid #ededed;
    }
    </style>
""", unsafe_allow_html=True)

# --- Optimized Pipeline & Model Loader ---
@st.cache_resource
def load_assets():
    try:
        model = joblib.load("model.pkl")
        pipeline = joblib.load("pipeline.pkl")
        return model, pipeline
    except Exception as e:
        st.error(f"Error loading backend binaries: {e}")
        return None, None

model, pipeline = load_assets()

# --- Header Section ---
st.title("🏠 California Real Estate Valuation Engine")
st.markdown("##### Adjust geographical markers and neighborhood parameters to simulate automated housing market price projections.")
st.write("---")

if model is not None and pipeline is not None:
    
    # --- Sidebar: Location Parameters & Map Preview ---
    with st.sidebar:
        st.header("📍 Geographic Coordinates")
        st.caption("Drag sliders or input exact regional tracking markers.")
        
        # Lat/Long bounds mapped around California geographic center extremes
        latitude = st.slider("Latitude", min_value=32.5, max_value=42.5, value=37.8, step=0.01)
        longitude = st.slider("Longitude", min_value=-124.5, max_value=-114.0, value=-122.2, step=0.01)
        
        st.write("---")
        # Live interactive localized map preview directly inside the sidebar
        st.markdown("**Target Coordinates Map**")
        map_df = pd.DataFrame({'lat': [latitude], 'lon': [longitude]})
        st.map(map_df, zoom=5, use_container_width=True)

    # --- Main Content Split Panels ---
    col1, col2 = st.columns(2, gap="large")
    
    with col1:
        st.markdown('<div class="kiosk-card">', unsafe_allow_html=True)
        st.subheader("📊 Socioeconomic Metrics")
        
        # Median income comes scaled down by 10,000s in the original dataset schema
        median_income = st.number_input(
            "Block Median Income (Units of $10k)", 
            min_value=0.5, max_value=15.0, value=3.8, step=0.1,
            help="E.g., 3.8 equals a $38,000 median block income framework."
        )
        
        housing_median_age = st.slider(
            "Median Block Structure Age", 
            min_value=1, max_value=52, value=28,
            help="The median age of housing structures across the localized cluster block."
        )
        
        ocean_proximity = st.selectbox(
            "Ocean Boundary Proximity Category",
            ["<1H OCEAN", "INLAND", "ISLAND", "NEAR BAY", "NEAR OCEAN"],
            help="Select spatial proximity grouping relative to maritime coastlines."
        )
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="kiosk-card">', unsafe_allow_html=True)
        st.subheader("🏘️ Structural & Capacity Vectors")
        
        population = st.number_input("Total Block Cohort Population", min_value=3, max_value=35000, value=1400, step=50)
        households = st.number_input("Total Local Operating Households", min_value=1, max_value=6000, value=500, step=10)
        
        st.write("") # Design spacing alignment
        
        total_rooms = st.number_input("Gross Count of Rooms in Block", min_value=2, max_value=40000, value=2600, step=100)
        total_bedrooms = st.number_input("Gross Count of Bedrooms in Block", min_value=1, max_value=6500, value=530, step=20)
        st.markdown('</div>', unsafe_allow_html=True)

    # --- Pre-computation Verification Ratios ---
    st.markdown("### 🔍 Computed Cluster Structural Density Checks")
    m_col1, m_col2, m_col3 = st.columns(3)
    
    calc_rooms_per_household = total_rooms / max(1, households)
    calc_bedrooms_per_room = total_bedrooms / max(1, total_rooms)
    calc_population_per_household = population / max(1, households)
    
    with m_col1:
        st.metric("Avg Rooms per House", f"{calc_rooms_per_household:.2f}")
    with m_col2:
        st.metric("Bedrooms to Rooms Ratio", f"{calc_bedrooms_per_room:.2f}", 
                  delta="Atypical High" if calc_bedrooms_per_room > 0.4 else None, delta_color="inverse")
    with m_col3:
        st.metric("Avg Household Occupancy Size", f"{calc_population_per_household:.1f} pax")

    st.write("---")

    # --- Prediction Execution Trigger ---
    if st.button("🔮 Evaluate Estimated Median Cluster Value", type="primary", use_container_width=True):
        with st.spinner("Transforming input features through target processing transformer pipeline..."):
            
            # 1. Map current state exactly matching training row structures 
            input_df = pd.DataFrame([{
                "longitude": longitude,
                "latitude": latitude,
                "housing_median_age": float(housing_median_age),
                "total_rooms": float(total_rooms),
                "total_bedrooms": float(total_bedrooms),
                "population": float(population),
                "households": float(households),
                "median_income": float(median_income),
                "ocean_proximity": ocean_proximity
            }])
            
            # 2. Run features through the pre-fit sklearn pipeline (Imputer + Scaler + OHE)
            try:
                prepared_features = pipeline.transform(input_df)
                
                # 3. Predict via Random Forest
                prediction = model.predict(prepared_features)[0]
                
                # Outlier protection logic handling extreme synthetic input vectors
                final_valuation = max(15000.0, prediction)
                
                st.markdown("### 🎯 Model Evaluation Result")
                res_col1, res_col2 = st.columns([1.5, 1])
                
                with res_col1:
                    st.success(f"### Projected Median House Value: **${final_valuation:,.2f}**")
                    st.caption("Projection processed based on California regional spatial metrics from historical census patterns.")
                    
                with res_col2:
                    if ocean_proximity in ["NEAR BAY", "NEAR OCEAN", "<1H OCEAN"] and median_income > 6.0:
                        st.info("⭐ Premium structural value applied automatically due to coastal proximity combined with higher local income indexes.")
                    elif ocean_proximity == "INLAND":
                        st.warning("📉 Inland localization baseline traditionally scales back absolute valuation thresholds relative to coastal brackets.")
                        
                # Raw output view drawer
                with st.expander("🛠️ View Parsed Pipeline Tracking Payload"):
                    st.dataframe(input_df)
                    
            except Exception as eval_err:
                st.error(f"Execution error running array pipelines: {eval_err}")
else:
    st.warning("⚠️ Critical configuration missing: Please verify that serialized 'model.pkl' and 'pipeline.pkl' files are placed correctly within the parent execution folder.")