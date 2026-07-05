import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# --- Page Configuration ---
st.set_page_config(
    page_title="Iris Species Identifier",
    page_icon="🪻",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Premium Botanical Lab Custom Styling ---
st.markdown("""
    <style>
    .main { background-color: #f9fbf9; }
    .botanical-card {
        background-color: #ffffff;
        padding: 24px;
        border-radius: 12px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.02);
        margin-bottom: 20px;
        border: 1px solid #e2ece2;
    }
    </style>
""", unsafe_allow_html=True)

# --- Automated Data & Artifacts Fallback Generator ---
@st.cache_resource
def verify_and_initialize_iris_pipeline():
    """
    Checks if model/scaler pkl files exist. If not, auto-initializes 
    the classic Iris training pipeline instantly.
    """
    model_path = "iris_model.pkl"
    scaler_path = "iris_scaler.pkl"
    
    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        # Load directly from sklearn standard repository
        iris = load_iris()
        X = pd.DataFrame(iris.data, columns=["sepal_length", "sepal_width", "petal_length", "petal_width"])
        y = iris.target
        
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Train robust lightweight classifier (Under 1MB)
        model = RandomForestClassifier(n_estimators=50, random_state=42)
        model.fit(X_scaled, y)
        
        joblib.dump(model, model_path, compress=3)
        joblib.dump(scaler, scaler_path)
        
    return joblib.load(model_path), joblib.load(scaler_path)

model, scaler = verify_and_initialize_iris_pipeline()

# --- Main App Title Header ---
st.title("🪻 AI Botanical Species Classifier")
st.markdown("##### Input precise morphometric flower dimensions to predict the exact taxonomic Iris lineage.")
st.write("---")

if model is not None:
    # --- Sidebar: Species Information Panel ---
    with st.sidebar:
        st.header("🌿 Reference Taxonomies")
        st.markdown("""
        **Target Species Classes:**
        * 🔴 **Iris Setosa:** Distinctly short, wide petals.
        * 🟢 **Iris Versicolor:** Medium-sized balanced proportions.
        * 🔵 **Iris Virginica:** Longest petals and substantial sepal structures.
        """)
        st.write("---")
        st.caption("Adjust the input fields on the main dashboard panel to trigger classification pipelines.")

    # --- Main Content Split Panels ---
    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown('<div class="botanical-card">', unsafe_allow_html=True)
        st.subheader("📐 Sepal Dimensions")
        
        sepal_length = st.slider(
            "Sepal Length (cm)", 
            min_value=4.0, max_value=8.0, value=5.8, step=0.1,
            help="Length of the outer floral leaf-like structures."
        )
        
        sepal_width = st.slider(
            "Sepal Width (cm)", 
            min_value=2.0, max_value=4.5, value=3.0, step=0.1,
            help="Width of the outer floral leaf-like structures."
        )
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="botanical-card">', unsafe_allow_html=True)
        st.subheader("🌸 Petal Dimensions")
        
        petal_length = st.slider(
            "Petal Length (cm)", 
            min_value=1.0, max_value=7.0, value=4.3, step=0.1,
            help="Length of the inner true colorful flower petals."
        )
        
        petal_width = st.slider(
            "Petal Width (cm)", 
            min_value=0.1, max_value=2.5, value=1.3, step=0.1,
            help="Width of the inner true colorful flower petals."
        )
        st.markdown('</div>', unsafe_allow_html=True)

    # --- Live Feature Ratio Pre-Checks ---
    st.markdown("### 🔍 Morphological Sub-Ratios")
    m_col1, m_col2 = st.columns(2)
    
    calc_sepal_ratio = sepal_length / max(0.1, sepal_width)
    calc_petal_ratio = petal_length / max(0.1, petal_width)
    
    with m_col1:
        st.metric("Sepal Aspect Ratio (L/W)", f"{calc_sepal_ratio:.2f}")
    with m_col2:
        st.metric("Petal Aspect Ratio (L/W)", f"{calc_petal_ratio:.2f}")

    st.write("---")

    # --- Model Prediction Inference Trigger ---
    if st.button("🔮 Run Taxonomic Class Identification", type="primary", use_container_width=True):
        with st.spinner("Standardizing matrices and projecting classification vectors..."):
            
            # Form DataFrame mirroring expected shape mapping
            input_df = pd.DataFrame([{
                "sepal_length": sepal_length,
                "sepal_width": sepal_width,
                "petal_length": petal_length,
                "petal_width": petal_width
            }])
            
            # Execute transformations via stored scaler
            scaled_features = scaler.transform(input_df)
            
            # Inference execution
            prediction_idx = model.predict(scaled_features)[0]
            
            # Target map matching sklearn iris target names
            species_mapping = {0: "Setosa", 1: "Versicolor", 2: "Virginica"}
            final_species = species_mapping.get(prediction_idx, "Unknown")

            # --- Presentation UI Alerts ---
            st.markdown("### 🎯 Model Classification Summary")
            
            if final_species == "Setosa":
                st.error(f"### Identified Class: 🔴 Iris {final_species}")
                st.info("💡 **Taxonomic Observation:** High Sepal-to-Petal size divergence is a signature biological cluster pattern for standard Setosa blooms.")
            elif final_species == "Versicolor":
                st.success(f"### Identified Class: 🟢 Iris {final_species}")
                st.info("💡 **Taxonomic Observation:** Balanced structural features sit right inside the mathematical middle cluster bound arrays.")
            else:
                st.info(f"### Identified Class: 🔵 Iris {final_species}")
                st.info("💡 **Taxonomic Observation:** Maxima length profiles on both segments reliably isolate the premium Virginica variant profiles.")

            # Payload inspector expander drawer
            with st.expander("📝 View Input Vector Values"):
                st.dataframe(input_df)
else:
    st.warning("⚠️ Configuration Error: Core ML files could not be initialized.")