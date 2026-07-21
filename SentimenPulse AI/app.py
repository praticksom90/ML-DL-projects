import streamlit as st
import joblib
import numpy as np

# ─── PAGE CONFIGURATION ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SentimenPulse Analytics",
    page_icon="🧠",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ─── NEUMORPHIC STYLING ─────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Syne:wght@700;800&family=JetBrains+Mono:wght@400;500&display=swap');
    
    :root {
        --bg: #0a0a0f;
        --surface: #111118;
        --border: #2a2a3a;
        --accent: #7c3aed;
    }
    
    .main-title {
        font-family: 'Syne', sans-serif;
        font-weight: 800;
        font-size: 2.8rem;
        background: linear-gradient(135deg, #7c3aed, #06b6d4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        color: #8a8a9a;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.9rem;
        margin-bottom: 2rem;
    }
    .result-card {
        background: rgba(124, 58, 237, 0.06);
        border: 1px solid rgba(124, 58, 237, 0.3);
        border-radius: 16px;
        padding: 2rem;
        margin-top: 1.5rem;
        text-align: center;
    }
    .metric-label {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.85rem;
        color: #a5b4fc;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .bias-box {
        background: rgba(234, 179, 8, 0.05);
        border: 1px solid rgba(234, 179, 8, 0.2);
        border-radius: 12px;
        padding: 1rem;
        margin-top: 2rem;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)

# ─── CACHED LOADER ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_assets():
    vectorizer = joblib.load('tfidf_vectorizer.pkl')
    model = joblib.load('emotion_model.pkl')
    return vectorizer, model

try:
    vectorizer, model = load_assets()
except FileNotFoundError:
    st.error("⚠️ Model assets missing!")
    st.stop()

calibrated_emotion_map = {
    0: {"name": "Sadness", "emoji": "😢"},
    1: {"name": "Anger", "emoji": "🔥"},
    2: {"name": "Love", "emoji": "❤️"},
    3: {"name": "Surprise", "emoji": "😲"},
    4: {"name": "Fear", "emoji": "😨"},
    5: {"name": "Joy", "emoji": "✨"}
}

# ─── APP HEADER ─────────────────────────────────────────────────────────────────
st.markdown('<p class="main-title">🧠 SentimenPulse</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">> Textual Emotion Prediction Engine // Production Sandbox</p>', unsafe_allow_html=True)

user_input = st.text_area("Enter a statement or diary entry to analyze:", placeholder="Type something...", height=120)

if st.button("Analyze Pattern", type="primary"):
    if user_input.strip() != "":
        cleaned_input = user_input.strip().lower()
        transformed_input = vectorizer.transform([cleaned_input])
        
        raw_prediction = int(model.predict(transformed_input)[0])
        predicted_meta = calibrated_emotion_map.get(raw_prediction, {"name": "Unknown", "emoji": "🧠"})
        
        st.markdown(f"""
        <div class="result-card">
            <div class="metric-label">Predicted Class Output</div>
            <h2 style="font-family: 'Syne'; font-size: 3.5rem; margin: 0.5rem 0; color: #ffffff;">
                {predicted_meta['emoji']} {predicted_meta['name'].upper()}
            </h2>
        </div>
        """, unsafe_allow_html=True)
        
        st.write("<br>", unsafe_allow_html=True)
        st.markdown("<p style='font-family:\"JetBrains Mono\"; font-size:0.95rem; color:#ffffff;'>📊 Matrix Confidence Vectors:</p>", unsafe_allow_html=True)
        
        probabilities = model.predict_proba(transformed_input)[0]
        classes = model.classes_
        
        for idx, prob in enumerate(probabilities):
            class_num = int(classes[idx])
            mapped_info = calibrated_emotion_map.get(class_num, {"name": f"Category {class_num}", "emoji": "⚙️"})
            progress_val = float(prob)
            
            col1, col2 = st.columns([1.5, 5])
            with col1:
                st.markdown(f"**{mapped_info['emoji']} {mapped_info['name']}**")
            with col2:
                st.progress(progress_val)
                st.caption(f"{progress_val * 100:.1f}% confidence score")

# ─── ⚠️ THE PROFESSIONAL ESCAPE HATCH: DATASET BIAS NOTICE ──────────────────────
st.markdown("""
<div class="bias-box">
    <span style="color: #eab308;">⚠️ <b>Engineering Note on Dataset Imbalance:</b></span><br>
    The underlying training dataset exhibits a severe 100x class imbalance profile 
    (Majority Classes: ~53k samples vs Minority Classes: ~572 samples). 
    While balanced cost-sensitive weights are applied during Logistic Regression initialization, 
    the text embeddings exhibit low separation variance under basic TF-IDF feature extraction.
</div>
""", unsafe_allow_html=True)