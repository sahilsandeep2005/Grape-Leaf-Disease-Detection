import streamlit as st
from PIL import Image
import numpy as np
import tensorflow as tf
import pandas as pd
import time

st.set_page_config(
    page_title="Grape Leaf Disease Detector",
    page_icon="🍇",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
/* App background */
.stApp {
    background: linear-gradient(135deg, #0f172a 0%, #111827 35%, #1e293b 100%);
    color: #f8fafc;
}

/* Main container spacing */
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}

/* Glassmorphism cards */
.glass-card {
    background: rgba(255, 255, 255, 0.12);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 20px;
    padding: 1.2rem 1.2rem;
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    box-shadow: 0 8px 30px rgba(0,0,0,0.25);
    margin-bottom: 1rem;
}

/* Header title */
.hero-title {
    font-size: 2.2rem;
    font-weight: 800;
    color: #f8fafc;
    margin-bottom: 0.25rem;
    letter-spacing: 0.3px;
}

.hero-subtitle {
    font-size: 1rem;
    color: #e2e8f0;
    margin-bottom: 0;
}

/* Highlight text */
.highlight {
    color: #22c55e;
    font-weight: 700;
}

/* Prediction badge */
.badge {
    display: inline-block;
    padding: 0.45rem 0.9rem;
    border-radius: 999px;
    font-weight: 700;
    font-size: 0.9rem;
    margin-top: 0.4rem;
}

.badge-danger {
    background: rgba(239, 68, 68, 0.18);
    color: #fecaca;
    border: 1px solid rgba(239, 68, 68, 0.35);
}

.badge-success {
    background: rgba(34, 197, 94, 0.16);
    color: #bbf7d0;
    border: 1px solid rgba(34, 197, 94, 0.35);
}

/* Metric card look */
.metric-card {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.09);
    border-radius: 16px;
    padding: 1rem;
    text-align: center;
}

/* Small labels */
.small-label {
    color: #cbd5e1;
    font-size: 0.88rem;
}

/* Divider glow */
hr {
    border: none;
    height: 1px;
    background: linear-gradient(to right, transparent, rgba(255,255,255,0.35), transparent);
    margin: 1rem 0;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: rgba(255,255,255,0.04);
    border: 1px dashed rgba(255,255,255,0.25);
    border-radius: 16px;
    padding: 0.8rem;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(90deg, #22c55e, #16a34a);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 0.55rem 1rem;
    font-weight: 700;
    box-shadow: 0 6px 20px rgba(34, 197, 94, 0.35);
}
.stButton > button:hover {
    transform: translateY(-1px);
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a 0%, #111827 100%) !important;
    border-right: 1px solid rgba(255,255,255,0.08) !important;
}

/* sidebar text */
section[data-testid="stSidebar"] * {
    color: #e5e7eb !important;
    opacity: 1 !important;
}

/* Headings brighter */
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] h4 {
    color: #f8fafc !important;
}

/* Markdown text / labels / bullet lists */
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] li,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] div {
    color: #cbd5e1 !important;
    opacity: 1 !important;
}

/* File uploader text */
section[data-testid="stSidebar"] [data-testid="stFileUploader"] label,
section[data-testid="stSidebar"] [data-testid="stFileUploader"] small {
    color: #e2e8f0 !important;
}

/* Code blocks in sidebar */
section[data-testid="stSidebar"] pre,
section[data-testid="stSidebar"] code {
    color: #f8fafc !important;
    background: rgba(255,255,255,0.08) !important;
    border-radius: 10px !important;
}

section[data-testid="stSidebar"] [data-testid="stAlert"] * {
    color: #f8fafc !important;
}

/* Divider */
section[data-testid="stSidebar"] hr {
    background: rgba(255,255,255,0.18) !important;
}
            
/* Metric card label  */
[data-testid="stMetricLabel"] {
    color: #e2e8f0 !important;
    opacity: 1 !important;
    font-weight: 600 !important;
}
[data-testid="stMetricLabel"] * {
    color: #e2e8f0 !important;
    opacity: 1 !important;
}

[data-testid="stMetricValue"] {
    color: #f8fafc !important;
    opacity: 1 !important;
    font-weight: 800 !important;
}
[data-testid="stMetricValue"] * {
    color: #f8fafc !important;
    opacity: 1 !important;
}

[data-testid="stMetricDelta"] {
    color: #cbd5e1 !important;
    opacity: 1 !important;
}
[data-testid="stMetricDelta"] * {
    opacity: 1 !important;
}

/* Hide default footer */
footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)



@st.cache_resource
def load_model():
    return tf.keras.models.load_model("mobile.keras")

model = load_model()

classes = [
    'Grape_Black_rot',
    'Grape_Esca_(Black_Measles)',
    'Grape_Leaf_blight_(Isariopsis_Leaf_Spot)',
    'Grape_Healthy'
]

friendly_names = {
    'Grape_Black_rot': "Black Rot",
    'Grape_Esca_(Black_Measles)': "Esca (Black Measles)",
    'Grape_Leaf_blight_(Isariopsis_Leaf_Spot)': "Leaf Blight (Isariopsis Leaf Spot)",
    'Grape_Healthy': "Healthy Leaf"
}

disease_info = {
    "Black Rot": {
        "symptoms": "Dark brown circular spots on leaves, lesions may enlarge and merge.",
        "action": "Remove infected leaves, improve air circulation, avoid overhead watering, and consult local fungicide guidelines."
    },
    "Esca (Black Measles)": {
        "symptoms": "Interveinal yellowing/browning, tiger-stripe patterns, weakened vine health.",
        "action": "Prune affected wood, sanitize tools, monitor vine stress, and seek vineyard expert advice."
    },
    "Leaf Blight (Isariopsis Leaf Spot)": {
        "symptoms": "Angular brown spots and drying patches, often spreads under humid conditions.",
        "action": "Remove infected foliage, reduce humidity, maintain spacing, and use recommended treatment if needed."
    },
    "Healthy Leaf": {
        "symptoms": "Leaf appears normal without visible disease symptoms.",
        "action": "Maintain good irrigation, balanced nutrition, and periodic monitoring."
    }
}

def preprocess(img: Image.Image):
    img = img.convert("RGB")  # Ensures 3 channels
    img = img.resize((227, 227))
    img_array = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(img_array, axis=0)

with st.sidebar:
    st.markdown("## 🍇 Grape Health AI")
    st.markdown(
        """
        Detect grape leaf diseases using your trained deep learning model.

        ### ✅ Supported classes
        - Black Rot
        - Esca (Black Measles)
        - Leaf Blight
        - Healthy

        ### 📸 Best image tips
        - Use clear leaf image
        - Good lighting
        - Single leaf focus
        - Avoid blur
        """
    )
    st.markdown("---")

st.markdown("""
<div class="glass-card">
    <div class="hero-title">🍇 Grape Leaf Disease Detector</div>
    <p class="hero-subtitle">
        Upload a grape leaf image and let the model detect possible diseases with confidence scores and class-wise probabilities.
    </p>
</div>
""", unsafe_allow_html=True)

# Upload card
st.markdown(
    '<p style="color:#f8fafc; font-size:1.05rem; font-weight:600; margin-bottom:0.35rem;">📤 Upload a grape leaf image</p>',
    unsafe_allow_html=True
)
uploaded = st.file_uploader(
    "Upload a grape leaf image",
    type=["jpg", "jpeg", "png"],
    label_visibility="collapsed"
)

st.markdown(
    '<p style="color:#f8fafc; font-size:1.05rem; font-weight:600; margin-top:0.8rem; margin-bottom:0.35rem;">📷 Or take a photo (optional)</p>',
    unsafe_allow_html=True
)
camera_img = st.camera_input(
    "Or take a photo (optional)",
    label_visibility="collapsed"
)

# Choose source
img_source = None
if camera_img is not None:
    img_source = camera_img
elif uploaded is not None:
    img_source = uploaded

if img_source is None:
    st.markdown("""
    <div class="glass-card">
        <p class="hero-subtitle">👈 Upload or capture an image to start detection.</p>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

image = Image.open(img_source).convert("RGB")

col1, col2 = st.columns([1.05, 1.25], gap="large")

with col1:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("### 🖼️ Uploaded Leaf Image")
    st.image(image, use_container_width=True)
    st.caption("Tip: Crop the image around the leaf for best results.")
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("### 🔬 Analysis Result")

    with st.spinner("Analyzing the image..."):
        processed_image = preprocess(image)
        time.sleep(0.5)
        prediction = model.predict(processed_image, verbose=0)[0]

    class_idx = int(np.argmax(prediction))
    confidence = float(np.max(prediction))
    raw_label = classes[class_idx]
    pred_label = friendly_names.get(raw_label, raw_label)

    is_healthy = "Healthy" in pred_label
    badge_class = "badge-success" if is_healthy else "badge-danger"

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="small-label">Predicted Class</div>
            <div style="font-size:1.35rem; font-weight:800; margin-top:0.35rem;">{pred_label}</div>
            <div class="badge {badge_class}">{'✅ Healthy' if is_healthy else '⚠️ Disease Detected'}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("<br>", unsafe_allow_html=True)

    m1, m2 = st.columns(2)
    with m1:
        st.metric("🎯 Confidence", f"{confidence*100:.2f}%")
    with m2:
        st.metric("🏷️ Class Index", f"{class_idx}")

    st.markdown("#### Confidence Level")
    st.progress(min(max(int(confidence * 100), 0), 100))
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<div class="glass-card">', unsafe_allow_html=True)
st.markdown("### 📊 Class-wise Probability Distribution")

prob_df = pd.DataFrame({
    "Class": [friendly_names[c] for c in classes],
    "Probability (%)": [float(p * 100) for p in prediction]
}).sort_values("Probability (%)", ascending=False)

st.bar_chart(prob_df.set_index("Class"))
st.dataframe(
    prob_df.style.format({"Probability (%)": "{:.2f}"}),
    use_container_width=True,
    hide_index=True
)
st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<div class="glass-card">', unsafe_allow_html=True)
st.markdown("### 🩺 Leaf Health Insights & Next Steps")

info = disease_info.get(pred_label, {
    "symptoms": "No detailed description available.",
    "action": "Please consult an expert for further evaluation."
})

colA, colB = st.columns(2, gap="large")
with colA:
    st.markdown("#### 🔍 Likely Symptoms")
    st.write(info["symptoms"])

with colB:
    st.markdown("#### ✅ Suggested Action")
    st.write(info["action"])

st.warning("⚠️ This tool is for screening/educational use. For agricultural decisions, verify with a plant pathology expert or local extension service.")
st.markdown('</div>', unsafe_allow_html=True)

if is_healthy and confidence > 0.90:
    st.balloons()