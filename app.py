"""
app.py – Movie & Product Review Sentiment Classifier

High-end, modern, polished UI for real-time sentiment analysis.
Adheres strictly to project requirements with premium SaaS-grade styling:
- Sleek modern layout
- Auto-sync sample reviews
- Gradient buttons & glowing sentiment cards
- Dynamic confidence meter
"""

import os
import streamlit as st
import joblib

# ── Page Configuration ────────────────────────────────────────────────
st.set_page_config(
    page_title="SentimentAI – Review Classifier",
    page_icon="🎬",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ── Load Model Pipeline ──────────────────────────────────────────────
MODEL_PATH = os.path.join("models", "best_model.joblib")


@st.cache_resource
def load_trained_model():
    if not os.path.exists(MODEL_PATH):
        st.error(f"Model file '{MODEL_PATH}' not found. Please run 'python train.py' first.")
        st.stop()
    return joblib.load(MODEL_PATH)


pipeline = load_trained_model()

# ── Premium Custom Styling (Works seamlessly in Dark & Light modes) ───
st.markdown("""
<style>
    /* Google Font */
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    /* Header Container */
    .hero-container {
        text-align: center;
        padding: 1.8rem 1rem 1rem 1rem;
        margin-bottom: 1.5rem;
    }
    .hero-badge {
        display: inline-block;
        padding: 5px 14px;
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.15), rgba(168, 85, 247, 0.15));
        border: 1px solid rgba(168, 85, 247, 0.35);
        border-radius: 30px;
        font-size: 0.82rem;
        font-weight: 700;
        letter-spacing: 0.8px;
        text-transform: uppercase;
        color: #a855f7;
        margin-bottom: 0.8rem;
    }
    .hero-title {
        font-size: 2.5rem;
        font-weight: 800;
        letter-spacing: -0.5px;
        margin: 0;
        background: linear-gradient(135deg, #6366f1 0%, #a855f7 50%, #ec4899 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-subtitle {
        color: #94a3b8;
        font-size: 1.05rem;
        margin-top: 0.4rem;
        font-weight: 400;
    }
    
    /* Input Styling */
    .stTextArea textarea {
        border-radius: 14px !important;
        border: 1.5px solid rgba(148, 163, 184, 0.25) !important;
        padding: 14px !important;
        font-size: 1rem !important;
        transition: all 0.25s ease !important;
    }
    .stTextArea textarea:focus {
        border-color: #a855f7 !important;
        box-shadow: 0 0 0 3px rgba(168, 85, 247, 0.2) !important;
    }
    
    /* Primary Action Button */
    div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #6366f1 0%, #a855f7 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 12px 24px !important;
        font-weight: 600 !important;
        font-size: 1.02rem !important;
        box-shadow: 0 4px 15px rgba(99, 102, 241, 0.35) !important;
        transition: all 0.25s ease !important;
    }
    div.stButton > button[kind="primary"]:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(99, 102, 241, 0.5) !important;
    }
    
    /* Secondary Clear Button */
    div.stButton > button[kind="secondary"] {
        border-radius: 12px !important;
        border: 1.5px solid rgba(148, 163, 184, 0.3) !important;
        padding: 12px 24px !important;
        font-weight: 600 !important;
        font-size: 1.02rem !important;
        transition: all 0.25s ease !important;
    }
    div.stButton > button[kind="secondary"]:hover {
        background: rgba(148, 163, 184, 0.1) !important;
        transform: translateY(-2px) !important;
    }
    
    /* Result Cards */
    .card-positive {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.12) 0%, rgba(5, 150, 105, 0.2) 100%);
        border: 1.5px solid #10b981;
        border-radius: 16px;
        padding: 1.6rem 1.4rem;
        text-align: center;
        margin-top: 1.5rem;
        box-shadow: 0 8px 24px rgba(16, 185, 129, 0.15);
        animation: fadeIn 0.4s ease;
    }
    .card-negative {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.12) 0%, rgba(220, 38, 38, 0.2) 100%);
        border: 1.5px solid #ef4444;
        border-radius: 16px;
        padding: 1.6rem 1.4rem;
        text-align: center;
        margin-top: 1.5rem;
        box-shadow: 0 8px 24px rgba(239, 68, 68, 0.15);
        animation: fadeIn 0.4s ease;
    }
    .result-badge {
        display: inline-block;
        padding: 6px 18px;
        border-radius: 30px;
        font-weight: 700;
        font-size: 1.4rem;
        letter-spacing: 0.3px;
        margin-bottom: 0.6rem;
    }
    .badge-pos {
        background-color: rgba(16, 185, 129, 0.2);
        color: #10b981;
        border: 1px solid rgba(16, 185, 129, 0.4);
    }
    .badge-neg {
        background-color: rgba(239, 68, 68, 0.2);
        color: #ef4444;
        border: 1px solid rgba(239, 68, 68, 0.4);
    }
    .confidence-value {
        font-size: 1.15rem;
        font-weight: 600;
        opacity: 0.95;
        margin-top: 0.3rem;
    }
    
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(8px); }
        to { opacity: 1; transform: translateY(0); }
    }
</style>
""", unsafe_allow_html=True)

# ── Hero Section ──────────────────────────────────────────────────────
st.markdown("""
<div class="hero-container">
    <div class="hero-badge">⚡ Natural Language Processing</div>
    <h1 class="hero-title">Sentiment Classifier</h1>
    <p class="hero-subtitle">Real-time sentiment prediction for movie &amp; product reviews</p>
</div>
""", unsafe_allow_html=True)

# ── Sample Reviews Library ───────────────────────────────────────────
SAMPLES = {
    "-- Choose a pre-filled sample (or write custom text below) --": "",
    "🎬 Positive Movie Review": "The movie was absolutely fantastic. The acting and storyline were amazing.",
    "👎 Negative Movie Review": "This movie was terrible. The plot was predictable and the acting was wooden.",
    "📱 Positive Product Review": "This product exceeded my expectations! Great build quality, fast shipping, and works perfectly.",
    "⚠️ Negative Product Review": "This product is terrible. It stopped working after two days.",
}

# ── Session State Management ──────────────────────────────────────────
if "review_area" not in st.session_state:
    st.session_state.review_area = ""


def handle_sample_change():
    chosen = st.session_state.sample_dropdown
    if chosen and chosen in SAMPLES and SAMPLES[chosen]:
        st.session_state.review_area = SAMPLES[chosen]


def clear_text():
    st.session_state.review_area = ""
    st.session_state.sample_dropdown = "-- Choose a pre-filled sample (or write custom text below) --"


# ── Sample Selector Dropdown ─────────────────────────────────────────
st.markdown("<p style='font-weight: 600; margin-bottom: 4px; font-size: 0.95rem;'>📋 Quick Test Samples:</p>", unsafe_allow_html=True)
st.selectbox(
    "Quick Test Samples",
    options=list(SAMPLES.keys()),
    key="sample_dropdown",
    on_change=handle_sample_change,
    label_visibility="collapsed",
)

# ── Review Input Text Area ───────────────────────────────────────────
st.markdown("<p style='font-weight: 600; margin: 12px 0 4px 0; font-size: 0.95rem;'>✍️ Enter Review Text:</p>", unsafe_allow_html=True)
review_input = st.text_area(
    "Enter Review Text",
    height=140,
    placeholder="Write or paste your review here (e.g. 'The film was thrilling and wonderfully directed!')...",
    key="review_area",
    label_visibility="collapsed",
)

# ── Action Buttons (Analyze & Clear) ──────────────────────────────────
col_btn1, col_btn2 = st.columns([1.3, 0.7], gap="medium")

with col_btn1:
    analyze_clicked = st.button("🚀 Analyze Sentiment", type="primary", use_container_width=True)

with col_btn2:
    st.button("🗑️ Clear", type="secondary", on_click=clear_text, use_container_width=True)

# ── Inference & Result Card ───────────────────────────────────────────
if analyze_clicked:
    clean_input = review_input.strip()
    if not clean_input:
        st.warning("⚠️ Please enter a review or choose a sample first.")
    else:
        with st.spinner("Analyzing review semantics..."):
            prediction = pipeline.predict([clean_input])[0]
            probabilities = pipeline.predict_proba([clean_input])[0]

            pos_prob = probabilities[1]
            neg_prob = probabilities[0]
            is_positive = (prediction == 1)
            confidence = (pos_prob if is_positive else neg_prob) * 100

            card_class = "card-positive" if is_positive else "card-negative"
            badge_class = "badge-pos" if is_positive else "badge-neg"
            sentiment_text = "😊 Positive Sentiment" if is_positive else "😞 Negative Sentiment"

        # Elegant Result Card
        st.markdown(f"""
        <div class="{card_class}">
            <div class="result-badge {badge_class}">{sentiment_text}</div>
            <div class="confidence-value">
                Prediction Confidence: <strong>{confidence:.1f}%</strong>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Sleek Breakdown Bars
        st.markdown("<div style='margin-top: 1.2rem;'></div>", unsafe_allow_html=True)
        col_bar1, col_bar2 = st.columns(2)
        with col_bar1:
            st.markdown(f"<span style='font-size:0.9rem; font-weight:600;'>😊 Positive: {pos_prob * 100:.1f}%</span>", unsafe_allow_html=True)
            st.progress(float(pos_prob))
        with col_bar2:
            st.markdown(f"<span style='font-size:0.9rem; font-weight:600;'>😞 Negative: {neg_prob * 100:.1f}%</span>", unsafe_allow_html=True)
            st.progress(float(neg_prob))
