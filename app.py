import streamlit as st
import pickle
import os

# =========================
# PAGE CONFIG (MUST BE FIRST)
# =========================
st.set_page_config(
    page_title="Spam Detector",
    page_icon="📧",
    layout="centered"
)

# =========================
# PATH SETUP
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "vectorizer.pkl")

# =========================
# LOAD MODEL
# =========================
@st.cache_resource
def load_artifacts():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
        st.error("❌ Model files not found. Run train.py first.")
        st.stop()

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    with open(VECTORIZER_PATH, "rb") as f:
        vectorizer = pickle.load(f)

    return model, vectorizer

model, vectorizer = load_artifacts()

# =========================
# UI
# =========================
st.title("📧 Spam Detector (Logistic Regression)")
st.write("Detect whether an email is **spam or not spam**.")

# Input
email_text = st.text_area(
    "✉️ Enter Email Text",
    height=200,
    placeholder="Type or paste email here..."
)

threshold = st.slider(
    "Spam Detection Threshold",
    min_value=0.0,
    max_value=1.0,
    value=0.5,
    help="Lower = more sensitive to spam"
)

# =========================
# PREDICTION
# =========================
def predict(text):
    vec = vectorizer.transform([text])
    prob = model.predict_proba(vec)[0][1]
    return prob

# =========================
# ACTION
# =========================
if st.button("🔍 Analyze Email"):
    if email_text.strip() == "":
        st.warning("⚠️ Please enter some text.")
    else:
        with st.spinner("Analyzing..."):
            prob = predict(email_text)

        # Results
        st.subheader("📊 Result")
        st.write(f"**Spam Probability:** `{prob:.4f}`")

        st.progress(float(prob))

        if prob >= threshold:
            st.error("🚨 This is SPAM")
        else:
            st.success("✅ This is NOT spam")

        # Extra interpretation
        st.markdown("### 🔎 Confidence Level")
        if prob > 0.8:
            st.write("Very high confidence spam.")
        elif prob > 0.6:
            st.write("Likely spam.")
        elif prob > 0.4:
            st.write("Borderline / uncertain.")
        else:
            st.write("Likely legitimate email.")

# =========================
# SIDEBAR
# =========================
st.sidebar.title("ℹ️ About")
st.sidebar.write("""
**Model:** Logistic Regression
**Vectorizer:** TF-IDF

Fast and lightweight spam detection system.
""")

st.sidebar.markdown("### 💡 Tips")
st.sidebar.write("""
- Try real spam messages
- Lower threshold for stricter filtering
- Works best on English text
""")
