import streamlit as st
import pickle
import pandas as pd

# ---------------------------
# Page Config
# ---------------------------
st.set_page_config(
    page_title="Fake Review Detector",
    page_icon="🕵️‍♂️",
    layout="centered"
)

# ---------------------------
# Load Model & TF-IDF
# ---------------------------
model = pickle.load(open("model/fake_review_model.pkl", "rb"))
tfidf = pickle.load(open("model/tfidf.pkl", "rb"))

# ---------------------------
# DARK AI THEME CSS
# ---------------------------
st.markdown("""
<style>
/* ---- FULL DARK BACKGROUND ---- */
html, body, [class*="css"] {
    background-color: #05080d !important;
    color: #ffffff !important;
}

.stApp {
    background-color: #05080d;
}

/* ---- TITLE ---- */
h1, h2, h3 {
    color: #ffffff !important;
}

/* ---- TEXTAREA ---- */
.stTextArea textarea {
    background-color: #0b1220 !important;
    color: #ffffff !important;
    border-radius: 14px !important;
    border: 2px solid #22d3ee !important;
    font-size: 15px !important;
    padding: 14px !important;
}

.stTextArea textarea:focus {
    border: 2px solid #22d3ee !important;
    box-shadow: 0 0 12px rgba(34,211,238,0.6);
}

/* ---- BUTTON ---- */
.stButton>button {
    background: linear-gradient(90deg, #22d3ee, #06b6d4);
    color: #000000;
    font-size: 16px;
    font-weight: 600;
    height: 3em;
    width: 100%;
    border-radius: 14px;
    border: none;
    transition: all 0.3s ease;
}

.stButton>button:hover {
    background: linear-gradient(90deg, #06b6d4, #0891b2);
    transform: translateY(-2px);
    box-shadow: 0 8px 18px rgba(34,211,238,0.4);
}

/* ---- INFO TEXT ---- */
p, label {
    color: #e5e7eb !important;
    font-size: 15px;
}

/* ---- BAR CHART BACKGROUND FIX ---- */
[data-testid="stVerticalBlock"] {
    background-color: transparent;
}

</style>
""", unsafe_allow_html=True)

# ---------------------------
# App Title
# ---------------------------
st.title("🕵️ Fake Review Detector")
st.subheader("AI-based system to check whether a review is Fake or Genuine")

# ---------------------------
# User Input
# ---------------------------
review = st.text_area(
    "Enter a review:",
    height=220,
    placeholder="Paste product review text or full review link here..."
)

# ---------------------------
# Prediction Button
# ---------------------------
if st.button("Check Review"):
    if review.strip() == "":
        st.warning("⚠ Please enter a review text!")
    else:
        # Transform input
        vector = tfidf.transform([review])
        
        # Predict probability
        probs = model.predict_proba(vector)[0]  # [Genuine_prob, Fake_prob]
        
        genuine_percent = round(probs[0] * 100, 2)
        fake_percent = round(probs[1] * 100, 2)
        
        # ---------------------------
        # Show probabilities
        # ---------------------------
        st.markdown(
            f"""
            ✅ **Genuine Review Probability:** `{genuine_percent}%`  
            ❌ **Fake Review Probability:** `{fake_percent}%`
            """
        )
        
        # ---------------------------
        # Bar chart visualization
        # ---------------------------
        st.subheader("📊 Review Authenticity Confidence")
        st.bar_chart(pd.DataFrame({
            "Probability (%)": [genuine_percent, fake_percent]
        }, index=["Genuine", "Fake"]))
        
        # ---------------------------
        # Show final verdict with border & hover effect
        # ---------------------------
        if genuine_percent > fake_percent:
            st.markdown(f"""
            <div style="
                background-color: #065f46; 
                color: #d1fae5;
                padding: 15px; 
                border-radius: 12px; 
                border: 2px solid #22d3ee;
                font-weight: 600; 
                font-size: 18px;
                text-align: center;
                box-shadow: 0 4px 12px rgba(34,211,238,0.5);
                transition: all 0.3s ease;
            " onmouseover="this.style.boxShadow='0 8px 20px rgba(34,211,238,0.8)';" 
               onmouseout="this.style.boxShadow='0 4px 12px rgba(34,211,238,0.5)';">
                ✅ This review is likely <strong>Genuine</strong>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div style="
                background-color: #991b1b; 
                color: #fee2e2;
                padding: 15px; 
                border-radius: 12px; 
                border: 2px solid #f87171;
                font-weight: 600; 
                font-size: 18px;
                text-align: center;
                box-shadow: 0 4px 12px rgba(255,0,0,0.5);
                transition: all 0.3s ease;
            " onmouseover="this.style.boxShadow='0 8px 20px rgba(255,0,0,0.8)';" 
               onmouseout="this.style.boxShadow='0 4px 12px rgba(255,0,0,0.5)';">
                ❌ This review is likely <strong>Fake</strong>
            </div>
            """, unsafe_allow_html=True)
