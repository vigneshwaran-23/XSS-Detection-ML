import streamlit as st
import joblib
import pandas as pd
import numpy as np
import re

# Streamlit Page Config
st.set_page_config(page_title="XSS Attack Detector", page_icon="🛡️", layout="centered")

st.title("🛡️ Cross-Site Scripting (XSS) Detector")
st.markdown("**Enter a web payload or comment below to check if it contains malicious XSS code or if it's safe.**")

# 1. Cache the loading of the AI model so it doesn't reload heavily on every click
@st.cache_resource
def load_brain():
    try:
        model = joblib.load('xss_hybrid_model.pkl')
        scaler = joblib.load('scaler.pkl')
        tfidf = joblib.load('tfidf.pkl')
        return model, scaler, tfidf
    except Exception as e:
        st.error("Error loading models. Please ensure you have run train_model1.py.")
        return None, None, None

model, scaler, tfidf = load_brain()

# 2. Text Input Area
user_input = st.text_area("Input:", height=150, placeholder="<script>alert('You have been hacked!');</script>")

# 3. Model Logic
def extract_features(text):
    # Same identical pipeline used in train_model1.py
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-zA-Z0-9<>/="\' ]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    
    payload_length = len(text)
    script_count = text.count("<script")
    event_count = len(re.findall(r'on\w+', text))
    special_char_count = len(re.findall(r'[<>=/"]', text))
    
    X_tfidf = tfidf.transform([text]).toarray()
    
    X_basic = np.array([[payload_length, script_count, event_count, special_char_count]])
    X_final = np.hstack((X_basic, X_tfidf))
    X_scaled = scaler.transform(X_final)
    
    return X_scaled

# 4. Trigger Prediction
if st.button("🔍 Analyze Payload", type="primary"):
    if not user_input.strip():
        st.warning("Please enter some text to analyze.")
    elif model is not None:
        with st.spinner("Analyzing with Hybrid AI..."):
            features = extract_features(user_input)
            prediction = model.predict(features)[0]
            
        st.markdown("### Analysis Result:")
        if prediction == 1:
            st.error("🚨 **MALICIOUS (XSS Attack Detected!)**")
            st.markdown("This input contains highly suspicious scripts or event handlers mapped to known browser attacks.")
        else:
            st.success("✅ **SAFE (Clean Text)**")
            st.markdown("This input appears to be standard text or benign HTML formatting.")

# 5. Sidebar Information
with st.sidebar:
    st.header("About the AI")
    st.markdown("""
    This app runs on a **Hybrid Ensemble Model** trained to spot data leakage and javascript vulnerabilities. 

    Combining:
    - ⚡ **XGBoost**
    - ⚡ **LightGBM**
    - ⚡ **CatBoost**
    
    It scans the syntax patterns, TF-IDF vectors (top 100 terms), and specific HTML manipulation attempts.
    """)
    st.info("College Project Demo")
