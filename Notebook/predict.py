import joblib
import pandas as pd
import numpy as np
import re

print("Loading AI Brain (Model & Encoders)...")
try:
    model = joblib.load('xss_hybrid_model.pkl')
    scaler = joblib.load('scaler.pkl')
    tfidf = joblib.load('tfidf.pkl')
except Exception as e:
    print("Error: Could not load the models. Please run train_model1.py first.")
    exit()

def predict_payload(text):
    original_text = text
    
    # 1. Cleaning Flow
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-zA-Z0-9<>/="\' ]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    
    # 2. Manual Feature Engineering Flow
    payload_length = len(text)
    script_count = text.count("<script")
    event_count = len(re.findall(r'on\w+', text))
    special_char_count = len(re.findall(r'[<>=/"]', text))
    
    # 3. TF-IDF Vocabulary Extraction
    X_tfidf = tfidf.transform([text]).toarray()
    
    # 4. Feature Combination & Scaling
    X_basic = np.array([[payload_length, script_count, event_count, special_char_count]])
    X_final = np.hstack((X_basic, X_tfidf))
    X_scaled = scaler.transform(X_final)
    
    # 5. Prediction via Hybrid Voting Classifier
    prediction = model.predict(X_scaled)[0]
    
    print(f"\nPayload: {original_text}")
    print("-------------------------------------------------")
    if prediction == 1:
        print(">> RESULT: 🚨 MALICIOUS (XSS Attack Detected!)")
    else:
        print(">> RESULT: ✅ SAFE (Clean Text)")
    print("-------------------------------------------------\n")

if __name__ == "__main__":
    print("\n--- Running AI Verification Tests ---\n")
    
    # Test 1: Safe text
    predict_payload("Hello world, this is just a normal comment on a blog!")
    
    # Test 2: Basic XSS payload
    predict_payload("<script>alert('You have been hacked!');</script>")

    # Test 3: Tricky Image event XSS
    predict_payload("<img src=x onerror=alert(1)>")
    
    # For interactive use, uncomment the loop below:
    # print("Type a custom payload to test (or 'exit' to quit):")
    # while True:
    #    user_input = input("> ")
    #    if user_input.lower() == 'exit': break
    #    predict_payload(user_input)
