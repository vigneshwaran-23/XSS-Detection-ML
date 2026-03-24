import pandas as pd
import numpy as np
import re
import joblib # Added for saving models
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.ensemble import VotingClassifier

# ==========================================
# Phase 1: Data Loading & Preprocessing
# ==========================================
def load_and_preprocess_data(filepath):
    print("Loading dataset...")
    df = pd.read_csv(filepath)
    df = df.rename(columns={"Sentence": "payload", "Label": "label"})
    
    print("Cleaning text and dropping duplicates...")
    # Convert to lowercase
    df['payload'] = df['payload'].astype(str).str.lower()
    # Remove URLs
    df['payload'] = df['payload'].apply(lambda x: re.sub(r'http\S+|www\S+', '', x))
    # Remove some special chars (keeping angular brackets, slashes, quotes which are common in XSS)
    df['payload'] = df['payload'].apply(lambda x: re.sub(r'[^a-zA-Z0-9<>/="\' ]', ' ', x))
    # Remove extra spaces
    df['payload'] = df['payload'].apply(lambda x: re.sub(r'\s+', ' ', x).strip())
    # Drop duplicates
    df = df.drop_duplicates(subset=['payload']).reset_index(drop=True)
    return df

# ==========================================
# Phase 2: Feature Engineering
# ==========================================
def create_features(df):
    print("Engineering manual features...")
    # 1. Payload length
    df['payload_length'] = df['payload'].apply(len)
    # 2. Count of script tags
    df['script_count'] = df['payload'].apply(lambda x: x.count("<script"))
    # 3. Count of JS event handlers (like onmouseover, onpointerdown)
    df['event_count'] = df['payload'].apply(lambda x: len(re.findall(r'on\w+', x)))
    # 4. Count of special characters
    df['special_char_count'] = df['payload'].apply(lambda x: len(re.findall(r'[<>=/"]', x)))
    
    print("Creating TF-IDF vectors...")
    tfidf = TfidfVectorizer(max_features=100)
    X_tfidf = tfidf.fit_transform(df['payload']).toarray()
    
    # Combine engineered features with TF-IDF features
    X_basic = df[['payload_length', 'script_count', 'event_count', 'special_char_count']].values
    X = np.hstack((X_basic, X_tfidf))
    y = df['label'].values
    
    return X, y, tfidf

# ==========================================
# Phase 3: Model Training
# ==========================================
def train_hybrid_model(X_train, y_train):
    print("Training Hybrid Voting Classifier (XGBoost + LightGBM + CatBoost)...")
    # Using soft voting (averages the probabilities for maximum accuracy)
    hybrid_model = VotingClassifier(
        estimators=[
            ('xgb', XGBClassifier(eval_metric='logloss')),
            ('lgb', LGBMClassifier(force_col_wise=True, verbose=-1)),
            ('cat', CatBoostClassifier(verbose=0))
        ],
        voting='soft'
    )
    hybrid_model.fit(X_train, y_train)
    return hybrid_model

# ==========================================
# Phase 4: Evaluation
# ==========================================
def evaluate_model(model, X_test, y_test):
    print("Evaluating Model...")
    y_pred = model.predict(X_test)
    print("-------------------------------------------------")
    print(f"Accuracy:  {accuracy_score(y_test, y_pred) * 100:.2f}%")
    print(f"Precision: {precision_score(y_test, y_pred) * 100:.2f}%")
    print(f"Recall:    {recall_score(y_test, y_pred) * 100:.2f}%")
    print(f"F1 Score:  {f1_score(y_test, y_pred) * 100:.2f}%")
    print("-------------------------------------------------")

# ==========================================
# Main Execution Flow
# ==========================================
if __name__ == "__main__":
    # 1. Prepare Data
    df = load_and_preprocess_data("../Dataset/XSS_dataset.csv")
    X, y, tfidf_vectorizer = create_features(df)
    
    # 2. Split and Scale Data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    # 3. Train & Evaluate
    final_model = train_hybrid_model(X_train, y_train)
    evaluate_model(final_model, X_test, y_test)
    
    # 4. Save artifacts for prediction phase (Phase 6 features)
    print("Saving model, scaler, and vectorizer to disk for future predictions...")
    joblib.dump(final_model, 'xss_hybrid_model.pkl')
    joblib.dump(scaler, 'scaler.pkl')
    joblib.dump(tfidf_vectorizer, 'tfidf.pkl')
    print("Done! You are ready to detect real XSS attacks.")
