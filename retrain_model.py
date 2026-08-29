"""
Retrain spam classifier with emails.csv dataset
Improvements:
- Better class balance (23.9% spam vs 13.4% in spam.csv)
- Balanced class weights to reduce bias toward 'ham'
- Bigrams for better pattern matching
- Larger feature space
"""

import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

# Set random seed for reproducibility
import numpy as np
np.random.seed(42)

print("=" * 70)
print("RETRAINING SPAM CLASSIFIER WITH EMAILS.CSV")
print("=" * 70)

# Load data
print("\n[1/5] Loading emails.csv dataset...")
df = pd.read_csv('data/emails.csv')
print(f"  ✓ Loaded {len(df)} messages")
print(f"  ✓ Class distribution: {df['spam'].value_counts()[1]} spam, {df['spam'].value_counts()[0]} ham")

# Prepare data
print("\n[2/5] Preparing data for training...")
X = df['text'].fillna("").astype(str)
y = df['spam'].map({0: 'ham', 1: 'spam'})  # Map to string labels like original

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"  ✓ Train set: {len(X_train)} messages")
print(f"  ✓ Test set: {len(X_test)} messages")

# Feature extraction with improved settings
print("\n[3/5] Extracting features (TfidfVectorizer)...")
print("  ✓ Using bigrams (1-2 grams) for better pattern matching")
print("  ✓ Max features: 5000")

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),      # Use unigrams + bigrams
    max_features=5000,        # More features = better patterns
    stop_words='english',
    lowercase=True,
    min_df=2,                 # Ignore words appearing in < 2 documents
    max_df=0.8                # Ignore words appearing in > 80% of documents
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print(f"  ✓ Feature matrix shape: {X_train_tfidf.shape}")
print(f"  ✓ Vocabulary size: {len(vectorizer.get_feature_names_out())}")

# Train model with balanced classes
print("\n[4/5] Training LogisticRegression with balanced classes...")
print("  ✓ Using class_weight='balanced' to reduce ham-bias")

classifier = LogisticRegression(
    max_iter=1000,
    class_weight='balanced',  # Important: balance the class weights
    random_state=42,
    solver='lbfgs'
)

classifier.fit(X_train_tfidf, y_train)
print("  ✓ Model trained successfully")

# Evaluate on test set
print("\n[5/5] Evaluating model performance...")
y_pred = classifier.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, pos_label='spam')
recall = recall_score(y_test, y_pred, pos_label='spam')
f1 = f1_score(y_test, y_pred, pos_label='spam')

print(f"\n  Accuracy:  {accuracy:.4f}")
print(f"  Precision: {precision:.4f} (of predicted spam, how many are real spam)")
print(f"  Recall:    {recall:.4f} (of actual spam, how many we caught)")
print(f"  F1-Score:  {f1:.4f}")

print("\n  Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred, labels=['ham', 'spam'])
print(f"                 Predicted")
print(f"                 ham  spam")
print(f"    Actual ham   {cm[0,0]:4d} {cm[0,1]:4d}")
print(f"    Actual spam  {cm[1,0]:4d} {cm[1,1]:4d}")

print("\n  Classification Report:")
print(classification_report(y_test, y_pred, labels=['ham', 'spam']))

# Save models
print("\n[SAVING] Saving models to models/ directory...")
models_dir = Path('models')
models_dir.mkdir(exist_ok=True)

joblib.dump(vectorizer, models_dir / 'tfidf_vectorizer.joblib')
joblib.dump(classifier, models_dir / 'spam_classifier.joblib')

print(f"  ✓ Saved vectorizer to models/tfidf_vectorizer.joblib")
print(f"  ✓ Saved classifier to models/spam_classifier.joblib")

# Test on known examples
print("\n" + "=" * 70)
print("TESTING ON KNOWN EXAMPLES")
print("=" * 70)

test_messages = [
    ("hey you won 5 lakh cash .share your bank details with us", "spam"),
    ("Limited time offer! Click now to get 50% off!", "spam"),
    ("Urgent: Verify your account by clicking this link", "spam"),
    ("OK let's meet tomorrow at the coffee shop", "ham"),
    ("Happy birthday! Hope you have a great day", "ham"),
    ("Hi, just checking in. How are you doing?", "ham"),
]

print("\nOld Model vs New Model Comparison:")
print("-" * 70)

for message, true_label in test_messages:
    # New model prediction
    features = vectorizer.transform([message])
    pred_new = classifier.predict(features)[0]
    proba_new = classifier.predict_proba(features)[0]
    
    status = "✓" if pred_new == true_label else "❌"
    spam_prob = proba_new[1] if classifier.classes_[1] == 'spam' else proba_new[0]
    
    print(f"\n{status} Message: {message[:60]}...")
    print(f"  True label: {true_label}")
    print(f"  Predicted: {pred_new} ({spam_prob:.1%} confidence)")

print("\n" + "=" * 70)
print("RETRAINING COMPLETE")
print("=" * 70)
print("""
Key Improvements:
✓ Better class balance (23.9% vs 13.4%)
✓ Balanced class weights reduce ham-bias
✓ Bigrams capture multi-word patterns
✓ Larger vocabulary (5000 features)

Next steps:
1. Test the app with new models
2. Consider augmenting with modern phishing examples
3. Monitor performance on real-world messages
""")
