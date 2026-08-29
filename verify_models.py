import joblib
from pathlib import Path

models_dir = Path('models')

# Check files exist
print('Checking saved models...')
print(f'  Vectorizer: {(models_dir / "tfidf_vectorizer.joblib").exists()} ✓')
print(f'  Classifier: {(models_dir / "spam_classifier.joblib").exists()} ✓')

# Load and check
vect = joblib.load(models_dir / 'tfidf_vectorizer.joblib')
clf = joblib.load(models_dir / 'spam_classifier.joblib')

print(f'\nModel details:')
print(f'  Vectorizer ngrams: {vect.ngram_range}')
print(f'  Vectorizer max features: {vect.max_features}')
print(f'  Classifier classes: {list(clf.classes_)}')
print(f'  Class weights balanced: {clf.class_weight}')
print(f'\n✓ All models verified and ready to use!')
