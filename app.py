from pathlib import Path

import joblib
import streamlit as st


PROJECT_DIR = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_DIR / "models"
vectorizer = joblib.load(MODELS_DIR / "tfidf_vectorizer.joblib")
classifier = joblib.load(MODELS_DIR / "spam_classifier.joblib")


def predict_message(message: str) -> tuple[str, float]:
	"""Return the predicted label and model confidence for one message."""
	features = vectorizer.transform([message])
	prediction = classifier.predict(features)[0]
	confidence = classifier.predict_proba(features)[0].max()
	return prediction, float(confidence)


st.set_page_config(page_title="Spam Classifier", page_icon="📨", layout="centered")

st.title("Spam Classifier")
st.write("Check whether a message is likely to be spam or a legitimate message.")

message = st.text_area(
	"Message",
	height=160,
	placeholder="Paste a message here...",
)

if st.button("Classify message", type="primary", use_container_width=True):
	if not message.strip():
		st.warning("Enter a message before classifying it.")
	else:
		prediction, confidence = predict_message(message.strip())
		if prediction == "spam":
			st.error("This message is likely spam.")
		else:
			st.success("This message is likely legitimate.")
		st.metric("Confidence", f"{confidence:.2%}")

