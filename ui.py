"""Streamlit interface for the emotion classifier."""

from pathlib import Path
import re

import joblib
import streamlit as st


APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "emotion_tfidf_model.joblib"


@st.cache_resource
def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}. Run NLP/train_model.py to create it."
        )
    return joblib.load(MODEL_PATH)


def clean_text(text: str) -> str:
    """Match the normalization used when training the classifier."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


st.set_page_config(page_title="Emotion Predictor", page_icon=":performing_arts:", layout="centered")
st.title("Emotion Predictor")
st.write("Type the thoughts on your mind today!")

user_text = st.text_area("Enter your text here:")
minimum_probability = st.slider(
    "Hide classes below this probability",
    min_value=0.0,
    max_value=20.0,
    value=1.0,
    step=0.5,
    format="%.1f%%",
)

if st.button("Predict emotion"):
    cleaned_text = clean_text(user_text)
    if not cleaned_text:
        st.warning("Please enter text containing letters or numbers to predict.")
    else:
        try:
            model = load_model()
            probabilities = model.predict_proba([cleaned_text])[0]
            class_probabilities = sorted(
                (
                    (str(label), float(probability))
                    for label, probability in zip(model.classes_, probabilities)
                    if probability > 0.0 and probability * 100 >= minimum_probability
                ),
                key=lambda item: item[1],
                reverse=True,
            )
            if not class_probabilities:
                st.error("The model did not return any non-zero class probabilities.")
            else:
                top_label, top_probability = class_probabilities[0]
                st.success(f"Most likely emotion: **{top_label}** ({top_probability:.1%})")
                st.subheader("Class probabilities")
                st.caption(
                    f"Showing non-zero probabilities at or above {minimum_probability:.1f}%. "
                    "Set the slider to 0% to show every non-zero class."
                )
                st.dataframe(
                    [
                        {"Emotion": label, "Probability": f"{probability:.2%}"}
                        for label, probability in class_probabilities
                    ],
                    hide_index=True,
                    use_container_width=True,
                )
        except (FileNotFoundError, OSError, ValueError, AttributeError) as error:
            st.error(f"Could not make a prediction: {error}")

st.markdown("---")
