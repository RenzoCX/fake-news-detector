import streamlit as st
import pandas as pd
import re
import joblib
from bs4 import BeautifulSoup

# ---- Load the saved pipeline (must sit in the same folder as this file) ----
tfidf = joblib.load('tfidf_vectorizer.joblib')
selector = joblib.load('feature_selector.joblib')
best_model = joblib.load('best_model.joblib')


def clean_txt(text):
    """Exact same cleaning used in the notebook before TF-IDF - must match
    or the model sees different-looking text than it was trained on."""
    text = str(text)
    text = BeautifulSoup(text, 'html.parser').get_text()   # strip HTML tags
    text = re.sub(r'http\S+|www\.\S+', ' ', text)            # URLs
    text = re.sub("'", "", text)                             # apostrophes
    text = re.sub(r"(\W)+", " ", text)                       # punctuation/special chars
    text = text.lower()
    return text


st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")

st.title("📰 Fake News Detector")
st.write(
    "Paste a news article's headline and body text below to estimate the "
    "probability that it's fake."
)

st.divider()

title = st.text_input("Article Title", placeholder="e.g. Senate passes new infrastructure bill")
text = st.text_area(
    "Article Text",
    placeholder="Paste the full article body here...",
    height=250
)

st.divider()

if st.button("Check Article", type="primary"):
    if not text.strip():
        st.error("Please paste some article text before checking.")
    else:
        # same combination + cleaning the notebook used: title + ' ' + text, then clean_txt
        full_text = clean_txt(f"{title} {text}")

        # same pipeline order as training: TF-IDF -> chi-square feature selection -> model
        input_tfidf = tfidf.transform([full_text])
        input_sel = selector.transform(input_tfidf)

        proba = best_model.predict_proba(input_sel)[0][1]  # probability of class 1 (fake)

        st.subheader("Result")
        st.metric("Fake News Probability", f"{proba * 100:.2f}%")
        st.write(f"This model estimates a **{proba * 100:.2f}% probability** that this article is fake.")

        if proba >= 0.5:
            st.warning(f"⚠️ Likely **Fake** ({proba * 100:.2f}% probability). Consider verifying with a trusted source before sharing.")
        else:
            st.success(f"✅ Likely **Real** ({(1 - proba) * 100:.2f}% probability of being real).")

st.divider()
st.caption(
    "Model trained on a labeled dataset of Reuters (real) vs known fake-news/"
    "hyperpartisan (fake) articles. Predictions are estimates based on writing "
    "style and vocabulary patterns, not a fact-check - always verify independently."
)