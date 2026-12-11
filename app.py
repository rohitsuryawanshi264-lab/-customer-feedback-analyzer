
import streamlit as st
import pandas as pd
import joblib
import re
import nltk
import matplotlib.pyplot as plt

from nltk.corpus import stopwords

# Download stopwords if required
try:
    STOP_WORDS = set(stopwords.words("english"))
except LookupError:
    nltk.download("stopwords", quiet=True)
    STOP_WORDS = set(stopwords.words("english"))

# Load trained ML model
model_data = joblib.load("customer_feedback_model.pkl")

model = model_data["model"]
vectorizer = model_data["vectorizer"]
model_name = model_data["model_name"]

# Page settings
st.set_page_config(
    page_title="Customer Feedback Analyzer",
    page_icon="📊",
    layout="wide"
)

# Store review history
if "history" not in st.session_state:
    st.session_state.history = []

# Clean review text
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    words = text.split()
    words = [word for word in words if word not in STOP_WORDS]
    return " ".join(words)

# Predict sentiment
def predict_sentiment(review):
    cleaned = clean_text(review)
    review_vector = vectorizer.transform([cleaned])
    prediction = model.predict(review_vector)[0]

    return "Positive" if prediction == 1 else "Negative"

# Website heading
st.title("📊 Customer Feedback Analyzer")

st.write(
    "Analyze customer reviews using Artificial Intelligence "
    "and Machine Learning."
)

st.divider()

# Model details
st.subheader("Machine Learning Model")
st.info(f"Selected Model: {model_name}")

# Review input
st.subheader("Analyze Customer Feedback")

review = st.text_area(
    "Enter your customer review:",
    placeholder="Example: The product quality is excellent!"
)

if st.button("Analyze Feedback", type="primary"):

    if review.strip():

        sentiment = predict_sentiment(review)

        st.session_state.history.append({
            "Review": review,
            "Sentiment": sentiment
        })

        if sentiment == "Positive":
            st.success("😊 Positive Customer Feedback")
        else:
            st.error("😞 Negative Customer Feedback")

    else:
        st.warning("Please enter a customer review.")

st.divider()

# Analytics dashboard
st.subheader("📈 Feedback Analytics")

history = st.session_state.history

positive = sum(
    item["Sentiment"] == "Positive" for item in history
)

negative = sum(
    item["Sentiment"] == "Negative" for item in history
)

col1, col2, col3 = st.columns(3)

col1.metric("Total Reviews", len(history))
col2.metric("Positive Reviews", positive)
col3.metric("Negative Reviews", negative)

# Sentiment chart
if history:

    chart_data = pd.DataFrame({
        "Sentiment": ["Positive", "Negative"],
        "Count": [positive, negative]
    })

    fig, ax = plt.subplots()

    ax.bar(
        chart_data["Sentiment"],
        chart_data["Count"]
    )

    ax.set_title("Customer Sentiment Distribution")
    ax.set_ylabel("Number of Reviews")

    st.pyplot(fig)

    # Review history
    st.subheader("📝 Customer Feedback History")

    st.dataframe(
        pd.DataFrame(history),
        use_container_width=True
    )

else:
    st.info("Analyze some reviews to see your dashboard.")

st.divider()

st.caption(
    "Customer Feedback Analyzer | MCA AIML Mini Project"
)
