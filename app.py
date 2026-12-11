
import streamlit as st
import pandas as pd
import joblib
import re
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Customer Feedback Analyzer",
    page_icon="📊",
    layout="wide"
)

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    return joblib.load("customer_feedback_model.pkl")

model_data = load_model()

model = model_data["model"]
vectorizer = model_data["vectorizer"]
model_name = model_data["model_name"]
performance = model_data["performance"]
cm = model_data["confusion_matrix"]

# ---------------- TEXT CLEANING ----------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

# ---------------- SESSION HISTORY ----------------
if "history" not in st.session_state:
    st.session_state.history = []

# ---------------- CUSTOM DESIGN ----------------
st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}
.title {
    font-size: 35px;
    font-weight: bold;
    color: #243b55;
}
.subtitle {
    color: #64748b;
    font-size: 16px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.markdown(
    '<p class="title">📊 Customer Feedback Analyzer</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">AI-powered customer review sentiment analysis dashboard</p>',
    unsafe_allow_html=True
)

st.divider()

# ---------------- SIDEBAR ----------------
st.sidebar.title("About Project")
st.sidebar.write(
    "This project uses Machine Learning and "
    "Natural Language Processing to classify "
    "customer reviews as Positive or Negative."
)

st.sidebar.subheader("Selected ML Model")
st.sidebar.success(model_name)

# ---------------- REVIEW ANALYSIS ----------------
st.subheader("🔍 Analyze Customer Review")

sample_reviews = {
    "Positive Sample": "The product is excellent and I am very happy with it.",
    "Negative Sample": "The product is terrible and I am disappointed.",
    "Neutral-style Sample": "The product arrived today and I have used it once."
}

selected_sample = st.selectbox(
    "Choose a sample review (optional)",
    ["Write your own review"] + list(sample_reviews.keys())
)

if selected_sample != "Write your own review":
    review = st.text_area(
        "Enter customer review",
        value=sample_reviews[selected_sample]
    )
else:
    review = st.text_area(
        "Enter customer review",
        placeholder="Type or paste a customer review here..."
    )

if st.button("Analyze Sentiment", type="primary"):
    if review.strip():

        cleaned_review = clean_text(review)
        transformed_review = vectorizer.transform([cleaned_review])

        prediction = model.predict(transformed_review)[0]
        probability = model.predict_proba(transformed_review)[0]

        sentiment = "Positive" if prediction == 1 else "Negative"
        confidence = max(probability) * 100

        if sentiment == "Positive":
            st.success(f"Positive Review 😊 | Confidence: {confidence:.2f}%")
        else:
            st.error(f"Negative Review ☹️ | Confidence: {confidence:.2f}%")

        st.session_state.history.append({
            "Review": review,
            "Sentiment": sentiment,
            "Confidence": round(confidence, 2)
        })

    else:
        st.warning("Please enter a customer review.")

st.divider()

# ---------------- FEEDBACK SUMMARY ----------------
st.subheader("📈 Feedback Summary")

history_df = pd.DataFrame(st.session_state.history)

total = len(history_df)
positive = 0
negative = 0

if total > 0:
    positive = (history_df["Sentiment"] == "Positive").sum()
    negative = (history_df["Sentiment"] == "Negative").sum()

col1, col2, col3 = st.columns(3)

col1.metric("Total Reviews", total)
col2.metric("Positive Reviews", positive)
col3.metric("Negative Reviews", negative)

if total > 0:
    st.subheader("Sentiment Distribution")
    fig, ax = plt.subplots()
    history_df["Sentiment"].value_counts().plot(
        kind="bar", ax=ax
    )
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Number of Reviews")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Feedback History")
    st.dataframe(history_df, use_container_width=True)

    csv = history_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Feedback Report (CSV)",
        data=csv,
        file_name="customer_feedback_report.csv",
        mime="text/csv"
    )

    if st.button("Clear History"):
        st.session_state.history = []
        st.rerun()

st.divider()

# ---------------- MODEL COMPARISON ----------------
st.subheader("🤖 Machine Learning Model Comparison")

st.dataframe(performance, use_container_width=True)

fig, ax = plt.subplots()
performance.set_index("Model")[
    ["Accuracy", "Precision", "Recall", "F1 Score"]
].plot(kind="bar", ax=ax)

ax.set_ylabel("Score (%)")
ax.set_ylim(0, 100)
ax.set_title("Model Performance Comparison")
plt.xticks(rotation=0)
st.pyplot(fig)
plt.close(fig)

# ---------------- CONFUSION MATRIX ----------------
st.subheader("Confusion Matrix")

fig, ax = plt.subplots()
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Negative", "Positive"],
    yticklabels=["Negative", "Positive"],
    ax=ax
)

ax.set_xlabel("Predicted Sentiment")
ax.set_ylabel("Actual Sentiment")
st.pyplot(fig)
plt.close(fig)

st.caption(
    "Developed using Python, NLP, TF-IDF, "
    "Naive Bayes, Logistic Regression and Decision Tree."
)

