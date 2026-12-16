import streamlit as st
import pandas as pd
import joblib
import re
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# =========================================================
# PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="Customer Feedback Analyzer",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# LOAD THE EXISTING TRAINED MODEL
# =========================================================
@st.cache_resource
def load_model():
    return joblib.load("customer_feedback_model.pkl")

try:
    model_data = load_model()
    model = model_data["model"]
    vectorizer = model_data["vectorizer"]
    model_name = model_data["model_name"]
    performance = model_data["performance"]
    cm = model_data["confusion_matrix"]
except Exception as error:
    st.error("The trained model could not be loaded.")
    st.info(
        "Check that customer_feedback_model.pkl is present in the "
        "same GitHub repository as app.py."
    )
    st.exception(error)
    st.stop()

# =========================================================
# TEXT PREPROCESSING
# Keep the same preprocessing used by the original project.
# =========================================================
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    return text

# =========================================================
# SESSION STATE
# =========================================================
if "history" not in st.session_state:
    st.session_state.history = []

if "last_result" not in st.session_state:
    st.session_state.last_result = None

# =========================================================
# CUSTOM STYLING
# =========================================================


st.markdown(
    """
    <style>
    /* Main application background */
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    section.main {
        background-color: #F5F7FB !important;
        color: #1E293B !important;
    }

    /* Main content text */
    [data-testid="stMain"] .block-container {
        color: #1E293B !important;
    }

    [data-testid="stMain"] [data-testid="stMarkdownContainer"],
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stMain"] h1,
    [data-testid="stMain"] h2,
    [data-testid="stMain"] h3,
    [data-testid="stMain"] label,
    [data-testid="stMain"] [data-testid="stCaptionContainer"] {
        color: #1E293B !important;
    }

    /* Input fields */
    [data-testid="stMain"] input,
    [data-testid="stMain"] textarea,
    [data-testid="stMain"] [data-baseweb="select"] {
        background-color: #FFFFFF !important;
        color: #1E293B !important;
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background-color: #FFFFFF !important;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 16px;
    }

    [data-testid="stMetricLabel"],
    [data-testid="stMetricValue"] {
        color: #1E293B !important;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #FFFFFF !important;
    }

    [data-testid="stSidebar"] * {
        color: #1E293B;
    }

    /* Buttons */
    div.stButton > button,
    div.stDownloadButton > button {
        border-radius: 8px;
        min-height: 40px;
    }
    </style>
    """,
    unsafe_allow_html=True
)



# =========================================================
# SIDEBAR NAVIGATION
# =========================================================
with st.sidebar:
    st.markdown("## 💬 FeedbackAI")
    st.caption("Customer Feedback Analyzer")
    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Analyze Review",
            "Feedback History",
            "Model Insights",
            "About Project"
        ],
        label_visibility="visible"
    )

    st.divider()
    st.markdown("**Selected ML Model**")
    st.success(str(model_name))
    st.caption("Powered by Python, NLP and Machine Learning")

# =========================================================
# COMMON HEADER
# =========================================================
st.markdown(
    '<p class="brand-title">Customer Feedback Analyzer</p>',
    unsafe_allow_html=True
)
st.markdown(
    '<p class="brand-subtitle">Understand customer opinions through '
    'machine learning and sentiment analysis.</p>',
    unsafe_allow_html=True
)
st.divider()

# Convert history to a DataFrame whenever needed.
history_df = pd.DataFrame(st.session_state.history)

# =========================================================
# PAGE 1: DASHBOARD
# =========================================================
if page == "Dashboard":
    st.subheader("📊 Dashboard")
    st.write("A quick overview of the customer reviews analyzed in this session.")

    total = len(history_df)
    positive = int((history_df["Sentiment"] == "Positive").sum()) if total else 0
    negative = int((history_df["Sentiment"] == "Negative").sum()) if total else 0
    positive_rate = (positive / total * 100) if total else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Reviews", total)
    c2.metric("Positive Reviews", positive)
    c3.metric("Negative Reviews", negative)
    c4.metric("Positive Rate", f"{positive_rate:.1f}%")

    st.markdown("### Quick Actions")
    a1, a2 = st.columns(2)
    with a1:
        st.info("**Analyze a review**\n\nGo to *Analyze Review* to classify a customer review.")
    with a2:
        st.info("**Explore model results**\n\nGo to *Model Insights* to view the ML model comparison.")

    st.markdown("### Recent Activity")
    if total:
        recent = history_df.tail(5).iloc[::-1]
        st.dataframe(recent, use_container_width=True, hide_index=True)
    else:
        st.info("No reviews analyzed yet. Open the Analyze Review page to get started.")

    if total:
        st.markdown("### Sentiment Overview")
        chart_col1, chart_col2 = st.columns([1, 1])
        with chart_col1:
            sentiment_counts = pd.Series(
                {"Positive": positive, "Negative": negative}
            )
            fig, ax = plt.subplots(figsize=(5, 3.5))
            sentiment_counts.plot(kind="bar", ax=ax)
            ax.set_ylabel("Number of Reviews")
            ax.set_xlabel("")
            ax.set_title("Review Sentiment")
            ax.tick_params(axis="x", rotation=0)
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        with chart_col2:
            st.markdown("#### What the numbers mean")
            st.write(f"- **{positive}** reviews were classified as positive.")
            st.write(f"- **{negative}** reviews were classified as negative.")
            st.write(f"- **{positive_rate:.1f}%** of analyzed reviews were positive.")

# =========================================================
# PAGE 2: ANALYZE REVIEW
# =========================================================
elif page == "Analyze Review":
    st.subheader("🔍 Analyze Customer Review")
    st.write("Enter a review or choose an example to predict its sentiment.")

    sample_reviews = {
        "Positive Sample": "The product is excellent and I am very happy with it.",
        "Negative Sample": "The product is terrible and I am disappointed.",
        "Neutral-style Sample": "The product arrived today and I have used it once."
    }

    with st.form("review_analysis_form"):
        selected_sample = st.selectbox(
            "Choose a sample review (optional)",
            ["Write your own review"] + list(sample_reviews.keys())
        )
        default_review = (
            sample_reviews[selected_sample]
            if selected_sample != "Write your own review"
            else ""
        )
        review = st.text_area(
            "Customer review",
            value=default_review,
            placeholder="Type or paste a customer review here...",
            height=150
        )
        submitted = st.form_submit_button("Analyze Sentiment", type="primary")

    if submitted:
        if review.strip():
            cleaned_review = clean_text(review)
            transformed_review = vectorizer.transform([cleaned_review])
            prediction = model.predict(transformed_review)[0]

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(transformed_review)[0]
                confidence = float(max(probabilities) * 100)
            else:
                confidence = None

            sentiment = "Positive" if prediction == 1 else "Negative"
            result = {
                "Review": review.strip(),
                "Sentiment": sentiment,
                "Confidence": round(confidence, 2) if confidence is not None else None,
                "Date & Time": datetime.now().strftime("%d %b %Y, %I:%M %p")
            }

            st.session_state.last_result = result
            st.session_state.history.append(result)
        else:
            st.warning("Please enter a customer review before analyzing.")

    if st.session_state.last_result:
        result = st.session_state.last_result
        st.markdown("### Analysis Result")
        result_col1, result_col2 = st.columns([2, 1])

        with result_col1:
            if result["Sentiment"] == "Positive":
                st.success("😊 Positive Review")
            else:
                st.error("☹️ Negative Review")
            st.write(result["Review"])

        with result_col2:
            if result["Confidence"] is not None:
                st.metric("Prediction Confidence", f'{result["Confidence"]:.2f}%')
            st.caption("Confidence is the model's probability for its predicted class.")

        st.caption(f'Analyzed on: {result["Date & Time"]}')

    st.caption(
        "Note: The model classifies reviews into Positive or Negative. "
        "The neutral-style sample is still assigned to one of these two classes."
    )

# =========================================================
# PAGE 3: FEEDBACK HISTORY
# =========================================================
elif page == "Feedback History":
    st.subheader("🗂️ Feedback History")
    st.write("Review the predictions made during the current app session.")

    if history_df.empty:
        st.info("There is no feedback history yet. Analyze a review first.")
    else:
        total = len(history_df)
        positive = int((history_df["Sentiment"] == "Positive").sum())
        negative = int((history_df["Sentiment"] == "Negative").sum())

        h1, h2, h3 = st.columns(3)
        h1.metric("Total", total)
        h2.metric("Positive", positive)
        h3.metric("Negative", negative)

        search_text = st.text_input("Search reviews", placeholder="Enter a word to filter reviews...")
        filtered_df = history_df.copy()

        if search_text.strip():
            filtered_df = filtered_df[
                filtered_df["Review"].str.contains(search_text, case=False, na=False)
            ]

        sentiment_filter = st.selectbox(
            "Filter by sentiment",
            ["All", "Positive", "Negative"]
        )
        if sentiment_filter != "All":
            filtered_df = filtered_df[filtered_df["Sentiment"] == sentiment_filter]

        st.dataframe(filtered_df, use_container_width=True, hide_index=True)

        csv_data = history_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Feedback Report (CSV)",
            data=csv_data,
            file_name="customer_feedback_report.csv",
            mime="text/csv"
        )

        if st.button("Clear Feedback History"):
            st.session_state.history = []
            st.session_state.last_result = None
            st.rerun()

        st.caption(
            "History is currently stored in Streamlit session state. "
            "It may reset when the app session ends."
        )

# =========================================================
# PAGE 4: MODEL INSIGHTS
# =========================================================
elif page == "Model Insights":
    st.subheader("🤖 Machine Learning Model Insights")
    st.write("Compare the models evaluated during project development.")

    if isinstance(performance, pd.DataFrame):
        st.dataframe(performance, use_container_width=True, hide_index=True)

        metric_columns = ["Accuracy", "Precision", "Recall", "F1 Score"]
        available_metrics = [col for col in metric_columns if col in performance.columns]

        if "Model" in performance.columns and available_metrics:
            st.markdown("### Model Performance Comparison")
            fig, ax = plt.subplots(figsize=(10, 5))
            performance.set_index("Model")[available_metrics].plot(
                kind="bar", ax=ax
            )
            ax.set_ylabel("Score (%)")
            ax.set_ylim(0, 100)
            ax.set_xlabel("")
            ax.set_title("Comparison of Machine Learning Models")
            ax.tick_params(axis="x", rotation=0)
            ax.legend(title="Evaluation Metric")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
    else:
        st.warning("Model performance information is not available in the expected table format.")

    st.markdown("### Confusion Matrix")
    try:
        fig, ax = plt.subplots(figsize=(5, 4))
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
        ax.set_title(f"Confusion Matrix - {model_name}")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    except Exception as error:
        st.warning("The confusion matrix could not be displayed.")
        st.caption(str(error))

    st.caption(
        "Accuracy, precision, recall and F1 score are used to evaluate "
        "classification performance."
    )

# =========================================================
# PAGE 5: ABOUT PROJECT
# =========================================================
elif page == "About Project":
    st.subheader("ℹ️ About the Project")
    st.write(
        "Customer Feedback Analyzer is a machine learning application that "
        "analyzes written customer reviews and classifies their sentiment."
    )

    st.markdown("### Project Objectives")
    st.markdown(
        """
        - Analyze written customer feedback.
        - Classify reviews as Positive or Negative.
        - Apply text preprocessing and TF-IDF feature extraction.
        - Train and compare machine learning classification algorithms.
        - Present model results through tables and visualizations.
        """
    )

    st.markdown("### Technologies Used")
    tech1, tech2, tech3 = st.columns(3)
    tech1.info("**Python**\n\nCore programming language")
    tech2.info("**Pandas & Scikit-learn**\n\nData handling and machine learning")
    tech3.info("**Streamlit**\n\nWeb application interface")

    st.markdown("### Machine Learning Workflow")
    st.markdown(
        """
        1. Collect the labelled customer review dataset.
        2. Preprocess the review text.
        3. Convert text into numerical features using TF-IDF.
        4. Train classification models.
        5. Evaluate and compare model performance.
        6. Use the selected trained model to predict new reviews.
        """
    )

    st.markdown("### Algorithms Evaluated")
    st.write("Naive Bayes, Logistic Regression and Decision Tree.")

    st.markdown("### Selected Model")
    st.success(str(model_name))

# =========================================================
# FOOTER
# =========================================================
st.divider()
st.caption(
    "Customer Feedback Analyzer | Built with Python, Streamlit, "
    "Natural Language Processing and Machine Learning"
)

