
import streamlit as st
import pandas as pd
import pickle
import re
from pathlib import Path

# ==========================================
# 1. DASHBOARD CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="Product Sentiment Analysis",
    page_icon="🛍️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "amazon_cells_labelled.txt"
MODEL_PATH = BASE_DIR / "sentiment_model.pkl"
COMPARISON_PATH = BASE_DIR / "model_comparison.csv"


# ==========================================
# 2. TEXT CLEANING
# Must match the training preprocessing
# ==========================================
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ==========================================
# 3. LOAD THE TRAINED MODEL
# ==========================================
@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as file:
        return pickle.load(file)


# ==========================================
# 4. LOAD AND CLEAN THE DATASET
# ==========================================
@st.cache_data
def load_data():
    df = pd.read_csv(
        DATA_PATH,
        sep="\t",
        header=None,
        names=["review", "sentiment"],
        encoding="utf-8"
    )

    df = df.dropna(subset=["review", "sentiment"])
    df = df.drop_duplicates(subset=["review"]).copy()

    df["sentiment"] = pd.to_numeric(
        df["sentiment"], errors="coerce"
    )

    df = df.dropna(subset=["sentiment"]).copy()
    df = df[df["sentiment"].isin([0, 1])].copy()
    df["sentiment"] = df["sentiment"].astype(int)

    df["sentiment_label"] = df["sentiment"].map({
        0: "Negative",
        1: "Positive"
    })

    return df.reset_index(drop=True)


# ==========================================
# 5. LOAD FILES
# ==========================================
st.title("🛍️ Product Sentiment Analysis")

st.write(
    "An interactive sentiment analysis dashboard using "
    "TF-IDF and machine learning to classify product reviews."
)

try:
    model = load_model()
    data = load_data()

except FileNotFoundError as error:
    st.error(f"Required file not found: {error}")
    st.info(
        "Check that amazon_cells_labelled.txt is in the dataset "
        "folder and sentiment_model.pkl is in the main project folder. "
        "Run python train_model.py if necessary."
    )
    st.stop()

except Exception as error:
    st.error(f"Could not load the model or dataset: {error}")
    st.stop()


# ==========================================
# 6. SIDEBAR NAVIGATION
# ==========================================
st.sidebar.title("🛍️ Navigation")

page = st.sidebar.radio(
    "Choose a page",
    [
        "Sentiment Predictor",
        "Dataset Explorer",
        "Model Overview",
        "Model Comparison"
    ]
)

st.sidebar.divider()
st.sidebar.caption("Dataset: Amazon Product Reviews")
st.sidebar.caption(f"Reviews loaded: {len(data)}")
st.sidebar.caption("Algorithm: TF-IDF + Naive Bayes / Model comparison")


# ==========================================
# 7. DASHBOARD METRICS
# ==========================================
positive_count = int((data["sentiment"] == 1).sum())
negative_count = int((data["sentiment"] == 0).sum())

col1, col2, col3 = st.columns(3)

col1.metric("Total Reviews", f"{len(data):,}")
col2.metric("Positive Reviews", f"{positive_count:,}")
col3.metric("Negative Reviews", f"{negative_count:,}")

st.divider()


# ==========================================
# PAGE 1: SENTIMENT PREDICTOR
# ==========================================
if page == "Sentiment Predictor":

    st.header("🔍 Analyze a Product Review")

    st.write(
        "Enter a customer review to predict its sentiment."
    )

    review = st.text_area(
        "Customer review",
        placeholder=(
            "Example: This product is excellent "
            "and worth the money."
        ),
        height=130
    )

    if st.button("Analyze Sentiment", type="primary"):

        if not review.strip():
            st.warning("Please enter a product review.")

        elif not clean_text(review):
            st.warning(
                "Please enter a review containing English letters."
            )

        else:
            cleaned_review = clean_text(review)

            prediction = int(
                model.predict([cleaned_review])[0]
            )

            st.subheader("Prediction Result")

            if prediction == 1:
                st.success("😊 Predicted Sentiment: POSITIVE")
            else:
                st.error("☹️ Predicted Sentiment: NEGATIVE")

            # Probability is available for Naive Bayes and
            # Logistic Regression, but not LinearSVC.
            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(
                    [cleaned_review]
                )[0]

                classes = list(model.classes_)
                confidence = probabilities[
                    classes.index(prediction)
                ]

                st.metric(
                    "Model Confidence",
                    f"{confidence:.1%}"
                )

                st.progress(float(confidence))

                st.caption(
                    "Confidence is the model's estimated probability, "
                    "not a guarantee that the prediction is correct."
                )
            else:
                st.info(
                    "The selected model does not provide probability "
                    "estimates. Its prediction is shown above."
                )


# ==========================================
# PAGE 2: DATASET EXPLORER
# ==========================================
elif page == "Dataset Explorer":

    st.header("📊 Dataset Explorer")

    st.write(
        "Explore the Amazon product-review dataset."
    )

    search_text = st.text_input(
        "Search reviews",
        placeholder="Type a word to filter reviews..."
    )

    filtered_data = data.copy()

    if search_text.strip():
        filtered_data = filtered_data[
            filtered_data["review"].str.contains(
                search_text,
                case=False,
                na=False,
                regex=False
            )
        ]

    st.subheader("Review Records")

    st.dataframe(
        filtered_data[
            ["review", "sentiment_label"]
        ].rename(columns={
            "review": "Review",
            "sentiment_label": "Sentiment"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.caption(f"Showing {len(filtered_data)} review(s).")

    st.subheader("Sentiment Distribution")

    chart_data = (
        data["sentiment_label"]
        .value_counts()
        .reindex(["Positive", "Negative"], fill_value=0)
    )

    st.bar_chart(chart_data)

    st.subheader("Sentiment Percentages")

    percentages = (
        data["sentiment_label"]
        .value_counts(normalize=True)
        .mul(100)
        .reindex(["Positive", "Negative"], fill_value=0)
        .round(2)
    )

    st.dataframe(
        percentages.rename("Percentage (%)"),
        use_container_width=True
    )


# ==========================================
# PAGE 3: MODEL OVERVIEW
# ==========================================
elif page == "Model Overview":

    st.header("🤖 Model Overview")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Model Information")
        st.write("**Feature extraction:** TF-IDF")
        st.write("**N-grams:** Unigrams and bigrams")
        st.write("**Classifier:** Saved best model")
        st.write("**Training script:** train_model.py")

    with col2:
        st.subheader("Dataset Information")
        st.write("**Dataset:** Amazon Product Reviews")
        st.write("**Original records:** 1,000")
        st.write(f"**Records after cleaning:** {len(data)}")
        st.write("**Sentiment classes:** Positive, Negative")

    st.divider()

    st.subheader("Dataset Summary")

    summary = pd.DataFrame({
        "Sentiment": ["Positive", "Negative"],
        "Number of Reviews": [
            positive_count,
            negative_count
        ]
    })

    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True
    )

    st.bar_chart(
        summary.set_index("Sentiment")
    )

    st.info(
        "The latest saved model is selected by the training script "
        "using test-set F1-score. Test performance may differ on new "
        "reviews and other datasets."
    )


# ==========================================
# PAGE 4: MODEL COMPARISON
# ==========================================
elif page == "Model Comparison":

    st.header("📈 Machine Learning Model Comparison")

    st.write(
        "Compare Naive Bayes, Logistic Regression, and Linear SVM "
        "using results saved by train_model.py."
    )

    if not COMPARISON_PATH.exists():

        st.warning(
            "model_comparison.csv was not found. "
            "Run python train_model.py first."
        )

    else:
        comparison = pd.read_csv(COMPARISON_PATH)

        required_columns = {
            "Algorithm",
            "Accuracy (%)",
            "Precision (%)",
            "Recall (%)",
            "F1-Score (%)"
        }

        if not required_columns.issubset(comparison.columns):

            st.error(
                "The comparison CSV does not contain all required "
                "columns. Please run train_model.py again."
            )

        else:
            st.subheader("Performance Metrics")

            st.dataframe(
                comparison,
                use_container_width=True,
                hide_index=True
            )

            # Accuracy chart
            st.subheader("Accuracy Comparison")

            accuracy_chart = comparison[
                ["Algorithm", "Accuracy (%)"]
            ].set_index("Algorithm")

            st.bar_chart(accuracy_chart)

            # Precision and recall chart
            st.subheader("Precision and Recall Comparison")

            precision_recall_chart = comparison[
                ["Algorithm", "Precision (%)", "Recall (%)"]
            ].set_index("Algorithm")

            st.bar_chart(precision_recall_chart)

            # F1-score chart
            st.subheader("F1-Score Comparison")

            f1_chart = comparison[
                ["Algorithm", "F1-Score (%)"]
            ].set_index("Algorithm")

            st.bar_chart(f1_chart)

            # Best algorithm based on saved F1-score
            best_model = comparison.loc[
                comparison["F1-Score (%)"].idxmax()
            ]

            st.success(
                f"Best model by test F1-score: "
                f"{best_model['Algorithm']} "
                f"({best_model['F1-Score (%)']:.2f}%)"
            )

            st.caption(
                "These are test-split results from the saved comparison. "
                "Selecting the winner using test-set performance can "
                "make the reported score optimistic. Use validation "
                "data for model selection and a separate test set for "
                "final research evaluation."
            )

            # Confusion matrix images
            st.divider()
            st.subheader("Confusion Matrix Heatmaps")

            matrix_files = {
                "Naive Bayes": (
                    BASE_DIR / "confusion_matrix_naive_bayes.png"
                ),
                "Logistic Regression": (
                    BASE_DIR / "confusion_matrix_logistic_regression.png"
                ),
                "Linear SVM": (
                    BASE_DIR / "confusion_matrix_linear_svm.png"
                )
            }

            for algorithm, image_path in matrix_files.items():

                with st.expander(
                    f"{algorithm} — Confusion Matrix",
                    expanded=True
                ):

                    if image_path.exists():
                        st.image(
                            str(image_path),
                            caption=f"{algorithm} confusion matrix",
                            use_container_width=True
                        )
                    else:
                        st.warning(
                            f"Image not found: {image_path.name}. "
                            "Check the image-saving code in train_model.py "
                            "and run it again."
                        )


# ==========================================
# 8. FOOTER
# ==========================================
st.divider()

st.caption(
    "Academic Data Mining Mini-Project | "
    "Amazon Reviews | TF-IDF and Machine Learning"
)
