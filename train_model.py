
import pandas as pd
import re
import pickle
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "amazon_cells_labelled.txt"
MODEL_PATH = BASE_DIR / "sentiment_model.pkl"
COMPARISON_PATH = BASE_DIR / "model_comparison.csv"


# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

print("=" * 60)
print("PRODUCT REVIEW SENTIMENT ANALYSIS")
print("=" * 60)

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}\n"
        "Check that amazon_cells_labelled.txt is inside the dataset folder."
    )

df = pd.read_csv(
    DATASET_PATH,
    sep="\t",
    header=None,
    names=["review", "sentiment"],
    on_bad_lines="skip"
)

print("\nDataset loaded successfully!")
print("Original reviews:", len(df))


# --------------------------------------------------
# 3. CLEAN DATA
# --------------------------------------------------

df = df.dropna(subset=["review", "sentiment"])
df["review"] = df["review"].astype(str).str.strip()
df["sentiment"] = pd.to_numeric(
    df["sentiment"], errors="coerce"
)

df = df.dropna(subset=["sentiment"])
df = df[df["sentiment"].isin([0, 1])]
df = df[df["review"] != ""]
df = df.drop_duplicates(subset=["review"]).reset_index(drop=True)


def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


df["clean_review"] = df["review"].apply(clean_text)
df = df[df["clean_review"] != ""].reset_index(drop=True)
df["sentiment"] = df["sentiment"].astype(int)

print("Reviews after cleaning:", len(df))
print("\nSentiment distribution:")
print(df["sentiment"].value_counts().sort_index())
print("0 = Negative, 1 = Positive")


# --------------------------------------------------
# 4. SPLIT DATASET
# --------------------------------------------------

X = df["clean_review"]
y = df["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining reviews:", len(X_train))
print("Testing reviews:", len(X_test))


# --------------------------------------------------
# 5. DEFINE THREE MACHINE LEARNING MODELS
# --------------------------------------------------

models = {
    "Naive Bayes": MultinomialNB(alpha=0.5),

    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        random_state=42
    ),

    "Linear SVM": LinearSVC(
        random_state=42
    )
}


# --------------------------------------------------
# 6. TRAIN, EVALUATE AND SAVE CONFUSION MATRICES
# --------------------------------------------------

results = []
trained_models = {}

for model_name, classifier in models.items():

    print("\n" + "=" * 60)
    print("MODEL:", model_name)
    print("=" * 60)

    # Each model gets its own TF-IDF vectorizer.
    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2),
                stop_words="english",
                max_features=10000
            )
        ),
        ("classifier", classifier)
    ])

    # Train the model
    model.fit(X_train, y_train)

    # Predict test reviews
    predictions = model.predict(X_test)

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    print(f"\nAccuracy:  {accuracy * 100:.2f}%")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall:    {recall * 100:.2f}%")
    print(f"F1-Score:  {f1 * 100:.2f}%")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Negative", "Positive"],
            zero_division=0
        )
    )

    # Confusion matrix
    cm = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    )

    print("Confusion Matrix:")
    print(cm)

    # Create and save a separate heatmap for this model
    fig, ax = plt.subplots(figsize=(6, 4.5))

    heatmap = ax.imshow(cm, interpolation="nearest")

    ax.set_title(f"{model_name} - Confusion Matrix")
    ax.set_xlabel("Predicted Sentiment")
    ax.set_ylabel("Actual Sentiment")

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Negative", "Positive"])

    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Negative", "Positive"])

    # Write the four matrix values on the heatmap
    for row in range(2):
        for col in range(2):
            ax.text(
                col,
                row,
                str(cm[row, col]),
                ha="center",
                va="center",
                fontsize=12
            )

    fig.colorbar(heatmap, ax=ax)
    fig.tight_layout()

    safe_name = model_name.lower().replace(" ", "_")
    image_path = BASE_DIR / f"confusion_matrix_{safe_name}.png"

    fig.savefig(
        image_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved confusion matrix: {image_path.name}")

    # Store model metrics
    results.append({
        "Algorithm": model_name,
        "Accuracy (%)": round(accuracy * 100, 2),
        "Precision (%)": round(precision * 100, 2),
        "Recall (%)": round(recall * 100, 2),
        "F1-Score (%)": round(f1 * 100, 2)
    })

    trained_models[model_name] = model


# --------------------------------------------------
# 7. COMPARE ALL THREE MODELS
# --------------------------------------------------

comparison_df = pd.DataFrame(results)

comparison_df = comparison_df.sort_values(
    by="F1-Score (%)",
    ascending=False
).reset_index(drop=True)

comparison_df.to_csv(COMPARISON_PATH, index=False)

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

print(comparison_df.to_string(index=False))
print(f"\nComparison saved to: {COMPARISON_PATH.name}")


# --------------------------------------------------
# 8. SELECT AND SAVE THE BEST MODEL
# --------------------------------------------------

best_model_name = comparison_df.iloc[0]["Algorithm"]
best_model = trained_models[best_model_name]

with open(MODEL_PATH, "wb") as file:
    pickle.dump(best_model, file)

print("\nBest model by test F1-score:", best_model_name)
print(
    "Best F1-score:",
    f"{comparison_df.iloc[0]['F1-Score (%)']:.2f}%"
)
print(f"Trained model saved to: {MODEL_PATH.name}")


# --------------------------------------------------
# 9. TEST SAMPLE REVIEWS
# --------------------------------------------------

print("\n" + "=" * 60)
print("SAMPLE REVIEW PREDICTIONS")
print("=" * 60)

sample_reviews = [
    "This product is excellent and works perfectly",
    "Very bad quality and completely disappointing",
    "The product is okay but nothing special"
]

for review in sample_reviews:
    cleaned_review = clean_text(review)
    prediction = best_model.predict([cleaned_review])[0]

    sentiment_label = (
        "Positive" if prediction == 1 else "Negative"
    )

    print(f"\nReview: {review}")
    print(f"Predicted sentiment: {sentiment_label}")


# --------------------------------------------------
# 10. COMPLETION MESSAGE
# --------------------------------------------------

print("\n" + "=" * 60)
print("TRAINING COMPLETED SUCCESSFULLY!")
print("=" * 60)

print("Check your project folder for these files:")
print("1. confusion_matrix_naive_bayes.png")
print("2. confusion_matrix_logistic_regression.png")
print("3. confusion_matrix_linear_svm.png")
print("4. model_comparison.csv")
print("5. sentiment_model.pkl")
