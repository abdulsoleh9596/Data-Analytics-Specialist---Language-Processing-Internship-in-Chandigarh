"""
YuvaIntern - Data Analytics Specialist (Language Processing)
Week 2: Designing and Implementing Text Classification Strategies
Author: Abdul Soleh
"""

import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)


def load_ag_news_sample_data() -> pd.DataFrame:
    """
    Loads a balanced 4-class news dataset modeled on the AG News corpus.
    Replace with `pd.read_csv('data/ag_news_train.csv')` for full 120,000-record runs.
    """
    records = [
        # World
        ("United Nations delegates convened in Geneva to negotiate new international climate treaties.", "World"),
        ("European Union ministers approved a joint diplomatic aid package for regional peacekeeping.", "World"),
        ("Parliamentary elections in Brazil drew record voter turnout across major urban provinces.", "World"),
        ("Foreign ministers from Asian nations met in Tokyo to discuss maritime trade security.", "World"),
        ("International observers monitored the ceasefire agreement along the disputed border region.", "World"),
        ("Global humanitarian agencies coordinated emergency relief supplies following severe flooding.", "World"),
        ("Prime ministers signed a bilateral defense and energy cooperation accord in London.", "World"),
        ("Security council diplomats debated sanctions and diplomatic mediation efforts in New York.", "World"),
        # Sports
        ("India clinched a thrilling final-over victory in the international cricket test series.", "Sports"),
        ("Olympic sprinters shattered the national relay record during the championship finals.", "Sports"),
        ("Manchester United secured a late equalizer in a high-stakes Premier League derby match.", "Sports"),
        ("Grand Slam tennis finalists battled through five intense sets on center court.", "Sports"),
        ("The national football coach announced the 23-player squad ahead of the World Cup qualifiers.", "Sports"),
        ("Formula One drivers faced wet track conditions during the Monaco Grand Prix qualifying session.", "Sports"),
        ("Basketball playoffs tipped off with record scoring performances from the top-seeded team.", "Sports"),
        ("World marathon champions prepared for high-altitude endurance training before the tournament.", "Sports"),
        # Business
        ("Central bank policymakers raised benchmark interest rates to curb consumer price inflation.", "Business"),
        ("Global equity markets rallied after quarterly corporate earnings surpassed analyst estimates.", "Business"),
        ("Major automotive manufacturers announced a multi-billion-dollar merger to streamline supply chains.", "Business"),
        ("Retail sales growth slowed in the third quarter amid tighter household credit conditions.", "Business"),
        ("Crude oil futures climbed 4% following export quota adjustments by major energy producers.", "Business"),
        ("Commercial banks expanded digital payment lending programs for small and medium enterprises.", "Business"),
        ("Venture capital investment rebounded in enterprise software and renewable energy startups.", "Business"),
        ("Export-oriented manufacturing firms reported higher operating margins on currency tailwinds.", "Business"),
        # Sci/Tech
        ("Researchers unveiled a quantum computing processor capable of reducing error rates significantly.", "Sci/Tech"),
        ("Software engineers released an open-source compiler optimization framework for deep neural networks.", "Sci/Tech"),
        ("Space agency scientists confirmed water ice deposits inside shadowed lunar craters.", "Sci/Tech"),
        ("Cybersecurity analysts patched a critical zero-day vulnerability in enterprise cloud servers.", "Sci/Tech"),
        ("Semiconductor foundries began mass production of next-generation 2-nanometer logic chips.", "Sci/Tech"),
        ("Biotechnology researchers engineered CRISPR gene-editing tools with improved cellular precision.", "Sci/Tech"),
        ("Astronomers captured high-resolution infrared spectra of distant exoplanet atmospheres.", "Sci/Tech"),
        ("Cloud infrastructure providers deployed liquid-cooled GPU clusters for artificial intelligence training.", "Sci/Tech"),
    ]
    return pd.DataFrame(records, columns=["text", "category"])


def preprocess_text(text: str) -> str:
    """Applies lowercasing, punctuation stripping, and whitespace normalization."""
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def compare_feature_extractors(X_train: pd.Series, y_train: pd.Series) -> None:
    """Benchmarks Bag-of-Words vs. Sublinear TF-IDF (1,2) using 5-fold stratified CV."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    extractors = {
        "Bag-of-Words (Unigram)": CountVectorizer(ngram_range=(1, 1), stop_words="english"),
        "TF-IDF (Unigram)": TfidfVectorizer(ngram_range=(1, 1), stop_words="english"),
        "Sublinear TF-IDF (1,2)": TfidfVectorizer(
            ngram_range=(1, 2), sublinear_tf=True, stop_words="english"
        ),
    }

    print("\n--- Feature Extraction Comparison (5-Fold Stratified CV with LinearSVC) ---")
    for name, vectorizer in extractors.items():
        pipe = Pipeline([("vec", vectorizer), ("clf", LinearSVC(random_state=42))])
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro")
        print(f"{name:<26} | Mean Macro F1: {scores.mean():.4f} (+/- {scores.std():.4f})")


def benchmark_classifiers(
    X_train: pd.Series, X_test: pd.Series, y_train: pd.Series, y_test: pd.Series
):
    """Trains and evaluates Multinomial NB, Logistic Regression, and Linear SVM."""
    models = {
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.5),
        "Logistic Regression": LogisticRegression(C=1.0, max_iter=1000, random_state=42),
        "Linear SVM (LinearSVC)": LinearSVC(C=1.0, random_state=42),
    }

    best_pipeline = None
    best_f1 = -1.0
    results = []

    for name, estimator in models.items():
        pipeline = Pipeline([
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    stop_words="english",
                    max_features=10000,
                ),
            ),
            ("clf", estimator),
        ])

        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)

        acc = accuracy_score(y_test, preds)
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_test, preds, average="macro", zero_division=0
        )
        results.append({
            "Model": name,
            "Accuracy": round(acc, 4),
            "Macro Precision": round(prec, 4),
            "Macro Recall": round(rec, 4),
            "Macro F1": round(f1, 4),
        })

        if f1 > best_f1:
            best_f1 = f1
            best_pipeline = pipeline

    results_df = pd.DataFrame(results)
    print("\n--- Classifier Benchmark Results (Test Split) ---")
    print(results_df.to_string(index=False))

    return best_pipeline


def save_confusion_matrix(y_true: pd.Series, y_pred: np.ndarray, labels: list) -> None:
    """Generates and saves a visual confusion matrix for the best-performing classifier."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(6.5, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=False,
    )
    plt.title("Text Classification Confusion Matrix (LinearSVC + TF-IDF)", fontsize=11, fontweight="bold")
    plt.xlabel("Predicted Category")
    plt.ylabel("Actual Category")
    plt.tight_layout()
    plt.savefig("week2_confusion_matrix.png", dpi=300)
    print("\nSaved confusion matrix plot to: week2_confusion_matrix.png")


def main():
    print("=== Week 2: Designing and Implementing Text Classification Strategies ===")
    df = load_ag_news_sample_data()
    df["clean_text"] = df["text"].apply(preprocess_text)

    # Leak-free stratified train/test split before any vectorization
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"],
        df["category"],
        test_size=0.25,
        random_state=42,
        stratify=df["category"],
    )

    # 1. Compare Feature Representations
    compare_feature_extractors(X_train, y_train)

    # 2. Benchmark Classification Algorithms
    best_model = benchmark_classifiers(X_train, X_test, y_train, y_test)

    # 3. Detailed Classification Report & Confusion Matrix for Best Model
    y_pred = best_model.predict(X_test)
    class_labels = sorted(df["category"].unique())
    print("\n--- Detailed Per-Class Report (Best Model: LinearSVC) ---")
    print(classification_report(y_test, y_pred, target_names=class_labels, zero_division=0))

    save_confusion_matrix(y_test, y_pred, class_labels)


if __name__ == "__main__":
    main()
