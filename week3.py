"""
YuvaIntern - Data Analytics Specialist (Language Processing)
Week 3: Implementing Sentiment Analysis and Named Entity Recognition (NER)
Author: Abdul Soleh
"""

import re
import numpy as np
import pandas as pd
import nltk
import spacy
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, accuracy_score

# Ensure required NLTK lexicon is available
nltk.download("vader_lexicon", quiet=True)


def load_financial_sample_data() -> pd.DataFrame:
    """
    Loads a representative financial news dataset modeled on Financial PhraseBank.
    Replace with `pd.read_csv('data/financial_phrasebank.csv')` for full corpus runs.
    """
    records = [
        ("Apple Inc. reported record quarterly revenue driven by strong iPhone sales in Europe.", "positive"),
        ("Microsoft Corporation expanded its cloud infrastructure partnership with OpenAI in Seattle.", "positive"),
        ("Tesla shares tumbled 8% after missing third-quarter delivery expectations in North America.", "negative"),
        ("Amazon Web Services announced a major price reduction across enterprise storage tiers.", "positive"),
        ("The Federal Reserve held benchmark interest rates steady amid persistent inflation concerns.", "neutral"),
        ("Nvidia posted a 120% surge in data center earnings, beating Wall Street forecasts.", "positive"),
        ("Intel delayed construction of its new semiconductor fabrication plant in Ohio.", "negative"),
        ("Goldman Sachs maintained its annual GDP growth forecast for India at 6.8%.", "neutral"),
        ("Boeing faced renewed regulatory scrutiny following supply chain disruptions in Washington.", "negative"),
        ("Alphabet unveiled next-generation AI search features at its annual Mountain View conference.", "positive"),
        ("JPMorgan Chase reported flat investment banking fees during the second quarter.", "neutral"),
        ("Meta Platforms experienced a sharp decline in European ad revenue due to regulatory fines.", "negative"),
        ("Samsung Electronics scheduled its quarterly shareholder meeting in Seoul next month.", "neutral"),
        ("Oracle secured a multi-year enterprise database contract with major healthcare providers.", "positive"),
        ("Netflix subscriber growth slowed significantly across Latin American markets.", "negative"),
        ("IBM completed the acquisition of a cloud security startup based in Boston.", "neutral"),
        ("Qualcomm exceeded analyst profit estimates on resilient smartphone chip demand.", "positive"),
        ("Ford Motor recalled 45,000 electric vehicles over battery software defects.", "negative"),
        ("Cisco Systems issued cautious revenue guidance for the upcoming fiscal year.", "negative"),
        ("Adobe raised its full-year recurring revenue outlook following strong Creative Cloud adoption.", "positive"),
        ("Morgan Stanley published its annual global macroeconomic outlook report on Monday.", "neutral"),
        ("PayPal shares dropped after management warned of margin compression in cross-border payments.", "negative"),
        ("Salesforce boosted operating margins through disciplined cost restructuring initiatives.", "positive"),
        ("Uber Technologies reached positive free cash flow across its global mobility segment.", "positive"),
    ]
    return pd.DataFrame(records, columns=["text", "sentiment"])


def clean_text(text: str) -> str:
    """Normalizes whitespace and strips non-standard characters while preserving casing for NER."""
    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def evaluate_vader_baseline(df: pd.DataFrame) -> pd.Series:
    """Runs lexicon-based VADER sentiment scoring and maps compound scores to labels."""
    sia = SentimentIntensityAnalyzer()

    def score_to_label(sentence: str) -> str:
        compound = sia.polarity_scores(sentence)["compound"]
        if compound >= 0.05:
            return "positive"
        elif compound <= -0.05:
            return "negative"
        return "neutral"

    return df["clean_text"].apply(score_to_label)


def train_supervised_sentiment(df: pd.DataFrame):
    """Trains a sublinear TF-IDF + Logistic Regression sentiment classifier."""
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"].str.lower(),
        df["sentiment"],
        test_size=0.25,
        random_state=42,
        stratify=df["sentiment"],
    )

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    clf = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
    clf.fit(X_train_vec, y_train)
    preds = clf.predict(X_test_vec)

    print("\n--- Supervised Sentiment Classifier (TF-IDF + Logistic Regression) ---")
    print(f"Accuracy : {accuracy_score(y_test, preds):.4f}")
    print(f"Macro F1 : {f1_score(y_test, preds, average='macro'):.4f}")
    print(classification_report(y_test, preds, zero_division=0))

    return vectorizer, clf


def extract_entities_and_map_sentiment(df: pd.DataFrame, vectorizer, clf) -> pd.DataFrame:
    """Extracts ORG, PERSON, and GPE entities via spaCy and links them to predicted sentiment."""
    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError:
        raise RuntimeError("spaCy model missing. Run: python -m spacy download en_core_web_sm")

    X_all = vectorizer.transform(df["clean_text"].str.lower())
    df["predicted_sentiment"] = clf.predict(X_all)

    entity_rows = []
    target_labels = {"ORG", "PERSON", "GPE"}

    for _, row in df.iterrows():
        doc = nlp(row["clean_text"])
        for ent in doc.ents:
            if ent.label_ in target_labels:
                entity_rows.append({
                    "entity": ent.text,
                    "entity_type": ent.label_,
                    "sentence_sentiment": row["predicted_sentiment"],
                    "source_headline": row["clean_text"],
                })

    return pd.DataFrame(entity_rows)


def main():
    print("=== Week 3: Sentiment Analysis & Named Entity Recognition Pipeline ===")
    df = load_financial_sample_data()
    df["clean_text"] = df["text"].apply(clean_text)

    # 1. Lexicon Baseline (VADER)
    df["vader_pred"] = evaluate_vader_baseline(df)
    print("\n--- Lexicon Baseline (VADER) Performance ---")
    print(f"Accuracy : {accuracy_score(df['sentiment'], df['vader_pred']):.4f}")
    print(f"Macro F1 : {f1_score(df['sentiment'], df['vader_pred'], average='macro'):.4f}")

    # 2. Supervised ML Sentiment Model
    vectorizer, clf = train_supervised_sentiment(df)

    # 3. Integrated NER + Entity-Level Sentiment Mapping
    entity_df = extract_entities_and_map_sentiment(df, vectorizer, clf)
    print("\n--- Extracted Entities & Linked Sentiment (Top 12) ---")
    print(entity_df[["entity", "entity_type", "sentence_sentiment"]].head(12).to_string(index=False))

    print("\n--- Entity Type Distribution ---")
    print(entity_df["entity_type"].value_counts().to_string())


if __name__ == "__main__":
    main()
