"""
YuvaIntern - Data Analytics Specialist (Language Processing)
Week 4: Advanced Analysis and Reporting of Language Trends using NLP Techniques
Author: Abdul Soleh
"""

import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.decomposition import NMF


def load_diachronic_abstracts() -> pd.DataFrame:
    """
    Generates a representative multi-year research corpus (2020-2025) modeled on arXiv CS abstracts.
    Replace with `pd.read_csv('data/arxiv_cs_2020_2025.csv')` for full corpus analysis.
    """
    corpus = [
        # 2020-2021: Traditional Supervised, CNNs, Edge IoT
        (2020, "Convolutional neural networks achieve strong image classification accuracy on benchmark datasets."),
        (2020, "Edge computing architectures reduce latency for real-time internet of things sensor networks."),
        (2020, "Graph neural networks model relational node representations in citation and social graphs."),
        (2020, "Gradient boosted decision trees outperform deep models on structured tabular datasets."),
        (2021, "Federated learning preserves user privacy across distributed edge devices without centralizing data."),
        (2021, "Self-supervised contrastive learning improves visual representation learning without manual labels."),
        (2021, "Transformer attention mechanisms replace recurrent neural networks in machine translation tasks."),
        (2021, "Lightweight convolutional models enable low-power object detection on embedded IoT hardware."),
        # 2022-2023: Foundation Models, Diffusion, Prompting
        (2022, "Diffusion probabilistic models generate high-resolution photorealistic images from text prompts."),
        (2022, "Large language models demonstrate emergent few-shot reasoning via chain-of-thought prompting."),
        (2022, "Multimodal vision-language pretraining aligns image encoders with natural language descriptions."),
        (2022, "Algorithmic fairness auditing mitigates demographic bias in automated clinical decision systems."),
        (2023, "Instruction tuning and reinforcement learning from human feedback align large language models."),
        (2023, "Parameter-efficient fine-tuning with low-rank adaptation reduces GPU memory for foundation models."),
        (2023, "Retrieval-augmented generation grounds large language models in external knowledge bases."),
        (2023, "Multimodal foundation models unify visual question answering and document understanding."),
        # 2024-2025: Agentic Workflows, Reasoning Models, Efficient Inference
        (2024, "Autonomous LLM agents use tool calling and iterative planning to solve complex coding tasks."),
        (2024, "Test-time compute scaling improves mathematical and logical reasoning in large language models."),
        (2024, "Quantization and speculative decoding accelerate low-latency inference for foundation models."),
        (2024, "Retrieval-augmented generation pipelines reduce hallucination in enterprise domain applications."),
        (2025, "Multi-agent orchestration frameworks coordinate specialized reasoning models for software engineering."),
        (2025, "Small language models distilled from frontier models enable on-device edge reasoning."),
        (2025, "Mechanistic interpretability reveals sparse feature circuits inside transformer language models."),
        (2025, "Multimodal reasoning agents integrate video, audio, and code execution in real time."),
    ]
    return pd.DataFrame(corpus, columns=["year", "abstract"])


def preprocess_academic_text(text: str) -> str:
    """Cleans scientific abstracts while preserving hyphenated technical compound terms."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def fit_nmf_topic_model(df: pd.DataFrame, n_topics: int = 4):
    """Extracts latent research themes using TF-IDF (1,2) and Non-Negative Matrix Factorization."""
    custom_stopwords = list(ENGLISH_STOP_WORDS.union({"models", "model", "using", "based", "tasks"}))

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_df=0.85,
        min_df=1,
        stop_words=custom_stopwords,
    )
    tfidf_matrix = vectorizer.fit_transform(df["clean_abstract"])

    nmf = NMF(
        n_components=n_topics,
        init="nndsvda",
        random_state=42,
        max_iter=500,
    )
    doc_topic_matrix = nmf.fit_transform(tfidf_matrix)

    # Normalize document-topic weights so each document sums to 1.0
    row_sums = doc_topic_matrix.sum(axis=1, keepdims=True)
    doc_topic_norm = np.divide(doc_topic_matrix, row_sums, where=row_sums != 0)

    feature_names = vectorizer.get_feature_names_out()
    topic_labels = {}
    print("\n--- Discovered NMF Topics & Top Keywords ---")
    for idx, topic_weights in enumerate(nmf.components_):
        top_indices = topic_weights.argsort()[::-1][:6]
        top_terms = [feature_names[i] for i in top_indices]
        label = f"Topic {idx + 1}: {', '.join(top_terms[:2]).title()}"
        topic_labels[idx] = label
        print(f"{label} -> [{', '.join(top_terms)}]")

    return doc_topic_norm, topic_labels


def compute_and_plot_trends(df: pd.DataFrame, doc_topic_norm: np.ndarray, topic_labels: dict):
    """Aggregates annual topic prevalence shares and saves a trend line chart."""
    topic_cols = [topic_labels[i] for i in range(doc_topic_norm.shape[1])]
    topic_df = pd.DataFrame(doc_topic_norm, columns=topic_cols)
    combined = pd.concat([df[["year"]], topic_df], axis=1)

    annual_trends = combined.groupby("year")[topic_cols].mean() * 100
    print("\n--- Annual Topic Prevalence Share (%) (2020–2025) ---")
    print(annual_trends.round(2).to_string())

    # Plot temporal evolution
    plt.figure(figsize=(10, 5.5))
    for col in topic_cols:
        plt.plot(annual_trends.index, annual_trends[col], marker="o", linewidth=2.2, label=col)

    plt.title("Diachronic Evolution of NLP & AI Research Topics (2020–2025)", fontsize=13, fontweight="bold")
    plt.xlabel("Publication Year", fontsize=11)
    plt.ylabel("Mean Topic Prevalence (%)", fontsize=11)
    plt.xticks(annual_trends.index)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="best", frameon=True)
    plt.tight_layout()
    plt.savefig("language_trends_2020_2025.png", dpi=300)
    print("\nSaved trend chart to: language_trends_2020_2025.png")


def main():
    print("=== Week 4: Advanced Language Trends & NMF Topic Modeling ===")
    df = load_diachronic_abstracts()
    df["clean_abstract"] = df["abstract"].apply(preprocess_academic_text)

    doc_topic_norm, topic_labels = fit_nmf_topic_model(df, n_topics=4)
    compute_and_plot_trends(df, doc_topic_norm, topic_labels)


if __name__ == "__main__":
    main()
