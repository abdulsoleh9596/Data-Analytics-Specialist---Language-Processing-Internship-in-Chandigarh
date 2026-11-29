import re
import string
import pandas as pd
import nltk
from collections import Counter
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag, word_tokenize

# Download required NLTK resources
for resource in ["punkt", "punkt_tab", "stopwords", "wordnet", "averaged_perceptron_tagger", "averaged_perceptron_tagger_eng"]:
    nltk.download(resource, quiet=True)

CONTRACTIONS = {
    "don't": "do not", "doesn't": "does not", "didn't": "did not",
    "can't": "cannot", "won't": "will not", "isn't": "is not",
    "aren't": "are not", "wasn't": "was not", "weren't": "were not",
    "it's": "it is", "i'm": "i am", "they're": "they are"
}

NEGATIONS = {"no", "not", "nor", "never", "neither", "none"}
CUSTOM_STOPWORDS = set(stopwords.words("english")) - NEGATIONS
lemmatizer = WordNetLemmatizer()

def get_wordnet_pos(treebank_tag: str):
    if treebank_tag.startswith("J"):
        return wordnet.ADJ
    elif treebank_tag.startswith("V"):
        return wordnet.VERB
    elif treebank_tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN

def preprocess_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    # 1. Strip HTML tags and URLs
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    # 2. Lowercase and expand contractions
    text = text.lower()
    for contraction, expanded in CONTRACTIONS.items():
        text = re.sub(r"\b" + re.escape(contraction) + r"\b", expanded, text)
    # 3. Remove digits and punctuation
    text = re.sub(r"\d+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    # 4. Tokenize, POS-tag, lemmatize, and prune stopwords
    tokens = word_tokenize(text)
    tagged_tokens = pos_tag(tokens)
    clean_tokens = [
        lemmatizer.lemmatize(tok, get_wordnet_pos(pos))
        for tok, pos in tagged_tokens
        if tok not in CUSTOM_STOPWORDS and len(tok) > 2
    ]
    return " ".join(clean_tokens)

def run_eda(df: pd.DataFrame, text_col: str = "review_text"):
    print("=== DATASET AUDIT ===")
    print(f"Total Records: {len(df)} | Missing Values: {df[text_col].isna().sum()}")
    df["clean_text"] = df[text_col].apply(preprocess_text)
    df["token_count"] = df["clean_text"].apply(lambda x: len(x.split()))
    print(f"Mean Clean Token Length: {df['token_count'].mean():.2f}")

    all_tokens = [tok for doc in df["clean_text"] for tok in doc.split()]
    vocab = set(all_tokens)
    print(f"Total Tokens: {len(all_tokens)} | Unique Vocabulary: {len(vocab)}")
    print("Top 10 Unigrams:", Counter(all_tokens).most_common(10))

    bigrams = list(nltk.ngrams(all_tokens, 2))
    print("Top 10 Bigrams:", Counter(bigrams).most_common(10))

if __name__ == "__main__":
    sample_data = pd.DataFrame({
        "review_text": [
            "<p>Great battery life! Doesn't overheat during heavy gaming.</p>",
            "Worst screen quality ever. Visit http://example.com for details.",
            "Audio is crisp, though the charging cable isn't durable.",
            "Amazing performance and fast delivery! Totally worth the price."
        ],
        "rating": [5, 1, 3, 5]
    })
    run_eda(sample_data)
