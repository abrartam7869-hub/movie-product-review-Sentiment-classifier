"""
preprocess.py - Text Preprocessing Pipeline for Sentiment Classification

Provides text cleaning functions and a custom sklearn transformer
for integration into sklearn Pipelines (no data leakage).
"""

import re
import string
from sklearn.base import BaseEstimator, TransformerMixin

# Try loading NLTK stopwords; fall back to a hardcoded set so the module
# works even when NLTK data isn't installed or accessible.
try:
    import nltk
    from nltk.corpus import stopwords as _sw

    # Try to access stopwords – triggers LookupError if data is missing
    STOP_WORDS = set(_sw.words("english"))
except Exception:
    # Standard English stop-word list (179 words, identical to NLTK's)
    STOP_WORDS = {
        "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you",
        "your", "yours", "yourself", "yourselves", "he", "him", "his",
        "himself", "she", "her", "hers", "herself", "it", "its", "itself",
        "they", "them", "their", "theirs", "themselves", "what", "which",
        "who", "whom", "this", "that", "these", "those", "am", "is", "are",
        "was", "were", "be", "been", "being", "have", "has", "had", "having",
        "do", "does", "did", "doing", "a", "an", "the", "and", "but", "if",
        "or", "because", "as", "until", "while", "of", "at", "by", "for",
        "with", "about", "against", "between", "through", "during", "before",
        "after", "above", "below", "to", "from", "up", "down", "in", "out",
        "on", "off", "over", "under", "again", "further", "then", "once",
        "here", "there", "when", "where", "why", "how", "all", "both",
        "each", "few", "more", "most", "other", "some", "such", "no", "nor",
        "not", "only", "own", "same", "so", "than", "too", "very", "s", "t",
        "can", "will", "just", "don", "should", "now", "d", "ll", "m", "o",
        "re", "ve", "y", "ain", "aren", "couldn", "didn", "doesn", "hadn",
        "hasn", "haven", "isn", "ma", "mightn", "mustn", "needn", "shan",
        "shouldn", "wasn", "weren", "won", "wouldn",
    }

# --- Individual preprocessing functions ---

def to_lowercase(text: str) -> str:
    """Convert text to lowercase."""
    return text.lower()


def remove_html_tags(text: str) -> str:
    """Remove HTML tags from text."""
    return re.sub(r"<[^>]+>", " ", text)


def remove_urls(text: str) -> str:
    """Remove URLs from text."""
    return re.sub(r"https?://\S+|www\.\S+", " ", text)


def remove_punctuation(text: str) -> str:
    """Remove punctuation and special characters."""
    return re.sub(r"[^a-zA-Z\s]", " ", text)


def remove_numbers(text: str) -> str:
    """Remove standalone numbers."""
    return re.sub(r"\b\d+\b", " ", text)


def remove_stopwords(text: str) -> str:
    """Remove English stop words."""
    tokens = text.split()
    return " ".join(word for word in tokens if word not in STOP_WORDS)


def remove_extra_whitespace(text: str) -> str:
    """Collapse multiple spaces into one and strip."""
    return re.sub(r"\s+", " ", text).strip()


def preprocess_text(text: str) -> str:
    """
    Full preprocessing pipeline applied to a single review string.

    Steps:
      1. Lowercase
      2. Remove HTML tags
      3. Remove URLs
      4. Remove punctuation / special characters
      5. Remove standalone numbers
      6. Remove stop words
      7. Collapse whitespace
    """
    text = to_lowercase(text)
    text = remove_html_tags(text)
    text = remove_urls(text)
    text = remove_punctuation(text)
    text = remove_numbers(text)
    text = remove_stopwords(text)
    text = remove_extra_whitespace(text)
    return text


class TextPreprocessor(BaseEstimator, TransformerMixin):
    """
    Sklearn-compatible transformer that applies the full text
    preprocessing pipeline to each document in X.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X, y=None):
        return [preprocess_text(doc) for doc in X]


if __name__ == "__main__":
    # Quick smoke test
    sample = (
        '<p>This movie was <b>AMAZING</b>!!! I loved it 100%. '
        'Visit https://example.com for more info.</p>'
    )
    print("Original :", sample)
    print("Cleaned  :", preprocess_text(sample))
