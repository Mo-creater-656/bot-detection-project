import pandas as pd
import numpy as np
import re
from collections import Counter
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

# Initialize once (avoids reloading on every row)
sia = SentimentIntensityAnalyzer()
stop_words = set(stopwords.words('english'))

# Common scam/spam trigger phrases (expand this list as needed)
SCAM_KEYWORDS = [
    'click here', 'free money', 'work from home', 'made $', 'earn $',
    'limited time', 'act now', 'guaranteed', 'no experience needed',
    'dm me', 'link in bio', 'giveaway', 'you won', 'claim your',
    'investment opportunity', 'crypto', 'double your'
]


def _safe_text(text) -> str:
    """Handles missing/NaN text gracefully."""
    if pd.isna(text) or text == "":
        return ""
    return str(text)


def compute_lexical_diversity(text: str) -> float:
    """
    Ratio of unique words to total words.
    Low diversity = repetitive, scripted, bot-like language.
    """
    text = _safe_text(text)
    if not text:
        return 0.0
    tokens = word_tokenize(text.lower())
    tokens = [t for t in tokens if t.isalpha()]
    if len(tokens) == 0:
        return 0.0
    return len(set(tokens)) / len(tokens)


def compute_duplicate_phrase_ratio(text: str) -> float:
    """
    Detects repeated phrasing within a user's combined posts.
    Bots often repost near-identical content.
    """
    text = _safe_text(text)
    if not text:
        return 0.0
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip().lower() for s in sentences if s.strip()]
    if len(sentences) <= 1:
        return 0.0
    counts = Counter(sentences)
    duplicates = sum(c for c in counts.values() if c > 1)
    return duplicates / len(sentences)


def compute_scam_keyword_count(text: str) -> int:
    """
    Counts occurrences of common scam/spam trigger phrases.
    """
    text = _safe_text(text).lower()
    return sum(text.count(keyword) for keyword in SCAM_KEYWORDS)


def compute_sentiment_polarity(text: str) -> float:
    """
    VADER compound sentiment score (-1 negative to +1 positive).
    Extreme/uniform sentiment across posts can indicate scripted content.
    """
    text = _safe_text(text)
    if not text:
        return 0.0
    return sia.polarity_scores(text)['compound']


def compute_stopword_ratio(text: str) -> float:
    """
    Ratio of stopwords to total words.
    Unusually low ratio can indicate keyword-stuffed/scripted spam.
    """
    text = _safe_text(text)
    if not text:
        return 0.0
    tokens = word_tokenize(text.lower())
    tokens = [t for t in tokens if t.isalpha()]
    if len(tokens) == 0:
        return 0.0
    stopword_count = sum(1 for t in tokens if t in stop_words)
    return stopword_count / len(tokens)


def extract_linguistic_features(df: pd.DataFrame, text_column: str = 'combined_post_text') -> pd.DataFrame:
    """
    Extracts NLP-based linguistic features from combined post text per user.
    Expects df to have 'user_id' and a text column (default: combined_post_text).
    """
    features = pd.DataFrame()
    features['user_id'] = df['user_id']

    print("Computing lexical diversity...")
    features['lexical_diversity'] = df[text_column].apply(compute_lexical_diversity)

    print("Computing duplicate phrase ratio...")
    features['duplicate_phrase_ratio'] = df[text_column].apply(compute_duplicate_phrase_ratio)

    print("Computing scam keyword count...")
    features['scam_keyword_count'] = df[text_column].apply(compute_scam_keyword_count)

    print("Computing sentiment polarity...")
    features['sentiment_polarity'] = df[text_column].apply(compute_sentiment_polarity)

    print("Computing stopword ratio...")
    features['stopword_ratio'] = df[text_column].apply(compute_stopword_ratio)

    return features


if __name__ == "__main__":
    # Quick standalone test
    sample = pd.DataFrame({
        'user_id': ['u1', 'u2'],
        'combined_post_text': [
            "Made $1000 from home! Click here to claim your free money now!",
            "Had a great day at the park with my family. Feeling grateful."
        ]
    })
    result = extract_linguistic_features(sample)
    print(result)