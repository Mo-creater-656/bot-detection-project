import pandas as pd

def extract_metadata_features(df: pd.DataFrame) -> pd.DataFrame:
    features = pd.DataFrame()
    features['user_id'] = df['user_id']

    features['profile_completeness'] = df['profile_completeness']
    features['has_profile_picture'] = df['profile_picture'].astype(int)
    features['has_banner'] = df['profile_banner'].astype(int)
    features['has_bio'] = df['has_bio'].astype(int)
    features['has_website'] = df['has_website'].astype(int)
    features['has_location'] = df['has_location'].astype(int)

    features['is_verified'] = df['is_verified'].astype(int)
    features['is_private'] = df['is_private'].astype(int)

    features['account_age_days'] = df['account_age_days']

    features['metadata_score'] = (
        features['profile_completeness'] * 0.3 +
        features['has_profile_picture'] * 0.15 +
        features['has_bio'] * 0.15 +
        features['has_website'] * 0.1 +
        features['has_location'] * 0.1 +
        features['is_verified'] * 0.2
    )

    return features