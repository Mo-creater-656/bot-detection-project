import pandas as pd

def extract_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    features = pd.DataFrame()
    features['user_id'] = df['user_id']

    safe_following = df['following_count'].replace(0, 1)

    features['follower_following_ratio'] = df['followers_count'] / safe_following

    features['imbalanced_ratio_flag'] = (
        features['follower_following_ratio'] < 0.1
    ).astype(int)

    features['followers_count'] = df['followers_count']
    features['following_count'] = df['following_count']

    return features