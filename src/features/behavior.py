import pandas as pd
import numpy as np

def extract_behavior_features(df: pd.DataFrame) -> pd.DataFrame:
    features = pd.DataFrame()
    features['user_id'] = df['user_id']

    safe_age = df['account_age_days'].replace(0, 1)

    features['posts_per_day'] = df['posts_count'] / safe_age

    velocity_threshold = features['posts_per_day'].quantile(0.95)
    features['high_velocity_flag'] = (
        features['posts_per_day'] > velocity_threshold
    ).astype(int)

    features['new_account_high_activity'] = (
        (df['account_age_days'] < 30) & (df['posts_count'] > 50)
    ).astype(int)

    return features