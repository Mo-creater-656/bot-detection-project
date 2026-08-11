import sys
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import joblib

# Allow importing from src/features (sibling folder)
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from features.metadata import extract_metadata_features
from features.behavior import extract_behavior_features
from features.interaction import extract_interaction_features
from features.linguistic import extract_linguistic_features


def load_data(profiles_path: str, activities_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    profiles_df = pd.read_csv(profiles_path, encoding='utf-8')
    activities_df = pd.read_csv(activities_path, encoding='utf-8')
    print(f"Profiles loaded: {profiles_df.shape[0]} rows, {profiles_df.shape[1]} columns")
    print(f"Activities loaded: {activities_df.shape[0]} rows, {activities_df.shape[1]} columns")
    return profiles_df, activities_df


def aggregate_activities_to_user_level(activities_df: pd.DataFrame) -> pd.DataFrame:
    agg = activities_df.groupby('user_id').agg(
        total_posts_logged=('activity_id', 'count'),
        avg_likes=('likes', 'mean'),
        avg_comments=('comments', 'mean'),
        avg_shares=('shares', 'mean'),
        avg_character_count=('character_count', 'mean'),
        avg_hashtag_count=('hashtag_count', 'mean'),
        avg_mention_count=('mention_count', 'mean'),
        url_usage_rate=('contains_url', 'mean'),
        weekend_posting_rate=('is_weekend', 'mean'),
        media_usage_rate=('has_media', 'mean'),
    ).reset_index()

    text_agg = activities_df.groupby('user_id')['content'].apply(
        lambda posts: ' '.join(posts.astype(str))
    ).reset_index()
    text_agg.columns = ['user_id', 'combined_post_text']

    agg = agg.merge(text_agg, on='user_id', how='left')
    return agg


def merge_datasets(profiles_df: pd.DataFrame, activities_agg_df: pd.DataFrame) -> pd.DataFrame:
    merged = profiles_df.merge(activities_agg_df, on='user_id', how='left')
    print(f"Merged dataset: {merged.shape[0]} rows, {merged.shape[1]} columns")
    return merged


def build_unified_feature_matrix(merged_df: pd.DataFrame) -> pd.DataFrame:
    """
    Runs all 4 feature extractors and joins them into one matrix, keyed on user_id.
    """
    print("\nExtracting metadata features...")
    metadata_feats = extract_metadata_features(merged_df)

    print("Extracting behavior features...")
    behavior_feats = extract_behavior_features(merged_df)

    print("Extracting interaction features...")
    interaction_feats = extract_interaction_features(merged_df)

    print("Extracting linguistic features (this takes longest)...")
    linguistic_feats = extract_linguistic_features(merged_df)

    # Join all 4 feature sets on user_id
    unified = metadata_feats.merge(behavior_feats, on='user_id')
    unified = unified.merge(interaction_feats, on='user_id')
    unified = unified.merge(linguistic_feats, on='user_id')

    # Attach the label
    unified = unified.merge(merged_df[['user_id', 'is_fake']], on='user_id')

    print(f"\nUnified feature matrix: {unified.shape[0]} rows, {unified.shape[1]} columns")
    return unified


def train_model(unified_df: pd.DataFrame):
    """
    Trains a Random Forest ensemble classifier on the unified feature matrix.
    """
    X = unified_df.drop(columns=['user_id', 'is_fake'])
    y = unified_df['is_fake']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"\nTraining set: {X_train.shape[0]} rows")
    print(f"Test set: {X_test.shape[0]} rows")

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        random_state=42,
        class_weight='balanced',
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print("\n--- Classification Report ---")
    print(classification_report(y_test, y_pred))

    print("--- Confusion Matrix ---")
    print(confusion_matrix(y_test, y_pred))

    print(f"\nROC-AUC Score: {roc_auc_score(y_test, y_proba):.4f}")

    return model, X_train, X_test, y_train, y_test


def assign_trust_score_and_tier(model, X: pd.DataFrame, user_ids: pd.Series) -> pd.DataFrame:
    """
    Converts model probabilities into a Composite Trust Score (0.0-1.0)
    and classifies each account into a risk tier.
    Trust Score = probability of being a REAL (legitimate) account.
    """
    fake_proba = model.predict_proba(X)[:, 1]  # probability of being fake
    trust_score = 1 - fake_proba  # invert: high trust = low fake probability

    def tier(score):
        if score >= 0.7:
            return "Legitimate"
        elif score >= 0.4:
            return "Suspicious"
        else:
            return "Malicious"

    results = pd.DataFrame({
        'user_id': user_ids,
        'trust_score': trust_score.round(3),
        'tier': [tier(s) for s in trust_score]
    })

    return results

if __name__ == "__main__":
    profiles_df, activities_df = load_data(
        profiles_path="data/raw_user_profiles.csv",
        activities_path="data/raw_user_activities.csv"
    )

    activities_agg_df = aggregate_activities_to_user_level(activities_df)
    merged_df = merge_datasets(profiles_df, activities_agg_df)

    unified_df = build_unified_feature_matrix(merged_df)

    # Save the unified matrix for reuse (e.g., in notebooks or the dashboard)
    unified_df.to_csv("data/unified_feature_matrix.csv", index=False)
    print("\nUnified feature matrix saved to data/unified_feature_matrix.csv")

    model, X_train, X_test, y_train, y_test = train_model(unified_df)

    # Save the trained model
    os.makedirs("src/models/saved", exist_ok=True)
    joblib.dump(model, "src/models/saved/bot_detector_rf.pkl")
    print("\nModel saved to src/models/saved/bot_detector_rf.pkl")
    # Score all users and assign tiers
    X_full = unified_df.drop(columns=['user_id', 'is_fake'])
    trust_results = assign_trust_score_and_tier(model, X_full, unified_df['user_id'])
    trust_results.to_csv("data/trust_scores.csv", index=False)

    print("\n--- Trust Score Distribution ---")
    print(trust_results['tier'].value_counts())
    print("\nSample results:")
    print(trust_results.head(10))