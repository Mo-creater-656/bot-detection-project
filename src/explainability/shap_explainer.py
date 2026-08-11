import sys
import os
import pandas as pd
import shap
import joblib
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))


def load_model_and_data(model_path: str, unified_matrix_path: str):
    """
    Loads the trained model and the unified feature matrix used to train it.
    """
    model = joblib.load(model_path)
    df = pd.read_csv(unified_matrix_path)
    X = df.drop(columns=['user_id', 'is_fake'])
    return model, X, df


def compute_shap_values(model, X: pd.DataFrame):
    """
    Computes SHAP values for the trained tree-based model.
    """
    print("Building SHAP explainer (this may take a minute)...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    # Handle different SHAP output formats across versions:
    # - list of arrays (older versions): [class_0_values, class_1_values]
    # - 3D array (newer versions): (samples, features, classes)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    elif shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]

    return explainer, shap_values


def plot_global_importance(shap_values, X: pd.DataFrame, output_path: str = "data/shap_global_importance.png"):
    """
    Saves a bar chart of global feature importance (mean absolute SHAP value per feature).
    """
    plt.figure()
    shap.summary_plot(shap_values, X, plot_type="bar", show=False)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Global feature importance chart saved to {output_path}")


def get_top_features_table(shap_values, X: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """
    Returns a ranked table of the most influential features overall.
    """
    import numpy as np
    mean_abs_shap = pd.DataFrame({
        'feature': X.columns,
        'mean_abs_shap_value': abs(shap_values).mean(axis=0)
    }).sort_values('mean_abs_shap_value', ascending=False).reset_index(drop=True)

    return mean_abs_shap.head(top_n)


if __name__ == "__main__":
    model, X, df = load_model_and_data(
        model_path="src/models/saved/bot_detector_rf.pkl",
        unified_matrix_path="data/unified_feature_matrix.csv"
    )

    explainer, shap_values = compute_shap_values(model, X)

    plot_global_importance(shap_values, X)

    top_features = get_top_features_table(shap_values, X)
    print("\n--- Top 10 Most Influential Features (Global) ---")
    print(top_features)

    top_features.to_csv("data/shap_top_features.csv", index=False)
    print("\nSaved to data/shap_top_features.csv")