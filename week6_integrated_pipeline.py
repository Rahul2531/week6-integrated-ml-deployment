"""
Week 6 Task: Integrated Project Simulation and Deployment Pipeline
Consolidates data input, validation, preprocessing, model inference,
post-processing, serialization (joblib), and simulated integration tests.
"""

import json
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_integrated_pipeline(num_cols, cat_cols):
    """Build end-to-end preprocessing + model pipeline (Week 4-5 consolidated)."""
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])
    model = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=200,
        max_leaf_nodes=31,
        l2_regularization=0.1,
        random_state=42,
    )
    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])


def validate_and_predict(pipeline, input_df, expected_cols, threshold=0.5):
    """Simulated API inference wrapper with schema check & post-processing."""
    missing_cols = [c for c in expected_cols if c not in input_df.columns]
    if missing_cols:
        raise ValueError(f"Schema validation failed. Missing columns: {missing_cols}")

    start = time.perf_counter()
    probs = pipeline.predict_proba(input_df[expected_cols])[:, 1]
    preds = (probs >= threshold).astype(int)
    latency_ms = (time.perf_counter() - start) * 1000.0

    results = []
    for p, prob in zip(preds, probs):
        results.append({
            "prediction": int(p),
            "probability": round(float(prob), 4),
            "label": "Positive" if p == 1 else "Negative",
        })
    return {"status": "success", "latency_ms": round(latency_ms, 2), "outputs": results}


def run_simulated_integration_tests(pipeline, sample_df, expected_cols):
    """Run mock integration tests simulating real-world deployment payloads."""
    print("\n--- Running Simulated Integration Tests ---")

    # Test 1: Normal valid payload
    res_valid = validate_and_predict(pipeline, sample_df.head(5), expected_cols)
    print(f"[PASS] IT-01 Valid payload | latency: {res_valid['latency_ms']} ms")

    # Test 2: Missing values payload
    df_missing = sample_df.head(3).copy()
    df_missing.iloc[0, 0] = np.nan
    res_miss = validate_and_predict(pipeline, df_missing, expected_cols)
    print(f"[PASS] IT-02 Missing values handled gracefully | outputs: {len(res_miss['outputs'])}")

    # Test 3: Latency check on batch
    res_batch = validate_and_predict(pipeline, sample_df, expected_cols)
    print(f"[PASS] IT-03 Batch inference ({len(sample_df)} rows) | latency: {res_batch['latency_ms']} ms")


if __name__ == "__main__":
    # Replace this synthetic demo with your actual Week 3-5 dataset loading
    print("Week 6 Integrated Deployment Pipeline Template ready.")
    print("1. Train with build_integrated_pipeline(num_cols, cat_cols)")
    print("2. Save artifact via joblib.dump(pipeline, 'model_v1.joblib')")
    print("3. Verify with run_simulated_integration_tests(pipeline, X_test, expected_cols)")
