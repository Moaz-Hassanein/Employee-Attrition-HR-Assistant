"""Train the employee attrition classifier and save it.

Run from the repository root:
    python -m ml.train_model
"""
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from ml.features import (
    CATEGORICAL_FEATURES,
    DATA_PATH,
    FEATURES,
    MODEL_PATH,
    NUMERIC_FEATURES,
    POSITIVE_LABEL,
    TARGET,
)

RANDOM_STATE = 42
TEST_SIZE = 0.2


def load_data():
    df = pd.read_csv(DATA_PATH)

    missing_columns = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing_columns:
        raise ValueError(f"Dataset is missing columns: {missing_columns}")

    df = df[FEATURES + [TARGET]].dropna()
    X = df[FEATURES]
    y = (df[TARGET] == POSITIVE_LABEL).astype(int)  # 1 = left, 0 = stayed
    return X, y


def build_pipeline():
    preprocess = ColumnTransformer(
        [("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES)],
        remainder="passthrough",  # numeric columns go to the model unchanged
    )
    model = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=5,
        class_weight="balanced",  # only ~16% of employees left, so weight them up
        random_state=RANDOM_STATE,
    )
    return Pipeline([("preprocess", preprocess), ("model", model)])


def describe_inputs(X):
    """Record the values seen in training, so predict.py can reject impossible inputs."""
    return {
        "categories": {c: sorted(X[c].unique().tolist()) for c in CATEGORICAL_FEATURES},
        "numeric_ranges": {
            c: [float(X[c].min()), float(X[c].max())] for c in NUMERIC_FEATURES
        },
    }


def main():
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    roc_auc = roc_auc_score(y_test, y_prob)

    print(f"Training rows: {len(X_train)} | Test rows: {len(X_test)}")
    print(classification_report(y_test, y_pred, target_names=["Stayed", "Left"]))
    print(f"ROC-AUC: {roc_auc:.3f}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": pipeline,
            "features": FEATURES,
            **describe_inputs(X_train),
            "test_roc_auc": round(roc_auc, 3),
        },
        MODEL_PATH,
    )
    print(f"Model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
