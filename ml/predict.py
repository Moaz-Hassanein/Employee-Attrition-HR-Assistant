"""Prediction function for the attrition classifier (the ML tool the agent calls).

predict_attrition(features) never raises: it always returns a JSON-ready dict with a "status":
    "ok"                   -> prediction made
    "missing_information"  -> some fields are missing; the agent should ask the user for them
    "invalid_input"        -> some values are wrong; "errors" says which and why
    "error"                -> the model could not be loaded or run

Try it from the repository root:
    python -m ml.predict
"""
import json
from functools import lru_cache

import joblib
import pandas as pd

from ml.features import CATEGORICAL_FEATURES, FEATURES, MODEL_PATH, NUMERIC_FEATURES

DISCLAIMER = (
    "This is a statistical estimate for HR support only. "
    "It must not be used to make real employment decisions."
)


@lru_cache(maxsize=1)
def load_model():
    return joblib.load(MODEL_PATH)


def is_missing(value):
    return value is None or (isinstance(value, str) and not value.strip())


def validate(features, bundle):
    """Return (clean_row, missing_fields, errors)."""
    missing = [f for f in FEATURES if is_missing(features.get(f))]
    errors = []
    row = {}

    for name in CATEGORICAL_FEATURES:
        if name in missing:
            continue
        allowed = bundle["categories"][name]
        value = str(features[name]).strip()
        match = next((a for a in allowed if a.lower() == value.lower()), None)
        if match is None:
            errors.append(f"{name}: '{value}' is not one of {allowed}")
        else:
            row[name] = match

    for name in NUMERIC_FEATURES:
        if name in missing:
            continue
        low, high = bundle["numeric_ranges"][name]
        try:
            value = float(features[name])
        except (TypeError, ValueError, OverflowError):
            errors.append(f"{name}: '{features[name]}' is not a number")
            continue
        if not low <= value <= high:
            errors.append(f"{name}: {value:g} is outside the range {low:g}-{high:g}")
        else:
            row[name] = value

    return row, missing, errors


def predict_attrition(features):
    if not isinstance(features, dict):
        return {"status": "invalid_input", "errors": ["Input must be a dictionary of employee features."]}

    try:
        bundle = load_model()
    except Exception as exc:  # missing or unreadable model file
        return {"status": "error", "message": f"Could not load the model: {exc}"}

    try:
        row, missing, errors = validate(features, bundle)
        ignored = sorted(str(key) for key in features if key not in FEATURES)
    except Exception as exc:  # anything odd inside the input itself
        return {"status": "invalid_input", "errors": [f"Could not read the input: {exc}"]}

    if errors:
        return {"status": "invalid_input", "errors": errors, "ignored_fields": ignored}
    if missing:
        return {
            "status": "missing_information",
            "missing_fields": missing,
            "message": "Ask the user for these fields before predicting.",
        }

    try:
        X = pd.DataFrame([row], columns=FEATURES)
        probability = float(bundle["pipeline"].predict_proba(X)[0, 1])
        label = int(bundle["pipeline"].predict(X)[0])
    except Exception as exc:
        return {"status": "error", "message": f"Prediction failed: {exc}"}

    return {
        "status": "ok",
        "prediction": "Likely to leave" if label == 1 else "Likely to stay",
        "attrition_risk": round(probability, 3),
        "inputs_used": row,
        "ignored_fields": ignored,
        "disclaimer": DISCLAIMER,
    }


if __name__ == "__main__":
    example = {
        "Department": "Sales",
        "JobRole": "Sales Representative",
        "OverTime": "Yes",
        "Age": 26,
        "MonthlyIncome": 2500,
        "JobSatisfaction": 1,
        "WorkLifeBalance": 2,
        "YearsAtCompany": 1,
        "YearsSinceLastPromotion": 0,
        "DistanceFromHome": 20,
    }
    print(json.dumps(predict_attrition(example), indent=2))
    print(json.dumps(predict_attrition({"Department": "Sales", "Age": 30}), indent=2))
    print(json.dumps(predict_attrition({**example, "JobSatisfaction": 9, "OverTime": "maybe"}), indent=2))
