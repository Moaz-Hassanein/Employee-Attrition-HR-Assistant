"""Shared settings for the attrition classifier: which columns it uses and where files live.

Both train_model.py and predict.py import from here, so the feature list is defined once.
"""
from pathlib import Path

ML_DIR = Path(__file__).parent
DATA_PATH = ML_DIR / "data" / "ibm_hr_attrition.csv"
MODEL_PATH = ML_DIR / "model" / "attrition_model.joblib"

TARGET = "Attrition"
POSITIVE_LABEL = "Yes"

# Text columns: the model one-hot encodes them.
CATEGORICAL_FEATURES = ["Department", "JobRole", "OverTime"]

# Number columns. JobSatisfaction and WorkLifeBalance are 1-4 survey scores.
NUMERIC_FEATURES = [
    "Age",
    "MonthlyIncome",
    "JobSatisfaction",
    "WorkLifeBalance",
    "YearsAtCompany",
    "YearsSinceLastPromotion",
    "DistanceFromHome",
]

FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
