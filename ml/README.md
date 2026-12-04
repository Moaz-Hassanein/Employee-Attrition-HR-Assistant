# ML tool: employee attrition classifier

Predicts whether an employee is likely to leave (classification: Yes/No + probability).

## Files
| File | What it does |
|---|---|
| `data/ibm_hr_attrition.csv` | IBM HR Attrition dataset, 1,470 fictional employees (see `data/SOURCE.md`) |
| `features.py` | The 10 input columns and the file paths, defined once |
| `train_model.py` | Loads the data, trains the model, prints test scores, saves the model |
| `model/attrition_model.joblib` | The saved model plus the allowed values for each input |
| `predict.py` | `predict_attrition(features: dict) -> dict`, the function the agent calls |
| `test_predict.py` | Tests for the function |

## How it works
1. **Data:** 10 columns an HR user can easily give: Department, JobRole, OverTime, Age, MonthlyIncome,
   JobSatisfaction (1-4), WorkLifeBalance (1-4), YearsAtCompany, YearsSinceLastPromotion, DistanceFromHome.
   Target: `Attrition` (Yes = 1, No = 0). Gender and marital status are deliberately not used.
2. **Preprocessing:** the 3 text columns are one-hot encoded (one 0/1 column per value); numbers are used as-is
   (a random forest does not need scaling).
3. **Model:** `RandomForestClassifier` with 300 trees and `class_weight="balanced"`, because only ~16% of
   employees left; without the weighting the model would mostly predict "stays".
4. **Evaluation:** 80/20 stratified split. Test results: recall for "left" 0.62, ROC-AUC 0.74.
5. **Prediction:** the input is checked against the values seen in training. The function never crashes; it
   returns a `status`:
   - `ok`: prediction, `attrition_risk` (0-1), the inputs used and a disclaimer
   - `missing_information`: lists `missing_fields`, so the agent can ask the user for them
   - `invalid_input`: lists what is wrong (unknown job role, satisfaction 9, text instead of a number...)
   - `error`: the model file could not be loaded

## Run it (from the repository root)
```bash
python -m pip install -r requirements.txt
python -m ml.train_model      # retrain and save the model (optional, the model is committed)
python -m ml.predict          # three example calls: valid, missing fields, invalid values
python -m pytest ml           # tests
```

## Use it from the agent
```python
from ml.predict import predict_attrition

result = predict_attrition({"Department": "Sales", "JobRole": "Sales Executive", "OverTime": "Yes", ...})
```

Predictions are statistical estimates for HR support only and must not be used to make real employment decisions.
