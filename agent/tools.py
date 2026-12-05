import json

from langchain_core.tools import tool

from ml.predict import predict_attrition


@tool
def employee_attrition_prediction(features: dict) -> str:
    """Predict employee attrition risk using employee features.

    Required employee features:
    Department, JobRole, OverTime, Age, MonthlyIncome,
    JobSatisfaction, WorkLifeBalance, YearsAtCompany,
    YearsSinceLastPromotion, DistanceFromHome.

    Returns a JSON string containing prediction status,
    missing fields, validation errors, or attrition prediction.
    """
    result = predict_attrition(features)
    return json.dumps(result, ensure_ascii=False)