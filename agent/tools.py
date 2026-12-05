import json

from langchain_core.tools import tool

from ml.predict import predict_attrition
from rag.retriever import retrieve_documents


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


@tool
def hr_retention_search(query: str) -> str:
    """Search HR retention documents for relevant information about employee attrition,
    job satisfaction, engagement, work-life balance, and retention strategies.
    """
    try:
        results = retrieve_documents(query)

        if not results:
            return json.dumps(
                {"status": "no_results", "results": []},
                ensure_ascii=False
            )

        return json.dumps(
            {"status": "ok", "results": results},
            ensure_ascii=False
        )

    except Exception as exc:
        return json.dumps(
            {"status": "error", "message": str(exc)},
            ensure_ascii=False
        )