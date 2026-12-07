import json

from langchain_core.tools import tool

from ml.predict import predict_attrition
from rag.retriever import retrieve_documents
from graph_database.queries import (
    search_nodes,
    get_relationships,
    get_nodes,
    get_graph_schema
)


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


@tool
def hr_graph_search(name: str = None, label: str = None) -> str:
    """
    Search the HR knowledge graph by node name, list nodes by label,
    or retrieve a general graph overview.
    """
    try:
        if name is None and label is None:
            result = get_graph_schema()

            return json.dumps({
                "status": "success",
                "type": "graph_overview",
                "data": result
            }, ensure_ascii=False, default=str)

        if label is not None and name is None:
            nodes = get_nodes(label)

            return json.dumps({
                "status": "success",
                "type": "label_search",
                "label": label,
                "nodes": nodes
            }, ensure_ascii=False, default=str)

        nodes = search_nodes(name, label)

        if not nodes:
            return json.dumps({
                "status": "not_found",
                "message": f"No graph nodes found for: {name}",
                "results": []
            }, ensure_ascii=False)

        relationships = get_relationships(name, label)

        return json.dumps({
            "status": "success",
            "type": "node_search",
            "nodes": nodes,
            "relationships": relationships
        }, ensure_ascii=False, default=str)

    except Exception as e:
        return json.dumps({
            "status": "error",
            "message": str(e)
        }, ensure_ascii=False)

@tool
def ask_user(question: str) -> str:
    """Ask the user for missing information required to answer their request."""
    return json.dumps(
        {
            "status": "waiting_for_user",
            "question": question
        },
        ensure_ascii=False
    )


TOOLS = [
    employee_attrition_prediction,
    hr_retention_search,
    hr_graph_search,
    ask_user
]