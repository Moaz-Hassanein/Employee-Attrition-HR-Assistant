import json

from langchain_core.tools import tool

from ml.predict import predict_attrition
from rag.retriever import retrieve_documents
from graph_database.queries import (
    search_nodes,
    get_relationships,
    get_nodes,
    get_graph_schema,
    get_related_nodes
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
def hr_graph_search(
    name: str = None,
    label: str = None,
    relationship_type: str = None,
    target_label: str = None
) -> str:
    """Search the HR knowledge graph for structured HR information.

    Use this tool for:
    - Benefits available for specific job roles.
    - Policies applicable to specific job roles.
    - Training programs offered to specific job roles.
    - Departments and their job roles.
    - Relationships between HR concepts.
    - General graph structure and contents.

    Usage rules:
    - For benefits, always provide target_label="Benefit".
    - For policies, always provide target_label="Policy".
    - For training programs, always provide target_label="Training".
    - For departments, always provide target_label="Department".
    - When target_label is provided, do not omit it.
    - Use relationship_type when the relationship is explicitly known.
    - Do not perform a general node search when the user asks about a specific relationship category.

    Parameters:
    - name: Exact name of a node.
    - label: Label of the node to search for.
    - relationship_type: Relationship to search through.
      Allowed values: AVAILABLE_FOR, APPLIES_TO, BELONGS_TO, OFFERED_TO.
    - target_label: Optional label of the related node.

    Leave all parameters empty to retrieve the graph overview.
    Prefer this tool over hr_retention_search for questions
    about specific HR entities and their stored relationships.
    """
    try:
        if relationship_type is not None:
            if name is None:
                raise ValueError("A node name is required for relationship search.")

            results = get_related_nodes(
                name,
                relationship_type,
                target_label
            )

            return json.dumps({
                "status": "success" if results else "not_found",
                "type": "relationship_search",
                "results": results
            }, ensure_ascii=False, default=str)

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