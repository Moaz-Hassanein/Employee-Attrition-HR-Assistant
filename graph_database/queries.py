from graph_database.connection import get_driver
from graph_database.config import NEO4J_DATABASE, LABELS


def execute_query(query, **parameters):
    with get_driver() as driver:
        with driver.session(database=NEO4J_DATABASE) as session:
            result = session.run(query, **parameters)
            return result.data()


def search_nodes(name, label=None):
    if label is not None and label not in LABELS:
        raise ValueError(f"Invalid label: {label}")

    query = """
        MATCH (n)
        WHERE toLower(n.name) = toLower($name)
        AND ($label IS NULL OR $label IN labels(n))
        RETURN labels(n)[0] AS type,
            properties(n) AS node
    """

    return execute_query(query, name=name, label=label)


def get_relationships(name, label=None):
    if label is not None and label not in LABELS:
        raise ValueError(f"Invalid label: {label}")

    query = """
        MATCH (n)-[r]-(m)
        WHERE toLower(n.name) = toLower($name)
        AND ($label IS NULL OR $label IN labels(n))
        RETURN DISTINCT
            n.name AS source_name,
            labels(n)[0] AS source_type,
            type(r) AS relationship,
            m.name AS target_name,
            labels(m)[0] AS target_type
    """

    return execute_query(query, name=name, label=label)


def get_related_nodes(source_name, relationship_type, target_label=None):
    if target_label is not None and target_label not in LABELS:
        raise ValueError(f"Invalid label: {target_label}")

    allowed_relationships = {
        "APPLIES_TO",
        "AVAILABLE_FOR",
        "BELONGS_TO",
        "OFFERED_TO"
    }

    if relationship_type not in allowed_relationships:
        raise ValueError(f"Invalid relationship: {relationship_type}")

    query = """
        MATCH (source {name: $source_name})-[r]-(target)
        WHERE type(r) = $relationship_type
        AND ($target_label IS NULL OR $target_label IN labels(target))
        RETURN
            source.name AS source_name,
            labels(source)[0] AS source_type,
            type(r) AS relationship,
            target.name AS target_name,
            labels(target)[0] AS target_type,
            properties(target) AS target_properties
        ORDER BY target.name
    """

    return execute_query(
        query,
        source_name=source_name,
        relationship_type=relationship_type,
        target_label=target_label
    )


def get_nodes(label):
    if label not in LABELS:
        raise ValueError(f"Invalid label: {label}")

    query = f"""
        MATCH (n:{label})
        RETURN labels(n)[0] AS type,
            properties(n) AS node
        ORDER BY n.name
    """

    return execute_query(query)


def get_graph_schema():
    query = """
        MATCH (n)
        UNWIND labels(n) AS label
        WITH label, count(n) AS node_count
        ORDER BY label
        WITH collect({
            label: label,
            count: node_count
        }) AS node_labels

        MATCH ()-[r]->()
        WITH node_labels,
            type(r) AS relationship,
            count(r) AS relationship_count
        ORDER BY relationship
        WITH node_labels,
            collect({
                relationship: relationship,
                count: relationship_count
            }) AS relationships

        RETURN node_labels, relationships
    """

    return execute_query(query)


if __name__ == "__main__":
    from pprint import pprint

    pprint(search_nodes("MANAGER"))
    pprint(search_nodes("manager"))
    pprint(search_nodes("Unknown"))
    pprint(search_nodes("Manager", "Policy"))
    pprint(search_nodes("Employee"))
