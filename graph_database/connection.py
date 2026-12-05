from neo4j import GraphDatabase

from graph_database.config import (
    NEO4J_URI,
    NEO4J_USERNAME,
    NEO4J_PASSWORD
)


def get_driver():
    if not all([NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD]):
        raise ValueError("Neo4j connection settings are missing from .env.")

    return GraphDatabase.driver(
        NEO4J_URI,
        auth=(NEO4J_USERNAME, NEO4J_PASSWORD)
    )


if __name__ == "__main__":
    with get_driver() as driver:
        driver.verify_connectivity()
        print("Connected successfully")
