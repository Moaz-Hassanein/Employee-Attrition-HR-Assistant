import pandas as pd

from graph_database.connection import get_driver
from graph_database.config import (
    ROLES_PATH,
    DOCUMENTS_DIR,
    NEO4J_DATABASE,
    LABELS,
    RELATIONSHIPS
)


def create_constraints(driver):
    with driver.session(database=NEO4J_DATABASE) as session:
        for label in LABELS:
            query = f"""
                CREATE CONSTRAINT IF NOT EXISTS
                FOR (n:{label})
                REQUIRE n.name IS UNIQUE
            """
            session.run(query).consume()


def load_roles(driver):
    df = pd.read_csv(ROLES_PATH)
    records = df.to_dict("records")

    query = """
        UNWIND $records AS row

        MERGE (d:Department {name: row.Department})

        MERGE (j:JobRole {name: row.JobRole})

        MERGE (j)-[:BELONGS_TO]->(d)
    """

    with driver.session(database=NEO4J_DATABASE) as session:
        session.run(query, records=records).consume()

    print("Roles and departments loaded successfully")


def parse_document(text):
    lines = text.strip().splitlines()

    name = lines[0].lstrip("#").strip()
    label = lines[1].split(":", 1)[1].strip()

    eligible_roles = [
        role.strip()
        for role in lines[3].split(":", 1)[1].split(",")
        if role.strip()
    ]

    description = "\n".join(lines[4:]).strip()

    return {
        "name": name,
        "label": label,
        "eligible_roles": eligible_roles,
        "description": description
    }


def load_resources(driver):
    files = DOCUMENTS_DIR.rglob("*.md")

    with driver.session(database=NEO4J_DATABASE) as session:
        for file in files:
            text = file.read_text(encoding="utf-8")
            resource = parse_document(text)

            label = resource["label"]

            if label not in RELATIONSHIPS:
                raise ValueError(f"Invalid label: {label}")

            relationship = RELATIONSHIPS[label]

            query = f"""
                MERGE (n:{label} {{name: $name}})
                SET n.description = $description
            """

            session.run(query, **resource).consume()

            query = f"""
                MATCH (n:{label} {{name: $name}})
                UNWIND $eligible_roles AS role
                MATCH (j:JobRole)
                WHERE toLower(trim(j.name)) = toLower(trim(role))
                OR toLower(trim(role)) IN ["all", "all roles"]
                MERGE (n)-[:{relationship}]->(j)
            """

            session.run(query, **resource).consume()

            print(f"Loaded: {resource['name']}")

    print("Resources loaded successfully")


def main():
    with get_driver() as driver:
        create_constraints(driver)
        load_roles(driver)
        load_resources(driver)

    print("Graph built successfully")


if __name__ == "__main__":
    main()
