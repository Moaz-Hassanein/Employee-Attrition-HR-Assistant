import os
from pathlib import Path
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
GRAPH_DIR = Path(__file__).resolve().parent

DATA_DIR = GRAPH_DIR / "data"
GRAPH_DATA_DIR = DATA_DIR / "graph"

ROLES_PATH = GRAPH_DATA_DIR / "roles.csv"
DOCUMENTS_DIR = GRAPH_DATA_DIR / "documents"

load_dotenv(PROJECT_ROOT / ".env")


# Neo4j configuration
NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE")


# Node labels
LABELS = [
    "Department",
    "JobRole",
    "Benefit",
    "Policy",
    "Training"
]


# Resource relationships
RELATIONSHIPS = {
    "Benefit": "AVAILABLE_FOR",
    "Training": "OFFERED_TO",
    "Policy": "APPLIES_TO"
}
