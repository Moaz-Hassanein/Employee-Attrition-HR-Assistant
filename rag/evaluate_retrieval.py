from pathlib import Path

import chromadb
from fastembed import TextEmbedding


BASE_DIR = Path(__file__).parent
DB_DIR = BASE_DIR / "chroma_db"

MODEL_NAME = "BAAI/bge-small-en-v1.5"
COLLECTION_NAME = "hr_retention"
TOP_K = 5

QUESTIONS = [
    "What are the main factors influencing employee turnover intention?",
    "How does work-life balance affect employee retention?",
    "What organizational practices help employees stay longer?",
    "How are job satisfaction and turnover intention related?",
    "What factors influence employees' decisions to leave their jobs?",
]

client = chromadb.PersistentClient(path=str(DB_DIR))
collection = client.get_collection(name=COLLECTION_NAME)
model = TextEmbedding(model_name=MODEL_NAME)

question_scores = []

for question_number, question in enumerate(QUESTIONS, start=1):
    query_embedding = list(model.query_embed([question]))[0]

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=TOP_K,
        include=["documents", "metadatas", "distances"],
    )

    print("\n" + "=" * 80)
    print(f"Question {question_number}: {question}")

    relevant_count = 0

    for i in range(TOP_K):
        print("\n" + "-" * 80)
        print(f"Result {i + 1}")
        print(f"Source: {results['metadatas'][0][i]['source']}")
        print(f"Distance: {results['distances'][0][i]:.4f}")
        print(results["documents"][0][i][:1000])

        while True:
            answer = input("Relevant? (y/n): ").strip().lower()
            if answer in {"y", "n"}:
                break

        if answer == "y":
            relevant_count += 1

    precision = relevant_count / TOP_K
    question_scores.append(precision)

    print(f"\nRelevant: {relevant_count}/{TOP_K}")
    print(f"Precision@5: {precision:.2f}")

print("\n" + "=" * 80)
print("EVALUATION SUMMARY")

for i, score in enumerate(question_scores, start=1):
    print(f"Question {i}: Precision@5 = {score:.2f}")

mean_precision = sum(question_scores) / len(question_scores)
print(f"\nMean Precision@5: {mean_precision:.2f}")
