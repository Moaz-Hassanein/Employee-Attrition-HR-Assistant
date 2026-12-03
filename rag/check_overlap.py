
import json
from pathlib import Path

BASE_DIR = Path(__file__).parent
CHUNKS_FILE = BASE_DIR / "corpus" / "chunks" / "chunks.json"

with CHUNKS_FILE.open("r", encoding="utf-8") as file:
    chunks = json.load(file)


def find_overlap(current_text, next_text):
    current_words = current_text.split()
    next_words = next_text.split()

    max_size = min(len(current_words), len(next_words))

    for size in range(max_size, 0, -1):
        current_suffix = [
            word.lower() for word in current_words[-size:]
        ]
        next_prefix = [
            word.lower() for word in next_words[:size]
        ]

        if current_suffix == next_prefix:
            return size, " ".join(current_words[-size:])

    return 0, ""


for i in range(len(chunks) - 1):
    current = chunks[i]
    following = chunks[i + 1]

    if current["source"] != following["source"]:
        continue

    overlap_size, overlap_text = find_overlap(
        current["text"],
        following["text"]
    )

    print("=" * 80)
    print(f'{current["chunk_id"]} -> {following["chunk_id"]}')
    print("Actual word overlap:", overlap_size)
    print("Overlap text:", overlap_text[:300])
    print("Current ending:", current["text"][-150:])
    print("Next beginning:", following["text"][:150])
