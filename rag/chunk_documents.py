import json
from pathlib import Path

from transformers import AutoTokenizer


BASE_DIR = Path(__file__).parent
INPUT_DIR = BASE_DIR / "corpus" / "extracted_text"
OUTPUT_DIR = BASE_DIR / "corpus" / "chunks"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TOKENIZER_NAME = "bert-base-uncased"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120

tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)


def count_tokens(text):
    return len(
        tokenizer.encode(text, add_special_tokens=False)
    )


def split_text(text):
    words = text.split()
    chunks = []

    start = 0

    while start < len(words):
        low = start + 1
        high = len(words)
        best_end = start

        while low <= high:
            mid = (low + high) // 2
            candidate = " ".join(words[start:mid])

            if count_tokens(candidate) <= CHUNK_SIZE:
                best_end = mid
                low = mid + 1
            else:
                high = mid - 1

        if best_end == start:
            raise ValueError("A single word exceeds the chunk token limit.")

        chunk_text = " ".join(words[start:best_end])
        chunks.append(chunk_text)

        if best_end == len(words):
            break

        overlap_start = best_end

        while overlap_start > start:
            candidate = " ".join(words[overlap_start - 1:best_end])

            if count_tokens(candidate) > CHUNK_OVERLAP:
                break

            overlap_start -= 1

        start = overlap_start

    return chunks


all_chunks = []

for file_path in sorted(INPUT_DIR.glob("*.txt")):
    text = file_path.read_text(encoding="utf-8")

    chunks = split_text(text)

    for chunk_index, chunk_text in enumerate(chunks):
        all_chunks.append(
            {
                "chunk_id": f"{file_path.stem}_chunk_{chunk_index}",
                "source": file_path.name,
                "chunk_index": chunk_index,
                "text": chunk_text,
                "token_count": count_tokens(chunk_text),
            }
        )


output_file = OUTPUT_DIR / "chunks.json"

with output_file.open("w", encoding="utf-8") as file:
    json.dump(all_chunks, file, ensure_ascii=False, indent=2)

print(f"Documents processed: {len(list(INPUT_DIR.glob('*.txt')))}")
print(f"Total chunks created: {len(all_chunks)}")
print(f"Output saved to: {output_file}")
