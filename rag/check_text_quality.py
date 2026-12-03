
from pathlib import Path
import re

TEXT_DIR = Path("corpus") / "extracted_text"

txt_files = sorted(TEXT_DIR.glob("*.txt"))

print(f"Found {len(txt_files)} TXT files\n")

for file_path in txt_files:
    text = file_path.read_text(encoding="utf-8")

    total_chars = len(text)
    total_words = len(text.split())

    pages = re.split(r"--- Page \d+ ---", text)
    non_empty_pages = sum(
        1 for page in pages if page.strip()
    )

    empty = total_chars == 0
    has_replacement_chars = "\ufffd" in text
    has_null_chars = "\x00" in text

    print(f"File: {file_path.name}")
    print(f"Characters: {total_chars:,}")
    print(f"Words: {total_words:,}")
    print(f"Non-empty pages: {non_empty_pages}")
    print(f"Empty: {empty}")
    print(f"Encoding issues: {has_replacement_chars}")
    print(f"Null characters: {has_null_chars}")
    print("-" * 60)

print("\nQuality check completed.")
