
from pathlib import Path
import re

TEXT_DIR = Path("corpus") / "extracted_text"

EXCLUDED_PATTERNS = [
    r"\bDOI\b",
    r"\bISSN\b",
    r"\bISBN\b",
    r"\bABSTRACT\b",
    r"\bKEYWORDS\b",
    r"\bCITATION\b",
    r"\bCOPYRIGHT\b",
    r"\bOPEN ACCESS\b",
    r"\bEDITED BY\b",
    r"\bREVIEWED BY\b",
    r"\bCORRESPONDENCE\b",
    r"\bARTICLE HISTORY\b",
    r"\bFIGURE\b",
    r"\bTABLE\b",
    r"\bORIGINAL PAPER\b",
    r"\bRESEARCH ARTICLE\b",
    r"\bSPECIALTY SECTION\b",
]

def is_excluded(line):
    return any(
        re.search(pattern, line, re.IGNORECASE)
        for pattern in EXCLUDED_PATTERNS
    )


def detect_headings(text):
    headings = []
    seen = set()

    for line in text.splitlines():
        line = line.strip()

        if not line or len(line) > 150:
            continue

        if is_excluded(line):
            continue

        if len(line.split()) < 2:
            continue

        # Detect numbered headings
        numbered = re.match(
            r"^\d+(\.\d+)*\.?\s+[A-Z].{2,}",
            line
        )

        # Detect short uppercase headings
        uppercase = (
            len(line.split()) <= 10
            and line.isupper()
            and len(line) >= 8
        )

        if numbered or uppercase:
            normalized = re.sub(r"\s+", " ", line).lower()

            if normalized not in seen:
                headings.append(line)
                seen.add(normalized)

    return headings


txt_files = sorted(TEXT_DIR.glob("*.txt"))

print(f"Analyzing {len(txt_files)} documents\n")

for file_path in txt_files:
    text = file_path.read_text(encoding="utf-8")

    pages = re.split(r"--- Page \d+ ---", text)
    non_empty_pages = sum(
        bool(page.strip()) for page in pages
    )

    words = len(text.split())
    headings = detect_headings(text)

    print("=" * 70)
    print(f"Document: {file_path.name}")
    print(f"Words: {words:,}")
    print(f"Pages: {non_empty_pages}")
    print(f"Potential headings: {len(headings)}")

    print("\nDetected headings:")

    for heading in headings[:20]:
        print(f"  - {heading}")

print("\nDocument structure analysis completed.")
