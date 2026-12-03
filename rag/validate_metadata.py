
from pathlib import Path
import json

CORPUS_DIR = Path("corpus")
PDF_DIR = CORPUS_DIR / "documents"
TXT_DIR = CORPUS_DIR / "extracted_text"
METADATA_FILE = CORPUS_DIR / "documents_metadata.json"

with open(METADATA_FILE, "r", encoding="utf-8") as f:
    metadata = json.load(f)

documents = metadata["documents"]

pdf_files = {
    path.name for path in PDF_DIR.rglob("*.pdf")
}

txt_files = {
    path.name for path in TXT_DIR.glob("*.txt")
}

metadata_files = {
    doc["suggested_filename"] for doc in documents
}

metadata_ids = [
    doc["document_id"] for doc in documents
]

print("Documents in metadata:", len(documents))
print("PDF files:", len(pdf_files))
print("TXT files:", len(txt_files))

print("\nDuplicate IDs:")
duplicates = {
    doc_id for doc_id in metadata_ids
    if metadata_ids.count(doc_id) > 1
}
print(duplicates if duplicates else "None")

print("\nMissing PDF files:")
missing_pdfs = metadata_files - pdf_files
print(missing_pdfs if missing_pdfs else "None")

print("\nPDF files without metadata:")
untracked_pdfs = pdf_files - metadata_files
print(untracked_pdfs if untracked_pdfs else "None")

expected_txt = {
    Path(filename).stem + ".txt"
    for filename in metadata_files
}

print("\nMissing TXT files:")
missing_txt = expected_txt - txt_files
print(missing_txt if missing_txt else "None")

print("\nMetadata validation completed.")
