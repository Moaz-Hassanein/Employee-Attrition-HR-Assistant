from pathlib import Path
import pymupdf

CORPUS_DIR = Path("corpus")
DOCUMENTS_DIR = CORPUS_DIR / "documents"
OUTPUT_DIR = CORPUS_DIR / "extracted_text"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

pdf_files = list(DOCUMENTS_DIR.rglob("*.pdf"))

print(f"Found {len(pdf_files)} PDF files")

for pdf_path in pdf_files:
    try:
        with pymupdf.open(pdf_path) as doc:
            extracted_pages = []

            for page_num, page in enumerate(doc, start=1):
                text = page.get_text("text")
                extracted_pages.append(
                    f"\n--- Page {page_num} ---\n{text}"
                )

        output_text = "\n".join(extracted_pages)

        output_path = OUTPUT_DIR / f"{pdf_path.stem}.txt"
        output_path.write_text(output_text, encoding="utf-8")

        print(
            f"Extracted: {pdf_path.name} | "
            f"Characters: {len(output_text)}"
        )

    except Exception as e:
        print(f"Failed: {pdf_path.name} | {e}")

print("Text extraction completed.")
