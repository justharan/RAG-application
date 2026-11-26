
from pathlib import Path
from pypdf import PdfReader

pdf_path = Path("data/raw/knowledge.pdf")

print("PDF exists:", pdf_path.is_file())
print("PDF path:", pdf_path.resolve())

reader = PdfReader(str(pdf_path))
print("Total pages:", len(reader.pages))
print("Encrypted:", reader.is_encrypted)

for page_number, page in enumerate(reader.pages, start=1):
    text = page.extract_text() or ""

    print(f"\n--- Page {page_number} ---")
    print("Extracted characters:", len(text))
    print("Text preview:", repr(text[:300]))
