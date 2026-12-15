"""
Stage 5 - Lesson 1: LOADING - getting text out of a PDF, page by page.
We keep the PAGE NUMBER of every piece of text, so answers can cite "page 3".
Run:  python stage5/01_read_pdf.py
"""
from pypdf import PdfReader

from common import PDF_DIR

pdfs = sorted(PDF_DIR.glob("*.pdf"))
if not pdfs:
    raise SystemExit("No PDFs found. Run:  python stage5/make_sample_pdf.py")

for path in pdfs:
    reader = PdfReader(path)
    print(f"===== {path.name}: {len(reader.pages)} pages =====")

    total_chars = 0
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""          # scanned (image-only) pages return ""
        total_chars += len(text)
        preview = " ".join(text.split())[:90]
        print(f"  page {page_number}: {len(text):5} chars | {preview}...")

    print(f"  TOTAL: {total_chars} characters (~{total_chars // 4} tokens)\n")

print("""Notes:
  - extract_text() reads the text layer of the PDF.
  - A SCANNED PDF is just images: extract_text() returns nothing -> you need OCR
    (e.g. Gemini can read images/PDFs directly, or tools like Tesseract).
  - Tables and multi-column layouts may come out in a messy order - always look at the text!""")
