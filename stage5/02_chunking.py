"""
Stage 5 - Lesson 2: CHUNKING - splitting pages into small overlapping pieces.
Why chunk?
  - A whole page mixes many topics -> its embedding is "blurry" -> worse search
  - Smaller chunks = sharper meaning + fewer tokens sent to the LLM
  - Too small = a chunk loses its context ("It is 2 weeks" - what is?)
Run:  python stage5/02_chunking.py
"""
from chunking import chunk_pdf, split_text
from common import PDF_DIR

# ---------- 1. See overlap in action on a small text ----------
text = ("Leave longer than 5 days needs approval. Approval must come 2 weeks in advance. "
        "Emergency leave can be approved the same day. Sick leave needs a certificate after 2 days.")
print("Small example (chunk_size=90, overlap=30):")
for i, c in enumerate(split_text(text, chunk_size=90, overlap=30)):
    print(f"  chunk {i}: {c!r}")
print("  -> the end of each chunk is repeated at the start of the next (overlap)\n")

# ---------- 2. Chunk the real PDF with different sizes ----------
pdf = sorted(PDF_DIR.glob("*.pdf"))[0]
for size, overlap in [(300, 50), (500, 100), (1000, 150)]:
    records = chunk_pdf(pdf, chunk_size=size, overlap=overlap)
    avg = sum(len(r["text"]) for r in records) / len(records)
    print(f"chunk_size={size:4} overlap={overlap:3} -> {len(records):3} chunks, average {avg:.0f} chars")

# ---------- 3. Look at a few chunks with their metadata ----------
records = chunk_pdf(pdf, chunk_size=500, overlap=100)
print(f"\nFirst 4 chunks of {pdf.name} (size 500):")
for r in records[:4]:
    print(f"  id={r['id']}  page={r['page']}\n     {r['text'][:120]}...")

print("\nRule of thumb: start with 300-1000 characters and 10-20% overlap, then TEST (Stage 6 & 8).")
