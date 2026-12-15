"""
Stage 1 - Lesson 1: Python basics you will use constantly in RAG.
Run:  python stage1/01_python_basics.py
"""

# ---------- 1. Variables & strings ----------
doc_title = "Company Leave Policy"
text = "Employees get 24 paid leave days per year. Unused days carry forward."
print("Title:", doc_title)
print("Characters:", len(text))

# f-strings -> this is exactly how RAG prompts are built
question = "How many leave days?"
prompt = f"Context: {text}\nQuestion: {question}"
print("\n--- Prompt ---\n" + prompt)

# ---------- 2. Lists (RAG = lists of chunks) ----------
chunks = ["Chunk about leave.", "Chunk about salary.", "Chunk about holidays."]
print("\nNumber of chunks:", len(chunks))
for i, chunk in enumerate(chunks):
    print(f"  [{i}] {chunk}")

# ---------- 3. Dictionaries (chunk + metadata) ----------
chunk_record = {
    "id": "policy-001",
    "text": "Employees get 24 paid leave days per year.",
    "metadata": {"source": "policy.pdf", "page": 3},
}
print("\nSource of chunk:", chunk_record["metadata"]["source"])

# ---------- 4. Functions ----------
def split_into_chunks(text: str, size: int = 30, overlap: int = 10) -> list[str]:
    """Very simple character-based chunker (a real RAG concept!)."""
    result = []
    step = size - overlap
    for start in range(0, len(text), step):
        result.append(text[start:start + size])
    return result

print("\nChunked text:")
for c in split_into_chunks(text):
    print("  ->", repr(c))

# ---------- 5. List comprehensions ----------
lengths = [len(c) for c in chunks]
long_chunks = [c for c in chunks if "salary" in c.lower()]
print("\nLengths:", lengths)
print("Filtered:", long_chunks)

# ---------- 6. Reading & writing files ----------
from pathlib import Path

data_dir = Path(__file__).parent / "data"
data_dir.mkdir(exist_ok=True)
file_path = data_dir / "sample.txt"
file_path.write_text(text, encoding="utf-8")
loaded = file_path.read_text(encoding="utf-8")
print("\nLoaded from file:", loaded)

# ---------- 7. Error handling ----------
try:
    Path("does_not_exist.pdf").read_text()
except FileNotFoundError as e:
    print("\nHandled error:", type(e).__name__)
