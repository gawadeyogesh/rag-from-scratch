"""
Stage 5 - Lesson 3: INDEXING - every PDF in stage5/pdfs -> chunks -> vectors -> ChromaDB.
Smart re-indexing with a file fingerprint (hash):
  - new PDF        -> index it
  - unchanged PDF  -> skip (no API calls)
  - changed PDF    -> delete its old chunks, index the new version
  - deleted PDF    -> remove its chunks from the database
Run:  python stage5/03_build_index.py     (run again whenever you add/change PDFs)
"""
import time

from chunking import chunk_pdf, file_hash
from common import PDF_DIR, embed, get_collection

collection = get_collection()


def stored_hash(source: str):
    found = collection.get(where={"source": source}, limit=1, include=["metadatas"])
    return found["metadatas"][0]["file_hash"] if found["ids"] else None


def build_index():
    pdfs = sorted(PDF_DIR.glob("*.pdf"))
    if not pdfs:
        raise SystemExit("No PDFs found. Run:  python stage5/make_sample_pdf.py")

    for path in pdfs:
        current = file_hash(path)
        previous = stored_hash(path.name)
        if previous == current:
            print(f"  skip     {path.name} (unchanged)")
            continue
        if previous is not None:
            collection.delete(where={"source": path.name})
            print(f"  changed  {path.name} -> removed old chunks")

        start = time.time()
        records = chunk_pdf(path)
        collection.add(
            ids=[r["id"] for r in records],
            documents=[r["text"] for r in records],
            embeddings=embed([r["text"] for r in records]),
            metadatas=[{"source": r["source"], "page": r["page"], "chunk": r["chunk"], "file_hash": current}
                       for r in records],
        )
        print(f"  indexed  {path.name}: {len(records)} chunks in {time.time() - start:.1f}s")

    # Remove chunks of PDFs that were deleted from the folder
    on_disk = {p.name for p in pdfs}
    in_db = {m["source"] for m in collection.get(include=["metadatas"])["metadatas"]}
    for gone in in_db - on_disk:
        collection.delete(where={"source": gone})
        print(f"  removed  {gone} (file deleted)")

    print(f"Total chunks in database: {collection.count()}")


if __name__ == "__main__":
    build_index()
