"""
Stage 4 - Lesson 5: RAG over real FILES, stored in ChromaDB.
  INDEX:  read every .txt in stage4/data -> split into chunks -> embed -> store
          (files already in the DB are skipped - no repeat API calls)
  ASK:    embed question -> Chroma top-K -> Gemini answers with citations
Run:  python stage4/05_rag_with_chroma.py        (type 'quit' to exit)
Add your own .txt files to stage4/data and run again - they get indexed automatically.
"""
from common import gemini, types, get_collection, embed, embed_query, similarity, DATA_DIR, CHAT_MODEL

collection = get_collection("company_docs")


# ---------------- INDEXING ----------------
def split_into_chunks(text: str) -> list[str]:
    """Simple chunker: one chunk per paragraph (blank-line separated).
    Stage 6 covers smarter chunking."""
    return [p.strip() for p in text.split("\n\n") if p.strip()]


def index_folder():
    for path in sorted(DATA_DIR.glob("*.txt")):
        already = collection.get(where={"source": path.name}, limit=1)
        if already["ids"]:
            print(f"  skip  {path.name} (already indexed)")
            continue
        chunks = split_into_chunks(path.read_text(encoding="utf-8"))
        collection.add(
            ids=[f"{path.name}::{i}" for i in range(len(chunks))],
            documents=chunks,
            embeddings=embed(chunks),
            metadatas=[{"source": path.name, "chunk": i} for i in range(len(chunks))],
        )
        print(f"  added {path.name}: {len(chunks)} chunks")


# ---------------- RETRIEVE + GENERATE ----------------
SYSTEM = (
    "You answer employee questions using ONLY the <context>. "
    "After each fact, cite its source in square brackets, e.g. [hr_policy.txt]. "
    "If the context does not contain the answer, say: \"I don't know based on the provided documents.\""
)


def ask(question: str, top_k: int = 4, min_similarity: float = 0.6) -> str:
    res = collection.query(query_embeddings=[embed_query(question)], n_results=top_k)
    hits = [
        (similarity(d), doc, meta)
        for doc, meta, d in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
        if similarity(d) >= min_similarity
    ]

    print("\n  Retrieved:")
    for sim, doc, meta in hits:
        print(f"    {sim:.3f} [{meta['source']}#{meta['chunk']}] {doc[:70]}...")
    if not hits:
        print("    (nothing relevant enough)")

    context = "\n\n".join(f"[{meta['source']}]\n{doc}" for _, doc, meta in hits)
    response = gemini.models.generate_content(
        model=CHAT_MODEL,
        contents=f"<context>\n{context}\n</context>\n\nQuestion: {question}",
        config=types.GenerateContentConfig(system_instruction=SYSTEM, max_output_tokens=8000),
    )
    return response.text or "[no answer]"


if __name__ == "__main__":
    print("Indexing documents...")
    index_folder()
    print(f"Total chunks in DB: {collection.count()}")

    print("\nAsk about leave, IT, travel... (type 'quit' to exit)")
    print("Try: 'Can I use my personal laptop?'  or  'How much for a hotel in Mumbai?'\n")
    while True:
        q = input("You: ").strip()
        if q.lower() in {"quit", "exit"}:
            break
        if q:
            print("\nAnswer:", ask(q), "\n")
