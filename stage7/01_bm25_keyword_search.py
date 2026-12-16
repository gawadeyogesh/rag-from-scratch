"""
Lesson 1 - Keyword search with BM25

Vector search understands MEANING. Keyword search (BM25) matches the EXACT words.
Exact words matter a lot for error codes, model numbers, SAP transaction codes and IDs.
Run: python stage7\01_bm25_keyword_search.py
"""
from common import CHUNKS, bm25, bm25_search, local_vector_search, short, tokenize, vector_search

print(f"Knowledge base: {len(CHUNKS)} chunks (one per helpdesk article)\n")

# ---- 1. Tokenizing: how BM25 'sees' text
sample = "What does error VPN-691 mean on my Latitude 7440?"
print("1) TOKENIZING")
print(f"   text   : {sample}")
print(f"   tokens : {tokenize(sample)}")
print("   -> small words ('what', 'does', 'my') are dropped. A code is kept whole AND split,")
print("      so 'VPN-691' and 'error 691' both match.\n")

# ---- 2. IDF: rare words matter more
print("2) IDF - how rare (= how useful) a word is")
for word in ["prn-202", "latitude", "vpn", "printer", "error"]:
    print(f"   {word:<10} idf = {bm25.idf.get(word, 0):.2f}")
print("   -> 'prn-202' appears in ONE chunk, so it is a strong signal; 'printer' is everywhere.\n")


# ---- 3. Head to head
def show(title, results, n=3):
    print(f"   {title}")
    for cid, score in results[:n]:
        print(f"      {score:7.3f}  {short(cid)}")


print("3) THREE SEARCHES, TWO KINDS OF QUESTION\n")
for q in ["PRN-202", "My notebook dies after two hours unplugged"]:
    print(f"Q: {q}")
    show("SMALL LOCAL vector model (MiniLM, free):", local_vector_search(q))
    show("GEMINI vector model:", vector_search(q))
    show("BM25 keywords:", bm25_search(q))
    print()

print("""What to notice
  - 'PRN-202' (paper jam in tray 2): BM25 finds the exact article with a huge lead.
    The small local model only sees 'some printer code' and puts toner articles first.
    Gemini's big model gets it right, but only just (0.690 vs 0.664).
  - 'notebook dies ... unplugged' (the article says 'lose charge', 'battery'): there are no
    shared words, so BM25 returns unrelated chunks. Both vector models understand it.
  -> Keyword and meaning search fail in DIFFERENT places. Lesson 2 combines them.""")
