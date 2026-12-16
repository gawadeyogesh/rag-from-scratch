"""
Stage 6 - Lesson 1: SIX chunking strategies on the same document - see the difference.
Run:  python stage6/01_chunking_strategies.py
"""
import chunkers
from common import HANDBOOK, embed

strategies = {
    "1. fixed_size (300 chars)": chunkers.fixed_size(HANDBOOK),
    "2. recursive (400 chars)":  chunkers.recursive(HANDBOOK),
    "3. sentences (3 per chunk)": chunkers.sentences(HANDBOOK),
    "4. markdown_sections":      chunkers.markdown_sections(HANDBOOK),
    "5. contextual (+ headers)": chunkers.contextual(HANDBOOK),
    "6. semantic (embeddings)":  chunkers.semantic(HANDBOOK, embed),
}

print(f"Document: {len(HANDBOOK)} characters\n")
print(f"{'Strategy':30} {'chunks':>6} {'avg len':>8} {'min':>5} {'max':>5}")
for name, chunks in strategies.items():
    lengths = [len(c["text"]) for c in chunks]
    print(f"{name:30} {len(chunks):6} {sum(lengths) / len(lengths):8.0f} {min(lengths):5} {max(lengths):5}")

# Show how each strategy handles the SAME part of the document: parental leave
print("\n\nWhich chunk contains 'Fathers receive 2 weeks'?  (look at the edges!)\n")
for name, chunks in strategies.items():
    chunk = next((c for c in chunks if "Fathers receive" in c["text"]), None)
    print(f"--- {name} ---")
    if chunk:
        print("   " + chunk["text"].replace("\n", " | ")[:400])
        extra = {k: v for k, v in chunk["metadata"].items() if k != "strategy"}
        if extra:
            print(f"   metadata: {extra}")
    print()

print("""What to notice:
  1. fixed_size    cuts words/sentences in half at the edges
  2. recursive     respects paragraphs, but can still mix the end of one topic with the next
  3. sentences     never cuts a sentence, but ignores the document structure
  4. markdown      one clean topic per chunk + section METADATA for filters & citations
  5. contextual    same, PLUS the heading path inside the text -> the embedding knows
                   this '2 weeks' is about PARENTAL leave, not travel booking
  6. semantic      finds topic changes by meaning - no headings needed (good for messy text)""")
