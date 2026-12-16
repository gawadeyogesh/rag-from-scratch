"""
Stage 6 - Lesson 3: METADATA - structure-based and LLM-generated.
  Part A: metadata from STRUCTURE (doc, section, subsection) -> filters + precise citations
  Part B: metadata from an LLM -> keywords, a one-line summary and the questions a chunk
          answers (Gemini "structured output" returns clean JSON that matches a schema)
Run:  python stage6/03_metadata.py
"""
import json

from pydantic import BaseModel

import chunkers
from common import HANDBOOK, embed, generate, top_k

chunks = chunkers.contextual(HANDBOOK)
texts = [c["text"] for c in chunks]
vectors = embed(texts)

# ---------------- Part A: filter by section ----------------
print("PART A - search only inside one section using metadata\n")
question = "What needs approval in advance?"


def search(q, section_filter=None, k=3):
    allowed = [i for i, c in enumerate(chunks)
               if section_filter is None or c["metadata"]["section"] == section_filter]
    ranked = top_k(q, [texts[i] for i in allowed], vectors[allowed], k=k)
    return [(score, chunks[allowed[j]]) for score, j in ranked]


for section in (None, "1. Leave", "2. Working hours and location", "4. Travel"):
    print(f"Q: {question}   filter section = {section or 'none'}")
    for score, c in search(question, section):
        m = c["metadata"]
        print(f"   {score:.3f}  ({m['section']} > {m['subsection']})  {c['text'].split(chr(10))[1][:70]}...")
    print()

# ---------------- Part B: LLM-generated metadata ----------------
print("PART B - ask Gemini to generate metadata for each chunk (structured JSON output)\n")


class ChunkMetadata(BaseModel):      # the JSON shape we want back
    keywords: list[str]
    summary: str
    questions_answered: list[str]


for c in chunks[3:6]:                # a few chunks (each is one API call)
    response = generate(
        f"Create search metadata for this handbook passage:\n\n{c['text']}",
        system="Return 3-5 keywords, a one-sentence summary, and 2-3 questions a user "
               "might ask that this passage answers.",
        response_mime_type="application/json",
        response_schema=ChunkMetadata,
    )
    meta: ChunkMetadata = response.parsed
    print(f"--- {c['metadata']['subsection']} ---")
    print(json.dumps(meta.model_dump(), indent=2))
    print()

print("""How these are used:
  - keywords           -> boost keyword search / filtering (Stage 7: hybrid search)
  - summary            -> show in citations, or search summaries first for big documents
  - questions_answered -> embed these too: user questions match QUESTIONS better than
                          they match statements ("hypothetical questions" technique)""")
