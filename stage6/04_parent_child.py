"""
Stage 6 - Lesson 4: PARENT-CHILD retrieval ("small-to-big").
The chunking dilemma:
   small chunks -> precise SEARCH, but the LLM gets too little context
   big chunks   -> rich CONTEXT, but blurry embeddings and worse search
Solution: SEARCH with small chunks (sentences), but SEND the LLM their bigger PARENT
(the whole section they came from).
Run:  python stage6/04_parent_child.py
"""
import chunkers
from common import HANDBOOK, embed, generate, top_k

# Parents = whole sections (with context headers)
parents = chunkers.contextual(HANDBOOK)

# Children = individual sentences, each remembering its parent's index
children = []
for p_idx, parent in enumerate(parents):
    body = parent["text"].split("\n", 1)[1]                  # drop the [header] line
    for sentence in chunkers.split_sentences(body):
        children.append({"text": sentence, "parent": p_idx})

child_texts = [c["text"] for c in children]
child_vectors = embed(child_texts)
print(f"{len(parents)} parent sections, {len(children)} child sentences\n")

question = "If I adopt a child, how much leave do I get, and is it paid?"
hits = top_k(question, child_texts, child_vectors, k=3)

print(f"Q: {question}\n\n1) SEARCH matched these small child chunks:")
for score, i in hits:
    print(f"   {score:.3f}  {child_texts[i]}")

# Collect the unique parents of the matched children, keeping rank order
parent_ids = list(dict.fromkeys(children[i]["parent"] for _, i in hits))
context = "\n\n".join(parents[p]["text"] for p in parent_ids)
print(f"\n2) SEND the LLM their {len(parent_ids)} parent section(s):")
for p in parent_ids:
    print("   " + parents[p]["text"].replace("\n", " ")[:150] + "...")

answer = generate(
    f"<context>\n{context}\n</context>\n\nQuestion: {question}",
    system="Answer using ONLY the context. Mention the section you used.",
).text
print(f"\n3) ANSWER:\n   {answer}")
