"""
Stage 3 - Lesson 2: Measuring meaning with COSINE SIMILARITY.

Think of each vector as an arrow pointing in some direction.
Cosine similarity = how much two arrows point the SAME way.
     1.0  -> same direction  -> same meaning
     ~0.5 -> somewhat related
     low  -> unrelated
Formula:  cos = (A . B) / (|A| * |B|)
Run:  python stage3/02_cosine_similarity.py
"""
import numpy as np

from common import embed

# ---------- 1. By hand, with tiny 2-D vectors so you can picture it ----------
a = np.array([1.0, 0.0])    # arrow pointing right
b = np.array([0.9, 0.1])    # almost the same direction
c = np.array([0.0, 1.0])    # pointing up (90 degrees away)

def cosine(x, y):
    dot = np.dot(x, y)                         # A . B
    lengths = np.linalg.norm(x) * np.linalg.norm(y)   # |A| * |B|
    return dot / lengths

print("Toy 2-D example:")
print(f"  a vs b (almost same direction): {cosine(a, b):.3f}")
print(f"  a vs c (90 degrees apart)     : {cosine(a, c):.3f}")

# ---------- 2. With REAL embeddings ----------
words = ["car", "automobile", "truck", "banana", "apple", "I love driving"]
vecs = embed(words, task_type="SEMANTIC_SIMILARITY")

print("\nSimilarity matrix (real Gemini embeddings):")
print(" " * 16 + "".join(f"{w[:10]:>12}" for w in words))
for i, w1 in enumerate(words):
    row = "".join(f"{cosine(vecs[i], vecs[j]):12.3f}" for j in range(len(words)))
    print(f"{w1[:15]:16}{row}")

print("\nThings to notice:")
print("  - 'car' & 'automobile' share NO letters, but score very high -> same MEANING")
print("  - 'banana' & 'apple' are closer to each other (fruits) than to 'car'")
print("  - Every word vs itself = 1.000")
print("  - Even unrelated words score ~0.7-0.8 with this model. Scores are RELATIVE:")
print("    what matters is which text scores HIGHER, not the absolute number.")
