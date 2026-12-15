"""
Stage 3 - Lesson 1: What IS an embedding?
An embedding model turns text into a list of numbers (a VECTOR).
Texts with similar MEANING get similar numbers - even with different words.
Run:  python stage3/01_what_is_an_embedding.py
"""
from common import embed, EMBED_MODEL, EMBED_DIM

sentence = "Employees get 24 paid leave days per year."
vectors = embed([sentence])
vector = vectors[0]

print("Model      :", EMBED_MODEL)
print("Text       :", sentence)
print("Vector size:", len(vector), f"numbers  (we asked for {EMBED_DIM})")
print("First 8    :", [round(float(x), 4) for x in vector[:8]])
print("Last 8     :", [round(float(x), 4) for x in vector[-8:]])

# The individual numbers mean nothing to a human.
# What matters is how CLOSE two vectors are -> next lesson.

# Same length no matter how long the text is:
short_and_long = embed(["Hi", "A very long paragraph about company leave policy " * 20])
print("\n'Hi' vector size        :", len(short_and_long[0]))
print("Long paragraph vector size:", len(short_and_long[1]))
print("-> Every text, short or long, becomes a vector of the SAME size.")
