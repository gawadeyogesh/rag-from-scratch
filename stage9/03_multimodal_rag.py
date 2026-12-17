"""
Lesson 3 - Multimodal RAG: answers that come from IMAGES

Real documents contain tables, diagrams, scanned posters and screenshots. Text-only RAG
can't see them. A common approach ("caption, then embed"):
  1. CAPTION : a vision LLM describes each image and copies out all its text
  2. INDEX   : embed the caption, next to the normal text chunks
  3. SEARCH  : a question can now find the IMAGE through its caption
  4. ANSWER  : send the ORIGINAL image (not just the caption) to the LLM with the question
Cost: 1 Gemini call per image (cached in stage9\\cache\\) + 1 per question.
Run: python stage9\\make_images.py   (once)  then   python stage9\\03_multimodal_rag.py
"""
import json
import sys

import numpy as np
from google.genai import types

from kit import HERE, call_model, rag

IMAGES = sorted((HERE / "images").glob("*.png"))
if not IMAGES:
    sys.exit("Run python stage9\\make_images.py first.")

CACHE = HERE / "cache" / "image_captions.json"
CACHE.parent.mkdir(exist_ok=True)
captions = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}


def image_part(path):
    return types.Part.from_bytes(data=path.read_bytes(), mime_type="image/png")


# ---------------------------------------------------------------- 1. CAPTION
print("1) CAPTIONS (what the vision model sees)\n")
for path in IMAGES:
    if path.name not in captions:
        response = call_model(
            [image_part(path), "Describe this image for a search index. Copy ALL text, including "
                               "every table row, exactly. Then one sentence on what it is for."],
            types.GenerateContentConfig(max_output_tokens=2000))
        captions[path.name] = response.text.strip()
        CACHE.write_text(json.dumps(captions, indent=2), encoding="utf-8")
    print(f"   [{path.name}]\n   " + captions[path.name][:300].replace("\n", "\n   ") + " ...\n")

# ---------------------------------------------------------------- 2. INDEX (text + images together)
items = [{"kind": "text", "name": c["title"], "text": c["text"]} for c in rag.CHUNKS]
items += [{"kind": "image", "name": p.name, "text": captions[p.name], "path": p} for p in IMAGES]
vectors = rag.embed([it["text"] for it in items])
vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
print(f"2) INDEX: {len(rag.CHUNKS)} text articles + {len(IMAGES)} images in one vector index\n")


def search(question: str, k: int = 3) -> list[dict]:
    q = rag.embed([question], "RETRIEVAL_QUERY")[0]
    scores = vectors @ (q / np.linalg.norm(q))
    return [items[i] for i in np.argsort(scores)[::-1][:k]]


# ---------------------------------------------------------------- 3 + 4. SEARCH and ANSWER
QUESTIONS = [
    "Which Wi-Fi network should I use on the 3rd floor?",
    "A visitor needs the guest Wi-Fi password. Where do they get it?",
    "The printer has a blinking orange light. What does it mean?",
]
print("3) QUESTIONS\n")
for question in QUESTIONS:
    hits = search(question)
    print(f"You: {question}")
    print("   retrieved: " + ", ".join(f"{'IMAGE ' if h['kind'] == 'image' else ''}{h['name']}" for h in hits))
    parts = ["Answer the question using ONLY the images and articles below. Be brief. "
             "Name your source (image file name or article title) in square brackets. "
             "If they don't contain the answer, say you don't know."]
    for h in hits:
        if h["kind"] == "image":
            parts += [f"IMAGE {h['name']}:", image_part(h["path"])]     # the real picture
        else:
            parts.append(f"ARTICLE {h['name']}:\n{h['text']}")
    parts.append(f"QUESTION: {question}")
    answer = call_model(parts, types.GenerateContentConfig(max_output_tokens=2000)).text
    print(f"Assistant: {answer.strip()}\n")

print("""What to notice
  - In Stage 7, 'What is the guest Wi-Fi password?' got "I don't know". The answer
    (ask at reception) was only in a poster image - now RAG can use it.
  - Search runs on the CAPTION, but the answer is read from the ORIGINAL image, so
    details the caption missed can still be used. Check the printer caption above: if it
    lost the light COLOURS (it did in our test run), the 'orange light' answer could only
    come from the picture itself.
  - Other approaches: multimodal embedding models (embed the image itself, no caption),
    or for PDFs, turn each page into an image and let a vision model read it
    (great for scanned documents and complex tables - see Stage 5's OCR note).""")
