"""
Stage 2 - Lesson 0: Which Gemini models can my API key use?
Run:  python stage2/00_list_models.py
"""
from common import client, MODEL

print(f"Currently using: {MODEL}\n")
print("Models that can generate text:")
for model in client.models.list():
    actions = model.supported_actions or []
    if "generateContent" in actions:
        print("  ", model.name.removeprefix("models/"))

print("\nModels that can create EMBEDDINGS (we need these in Stage 3):")
for model in client.models.list():
    if "embedContent" in (model.supported_actions or []):
        print("  ", model.name.removeprefix("models/"))
