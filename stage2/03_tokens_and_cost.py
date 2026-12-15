"""
Stage 2 - Lesson 3: Tokens, context window, and cost.
- LLMs read text as TOKENS (roughly 3/4 of an English word each).
- The CONTEXT WINDOW = max tokens the model can read at once (~1M for Gemini Flash).
- On paid tiers you pay per token: input (what you send) + output (what it writes).
Why it matters for RAG: you can't paste ALL your documents into every prompt -
it's too expensive and too slow. So you retrieve only the relevant chunks.
Run:  python stage2/03_tokens_and_cost.py
"""
from common import client, MODEL

# EXAMPLE price only - check the real one at https://ai.google.dev/pricing
EXAMPLE_INPUT_PRICE_PER_MILLION = 0.30   # USD

samples = {
    "one sentence": "RAG retrieves documents before generating an answer.",
    "one paragraph": "Retrieval-Augmented Generation " * 40,
    "a 'big document'": "Employees get 24 paid leave days per year. " * 2000,
}

for name, text in samples.items():
    # count_tokens is free: it tells you the size BEFORE you send a request.
    tokens = client.models.count_tokens(model=MODEL, contents=text).total_tokens
    cost = tokens / 1_000_000 * EXAMPLE_INPUT_PRICE_PER_MILLION
    print(f"{name:18} words={len(text.split()):6}  tokens={tokens:7}  example cost=${cost:.5f}")

print("\nImagine sending the 'big document' with EVERY question, 10,000 times a day.")
print("That is why RAG sends only the few relevant chunks instead.")
