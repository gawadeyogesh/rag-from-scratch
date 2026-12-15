"""
Stage 2 - Lesson 1: Your first LLM call, and what comes back.
Run:  python stage2/01_first_call.py
"""
from common import client, MODEL, types, text_of, finish_reason

response = client.models.generate_content(
    model=MODEL,
    contents="Explain RAG to a beginner in 3 sentences.",
    config=types.GenerateContentConfig(
        max_output_tokens=8000,   # upper limit on the answer length (incl. "thinking")
    ),
)

# ---- 1. The answer ----
print("ANSWER:\n" + text_of(response))

# ---- 2. Why did it stop? ----
#   STOP       -> finished normally
#   MAX_TOKENS -> got cut off (raise max_output_tokens)
#   SAFETY     -> blocked by safety filters
print("\nfinish_reason:", finish_reason(response))

# ---- 3. Tokens used (this is what you pay for) ----
usage = response.usage_metadata
print("input tokens   :", usage.prompt_token_count)
print("output tokens  :", usage.candidates_token_count)
print("thinking tokens:", usage.thoughts_token_count)   # newer models "think" first
print("total tokens   :", usage.total_token_count)
