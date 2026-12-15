"""
Stage 2 - Lesson 5: Streaming - show the answer piece by piece as it's written
(like the Gemini / ChatGPT apps). Much better user experience for long answers.
Run:  python stage2/05_streaming.py
"""
from common import client, MODEL, types

last_chunk = None
for chunk in client.models.generate_content_stream(
    model=MODEL,
    contents="Write a short 6-line poem about searching a library.",
    config=types.GenerateContentConfig(max_output_tokens=8000),
):
    if chunk.text:
        print(chunk.text, end="", flush=True)   # print each piece immediately
    last_chunk = chunk

if last_chunk and last_chunk.usage_metadata:
    print(f"\n\n[done - {last_chunk.usage_metadata.candidates_token_count} output tokens]")
