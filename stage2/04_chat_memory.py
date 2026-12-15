"""
Stage 2 - Lesson 4: Multi-turn chat. The API has NO memory!
You must send the whole conversation history every time.
(Gemini calls the assistant's role "model", not "assistant".)
Run:  python stage2/04_chat_memory.py      (type 'quit' to exit)
"""
from common import client, MODEL, types, text_of

history: list[types.Content] = []

config = types.GenerateContentConfig(
    system_instruction="You are a friendly tutor helping someone learn RAG. Keep answers short.",
    max_output_tokens=8000,
)

print("Chat with Gemini. Try: 'My name is Alex' then 'What is my name?'. Type 'quit' to stop.\n")
while True:
    user_text = input("You: ").strip()
    if user_text.lower() in {"quit", "exit"}:
        break
    if not user_text:
        continue

    history.append(types.Content(role="user", parts=[types.Part(text=user_text)]))

    response = client.models.generate_content(
        model=MODEL,
        contents=history,          # <-- the FULL history, every time
        config=config,
    )

    # Store the model's reply so the next turn can "remember" it.
    if response.candidates:
        history.append(response.candidates[0].content)

    print("Gemini:", text_of(response))
    print(f"   (messages in history: {len(history)}, "
          f"input tokens this turn: {response.usage_metadata.prompt_token_count})\n")

# Notice: input tokens GROW every turn, because the history grows.
# (The SDK also has client.chats.create(...) which manages history for you -
#  but now you know what it does under the hood.)
