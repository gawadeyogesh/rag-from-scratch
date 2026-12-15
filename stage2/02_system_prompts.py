"""
Stage 2 - Lesson 2: System instructions - the "job description" for the model.
In RAG, the system instruction is where you say "answer ONLY from the context".
Run:  python stage2/02_system_prompts.py
"""
from common import client, MODEL, types, text_of

question = "What is a vector database?"

system_prompts = {
    "Teacher for kids": "You explain things to a 10-year-old. Use a simple everyday analogy. Max 3 sentences.",
    "Senior engineer":  "You are a senior ML engineer. Be precise and technical. Max 3 sentences.",
}

for role_name, system in system_prompts.items():
    response = client.models.generate_content(
        model=MODEL,
        contents=question,
        config=types.GenerateContentConfig(
            system_instruction=system,        # <-- the only thing that changes
            max_output_tokens=8000,
        ),
    )
    print(f"===== {role_name} =====")
    print(text_of(response), "\n")
