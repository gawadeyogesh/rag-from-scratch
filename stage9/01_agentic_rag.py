"""
Lesson 1 - Agentic RAG: the LLM decides WHEN and WHAT to search

Classic RAG always searches once, with the user's exact words, before answering.
Agentic RAG gives the LLM TOOLS and lets it plan:
  - no search at all for small talk
  - one search for a simple question
  - several searches, with its own queries, for a multi-part question
  - combining the knowledge base with LIVE data (here: the user's laptop record)
This is "function calling": the model replies with a request to call a tool, OUR code
runs the tool, sends the result back, and the model continues until it can answer.
Cost: about 2-4 Gemini calls per question (one per step).
Run: python stage9\01_agentic_rag.py
"""
import json

from google.genai import types

from kit import TITLE, call_model, rag, search_kb


# ---------------------------------------------------------------- the tools (plain Python)
def search_helpdesk(query: str) -> dict:
    """Search the IT helpdesk knowledge base."""
    ids = search_kb(query, k=3)
    return {"articles": [{"title": TITLE[i], "text": rag.TEXTS[i]} for i in ids]}


def get_my_laptop() -> dict:
    """Live data from the asset database (fake, for the demo)."""
    return {"model": "Latitude 7440", "purchased": "2024-03-10", "bios_version": "1.8",
            "serial": "ACME-LT-55102"}


TOOLS = {"search_helpdesk": search_helpdesk, "get_my_laptop": get_my_laptop}

# What the model is told about the tools (name, purpose, parameters as JSON Schema)
DECLARATIONS = types.Tool(function_declarations=[
    types.FunctionDeclaration(
        name="search_helpdesk",
        description="Search ACME's IT helpdesk articles. Use short, specific IT queries. "
                    "Call it several times for questions with several parts.",
        parameters_json_schema={"type": "object",
                                "properties": {"query": {"type": "string", "description": "search text"}},
                                "required": ["query"]}),
    types.FunctionDeclaration(
        name="get_my_laptop",
        description="Get the current user's laptop record: model, purchase date, BIOS version.",
        parameters_json_schema={"type": "object", "properties": {}}),
])

SYSTEM = """You are ACME's IT helpdesk agent. Today is 2026-12-16.
Use the tools to look things up; never invent company rules, numbers or procedures.
Small talk needs no tools. Cite article titles in square brackets.
If the tools don't give the answer, say you don't know."""

CONFIG = types.GenerateContentConfig(
    system_instruction=SYSTEM, tools=[DECLARATIONS], max_output_tokens=4000,
    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))  # we run the loop


def run_agent(question: str, max_steps: int = 6) -> str:
    contents = [types.Content(role="user", parts=[types.Part.from_text(text=question)])]
    for step in range(1, max_steps + 1):
        response = call_model(contents, CONFIG)
        calls = response.function_calls or []
        if not calls:                                       # no tool request -> final answer
            return response.text.strip()
        contents.append(response.candidates[0].content)     # keep the model's tool request
        results = []
        for call in calls:
            args = dict(call.args or {})
            print(f"   step {step}: {call.name}({json.dumps(args)})")
            output = TOOLS[call.name](**args)
            if call.name == "search_helpdesk":
                print(f"           found: {[a['title'] for a in output['articles']]}")
            else:
                print(f"           got  : {output}")
            results.append(types.Part.from_function_response(name=call.name, response=output, id=call.id))
        contents.append(types.Content(role="user", parts=results))  # tool results go back
    return "(stopped: too many steps)"


QUESTIONS = [
    "Hi! What kind of things can you help me with?",
    "My printer shows PRN-211. What should I do?",
    "My battery dies really fast. Is my laptop one of the affected models, and is a new battery still free for me?",
]

for q in QUESTIONS:
    print("=" * 78)
    print(f"You: {q}")
    answer = run_agent(q)
    print(f"\nAgent: {answer}\n")

print("""What to notice
  - Question 1: no tool calls. Classic RAG would have searched anyway (wasted work).
  - Question 2: one search, with a query the agent wrote itself.
  - Question 3: the agent fetched YOUR laptop record AND searched the knowledge base,
    then reasoned over both (model + purchase date vs '3 years') - classic RAG can't.
  - The price: more LLM calls (slower, costs more) and less predictable behaviour.
    Always cap the steps (max_steps) and log every tool call, as we do here.
  - Frameworks that run this loop for you: LangGraph, LlamaIndex agents, the Gemini
    SDK's automatic function calling (we turned it off to show the loop).""")
