"""
Stage 5 - Lesson 4: CHAT WITH YOUR PDFs - the complete RAG application.

For every user message:
  1. REWRITE  follow-up questions into stand-alone ones using the chat history
              ("what about fathers?" -> "How much paternity leave do fathers get?")
  2. RETRIEVE the top chunks from ChromaDB
  3. GENERATE a streamed answer that cites [file, page]

Commands while chatting:  /sources  (show chunks used for the last answer)   /quit
Run:  python stage5/04_chat_with_pdfs.py
"""
import importlib

from common import embed_query, generate, get_collection

build_index = importlib.import_module("03_build_index").build_index   # file name starts with a digit

TOP_K = 5
MIN_SIMILARITY = 0.55
HISTORY_TURNS = 3          # how many previous Q&A pairs to remember

ANSWER_SYSTEM = """You are a helpful assistant answering questions about the user's PDF documents.
Rules:
- Use ONLY the information in <context>. Never use outside knowledge.
- After each fact, cite it as [file name, p. N] using the source and page shown in the context.
- If the context does not contain the answer, say: "I couldn't find that in the documents."
- Be concise. Use bullet points for lists."""

REWRITE_SYSTEM = """Rewrite the user's latest message as a single stand-alone search question,
using the conversation history to fill in missing details. Return ONLY the rewritten question."""


def rewrite_question(question: str, history: list[tuple[str, str]]) -> str:
    if not history:
        return question
    convo = "\n".join(f"User: {q}\nAssistant: {a}" for q, a in history[-HISTORY_TURNS:])
    rewritten = generate(f"<history>\n{convo}\n</history>\n\nLatest message: {question}", REWRITE_SYSTEM)
    return rewritten.strip() or question


def retrieve(query: str) -> list[dict]:
    res = get_collection().query(query_embeddings=[embed_query(query)], n_results=TOP_K)
    hits = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        if 1 - dist >= MIN_SIMILARITY:
            hits.append({"text": doc, "source": meta["source"], "page": meta["page"], "similarity": 1 - dist})
    return hits


def build_prompt(question: str, hits: list[dict], history: list[tuple[str, str]]) -> str:
    context = "\n\n".join(f"[{h['source']}, p. {h['page']}]\n{h['text']}" for h in hits) or "(no relevant text found)"
    convo = "\n".join(f"User: {q}\nAssistant: {a}" for q, a in history[-HISTORY_TURNS:])
    return f"<history>\n{convo}\n</history>\n\n<context>\n{context}\n</context>\n\nQuestion: {question}"


def main():
    print("Checking the index...")
    build_index()
    print("\nChat with your PDFs! Commands: /sources  /quit")
    print("Try: 'How much maternity leave do mothers get?' then 'and fathers?'\n")

    history: list[tuple[str, str]] = []
    last_hits: list[dict] = []
    while True:
        question = input("You: ").strip()
        if not question:
            continue
        if question.lower() in {"/quit", "quit", "exit"}:
            break
        if question.lower() == "/sources":
            for h in last_hits:
                print(f"  {h['similarity']:.3f} [{h['source']}, p. {h['page']}] {h['text'][:100]}...")
            print()
            continue

        search_query = rewrite_question(question, history)
        if search_query != question:
            print(f"  (searching for: {search_query})")
        last_hits = retrieve(search_query)

        print("Assistant: ", end="", flush=True)
        answer = ""
        for piece in generate(build_prompt(question, last_hits, history), ANSWER_SYSTEM, stream=True):
            print(piece, end="", flush=True)
            answer += piece
        print(f"\n  ({len(last_hits)} chunks used - type /sources to see them)\n")
        history.append((question, answer))


if __name__ == "__main__":
    main()
