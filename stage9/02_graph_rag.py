"""
Lesson 2 - GraphRAG: a knowledge graph for "connect the dots" questions

Vector search returns the top-k chunks that LOOK LIKE the question. That fails for
questions that need facts SPREAD over many documents:
    "What needs my manager's approval?"  -> the answer is in 3 different articles.
GraphRAG:
  1. INDEX : the LLM reads every article and extracts (subject, relation, object) facts
             -> e.g. (installing software, requires approval from, manager)
  2. GRAPH : the facts become a network: entities = nodes, relations = edges
  3. QUERY : find the entity ('manager'), follow its edges, collect every connected fact
Cost: 1 Gemini call to build the graph (saved to stage9\\cache\\) + 1 per answered question.
Run: python stage9\02_graph_rag.py
"""
import json

import networkx as nx
from pydantic import BaseModel

from kit import HERE, TITLE, rag, search_kb


class Fact(BaseModel):
    subject: str
    relation: str
    object: str
    article: str


CACHE = HERE / "cache" / "graph_facts.json"
CACHE.parent.mkdir(exist_ok=True)

# ---------------------------------------------------------------- 1. INDEX: extract facts
if CACHE.exists():
    facts = json.loads(CACHE.read_text(encoding="utf-8"))
    print(f"1) Loaded {len(facts)} facts from the cache.\n")
else:
    print("1) Asking Gemini to extract facts from all articles (one call)...")
    articles = "\n\n".join(f"ARTICLE: {c['title']}\n{c['text']}" for c in rag.CHUNKS)
    response = rag.generate(
        "Extract the key facts from these IT helpdesk articles as (subject, relation, object) triples.\n"
        "Rules: short lowercase entity names, and use the SAME name for the same thing everywhere "
        "(always 'manager', 'helpdesk', 'it portal', 'finance controller', 'onedrive'). "
        "Relations are short verb phrases like 'requires approval from', 'is fixed by', "
        "'is requested in', 'contact'. 'article' = the exact ARTICLE title the fact came from. "
        "Extract 3-6 facts per article.\n\n" + articles,
        response_mime_type="application/json", response_schema=list[Fact])
    facts = [f.model_dump() for f in response.parsed]
    CACHE.write_text(json.dumps(facts, indent=2), encoding="utf-8")
    print(f"   extracted {len(facts)} facts and saved them.\n")

for f in facts[:5]:
    print(f"   ({f['subject']}) --[{f['relation']}]--> ({f['object']})")
print("   ...\n")

# ---------------------------------------------------------------- 2. GRAPH
graph = nx.MultiDiGraph()
for f in facts:
    graph.add_edge(f["subject"].lower().strip(), f["object"].lower().strip(),
                   relation=f["relation"], article=f["article"])
hubs = sorted(graph.degree, key=lambda x: x[1], reverse=True)[:6]
print(f"2) Graph: {graph.number_of_nodes()} entities, {graph.number_of_edges()} relations")
print("   Most connected entities (hubs): " + ", ".join(f"{n} ({d})" for n, d in hubs) + "\n")


def graph_lookup(entity: str) -> tuple[list[str], set[str]]:
    """All facts touching any node whose name contains `entity` (1 hop, both directions)."""
    lines, articles = [], set()
    for node in [n for n in graph.nodes if entity in n]:
        for s, o, data in list(graph.out_edges(node, data=True)) + list(graph.in_edges(node, data=True)):
            line = f"({s}) --[{data['relation']}]--> ({o})   [{data['article']}]"
            if line not in lines:
                lines.append(line)
                articles.add(data["article"])
    return lines, articles


# ---------------------------------------------------------------- 3. QUERY: graph vs vector
QUESTIONS = [
    ("What things need my manager's approval?", "manager",
     {"App access denied (error AUTH-403)", "MacBook Pro M3 eligibility", "Installing new software"}),
    ("What can I do in the IT portal?", "it portal",
     {"App access denied (error AUTH-403)", "MacBook Pro M3 eligibility", "Error 0x0000011b when printing"}),
]

print("3) GRAPH vs VECTOR on 'connect the dots' questions\n")
for question, entity, should_find in QUESTIONS:
    vec = {TITLE[i] for i in search_kb(question, k=3)}
    lines, graph_articles = graph_lookup(entity)
    print(f"Q: {question}    (entity: '{entity}')")
    print(f"   should find  : {sorted(should_find)}")
    print(f"   vector top-3 : found {len(vec & should_find)}/{len(should_find)}  "
          f"missed {sorted(should_find - vec) or 'nothing'}")
    print(f"   graph        : found {len(graph_articles & should_find)}/{len(should_find)}  "
          f"missed {sorted(should_find - graph_articles) or 'nothing'}  "
          f"({len(lines)} facts from {len(graph_articles)} articles)\n")

# Answer the first question from the graph facts
question, entity, _ = QUESTIONS[0]
lines, _ = graph_lookup(entity)
answer = rag.generate(
    "Answer the question using ONLY these facts from a knowledge graph. "
    "List every item; cite the [article] for each.\n\nFACTS:\n" + "\n".join(lines) +
    f"\n\nQUESTION: {question}").text
print(f"GraphRAG answer to: {question}\n{answer.strip()}\n")

print("""What to notice
  - Vector top-3 can only return 3 chunks, and they must each LOOK LIKE the question.
    The graph collects EVERY fact linked to 'manager', wherever it was written.
  - The graph is only as good as the extraction: if the LLM names the same thing in two
    ways ('manager' vs 'line manager'), the dots don't connect. That's why the prompt
    insists on consistent names (real systems also merge similar entities).
  - Building the graph costs LLM calls for EVERY document - expensive for big collections.
  - Real GraphRAG (e.g. Microsoft GraphRAG, Neo4j, LightRAG) also lets the LLM pick the
    entity from the question and summarises whole clusters of the graph ('communities')
    to answer broad questions like 'what are the main themes?'.""")
