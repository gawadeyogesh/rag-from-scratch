"""
How OTHER programs use your RAG service: any language that can send HTTP can ask it questions.
Start the server first (see stage10\\README.md), then:

    python stage10\\client_demo.py
"""
import os
import sys

import requests

URL = os.getenv("RAG_URL", "http://localhost:8000")
HEADERS = {"X-API-Key": os.environ["APP_API_KEY"]} if os.getenv("APP_API_KEY") else {}

try:
    print("health:", requests.get(f"{URL}/health", timeout=5).json())
except requests.ConnectionError:
    sys.exit(f"No server at {URL}. Start it first (see stage10\\README.md).")

for question in ["My printer shows PRN-211", "my printer shows prn-211?"]:   # 2nd = same question -> cache
    r = requests.post(f"{URL}/ask", json={"question": question}, headers=HEADERS, timeout=120)
    if r.status_code != 200:
        print(f"\n{r.status_code}: {r.json()}")
        continue
    a = r.json()
    print(f"\nQ: {question}\nA: {a['answer'].strip()}")
    print(f"   sources: {[s['title'] for s in a['sources']]}")
    print(f"   cached={a['cached']}  latency={a['latency_ms']} ms  model={a['model']}  "
          f"search={a['search_mode']}  request_id={a['request_id']}")

print("\nstats:", requests.get(f"{URL}/stats", timeout=5).json())
