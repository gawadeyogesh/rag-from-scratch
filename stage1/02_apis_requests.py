"""
Stage 1 - Lesson 2: Calling APIs with `requests` and handling JSON.
Every LLM / embedding service is called this way under the hood.
Run:  python stage1/02_apis_requests.py
"""
import json
import requests

# ---------- 1. A simple GET request ----------
# httpbin.org is a free test API that echoes back what you send.
response = requests.get("https://httpbin.org/get", params={"topic": "rag"}, timeout=15)
print("Status code:", response.status_code)       # 200 = OK
data = response.json()                              # JSON -> Python dict
print("Args we sent:", data["args"])

# ---------- 2. A POST request with a JSON body ----------
# This is the SAME shape as calling an LLM API: URL + headers + JSON body.
payload = {
    "model": "some-model",
    "messages": [{"role": "user", "content": "What is RAG?"}],
}
headers = {"Content-Type": "application/json", "Authorization": "Bearer FAKE_KEY"}
response = requests.post("https://httpbin.org/post", json=payload, headers=headers, timeout=15)
echoed = response.json()["json"]
print("\nServer received this body:")
print(json.dumps(echoed, indent=2))

# ---------- 3. Handling errors properly ----------
try:
    r = requests.get("https://httpbin.org/status/404", timeout=15)
    r.raise_for_status()                            # raises on 4xx/5xx
except requests.HTTPError as e:
    print("\nHTTP error handled:", e)
except requests.ConnectionError:
    print("\nNo internet connection?")
