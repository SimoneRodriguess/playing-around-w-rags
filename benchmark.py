import time
from embedder import embed, collection
import requests

OLLAMA = "http://192.168.224.1:11434"

def retrieve(query, top_k=3):
    q_embed = embed(query)
    results = collection.query(
        query_embeddings=[q_embed],
        n_results=min(top_k, collection.count())
    )
    return results["documents"][0]

def generate(query, chunks):
    context = "\n\n".join(chunks)
    prompt = f"""Use only the context below to answer the question.
Context:
{context}
Question: {query}
Answer:"""
    res = requests.post(f"{OLLAMA}/api/generate", json={
        "model": "gemma3:1b",
        "prompt": prompt,
        "stream": False
    })
    return res.json()["response"]

# --- edit your test questions here ---
QUERIES = [
    "What modalities does MADA use for abuse detection?",
    "What is the ADIMA dataset?",
    "How does MADA compare to the two-stage process?",
    "What role do emotions play in abuse detection?",
    "What is the classification accuracy of MADA for Hindi?",
]


print("=" * 50)
print("LATENCY BENCHMARK")
print("=" * 50)

retrieval_times = []
generation_times = []
total_times = []

for q in QUERIES:
    t0 = time.time()
    chunks = retrieve(q)
    t1 = time.time()
    answer = generate(q, chunks)
    t2 = time.time()

    r_ms = (t1 - t0) * 1000
    g_ms = (t2 - t1) * 1000
    total_ms = (t2 - t0) * 1000

    retrieval_times.append(r_ms)
    generation_times.append(g_ms)
    total_times.append(total_ms)

    print(f"\nQ: {q}")
    print(f"A: {answer.strip()[:100]}...")
    print(f"   retrieval={r_ms:.0f}ms  generation={g_ms:.0f}ms  total={total_ms:.0f}ms")

print("\n" + "=" * 50)
print("AVERAGES")
print("=" * 50)
print(f"Retrieval : {sum(retrieval_times)/len(retrieval_times):.0f} ms")
print(f"Generation: {sum(generation_times)/len(generation_times):.0f} ms")
print(f"Total     : {sum(total_times)/len(total_times):.0f} ms")

print("\n" + "=" * 50)
print("THROUGHPUT")
print("=" * 50)
start = time.time()
for q in QUERIES * 3:   # edit multiplier to run more queries
    retrieve(q)
    generate(q, retrieve(q))
elapsed = time.time() - start
n = len(QUERIES) * 3
print(f"{n} queries in {elapsed:.1f}s = {n/elapsed:.2f} queries/sec")

print("\n" + "=" * 50)
print("DB STATUS")
print("=" * 50)
print(f"Total chunks in knowledge base: {collection.count()}")
