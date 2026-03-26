import requests
from embedder import embed, collection

OLLAMA = "http://192.168.224.1:11434"

def retrieve(query: str, top_k=3) -> list[str]:
    q_embed = embed(query)
    results = collection.query(query_embeddings=[q_embed], n_results=min(top_k, collection.count()))
    return results["documents"][0]

def generate(query: str, chunks: list[str]) -> str:
    context = "\n\n".join(chunks)
    prompt = f"""Use only the context below to answer the question. If the answer isn't in the context, say "I don't know".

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

def rag_query(query: str) -> str:
    chunks = retrieve(query)
    return generate(query, chunks)

if __name__ == "__main__":
    q = "What does Flash Attention do to memory usage?"
    print(f"Q: {q}")
    print(f"A: {rag_query(q)}")
