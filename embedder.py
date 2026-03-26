import requests
import chromadb

OLLAMA = "http://192.168.224.1:11434"

def embed(text: str) -> list[float]:
    res = requests.post(f"{OLLAMA}/api/embeddings", json={
        "model": "nomic-embed-text",
        "prompt": text
    })
    return res.json()["embedding"]

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection("docs")

if __name__ == "__main__":
    test = embed("hello world")
    print(f"Embedding dim: {len(test)}")
    print("ChromaDB collection ready, count:", collection.count())
