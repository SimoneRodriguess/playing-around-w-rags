import os
from pypdf import PdfReader
from embedder import embed, collection

def chunk_text(text: str, size=400, overlap=50) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start+size])
        start += size - overlap
    return [c for c in chunks if c.strip()]

def read_file(path: str) -> str:
    if path.endswith(".pdf"):
        reader = PdfReader(path)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    else:
        return open(path, encoding="utf-8").read()

def ingest_file(path: str):
    print(f"Ingesting {path}...")
    text = read_file(path)
    chunks = chunk_text(text)
    embeddings = [embed(c) for c in chunks]
    ids = [f"{os.path.basename(path)}_chunk{i}" for i in range(len(chunks))]
    collection.add(
        documents=chunks,
        embeddings=embeddings,
        ids=ids,
        metadatas=[{"source": os.path.basename(path), "chunk": i} for i in range(len(chunks))]
    )
    print(f"  Done — {len(chunks)} chunks stored")

def ingest_folder(folder: str):
    for fname in os.listdir(folder):
        if fname.endswith((".txt", ".pdf")):
            ingest_file(os.path.join(folder, fname))

if __name__ == "__main__":
    print(f"Docs in DB before: {collection.count()}")
    ingest_folder("./docs")
    print(f"Docs in DB after: {collection.count()}")
