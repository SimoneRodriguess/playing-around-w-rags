from rag import rag_query

print("Offline RAG ready. Type 'quit' to exit.\n")
while True:
    q = input("Q: ").strip()
    if q.lower() == "quit":
        break
    if q:
        print(f"A: {rag_query(q)}\n")
