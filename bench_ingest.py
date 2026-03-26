import time
import os
from ingest import ingest_file, chunk_text, read_file
from embedder import collection


FILE = "./docs/MADA_Sharon.pdf"

print("=" * 50)
print("INGESTION BENCHMARK")
print("=" * 50)


before = collection.count()

start = time.time()
ingest_file(FILE)
elapsed = time.time() - start

after = collection.count()
new_chunks = after - before

text = read_file(FILE)
words = len(text.split())

print(f"File     : {os.path.basename(FILE)}")
print(f"Words    : {words}")
print(f"Chunks   : {new_chunks}")
print(f"Time     : {elapsed:.2f}s")
print(f"Speed    : {new_chunks/elapsed:.1f} chunks/sec")
