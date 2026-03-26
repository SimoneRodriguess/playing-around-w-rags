# Offline RAG + MCP

A fully offline RAG system exposed as an MCP server. No API calls, no cloud.

## Stack
- LLM: gemma3:1b via Ollama
- Embeddings: nomic-embed-text via Ollama
- Vector DB: ChromaDB (persistent, local)
- MCP: Anthropic Python MCP SDK

## Setup
ollama pull gemma3:1b
ollama pull nomic-embed-text
pip install -r requirements.txt
python ingest.py

## Usage
python cli.py        # interactive queries
python server.py     # run MCP server
python test_client.py  # test MCP server

## MCP Tools
- query_rag: ask a question, get answer from your docs
- ingest_document: add a file to the knowledge base
- list_documents: check how many chunks are stored
