import asyncio
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp import types
from rag import rag_query
from ingest import ingest_file
from embedder import collection

server = Server("offline-rag")

@server.list_tools()
async def list_tools() -> list[types.Tool]:
    return [
        types.Tool(
            name="query_rag",
            description="Query the local document knowledge base and get an answer",
            inputSchema={
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "The question to answer"}
                },
                "required": ["question"]
            }
        ),
        types.Tool(
            name="ingest_document",
            description="Add a document to the knowledge base",
            inputSchema={
                "type": "object",
                "properties": {
                    "filepath": {"type": "string", "description": "Absolute path to .txt or .pdf file"}
                },
                "required": ["filepath"]
            }
        ),
        types.Tool(
            name="list_documents",
            description="Show how many chunks are currently in the knowledge base",
            inputSchema={"type": "object", "properties": {}}
        )
    ]

@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[types.TextContent]:
    if name == "query_rag":
        result = rag_query(arguments["question"])
        return [types.TextContent(type="text", text=result)]
    elif name == "ingest_document":
        ingest_file(arguments["filepath"])
        return [types.TextContent(type="text", text=f"Ingested {arguments['filepath']} successfully")]
    elif name == "list_documents":
        count = collection.count()
        return [types.TextContent(type="text", text=f"Knowledge base contains {count} chunks")]
    else:
        return [types.TextContent(type="text", text=f"Unknown tool: {name}")]

async def main():
    async with stdio_server() as (r, w):
        await server.run(r, w, server.create_initialization_options())

asyncio.run(main())
