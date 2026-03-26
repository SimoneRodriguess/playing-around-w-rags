import asyncio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

async def main():
    params = StdioServerParameters(command="python", args=["server.py"])
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as session:
            await session.initialize()

            # List tools
            tools = await session.list_tools()
            print("=== Tools available ===")
            for t in tools.tools:
                print(f"  - {t.name}: {t.description}")

            # Test query
            print("\n=== Test query ===")
            result = await session.call_tool("query_rag", {"question": "What does Flash Attention do to memory?"})
            print(f"  {result.content[0].text}")

            # Test list_documents
            print("\n=== DB status ===")
            result = await session.call_tool("list_documents", {})
            print(f"  {result.content[0].text}")

asyncio.run(main())
