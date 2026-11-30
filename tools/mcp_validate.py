# /// script
# requires-python = ">=3.10"
# dependencies = ["mcp>=2,<3", "httpx2"]
# ///
"""Real MCP calls against RAGFlow (ragflow_list_datasets + ragflow_retrieval).

Usage:  set -a; . ~/.config/ragflow-research/secrets.env; set +a
        uv run tools/mcp_validate.py "question" [--doc <document_id> ...] [--top 5]
        uv run tools/mcp_validate.py --list
"""
import argparse
import asyncio
import json
import os

import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client

URL = os.environ.get("RAGFLOW_BASE_URL", "http://127.0.0.1:9380") + "/api/v1/mcp"
DATASET_ID = "2989cbfa699c49198c6915a80e50d4b0"  # Research-Papers


async def main(a):
    headers = {"Authorization": f"Bearer {os.environ['RAGFLOW_API_KEY']}"}
    async with httpx2.AsyncClient(headers=headers, timeout=httpx2.Timeout(30.0, read=300.0)) as http:
        async with Client(streamable_http_client(URL, http_client=http)) as client:
            if a.list:
                tools = await client.list_tools()
                print("tools:", [t.name for t in tools.tools])
                res = await client.call_tool("ragflow_list_datasets", {})
                print(res.content[0].text)
                return
            args = {"question": a.question, "dataset_ids": [DATASET_ID], "page_size": a.top,
                    "similarity_threshold": a.threshold}
            if a.doc:
                args["document_ids"] = a.doc
            res = await client.call_tool("ragflow_retrieval", args)
            data = json.loads(res.content[0].text)
            print("query_info:", json.dumps(data.get("query_info"), ensure_ascii=False))
            print("total_chunks:", data.get("pagination", {}).get("total_chunks"))
            for c in data.get("chunks", []):
                pages = sorted({p[0] for p in c.get("positions") or []})
                print(f"\n[{c.get('similarity', 0):.3f}] {c.get('document_name') or c.get('document_keyword')} "
                      f"pág {pages}")
                print("   ", " ".join(c.get("content", "").split())[: a.chars])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--doc", action="append")
    ap.add_argument("--top", type=int, default=4)
    ap.add_argument("--threshold", type=float, default=0.2)
    ap.add_argument("--chars", type=int, default=400)
    asyncio.run(main(ap.parse_args()))
