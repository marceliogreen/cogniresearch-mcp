#!/usr/bin/env python3
"""
CogniResearch MCP Server

A Model Context Protocol server for academic research combining:
- Local RAG over personal documents
- Semantic Scholar API for paper search
- Configurable personas for different research workflows
"""

import os
import sys
from pathlib import Path
from typing import Optional

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from mcp import Server
from mcp.types import Tool, TextContent
import pydantic

from cogniresearch.config import get_config, set_persona
from cogniresearch.rag import DocumentIndexer, SearchResult
from cogniresearch.semantic_scholar import SemanticScholarClient, search as ss_search


# Initialize server
server = Server("cogniresearch")

# Get configuration
config = get_config()
current_persona = os.getenv("DEFAULT_PERSONA", "default")
system_prompt = config.get_system_prompt(current_persona)

# Initialize components
documents_path = os.getenv("DOCUMENTS_PATH", "./documents")
rag_indexer: Optional[DocumentIndexer] = None
ss_client: Optional[SemanticScholarClient] = None


def get_rag_indexer() -> DocumentIndexer:
    """Get or create RAG indexer instance."""
    global rag_indexer
    if rag_indexer is None:
        rag_config = config.get_rag_config()
        rag_indexer = DocumentIndexer(
            documents_path=documents_path,
            chunk_size=rag_config["chunk_size"],
            chunk_overlap=rag_config["chunk_overlap"],
            embedding_model=rag_config["embedding_model"]
        )
    return rag_indexer


def get_semantic_scholar_client() -> SemanticScholarClient:
    """Get or create Semantic Scholar client."""
    global ss_client
    if ss_client is None:
        ss_config = config.get_semantic_scholar_config()
        ss_client = SemanticScholarClient(
            api_key=config.api_key,
            rate_limit_delay=ss_config["rate_limit_delay"]
        )
    return ss_client


@server.list_tools()
async def list_tools() -> list[Tool]:
    """List available MCP tools."""
    return [
        Tool(
            name="search_papers",
            description="Search academic literature on Semantic Scholar. Returns paper titles, authors, abstracts, venues, and citation counts. Use for discovering relevant research on your topic.",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query for academic papers (e.g., 'real-time crime centers effectiveness')"
                    },
                    "limit": {
                        "type": "number",
                        "description": "Number of results to return (1-100, default 10)",
                        "default": 10
                    },
                    "year": {
                        "type": "string",
                        "description": "Filter by year or year range (e.g., '2020' or '2015-2023')"
                    },
                    "venue": {
                        "type": "string",
                        "description": "Filter by venue/journal name"
                    }
                },
                "required": ["query"]
            }
        ),
        Tool(
            name="get_paper_details",
            description="Get detailed information about a specific paper including full abstract and citation details. Use the paperId from search results.",
            inputSchema={
                "type": "object",
                "properties": {
                    "paper_id": {
                        "type": "string",
                        "description": "Semantic Scholar paper ID (from search results)"
                    }
                },
                "required": ["paper_id"]
            }
        ),
        Tool(
            name="search_library",
            description="Search your local document library using semantic search. Finds relevant passages from your indexed documents including thesis notes and saved papers.",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query for local documents"
                    },
                    "top_k": {
                        "type": "number",
                        "description": "Number of results to return (default 5)",
                        "default": 5
                    }
                },
                "required": ["query"]
            }
        ),
        Tool(
            name="get_context",
            description="Retrieve relevant context from your library for a specific topic. Returns formatted passages with source attribution for use in literature reviews and writing.",
            inputSchema={
                "type": "object",
                "properties": {
                    "topic": {
                        "type": "string",
                        "description": "Topic to retrieve context for"
                    },
                    "max_results": {
                        "type": "number",
                        "description": "Maximum number of passages (default 3)",
                        "default": 3
                    }
                },
                "required": ["topic"]
            }
        ),
        Tool(
            name="list_personas",
            description="List available system prompt personas. Each persona changes the assistant's behavior and focus.",
            inputSchema={
                "type": "object",
                "properties": {},
                "required": []
            }
        ),
        Tool(
            name="set_persona",
            description="Switch the active persona to change assistant behavior. Options include: default (general research), critical (methodology review), synthesis (thesis writing).",
            inputSchema={
                "type": "object",
                "properties": {
                    "persona": {
                        "type": "string",
                        "description": "Persona name (default, critical, or synthesis)",
                        "enum": ["default", "critical", "synthesis"]
                    }
                },
                "required": ["persona"]
            }
        )
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    """Handle tool calls."""

    try:
        if name == "search_papers":
            query = arguments.get("query", "")
            limit = arguments.get("limit", 10)
            year = arguments.get("year")
            venue = arguments.get("venue")

            client = get_semantic_scholar_client()
            papers = client.search_papers(
                query=query,
                limit=limit,
                year=year,
                venue=venue
            )
            result = client.format_results(papers)

            return [TextContent(type="text", text=result)]

        elif name == "get_paper_details":
            paper_id = arguments.get("paper_id", "")

            client = get_semantic_scholar_client()
            paper = client.get_paper_details(paper_id, include_citations=True)

            if paper:
                lines = [
                    f"Title: {paper.title}",
                    f"Authors: {', '.join([a.name for a in paper.authors])}",
                    f"Year: {paper.year or 'Unknown'}",
                    f"Venue: {paper.venue or 'Unknown'}",
                    f"Citations: {paper.citation_count}",
                ]
                if paper.abstract:
                    lines.append(f"\nAbstract:\n{paper.abstract}")
                if paper.url:
                    lines.append(f"\nURL: {paper.url}")
                result = "\n".join(lines)
            else:
                result = f"Could not find paper with ID: {paper_id}"

            return [TextContent(type="text", text=result)]

        elif name == "search_library":
            query = arguments.get("query", "")
            top_k = arguments.get("top_k", 5)

            indexer = get_rag_indexer()
            results = indexer.search(query, top_k=top_k)

            if not results:
                result = f"No results found for '{query}'. Make sure documents are indexed in {documents_path}."
            else:
                lines = [f"Found {len(results)} relevant passages:\n"]
                for i, r in enumerate(results, 1):
                    source = Path(r.source).stem
                    lines.append(f"{i}. [{source}] (score: {r.score:.2f})")
                    lines.append(f"   {r.content[:300]}...")
                    lines.append("")
                result = "\n".join(lines)

            return [TextContent(type="text", text=result)]

        elif name == "get_context":
            topic = arguments.get("topic", "")
            max_results = arguments.get("max_results", 3)

            indexer = get_rag_indexer()
            result = indexer.get_context(topic, max_results=max_results)

            return [TextContent(type="text", text=result)]

        elif name == "list_personas":
            personas = config.available_personas
            lines = ["Available personas:"]
            for p in personas:
                p_config = config.get_persona(p)
                lines.append(f"\n- {p}: {p_config['role']}")
                lines.append(f"  Tone: {p_config['tone']}")
            result = "\n".join(lines)

            return [TextContent(type="text", text=result)]

        elif name == "set_persona":
            persona = arguments.get("persona", "default")
            prompt = config.get_system_prompt(persona)

            lines = [
                f"Switched to '{persona}' persona.",
                f"\nRole: {config.get_persona(persona)['role']}",
                f"Tone: {config.get_persona(persona)['tone']}"
            ]
            result = "\n".join(lines)

            return [TextContent(type="text", text=result)]

        else:
            return [TextContent(type="text", text=f"Unknown tool: {name}")]

    except Exception as e:
        return [TextContent(type="text", text=f"Error: {str(e)}")]


async def main():
    """Run the MCP server."""
    from mcp.server.stdio import stdio_server

    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            server.create_initialization_options()
        )


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
