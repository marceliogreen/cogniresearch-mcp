# CogniResearch Architecture Documentation

## Overview

CogniResearch is a Model Context Protocol (MCP) server designed for academic research workflows. It combines local document retrieval (RAG) with external API access to Semantic Scholar, providing a unified interface for literature review and academic writing.

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         Claude Code                             │
└──────────────────────────────┬──────────────────────────────────┘
                               │ MCP Protocol
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│                     CogniResearch Server                         │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │                    Tool Dispatcher                         │  │
│  │  - search_papers          - get_paper_details             │  │
│  │  - search_library         - get_context                   │  │
│  │  - list_personas          - set_persona                   │  │
│  └───────────────┬───────────────────────┬───────────────────┘  │
│                  │                       │                       │
│          ┌───────▼─────────┐     ┌──────▼────────┐             │
│          │ Semantic Scholar│     │  RAG Module   │             │
│          │      Client      │     │               │             │
│          └───────┬─────────┘     │  ┌───────────┴────────┐    │
│                  │               │  │ Vector Store       │    │
│                  ▼               │  │ (ChromaDB)         │    │
│         ┌────────────────┐      │  └────────────────────┘    │
│         │ S2 Graph API   │      │  ┌────────────────────┐    │
│         └────────────────┘      │  │ Sentence Transformer│    │
│                                  │  │ (all-MiniLM-L6-v2) │    │
│                                  │  └────────────────────┘    │
│                                  └──────────────────────────────┘
│  ┌───────────────────────────────────────────────────────────┐  │
│  │                  Config Module                             │  │
│  │  - Persona definitions    - RAG parameters               │  │
│  │  - API configuration      - System prompts               │  │
│  └───────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

## Components

### 1. MCP Server (`server.py`)

The main server implements the Model Context Protocol, exposing six tools:

- **search_papers**: Queries Semantic Scholar for academic papers
- **get_paper_details**: Retrieves detailed paper information including abstract
- **search_library**: Semantic search over indexed local documents
- **get_context**: Returns formatted passages with source attribution
- **list_personas**: Shows available system prompt variants
- **set_persona**: Switches active persona for different workflows

**Design decision**: Tool granularity was chosen to allow Claude to compose operations. For example, literature review requires both external search and local retrieval, which can be combined flexibly rather than being forced into a single "do_literature_review" tool.

### 2. RAG Module (`rag.py`)

Handles local document search using vector embeddings:

- **DocumentChunker**: Splits documents into overlapping chunks
- **VectorStore**: ChromaDB wrapper for persistent storage
- **DocumentIndexer**: High-level interface for indexing and searching

**Chunking strategy**: Chunks are built by paragraph boundaries where possible, falling back to sentence splitting for long paragraphs. Overlap is calculated to start at natural sentence breaks near the overlap target.

**Embedding model**: `all-MiniLM-L6-v2` was chosen for:
- Fast inference (important for interactive use)
- Good performance on semantic similarity tasks
- Small model size (~80MB)

### 3. Semantic Scholar Client (`semantic_scholar.py`)

Provides access to academic paper metadata:

- Rate limiting to avoid API throttling
- Field selection for efficient queries
- Citation formatting for academic output

**Design decision**: The client maintains state (last request time) for rate limiting rather than using a token bucket algorithm, as the free tier has simple per-second limits.

### 4. Config Module (`config.py`)

Manages system prompts and parameters:

- Loads personas from YAML
- Provides system prompts for different modes
- Centralizes RAG and API configuration

**Persona system**: Three personas address different research workflows:
- **default**: General literature search and citation
- **critical**: Methodology review with adversarial tone
- **synthesis**: Writing assistance focused on prose quality

## Build Process

### Initial Design Decisions

1. **Framework choice**: FastMCP was considered but raw `mcp` library was used for more direct control. This allows cleaner separation between tool logic and protocol handling.

2. **Vector database**: ChromaDB chosen over Pinecone/Weaviate because:
   - Runs locally (no API key needed)
   - Persistent storage on disk
   - Simple Python API
   - Sufficient scale for personal document libraries

3. **Embedding model**: `all-MiniLM-L6-v2` over larger models because:
   - Interactive use requires fast response
   - Academic text is well-represented in this model's training
   - Can swap to larger model later if needed

### Challenges Encountered

1. **Chunking boundaries**: Initial implementation used fixed character count, which cut sentences mid-word. Revised to prefer paragraph and sentence boundaries while still respecting target size.

2. **MCP protocol version**: The `mcp` package went through significant API changes. Had to reference latest documentation and examples for correct tool schema format.

3. **Import paths**: When running as a module (`python -m cogniresearch.server`), relative imports failed. Fixed by adding parent directory to `sys.path`.

## Future Improvements

1. **Hybrid search**: Add keyword search (BM25) combined with semantic search for better results on specific terms.

2. **Citation management**: Track which papers have been cited across sessions and suggest relevant prior sources.

3. **PDF ingestion**: Currently basic; could add table/figure extraction and better section parsing.

4. **Citation graph**: Build local citation graph to find related papers through reference chains.

## Configuration Files

- `config/prompts.yaml`: Persona definitions and system prompts
- `.env`: API keys and paths (create from `.env.example`)
- `pyproject.toml`: Modern Python packaging with setuptools
