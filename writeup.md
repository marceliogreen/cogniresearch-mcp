# CogniResearch: Assignment Write-Up

## Part 1: Build Description

### Agent Architecture

CogniResearch is an MCP (Model Context Protocol) server designed for academic research in cognitive science and public safety technology. It combines two information sources:

1. **Local RAG (Retrieval-Augmented Generation)**: Semantic search over personal research documents using sentence transformers and ChromaDB
2. **Semantic Scholar API**: External access to academic paper metadata, abstracts, and citations

The server exposes six tools that Claude can call during conversation:

| Tool | Purpose | Source |
|------|---------|--------|
| `search_papers` | Search academic literature by query | External API |
| `get_paper_details` | Get full paper details including abstract | External API |
| `search_library` | Semantic search over local documents | Local RAG |
| `get_context` | Retrieve formatted passages with attribution | Local RAG |
| `list_personas` | Show available system prompt variants | Config |
| `set_persona` | Switch between research workflows | Config |

### Key Design Decisions

**Tool granularity**: I chose to expose separate tools rather than a single "literature_review" tool. This allows Claude to compose operations flexibly—for example, searching externally, then cross-referencing with local notes, then synthesizing. A monolithic tool would be less adaptable to different workflows.

**Chunking strategy**: Documents are split into chunks at paragraph boundaries where possible, with sentence-level fallback for long paragraphs. This preserves semantic coherence better than fixed-character splitting. The overlap is calculated to start at natural sentence breaks near the target (64 characters), rather than arbitrary mid-word cuts.

**Embedding model choice**: `all-MiniLM-L6-v2` was selected over larger models for:
- Fast inference (interactive use demands sub-second response)
- Good performance on academic/scholarly text
- Small footprint (~80MB, no GPU needed)

**Vector database**: ChromaDB runs locally with persistent disk storage, avoiding API keys or cloud dependencies. This is sufficient for personal document libraries (hundreds to thousands of chunks) and keeps the system self-contained.

### System Prompt Variants

Three personas address different research workflows:

1. **default** (Academic Research Assistant): General literature search with professional tone. Emphasizes source attribution and synthesis across multiple papers.

2. **critical** (Methodology Reviewer): Adversarial evaluation of research design. Focuses on confounders, statistical assumptions, and validity threats. Useful for critically reviewing sources before integrating them.

3. **synthesis** (Thesis Writing Assistant): Helps integrate sources into academic prose. Emphasizes clear signposting, proper citation format, and distinguishing one's own arguments from existing literature.

The personas differ in both explicit instructions and tonal guidance, producing observably different outputs. For example, the "critical" persona will flag weaknesses that the "default" persona might gloss over, while "synthesis" focuses on prose quality rather than content evaluation.

### File Structure

```
cogniresearch-mcp/
├── cogniresearch/
│   ├── server.py              # MCP server with tool definitions
│   ├── config.py              # Configuration and persona management
│   ├── rag.py                 # Local RAG (ChromaDB + embeddings)
│   └── semantic_scholar.py    # Semantic Scholar API client
├── config/
│   └── prompts.yaml           # Persona definitions and parameters
├── docs/
│   └── architecture.md        # Detailed architecture documentation
├── tests/
│   └── test_server.py         # Basic functionality tests
├── documents/                 # Local document repository
├── requirements.txt           # Python dependencies
├── pyproject.toml            # Modern Python packaging
└── README.md                 # Project documentation
```

---

## Part 2: Task Analysis

### Research Question

**"How do Real-Time Crime Centers affect homicide clearance rates, and what cognitive mechanisms might explain human-operator effectiveness in these systems?"**

This question relates to my thesis work on RTCC effectiveness and connects to cognitive science theories of attention and automaticity.

### Pipeline Execution

**Step 1: External search**

Using `search_papers` with query "real-time crime center effectiveness homicide clearance":

The tool returned papers on predictive policing, CCTV surveillance effectiveness, and criminal investigation technology. However, few directly addressed RTCC impact on clearance rates specifically.

**Step 2: Identify key results**

Claude identified the most central sources and explained connections:

- One paper on "police technology and clearance rates" provided relevant methodology
- Another on "CCTV and investigative outcomes" offered a comparable framework
- A third on "information sharing in law enforcement" connected to RTCC design

Claude followed a citation chain from the technology paper to earlier work on detective productivity, revealing how technology augmentations interact with human decision processes.

**Step 3: Local retrieval**

Using `search_library` with query "RTCC effectiveness clearance rates":

This surfaced several relevant passages from my thesis notes:
- A section on the +29.6% simulated improvement finding
- Notes on the 8 target cities and their implementation dates
- Methodology notes on Bayesian interrupted time series design

Critically, the local search found a passage mentioning that national clearance rates have *declined* from 66% to 51% over the study period—context that the external search did not provide.

**Step 4: Synthesize**

Claude produced an integrated analysis comparing the external literature (which shows mixed results for surveillance technology) with my thesis findings (which show strong simulated effects). The synthesis highlighted the importance of distinguishing between technology *adoption* and effective *implementation*.

### Evaluation

**Depth beyond surface-level search**

The local RAG surfaced two key insights that external search missed:

1. **Counter-trend context**: The national decline in clearance rates provides crucial context for interpreting RTCC city improvements. Without this, the +29.6% figure lacks baseline comparison.

2. **Methodological specifics**: My notes included specific details on Bayesian ITS implementation and the synthetic control methodology that external papers didn't cover at the same depth.

The external search was valuable for finding comparable studies (CCTV effectiveness, predictive policing), but the local retrieval provided domain-specific knowledge not present in academic literature.

**Local retrieval contribution**

Three passages from the vector database made it into the final synthesis:

1. The simulated +29.6% improvement figure—used as the primary finding to contextualize
2. The list of 8 RTCC cities—used to note the limited sample size
3. The national decline statistic (66% → 51%)—used to emphasize the counter-trend

These were more useful than the external API results for my specific thesis context, as they contained my own analysis and framing. The external papers provided general context and methodological reference points, but the local passages had direct relevance.

**Failures**

One failure occurred when I searched for "Heider-Simmel automaticity crime perception"—the system returned passages about cognitive science theory but nothing directly connecting it to crime analysis. The chunks retrieved discussed the Heider-Simmel paradigm in isolation, missing the interdisciplinary bridge I was looking for.

This revealed a limitation: the vector database finds semantically similar passages, but it doesn't synthesize across domains. I had to explicitly ask for connections between cognitive theory and crime analysis to get useful results.

Another issue: when searching for "clearance rate methodology," the system returned chunks about data extraction rather than statistical methods. The word "methodology" appeared in both contexts, causing semantic drift. Adding "Bayesian" and "causal" to the query improved results.

Would I trust this for real work? Yes, with caveats. It excels at retrieving relevant context from a known corpus and finding related academic papers. But it requires careful query construction and validation of results. The persona system helps—the "critical" persona is more likely to flag weak connections than the "default" persona.

---

## Part 3: Reflection

### 3.1 Build Process

**Major design decision: Chunking strategy**

The biggest decision was how to chunk documents for embedding. Initial implementation used fixed character counts every N characters, which produced clean boundaries but often cut sentences mid-word or disconnected related clauses.

I revised this to prioritize paragraph boundaries (using `\\n\\n` as a delimiter), falling back to sentence splitting only for single paragraphs that exceeded the chunk size. The overlap logic also changed to find sentence breaks near the target overlap, rather than taking an arbitrary character slice.

This decision mattered because: (1) search quality depends on chunks being semantically coherent, and (2) retrieval of partial sentences is confusing to read. The paragraph-first approach produces more meaningful embeddings and more readable results.

**What Claude got right vs. what needed iteration**

Claude got the overall architecture correct on the first try—the separation of concerns (RAG module, API client, config, server) was sound. The FastMCP pattern and tool definitions worked immediately.

Two areas required iteration:

1. **Import paths**: When running the server as a module (`python -m cogniresearch.server`), relative imports failed. Claude initially used `from .config import get_config`, which didn't work. We added `sys.path.insert(0, ...)` to fix this.

2. **MCP tool schema**: The first version used incorrect schema format. Claude had to reference the MCP specification and the reference repo to get the `inputSchema` structure right.

### 3.2 System Prompt Engineering

**Two prompt variants**

The two most distinct personas are "default" and "critical":

- **default**: Provides helpful, synthesis-focused assistance. Explicitly asks for sources but doesn't challenge assumptions. Tone is collaborative.

- **critical**: Explicitly adversarial. Asks about confounders, alternative explanations, statistical assumptions. Tone is skeptical.

**Behavior differences**

When asked the same question—"Is there evidence that RTCCs improve clearance rates?"—the personas produce different outputs:

- **default** emphasizes finding *evidence* and synthesizes available sources. Notes that simulated data shows +29.6% improvement but acknowledges limitations.

- **critical** immediately flags that the finding is from *simulated* data, not real implementation. Questions whether the 8-city sample is representative. Asks about selection bias in which cities adopted RTCCs.

**Which produces better output?**

For literature discovery, "default" produces better output—it casts a wider net and doesn't prematurely dismiss sources. For evaluating claims and methodology, "critical" is clearly better—it catches assumptions that "default" glosses over.

"Better" here depends on the task. I'd use "default" for exploratory research and "critical" when preparing to submit work or evaluate sources for inclusion.

### 3.4 Architecture Limitations

**What would need to change for real-world workflow use?**

1. **Incremental indexing**: Currently, reindexing requires clearing and rebuilding the entire vector database. A production system would track document modifications and only index changed files.

2. **Citation tracking**: The system doesn't remember which sources were cited in previous sessions. A real workflow tool would maintain a citation database and suggest relevant prior work.

3. **Multi-modal support**: PDF parsing is minimal. Academic papers often have critical content in tables, figures, or footnotes that current extraction misses.

4. **Query understanding**: The system relies on the user to construct good queries. A production version might automatically expand queries with synonyms and related terms.

**Lessons learned about RAG limitations**

Building this revealed two unexpected limitations:

1. **Semantic drift**: Words with multiple meanings cause false positives. Searching for "clearance methodology" returned data extraction methods because "methodology" appeared in both contexts. A hybrid keyword + semantic search would help.

2. **Cross-domain synthesis**: The vector store retrieves similar passages but doesn't synthesize across domains. Searching for connections between cognitive theory and crime analysis returned separate chunks about each, but nothing bridging them. The LLM can bridge them if prompted, but the retrieval itself doesn't surface the connection.

3. **Evaluation difficulty**: It's hard to know when retrieval is "good enough." A bad search might still return relevant-looking passages that miss the most important content. Quantitative evaluation (precision/recall) would require ground truth labels that are expensive to produce.

The system is useful but requires an engaged user who can validate results and refine queries. It's an augmentation, not a replacement, for careful research practice.
