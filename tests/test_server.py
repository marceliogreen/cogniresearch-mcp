"""
Basic tests for CogniResearch MCP server.

Run with: python -m pytest tests/
"""

import pytest
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def test_config_loading():
    """Test configuration loading."""
    from cogniresearch.config import Config, get_config

    config = get_config()
    assert config is not None

    # Check personas exist
    personas = config.available_personas
    assert "default" in personas
    assert "critical" in personas
    assert "synthesis" in personas


def test_system_prompt_generation():
    """Test system prompt generation for different personas."""
    from cogniresearch.config import get_config

    config = get_config()

    default_prompt = config.get_system_prompt("default")
    assert "Academic Research Assistant" in default_prompt
    assert "literature search" in default_prompt.lower()

    critical_prompt = config.get_system_prompt("critical")
    assert "Methodology Reviewer" in critical_prompt
    assert "adversarial" in critical_prompt.lower()


def test_chunker_basic():
    """Test document chunking functionality."""
    from cogniresearch.rag import DocumentChunker

    chunker = DocumentChunker(chunk_size=200, chunk_overlap=50)

    text = """
    This is the first paragraph with some content.

    This is the second paragraph with more content. It should be long enough to trigger chunking when combined with other paragraphs.

    This is the third paragraph that continues the document.
    """

    chunks = chunker.chunk_text(text, source="test.txt")

    assert len(chunks) > 0
    assert all("content" in c["content"] for c in chunks)
    assert all(c["source"] == "test.txt" for c in chunks)


def test_semantic_scholar_client_init():
    """Test Semantic Scholar client initialization."""
    from cogniresearch.semantic_scholar import SemanticScholarClient

    client = SemanticScholarClient()
    assert client is not None
    assert client.base_url == "https://api.semanticscholar.org/graph/v1"

    client.close()


@pytest.mark.skipif(True, reason="Requires network access")
def test_semantic_scholar_search():
    """Test actual Semantic Scholar search (network required)."""
    from cogniresearch.semantic_scholar import search

    results = search("machine learning", limit=5)
    assert results is not None
    # Would check for actual results if network was allowed


def test_paper_citation_format():
    """Test paper citation formatting."""
    from cogniresearch.semantic_scholar import Paper, Author

    paper = Paper(
        paper_id="test123",
        title="Test Paper on Cognitive Science",
        abstract="This is a test abstract.",
        authors=[
            Author(name="Smith, J."),
            Author(name="Doe, A."),
            Author(name="Johnson, B.")
        ],
        year=2023,
        venue="Journal of Cognitive Science",
        citation_count=42,
        publication_date="2023-01-15"
    )

    citation = paper.format_citation()
    assert "Smith, J." in citation
    assert "2023" in citation
    assert "Test Paper on Cognitive Science" in citation
    assert "Journal of Cognitive Science" in citation


def test_vector_store_init():
    """Test vector store initialization."""
    from cogniresearch.rag import VectorStore
    import tempfile
    import shutil

    temp_dir = tempfile.mkdtemp()
    try:
        store = VectorStore(
            collection_name="test_collection",
            persist_directory=temp_dir,
            embedding_model="all-MiniLM-L6-v2"
        )

        assert store.collection is not None
        assert store.count == 0

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
