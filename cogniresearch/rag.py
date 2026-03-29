"""
RAG (Retrieval-Augmented Generation) module for local document search.

Uses sentence-transformers for embeddings and ChromaDB for vector storage.
Supports markdown, text, and PDF documents.
"""

import os
import re
from pathlib import Path
from typing import List, Dict, Optional, Any
from dataclasses import dataclass

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer


@dataclass
class SearchResult:
    """A single search result from the vector database."""
    content: str
    source: str
    score: float
    metadata: Dict[str, Any]


class DocumentChunker:
    """Split documents into overlapping chunks for embedding."""

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 64):
        """
        Initialize chunker with size and overlap.

        Args:
            chunk_size: Target chunk size in characters
            chunk_overlap: Number of characters to overlap between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_text(self, text: str, source: str = "") -> List[Dict[str, str]]:
        """
        Split text into overlapping chunks.

        Uses paragraph boundaries where possible to avoid mid-sentence cuts.

        Args:
            text: Document text to chunk
            source: Source identifier for metadata

        Returns:
            List of chunk dictionaries with content, source, and index
        """
        # Normalize line endings and remove excessive whitespace
        text = re.sub(r'\r\n', '\n', text)
        text = re.sub(r'\n{3,}', '\n\n', text)

        # Split into paragraphs
        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        if not paragraphs:
            paragraphs = [text]

        chunks = []
        current_chunk = ""
        chunk_index = 0

        for para in paragraphs:
            # If paragraph alone is larger than chunk size, split it
            if len(para) > self.chunk_size:
                # Save current chunk if it has content
                if current_chunk:
                    chunks.append({
                        "content": current_chunk.strip(),
                        "source": source,
                        "chunk_index": chunk_index
                    })
                    chunk_index += 1
                    current_chunk = ""

                # Split long paragraph by sentences
                sentences = re.split(r'(?<=[.!?])\s+', para)
                for sentence in sentences:
                    if len(current_chunk) + len(sentence) + 1 <= self.chunk_size:
                        current_chunk += " " + sentence if current_chunk else sentence
                    else:
                        if current_chunk:
                            chunks.append({
                                "content": current_chunk.strip(),
                                "source": source,
                                "chunk_index": chunk_index
                            })
                            chunk_index += 1
                        current_chunk = sentence
            else:
                # Check if adding paragraph exceeds chunk size
                if len(current_chunk) + len(para) + 2 <= self.chunk_size:
                    current_chunk += "\n\n" + para if current_chunk else para
                else:
                    # Save current chunk and start new one
                    if current_chunk:
                        chunks.append({
                            "content": current_chunk.strip(),
                            "source": source,
                            "chunk_index": chunk_index
                        })
                        chunk_index += 1

                    # Start new chunk with overlap from previous
                    overlap_text = self._get_overlap(current_chunk)
                    current_chunk = overlap_text + "\n\n" + para if overlap_text else para

        # Add final chunk
        if current_chunk:
            chunks.append({
                "content": current_chunk.strip(),
                "source": source,
                "chunk_index": chunk_index
            })

        return chunks

    def _get_overlap(self, text: str) -> str:
        """Get overlap text from the end of previous chunk."""
        if not text or len(text) <= self.chunk_overlap:
            return ""

        # Find a good breaking point near the overlap size
        target = len(text) - self.chunk_overlap
        # Look for sentence boundary
        for i in range(target, min(target + 100, len(text))):
            if i < len(text) and text[i] in '.!?' and i + 1 < len(text) and text[i + 1] == ' ':
                return text[i + 2:]

        # Fallback: return last chunk_overlap characters
        return text[-self.chunk_overlap:]


class VectorStore:
    """Vector database wrapper using ChromaDB."""

    def __init__(self,
                 collection_name: str = "documents",
                 persist_directory: str = "./chroma_db",
                 embedding_model: str = "all-MiniLM-L6-v2"):
        """
        Initialize vector store.

        Args:
            collection_name: Name of ChromaDB collection
            persist_directory: Where to store the database
            embedding_model: Name of sentence-transformers model
        """
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self.embedding_model = SentenceTransformer(embedding_model)
        self.client = None
        self.collection = None
        self._initialize_db()

    def _initialize_db(self):
        """Initialize ChromaDB client and collection."""
        os.makedirs(self.persist_directory, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=self.persist_directory,
            settings=Settings(anonymized_telemetry=False)
        )

        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"description": "Academic research documents"}
        )

    def add_documents(self, chunks: List[Dict[str, str]]) -> None:
        """
        Add document chunks to the vector store.

        Args:
            chunks: List of chunk dictionaries with content, source, chunk_index
        """
        if not chunks:
            return

        # Generate embeddings
        texts = [chunk["content"] for chunk in chunks]
        embeddings = self.embedding_model.encode(texts).tolist()

        # Prepare metadata
        ids = [f"{chunk['source']}_{chunk['chunk_index']}" for chunk in chunks]
        metadatas = [
            {"source": chunk["source"], "chunk_index": chunk["chunk_index"]}
            for chunk in chunks
        ]

        self.collection.add(
            documents=texts,
            embeddings=embeddings,
            ids=ids,
            metadatas=metadatas
        )

    def search(self,
               query: str,
               top_k: int = 5,
               min_score: float = 0.0) -> List[SearchResult]:
        """
        Search for similar documents.

        Args:
            query: Search query text
            top_k: Number of results to return
            min_score: Minimum similarity score (0-1)

        Returns:
            List of SearchResult objects
        """
        # Generate query embedding
        query_embedding = self.embedding_model.encode([query]).tolist()

        # Query ChromaDB
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=top_k
        )

        # Convert to SearchResult objects
        search_results = []
        if results["documents"] and results["documents"][0]:
            for i, doc in enumerate(results["documents"][0]):
                score = 1.0 - (results["distances"][0][i] if results["distances"] else 0)
                if score >= min_score:
                    search_results.append(SearchResult(
                        content=doc,
                        source=results["metadatas"][0][i].get("source", "unknown"),
                        score=score,
                        metadata=results["metadatas"][0][i]
                    ))

        return search_results

    def clear(self) -> None:
        """Remove all documents from the collection."""
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.create_collection(
            name=self.collection_name,
            metadata={"description": "Academic research documents"}
        )

    @property
    def count(self) -> int:
        """Return number of documents in the collection."""
        return self.collection.count()


class DocumentIndexer:
    """Main interface for indexing and searching documents."""

    def __init__(self,
                 documents_path: str = "./documents",
                 chunk_size: int = 512,
                 chunk_overlap: int = 64,
                 embedding_model: str = "all-MiniLM-L6-v2"):
        """
        Initialize document indexer.

        Args:
            documents_path: Directory containing documents to index
            chunk_size: Target chunk size in characters
            chunk_overlap: Overlap between chunks
            embedding_model: Sentence-transformers model name
        """
        self.documents_path = Path(documents_path)
        self.chunker = DocumentChunker(chunk_size, chunk_overlap)
        self.vector_store = VectorStore(
            embedding_model=embedding_model,
            persist_directory=str(self.documents_path / ".chroma_db")
        )

    def index_directory(self, file_patterns: Optional[List[str]] = None) -> Dict[str, int]:
        """
        Index all supported documents in the directory.

        Args:
            file_patterns: List of glob patterns to match (default: ["*.md", "*.txt", "*.pdf"])

        Returns:
            Dictionary with counts by file type
        """
        if file_patterns is None:
            file_patterns = ["*.md", "*.txt", "*.pdf"]

        stats = {"total_files": 0, "total_chunks": 0, "by_type": {}}

        # Clear existing index
        self.vector_store.clear()

        # Process each pattern
        for pattern in file_patterns:
            files = list(self.documents_path.rglob(pattern))
            ext = pattern.replace("*", "")
            stats["by_type"][ext] = 0

            for filepath in files:
                chunks = self._index_file(filepath)
                if chunks:
                    stats["total_files"] += 1
                    stats["total_chunks"] += chunks
                    stats["by_type"][ext] += 1

        return stats

    def _index_file(self, filepath: Path) -> int:
        """
        Index a single file.

        Args:
            filepath: Path to file

        Returns:
            Number of chunks created
        """
        try:
            # Read file content
            if filepath.suffix == ".pdf":
                content = self._read_pdf(filepath)
            else:
                with open(filepath, "r", encoding="utf-8") as f:
                    content = f.read()

            if not content.strip():
                return 0

            # Chunk and add to vector store
            chunks = self.chunker.chunk_text(content, source=str(filepath))
            if chunks:
                self.vector_store.add_documents(chunks)
                return len(chunks)

        except Exception as e:
            print(f"Warning: Failed to index {filepath}: {e}")

        return 0

    def _read_pdf(self, filepath: Path) -> str:
        """Extract text from PDF file."""
        try:
            import pypdf
            text = ""
            with open(filepath, "rb") as f:
                reader = pypdf.PdfReader(f)
                for page in reader.pages:
                    text += page.extract_text() + "\n"
            return text
        except ImportError:
            # pypdf not available
            return ""
        except Exception:
            return ""

    def search(self, query: str, top_k: int = 5) -> List[SearchResult]:
        """
        Search indexed documents.

        Args:
            query: Search query
            top_k: Number of results

        Returns:
            List of search results
        """
        return self.vector_store.search(query, top_k=top_k)

    def get_context(self, topic: str, max_results: int = 3) -> str:
        """
        Get relevant context for a topic.

        Args:
            topic: Topic to search for
            max_results: Maximum number of passages to include

        Returns:
            Formatted context string with sources
        """
        results = self.search(topic, top_k=max_results)

        if not results:
            return f"No relevant documents found for '{topic}'."

        context_parts = []
        for i, result in enumerate(results, 1):
            source_name = Path(result.source).stem
            context_parts.append(
                f"[{i}] {source_name} (relevance: {result.score:.2f})\n{result.content}"
            )

        return "\n\n".join(context_parts)
