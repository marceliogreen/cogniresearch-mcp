"""
Semantic Scholar API client for academic paper search.

Provides access to paper metadata, abstracts, and citations.
"""

import time
import os
from typing import List, Dict, Optional, Any
from dataclasses import dataclass
from datetime import datetime

import httpx


@dataclass
class Author:
    """Author information."""
    name: str
    author_id: Optional[str] = None


@dataclass
class Paper:
    """Paper metadata from Semantic Scholar."""
    paper_id: str
    title: str
    abstract: Optional[str]
    authors: List[Author]
    year: Optional[int]
    venue: Optional[str]
    citation_count: int
    publication_date: Optional[str]
    url: Optional[str] = None

    def format_citation(self) -> str:
        """Format paper as academic citation."""
        authors = ", ".join([a.name for a in self.authors[:3]])
        if len(self.authors) > 3:
            authors += " et al."

        venue = self.venue or ""
        year = self.year or "n.d."

        if venue:
            return f"{authors} ({year}). {self.title}. {venue}."
        return f"{authors} ({year}). {self.title}."


class SemanticScholarClient:
    """Client for Semantic Scholar Graph API."""

    def __init__(self,
                 api_key: Optional[str] = None,
                 base_url: str = "https://api.semanticscholar.org/graph/v1",
                 rate_limit_delay: float = 1.0):
        """
        Initialize Semantic Scholar client.

        Args:
            api_key: Optional API key for higher rate limits
            base_url: API base URL
            rate_limit_delay: Seconds to wait between requests
        """
        self.api_key = api_key or os.getenv("SEMANTIC_SCHOLAR_API_KEY", "")
        self.base_url = base_url.rstrip("/")
        self.rate_limit_delay = rate_limit_delay
        self._last_request_time = 0

        self.client = httpx.Client(
            timeout=30.0,
            headers=self._build_headers()
        )

    def _build_headers(self) -> Dict[str, str]:
        """Build request headers."""
        headers = {
            "User-Agent": "CogniResearch/0.1.0",
            "Accept": "application/json"
        }
        if self.api_key:
            headers["x-api-key"] = self.api_key
        return headers

    def _rate_limit_wait(self) -> None:
        """Ensure we don't exceed rate limits."""
        now = time.time()
        time_since_last = now - self._last_request_time
        if time_since_last < self.rate_limit_delay:
            time.sleep(self.rate_limit_delay - time_since_last)
        self._last_request_time = time.time()

    def search_papers(self,
                     query: str,
                     limit: int = 10,
                     fields: Optional[str] = None,
                     year: Optional[str] = None,
                     venue: Optional[str] = None,
                     publication_type: Optional[str] = None) -> List[Paper]:
        """
        Search for papers by query.

        Args:
            query: Search query string
            limit: Maximum number of results (1-100)
            fields: Comma-separated list of fields to return
            year: Year or year range (e.g., "2020" or "2015-2023")
            venue: Filter by venue/journal name
            publication_type: Filter by type (e.g., "JournalArticle", "Conference")

        Returns:
            List of Paper objects
        """
        if fields is None:
            fields = "paperId,title,abstract,authors,year,citationCount,venue,publicationDate,url"

        self._rate_limit_wait()

        params = {
            "query": query,
            "limit": min(limit, 100),
            "fields": fields
        }

        if year:
            params["year"] = year
        if venue:
            params["venue"] = venue
        if publication_type:
            params["publicationType"] = publication_type

        try:
            response = self.client.get(
                f"{self.base_url}/paper/search",
                params=params
            )
            response.raise_for_status()

            data = response.json()
            return self._parse_search_results(data.get("data", []))

        except httpx.HTTPError as e:
            return [Paper(
                paper_id="error",
                title=f"Search failed: {str(e)}",
                abstract=None,
                authors=[],
                year=None,
                venue=None,
                citation_count=0,
                publication_date=None
            )]

    def get_paper_details(self,
                         paper_id: str,
                         include_citations: bool = False) -> Optional[Paper]:
        """
        Get detailed information about a specific paper.

        Args:
            paper_id: Semantic Scholar paper ID
            include_citations: Whether to include citation list

        Returns:
            Paper object with full details
        """
        self._rate_limit_wait()

        fields = "paperId,title,abstract,authors,year,citationCount,venue,publicationDate,url"
        if include_citations:
            fields += ",citations"

        try:
            response = self.client.get(
                f"{self.base_url}/paper/{paper_id}",
                params={"fields": fields}
            )
            response.raise_for_status()

            data = response.json()
            return self._parse_paper(data)

        except httpx.HTTPError:
            return None

    def _parse_search_results(self, results: List[Dict]) -> List[Paper]:
        """Parse search results into Paper objects."""
        papers = []
        for item in results:
            paper = self._parse_paper(item)
            if paper:
                papers.append(paper)
        return papers

    def _parse_paper(self, data: Dict[str, Any]) -> Optional[Paper]:
        """Parse paper data from API response."""
        if not data or not data.get("title"):
            return None

        # Parse authors
        authors = []
        for author_data in data.get("authors", []):
            name = author_data.get("name", "Unknown")
            author_id = author_data.get("authorId")
            authors.append(Author(name=name, author_id=author_id))

        # Extract year from publicationDate or year field
        year = data.get("year")
        if not year and data.get("publicationDate"):
            try:
                year = datetime.fromisoformat(
                    data["publicationDate"].replace("Z", "+00:00")
                ).year
            except (ValueError, AttributeError):
                pass

        # Get URL (prefer S2FieldViewUrl)
        url = None
        if data.get("url"):
            url = data["url"]
        elif data.get("s2FieldsOfStudy"):
            url = f"https://www.semanticscholar.org/paper/{data.get('paperId', '')}"

        return Paper(
            paper_id=data.get("paperId", ""),
            title=data.get("title", ""),
            abstract=data.get("abstract"),
            authors=authors,
            year=year,
            venue=data.get("venue"),
            citation_count=data.get("citationCount", 0),
            publication_date=data.get("publicationDate"),
            url=url
        )

    def format_results(self, papers: List[Paper], max_abstract_length: int = 500) -> str:
        """
        Format paper search results for display.

        Args:
            papers: List of Paper objects
            max_abstract_length: Maximum characters for abstract

        Returns:
            Formatted string with paper details
        """
        if not papers:
            return "No papers found."

        lines = []
        for i, paper in enumerate(papers, 1):
            lines.append(f"{i}. {paper.title}")

            # Authors and year
            authors = ", ".join([a.name for a in paper.authors[:2]])
            if len(paper.authors) > 2:
                authors += " et al."
            year_str = str(paper.year) if paper.year else "n.d."
            lines.append(f"   {authors} ({year_str})")

            # Venue and citations
            venue_info = []
            if paper.venue:
                venue_info.append(paper.venue)
            if paper.citation_count > 0:
                venue_info.append(f"{paper.citation_count} citations")
            if venue_info:
                lines.append(f"   {', '.join(venue_info)}")

            # Abstract (truncated)
            if paper.abstract:
                abstract = paper.abstract
                if len(abstract) > max_abstract_length:
                    abstract = abstract[:max_abstract_length] + "..."
                lines.append(f"   Abstract: {abstract}")

            # URL
            if paper.url:
                lines.append(f"   {paper.url}")

            lines.append("")  # Blank line between papers

        return "\n".join(lines)

    def close(self) -> None:
        """Close the HTTP client."""
        self.client.close()

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()


# Convenience function for quick searches
def search(query: str,
           limit: int = 10,
           api_key: Optional[str] = None) -> str:
    """
    Quick search function for Semantic Scholar.

    Args:
        query: Search query
        limit: Number of results
        api_key: Optional API key

    Returns:
        Formatted results string
    """
    with SemanticScholarClient(api_key=api_key) as client:
        papers = client.search_papers(query, limit=limit)
        return client.format_results(papers)
