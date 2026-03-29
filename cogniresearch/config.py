"""
Configuration management for CogniResearch.

Loads system prompts and RAG parameters from YAML config.
"""

import os
import yaml
from pathlib import Path
from typing import Dict, Any, Optional


class Config:
    """Central configuration manager."""

    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration.

        Args:
            config_path: Path to prompts.yaml. Defaults to config/prompts.yaml
        """
        if config_path is None:
            # Default to config/prompts.yaml relative to this file
            project_root = Path(__file__).parent.parent
            config_path = project_root / "config" / "prompts.yaml"

        self.config_path = Path(config_path)
        self._config = None
        self._load_config()

        # Environment overrides
        self.api_key = os.getenv("SEMANTIC_SCHOLAR_API_KEY", "")
        self.documents_path = os.getenv("DOCUMENTS_PATH", "./documents")

    def _load_config(self) -> None:
        """Load YAML configuration file."""
        if not self.config_path.exists():
            raise FileNotFoundError(f"Config file not found: {self.config_path}")

        with open(self.config_path, "r") as f:
            self._config = yaml.safe_load(f)

    def get_persona(self, name: str) -> Dict[str, str]:
        """
        Get persona configuration by name.

        Args:
            name: Persona name (default, critical, synthesis)

        Returns:
            Dictionary with persona keys: name, role, tone, instructions
        """
        personas = self._config.get("personas", {})
        if name not in personas:
            available = ", ".join(personas.keys())
            raise ValueError(f"Unknown persona '{name}'. Available: {available}")

        return personas[name]

    def get_system_prompt(self, persona: str = "default") -> str:
        """
        Get full system prompt for a persona.

        Args:
            persona: Persona name to load

        Returns:
            Complete system prompt string
        """
        persona_config = self.get_persona(persona)

        prompt_parts = [
            f"# {persona_config['name']}\n",
            f"Role: {persona_config['role']}\n",
            f"Tone: {persona_config['tone']}\n",
            f"\n{persona_config['instructions']}"
        ]

        return "\n".join(prompt_parts)

    def get_rag_config(self) -> Dict[str, Any]:
        """Get RAG configuration parameters."""
        return self._config.get("rag", {
            "chunk_size": 512,
            "chunk_overlap": 64,
            "top_k": 5,
            "similarity_threshold": 0.6,
            "embedding_model": "all-MiniLM-L6-v2"
        })

    def get_semantic_scholar_config(self) -> Dict[str, Any]:
        """Get Semantic Scholar API configuration."""
        return self._config.get("semantic_scholar", {
            "base_url": "https://api.semanticscholar.org/graph/v1",
            "fields": "paperId,title,abstract,authors,year,citationCount,venue",
            "max_results": 100,
            "rate_limit_delay": 1.0
        })

    @property
    def available_personas(self) -> list:
        """List of available persona names."""
        return list(self._config.get("personas", {}).keys())


# Global config instance
_config_instance: Optional[Config] = None


def get_config() -> Config:
    """Get global configuration instance."""
    global _config_instance
    if _config_instance is None:
        _config_instance = Config()
    return _config_instance


def set_persona(persona: str) -> str:
    """
    Set the active persona and return its system prompt.

    Args:
        persona: Persona name to activate

    Returns:
        System prompt for the requested persona
    """
    return get_config().get_system_prompt(persona)
