# rag_pipeline/agents/__init__.py

# Avoid importing integration module here to prevent circular imports
# Import RAGAgent directly from its module
from .rag_agent import RAGAgent

__all__ = ["RAGAgent"]