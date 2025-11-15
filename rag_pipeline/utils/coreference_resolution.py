"""
Simple context handling for RAG system.
This module provides basic context management without complex coreference resolution.
"""

from typing import List, Dict


def resolve_query_references(query: str, conversation_history: List[Dict]) -> str:
    """
    Simple function that returns the original query.
    We now handle context at the prompt level by including conversation history.
    """
    # For the simple approach, we just return the original query
    # Context is handled by including conversation history in the prompt
    return query