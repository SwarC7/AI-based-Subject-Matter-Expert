"""Simple context-aware query processor for RAG system."""

from typing import List, Dict, Optional


def build_context_aware_query(query: str, conversation_history: List[Dict], max_context_length: int = 2000) -> str:
    """
    Build a context-aware query by adding recent conversation history.

    For retrieval purposes: Return the original query only so FAISS can find relevant documents.
    For response purposes: Separate context is used to inform the LLM about conversation history.

    Args:
        query: The current user query
        conversation_history: List of previous conversation entries [{'role': 'user'|'assistant', 'content': '...'}]
        max_context_length: Maximum length of context to include

    Returns:
        Original query for FAISS retrieval (conversation history is handled separately for response generation)
    """
    # Return the original query ONLY for retrieval - let FAISS search based on current query alone
    return query


def build_context_for_response(query: str, conversation_history: List[Dict], max_context_length: int = 2000) -> str:
    """
    Build context string to include in the response generation (not for retrieval).

    Args:
        query: Current user query
        conversation_history: List of previous conversation entries
        max_context_length: Maximum length of context to include

    Returns:
        Formatted context string for response generation
    """
    if not conversation_history:
        return query

    # Get recent conversation history (last 5 exchanges)
    recent_history = conversation_history[-5:]  # Last 5 exchanges

    if not recent_history:
        return query

    # Build context string from recent messages, filtering out problematic entries
    context_parts = []
    for msg in recent_history:
        role = msg.get('role', 'user').lower()
        content = msg.get('content', '')

        # Skip empty messages or messages that contain only system feedback
        if not content or content.strip() in ["I don't know based on the available data.", "I don’t know based on the available data."]:
            continue

        # Skip malformed messages that might contain the "Recent conversation history:" prefix already
        if "Recent conversation history:" in content:
            continue

        # Skip messages that look like conversation history to prevent recursion
        if role.title() + ": " in content and len(content.split(": ")) > 1:
            # This looks like a formatted conversation entry, skip it
            continue

        if content.strip():
            context_parts.append(f"{role.capitalize()}: {content.strip()}")

    if not context_parts:
        return query

    # Combine context - limit to only 3 recent messages to prevent large context buildup
    recent_context_parts = context_parts[-3:]

    if not recent_context_parts:
        return query

    # Combine context
    context_str = "\n".join(recent_context_parts)

    # Truncate if too long
    if len(context_str) > max_context_length:
        # Take from the end to preserve more recent conversations
        context_str = context_str[-max_context_length:]

    # Build enhanced query with context for response generation
    enhanced_query = f"Recent conversation history:\n{context_str}\n\nCurrent query: {query}"

    return enhanced_query


def extract_last_n_exchanges(conversation_history: List[Dict], n: int = 5) -> List[Dict]:
    """
    Extract the last n exchanges from conversation history.

    Args:
        conversation_history: Full conversation history
        n: Number of exchanges to return

    Returns:
        Last n exchanges from the conversation
    """
    return conversation_history[-n:] if conversation_history else []