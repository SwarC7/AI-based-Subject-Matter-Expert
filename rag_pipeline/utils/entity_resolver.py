"""
Entity resolution and coreference resolution utilities for RAG system.
"""

from typing import List, Dict, Optional
import re


def resolve_coreferences(query: str, conversation_history: List[Dict]) -> str:
    """
    Resolve pronouns and references in query based on conversation history.

    Args:
        query: The current user query that may contain pronouns or references
        conversation_history: List of previous conversation messages [{'role': 'user'|'assistant', 'content': '...'}]

    Returns:
        Query with resolved pronouns/references
    """
    if not conversation_history:
        return query

    # Find the most recent relevant entity that pronouns might refer to
    relevant_entity = _extract_most_recent_entity(conversation_history)

    if not relevant_entity:
        return query

    # Common pronouns to replace
    pronouns = ["it", "this", "that", "those", "these"]
    resolved_query = query

    for pronoun in pronouns:
        # Case-insensitive replacement with word boundaries
        pattern = r'\b' + re.escape(pronoun) + r'\b'
        resolved_query = re.sub(pattern, relevant_entity, resolved_query, flags=re.IGNORECASE)

    return resolved_query


def _extract_most_recent_entity(conversation_history: List[Dict]) -> Optional[str]:
    """
    Extract the most recently discussed entity from conversation history.

    Args:
        conversation_history: List of conversation messages

    Returns:
        Most likely entity that pronouns refer to, or None
    """
    # Look through history in reverse order (most recent first)
    for msg in reversed(conversation_history):
        content = msg.get('content', '')
        if not content:
            continue

        # Look for specific medical/anatomy entities that are likely to be referenced
        # These are in order of likelihood to be the "it" being referenced
        common_medical_entities = [
            # Specific organs
            r"heart", r"heart's",
            r"lungs", r"lung", r"lungs'",
            r"brain", r"brain's",
            r"kidneys", r"kidney", r"kidneys'",
            r"liver", r"liver's",
            r"stomach", r"stomach's",

            # General terms that might follow "the"
            r"organ", r"system", r"structure", r"tissue", r"muscle", r"bone",
        ]

        # Search for each entity in the content
        for entity in common_medical_entities:
            if re.search(r'\b(the\s+)?' + entity + r'\b', content, re.IGNORECASE):
                # Extract the complete entity phrase
                match = re.search(r'(the\s+)?' + entity, content, re.IGNORECASE)
                if match:
                    return match.group(0)  # Return the matched phrase (e.g., "the heart", "heart")

    # If nothing specific found, check for general terms
    for msg in reversed(conversation_history):
        content = msg.get('content', '')
        # Look for mentions of specific organs or systems
        if 'heart' in content.lower():
            return 'heart'
        elif 'lung' in content.lower():
            return 'lung'
        elif 'brain' in content.lower():
            return 'brain'
        elif 'organ' in content.lower() and 'heart' in content.lower():
            return 'heart'
        elif 'organ' in content.lower():
            return 'organ'
        elif 'system' in content.lower() and 'cardiovascular' in content.lower():
            return 'cardiovascular system'

    return None


def enhance_query_with_context(query: str, conversation_history: List[Dict]) -> tuple[str, str]:
    """
    Enhance query with resolved entities for retrieval and keep conversation context for response.

    Args:
        query: Original user query
        conversation_history: Conversation history for context resolution

    Returns:
        Tuple of (resolved_query_for_retrieval, combined_context_for_response)
    """
    # Resolve pronouns for the retrieval query
    resolved_query = resolve_coreferences(query, conversation_history)

    # Build conversation context for response generation
    conversation_context = ""
    if conversation_history:
        conv_parts = []
        for msg in conversation_history[-3:]:  # Use last 3 exchanges
            role = msg.get('role', 'user').title()
            content = msg.get('content', '')
            if content.strip():
                conv_parts.append(f"{role}: {content.strip()}")

        if conv_parts:
            conversation_context = "Recent conversation:\n" + "\n".join(conv_parts) + "\n\n"

    return resolved_query, conversation_context