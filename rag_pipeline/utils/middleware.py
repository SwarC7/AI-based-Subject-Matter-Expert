"""Middleware utilities for the RAG pipeline."""

from fastapi import Request, HTTPException
from typing import Dict, Any, List


async def check_profanity_middleware(request: Request):
    """
    Middleware to check for profanity in request bodies.
    This provides an additional layer of protection.
    """
    from .profanity_filter import is_safe_input, sanitize_input
    
    # For JSON requests, check relevant fields
    if request.method in ["POST", "PUT", "PATCH"]:
        try:
            body = await request.json()
            # Check common fields that might contain user input
            fields_to_check = ["query", "question", "topic", "content", "text", "input", "message", "prompt"]
            
            for field in fields_to_check:
                if field in body:
                    field_value = body[field]
                    
                    # Handle different data types
                    if isinstance(field_value, str):
                        if not is_safe_input(field_value):
                            is_safe, profanity_found, _ = sanitize_input(field_value)
                            raise HTTPException(
                                status_code=400,
                                detail=f"Input contains profanity ('{', '.join(profanity_found) if profanity_found else 'various terms'}). Please try again without offensive language."
                            )
                    elif isinstance(field_value, list):
                        for item in field_value:
                            if isinstance(item, str) and not is_safe_input(item):
                                is_safe, profanity_found, _ = sanitize_input(item)
                                raise HTTPException(
                                    status_code=400,
                                    detail=f"Input contains profanity ('{', '.join(profanity_found) if profanity_found else 'various terms'}). Please try again without offensive language."
                                )
                    elif isinstance(field_value, dict):
                        # Recursively check nested dictionaries
                        await _check_nested_dict_profanity(field_value)
        except:
            # If we can't parse the body (e.g., not JSON), continue without checking
            pass


async def _check_nested_dict_profanity(data: Dict[str, Any]):
    """Recursively check nested dictionary for profanity."""
    from .profanity_filter import is_safe_input, sanitize_input
    
    for key, value in data.items():
        if isinstance(value, str):
            if not is_safe_input(value):
                is_safe, profanity_found, _ = sanitize_input(value)
                raise HTTPException(
                    status_code=400,
                    detail=f"Input contains profanity ('{', '.join(profanity_found) if profanity_found else 'various terms'}). Please try again without offensive language."
                )
        elif isinstance(value, dict):
            await _check_nested_dict_profanity(value)
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, str):
                    if not is_safe_input(item):
                        is_safe, profanity_found, _ = sanitize_input(item)
                        raise HTTPException(
                            status_code=400,
                            detail=f"Input contains profanity ('{', '.join(profanity_found) if profanity_found else 'various terms'}). Please try again without offensive language."
                        )
                elif isinstance(item, dict):
                    await _check_nested_dict_profanity(item)