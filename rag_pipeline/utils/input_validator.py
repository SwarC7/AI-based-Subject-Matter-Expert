"""Input validation and sanitization utilities for API endpoints."""

from functools import wraps
from typing import Any, Dict, List, Callable
from fastapi import HTTPException
from .profanity_filter import sanitize_input, is_safe_input


def validate_input_fields(*field_names: str, error_message: str = None):
    """
    Decorator to validate input fields for profanity.
    
    Args:
        *field_names: Field names to check (e.g., 'query', 'topic', 'user_input')
        error_message: Custom error message (optional)
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            # Check if arguments contain the specified field names
            for field_name in field_names:
                field_value = None
                
                # Check in kwargs first
                if field_name in kwargs:
                    field_value = kwargs[field_name]
                # Check in positional args (if it's a dict-like request object)
                elif args:
                    last_arg = args[-1]  # Often the request object
                    if hasattr(last_arg, field_name):
                        field_value = getattr(last_arg, field_name)
                    elif isinstance(last_arg, dict) and field_name in last_arg:
                        field_value = last_arg[field_name]
                
                if field_value:
                    # Handle both string values and lists of strings
                    values_to_check = []
                    if isinstance(field_value, str):
                        values_to_check = [field_value]
                    elif isinstance(field_value, list):
                        values_to_check = [v for v in field_value if isinstance(v, str)]
                    
                    for value in values_to_check:
                        if not is_safe_input(str(value)):
                            profanity_msg = error_message or f"Input contains profanity. Please try again without offensive language."
                            raise HTTPException(status_code=400, detail=profanity_msg)
            
            return func(*args, **kwargs)
        return wrapper
    return decorator


def check_profanity_in_request(request_data: Dict[str, Any], fields_to_check: List[str]) -> None:
    """
    Check specified fields in request data for profanity.
    
    Args:
        request_data: Dictionary containing request data
        fields_to_check: List of field names to check for profanity
        
    Raises:
        HTTPException: If profanity is detected
    """
    for field_name in fields_to_check:
        if field_name in request_data:
            field_value = request_data[field_name]
            
            # Handle different data types
            if isinstance(field_value, str):
                if not is_safe_input(field_value):
                    profanity_matches = []  # We'll use sanitize_input to get matches if needed
                    is_safe, profanity_matches, _ = sanitize_input(field_value)
                    raise HTTPException(
                        status_code=400, 
                        detail=f"Input contains profanity ('{', '.join(profanity_matches) if profanity_matches else 'various terms'}). Please try again without offensive language."
                    )
            elif isinstance(field_value, list):
                for item in field_value:
                    if isinstance(item, str) and not is_safe_input(item):
                        is_safe, profanity_matches, _ = sanitize_input(item)
                        raise HTTPException(
                            status_code=400, 
                            detail=f"Input contains profanity ('{', '.join(profanity_matches) if profanity_matches else 'various terms'}). Please try again without offensive language."
                        )
            elif isinstance(field_value, dict):
                # Recursively check nested dictionaries
                check_profanity_in_request(field_value, [key for key in field_value.keys() if isinstance(key, str)])


def sanitize_and_clean(text: str) -> str:
    """
    Sanitize text by removing profanity.
    
    Args:
        text: Text to sanitize
        
    Returns:
        Cleaned text with profanity filtered
    """
    is_safe, _, cleaned_text = sanitize_input(text)
    return cleaned_text if not is_safe else text