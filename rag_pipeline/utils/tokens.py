# utils/tokens.py
from __future__ import annotations
import tiktoken
from typing import List, Union

# model can be anything tokenized like GPT-3.5/4 encoding; cl100k_base is fine for general English
_DEF_ENCODING = "cl100k_base"

def get_tiktoken_len(model: str = _DEF_ENCODING):
    enc = tiktoken.get_encoding(model)
    def _len_fn(text: str) -> int:
        return len(enc.encode(text or ""))
    return _len_fn

def count_tokens(text: Union[str, List[str]]) -> Union[int, List[int]]:
    """Count tokens in text or list of texts using tiktoken."""
    enc = tiktoken.get_encoding(_DEF_ENCODING)
    if isinstance(text, str):
        return len(enc.encode(text))
    else:
        return [len(enc.encode(t)) for t in text]

def count_tokens_batch(texts: List[str]) -> List[int]:
    """Count tokens for a batch of texts efficiently."""
    enc = tiktoken.get_encoding(_DEF_ENCODING)
    return [len(enc.encode(text)) for text in texts]
