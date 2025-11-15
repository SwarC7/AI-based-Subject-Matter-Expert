# rag_pipeline/utils/uid_tools.py
import hashlib
import uuid
from datetime import datetime
from langchain_core.documents import Document


def hash_text(text: str) -> str:
    """Stable UID from a text block."""
    return hashlib.sha1(text[:512].encode("utf-8", "ignore")).hexdigest()[:12]


def set_uid_metadata(doc: Document, uid: str, parent_uid=None, parent_gran=None, granularity=None):
    """Attach structural identifiers."""
    doc.metadata["uid"] = uid
    if parent_uid:
        doc.metadata["parent_uid"] = parent_uid
    if parent_gran:
        doc.metadata["parent_granularity"] = parent_gran
    if granularity:
        doc.metadata["granularity"] = granularity
    return doc


def generate_uid() -> str:
    """Generate a unique identifier."""
    return str(uuid.uuid4())


def generate_session_id() -> str:
    """Generate a unique session identifier."""
    return f"session_{str(uuid.uuid4())[:8]}_{int(datetime.now().timestamp())}"
