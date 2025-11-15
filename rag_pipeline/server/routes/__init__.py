# rag_pipeline/server/routes/__init__.py
# Import all route modules to make them available in the API

from . import chat
from . import quiz
from . import explain
from . import reasoning
from . import report

# Export routers for main_api
__all__ = ["chat", "quiz", "explain", "report", "reasoning"]