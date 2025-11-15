"""Session management for conversational AI system."""

from typing import Dict, Optional, Any
import uuid
from datetime import datetime, timedelta
from .state import ConversationState, AgentState


class Session:
    """Represents a conversation session."""
    
    def __init__(self, session_id: str = None):
        self.session_id = session_id or str(uuid.uuid4())
        self.created_at = datetime.now()
        self.last_accessed = datetime.now()
        self.conversation_state = ConversationState()
        self.metadata = {}
    
    def update_access_time(self):
        """Update the last accessed time."""
        self.last_accessed = datetime.now()
    
    def is_expired(self, ttl_minutes: int = 30) -> bool:
        """Check if session has expired."""
        expiry_time = self.last_accessed + timedelta(minutes=ttl_minutes)
        return datetime.now() > expiry_time


class SessionManager:
    """Manages conversation sessions."""
    
    def __init__(self, ttl_minutes: int = 30):
        self.sessions: Dict[str, Session] = {}
        self.ttl_minutes = ttl_minutes
    
    def create_session(self) -> Session:
        """Create a new conversation session."""
        session = Session()
        self.sessions[session.session_id] = session
        return session
    
    def get_session(self, session_id: str) -> Optional[Session]:
        """Get a session by ID."""
        session = self.sessions.get(session_id)
        if session and not session.is_expired(self.ttl_minutes):
            session.update_access_time()
            return session
        elif session:  # Session exists but is expired
            del self.sessions[session_id]
        return None
    
    def update_session(self, session_id: str, state: ConversationState) -> bool:
        """Update a session with new state."""
        session = self.get_session(session_id)
        if session:
            session.conversation_state = state
            return True
        return False
    
    def delete_session(self, session_id: str) -> bool:
        """Delete a session."""
        if session_id in self.sessions:
            del self.sessions[session_id]
            return True
        return False
    
    def cleanup_expired_sessions(self):
        """Remove expired sessions."""
        expired_ids = []
        for session_id, session in self.sessions.items():
            if session.is_expired(self.ttl_minutes):
                expired_ids.append(session_id)
        
        for session_id in expired_ids:
            del self.sessions[session_id]


# Global session manager instance
session_manager = SessionManager()