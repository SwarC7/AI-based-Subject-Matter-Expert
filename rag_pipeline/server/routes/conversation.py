"""Minimal conversation routes with session management functionality."""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
from enum import Enum

router = APIRouter(prefix="/conversation", tags=["Conversation"])

@router.get("/session/{session_id}")
async def get_session_state(session_id: str):
    """Get the current state of a conversation session."""
    try:
        from rag_pipeline.conversational.session_manager import session_manager

        session = session_manager.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")

        return {
            "session_id": session.session_id,
            "created_at": session.created_at.isoformat(),
            "last_accessed": session.last_accessed.isoformat(),
            "message_count": len(session.conversation_state.agent_state.messages),
            "current_intent": session.conversation_state.agent_state.current_intent.dict() if session.conversation_state.agent_state.current_intent else None,
            "current_agent": session.conversation_state.agent_state.next_agent,
            "plan_exists": session.conversation_state.agent_state.conversation_plan is not None
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Session retrieval error: {str(e)}")

@router.delete("/session/{session_id}")
async def delete_session(session_id: str):
    """Delete a conversation session."""
    try:
        from rag_pipeline.conversational.session_manager import session_manager

        success = session_manager.delete_session(session_id)
        if not success:
            raise HTTPException(status_code=404, detail="Session not found")

        return {"message": "Session deleted successfully", "session_id": session_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Session deletion error: {str(e)}")