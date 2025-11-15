# rag_pipeline/server/routes/chat.py

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional
import uuid

router = APIRouter(prefix="/chat", tags=["Chat"])

class ChatRequest(BaseModel):
    query: str
    session_id: Optional[str] = None

@router.post("/")
async def chat_endpoint(request: ChatRequest):
    """
    Enhanced chat endpoint powered by conversational planning, reasoning, and agent routing.
    """
    try:
        # Input validation and profanity check
        from rag_pipeline.utils.profanity_filter import is_safe_input
        if not is_safe_input(request.query):
            from rag_pipeline.utils.profanity_filter import sanitize_input
            is_safe, profanity_found, _ = sanitize_input(request.query)
            raise HTTPException(
                status_code=400,
                detail=f"Input contains profanity ('{', '.join(profanity_found) if profanity_found else 'various terms'}). Please try again without offensive language."
            )

        # Use the new conversational system
        from rag_pipeline.conversational import conversational_workflow
        from rag_pipeline.conversational.session_manager import session_manager, Session

        # Get or create session
        if request.session_id:
            session = session_manager.get_session(request.session_id)
            if not session:
                # Session doesn't exist, create a new one
                session = Session(session_id=request.session_id)
                session_manager.sessions[request.session_id] = session
        else:
            # Create a new session
            session = session_manager.create_session()

        # Build context-aware query using recent conversation history
        from rag_pipeline.utils.context_aware import build_context_aware_query

        # Get recent conversation history for context
        conversation_history = []
        if session.session_id and session_manager.sessions.get(session.session_id):
            existing_session = session_manager.sessions[session.session_id]
            # Convert the session's conversation state messages to a format suitable for context awareness
            for msg in existing_session.conversation_state.agent_state.messages[-5:]:  # Get last 5 messages
                # Only add messages that don't contain conversation history markers to avoid recursion
                content = msg.content
                if content and "Recent conversation history:" not in content and "Current query:" not in content:
                    conversation_history.append({
                        "role": msg.role,
                        "content": content
                    })

        # Build context-aware query with conversation history
        enhanced_query = build_context_aware_query(request.query, conversation_history)

        # Process the enhanced message through the conversational workflow
        result = await conversational_workflow.process_message(
            enhanced_query,  # Use the context-enhanced query
            session.session_id
        )

        # Update session with new state
        session.conversation_state.agent_state = result["updated_state"]
        session_manager.update_session(session.session_id, session.conversation_state)

        # Get conversation history for context_used field
        conversation_history = []
        if session.session_id and session_manager.sessions.get(session.session_id):
            existing_session = session_manager.sessions[session.session_id]
            for msg in existing_session.conversation_state.agent_state.messages[-5:]:  # Get last 5 messages
                conversation_history.append({
                    "role": msg.role,
                    "content": msg.content
                })

        return {
            "query": request.query,
            "response": result["response"],
            "session_id": session.session_id,
            "intent": result["intent"],
            "agent_used": result["agent_used"],
            "sources": result["sources"] if result["sources"] else [],
            "context_used": conversation_history  # Add context information to response
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chat processing error: {str(e)}")


@router.post("/new_session")
async def create_new_session():
    """Create a new chat session."""
    try:
        from rag_pipeline.conversational.session_manager import session_manager
        session = session_manager.create_session()
        return {"session_id": session.session_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Session creation error: {str(e)}")