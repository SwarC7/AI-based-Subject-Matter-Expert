"""Conversational workflow using LangGraph."""

from typing import Dict, Annotated, Literal, Optional
from pydantic import BaseModel
import asyncio
from .state import AgentState, ConversationState
from .router import conversation_planner
from .agents import agent_registry


class GraphState(BaseModel):
    """State for the LangGraph workflow."""
    conversation_state: ConversationState
    user_input: str
    current_agent: str
    should_continue: bool


class ConversationalWorkflow:
    """Main class for the conversational workflow."""

    def __init__(self):
        # For now, implement a simplified version without LangGraph
        # This allows us to proceed while working on a proper LangGraph integration
        pass

    async def process_message(self, user_input: str, session_id: str = None) -> Dict:
        """Process a user message through the conversational workflow."""
        from .agents import AgentInput

        # Get existing conversation state if session exists, otherwise create new
        if session_id:
            from .session_manager import session_manager
            session = session_manager.get_session(session_id)
            if session:
                # Use existing state from session
                conversation_state = session.conversation_state
            else:
                # Session doesn't exist, create new one but assign the session_id
                conversation_state = ConversationState()
                conversation_state.agent_state.session_id = session_id
                # Create the session in session_manager
                from .session_manager import Session
                new_session = Session(session_id=session_id)
                new_session.conversation_state = conversation_state
                session_manager.sessions[session_id] = new_session
        else:
            # Create a new conversation state for this interaction
            conversation_state = ConversationState()

        # Add the user message to the existing state
        conversation_state.add_message("user", user_input)

        # Use the conversation planner to determine next agent
        updated_agent_state = conversation_planner.plan_conversation_step(
            user_input,
            conversation_state.agent_state
        )

        # Select the agent to execute
        agent_name = updated_agent_state.next_agent or "research"

        # Create agent input with the full conversation state
        agent_input = AgentInput(
            state=updated_agent_state,
            user_input=user_input
        )

        # Execute the selected agent
        result_state = await agent_registry.execute_agent(agent_name, agent_input)

        # Get the last AI response
        ai_responses = [msg for msg in result_state.messages if msg.role == "assistant"]
        response_text = ai_responses[-1].content if ai_responses else "I'm not sure how to help with that."

        return {
            "response": response_text,
            "intent": result_state.current_intent,
            "agent_used": result_state.next_agent,
            "sources": result_state.sources,
            "updated_state": result_state
        }

    def get_conversation_history(self, agent_state: AgentState) -> list:
        """Get formatted conversation history."""
        return [msg.dict() for msg in agent_state.messages]


# Global instance
conversational_workflow = ConversationalWorkflow()