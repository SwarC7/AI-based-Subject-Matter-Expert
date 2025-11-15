"""Agent routing system for conversational AI."""

from typing import Dict, Optional, Literal
from .state import AgentState, Intent
from .agents import agent_registry
from .intent_detector import IntentDetector


class AgentRouter:
    """Routes user requests to appropriate specialized agents."""
    
    def __init__(self):
        self.intent_detector = IntentDetector()
        self.agent_mapping = {
            "planning": "planning",
            "question": "research",
            "explanation": "teaching", 
            "quiz": "quiz",
            "summary": "research",
            "navigation": "research",
            "chitchat": "teaching",  # Handle casual conversation with teaching agent
            "unknown": "research"    # Default to research for unknown intent
        }
    
    def route_intent(self, intent: Intent) -> Optional[str]:
        """Determine which agent should handle the detected intent."""
        primary_intent = intent.primary_intent
        confidence = intent.confidence
        
        # If confidence is low, default to research agent
        if confidence < 0.5:
            return "research"
        
        return self.agent_mapping.get(primary_intent, "research")
    
    def route_message(self, message: str, state: AgentState) -> str:
        """Route a user message to the appropriate agent."""
        # Detect intent from the message
        history_msgs = [msg.dict() for msg in state.messages[-3:]]  # Last 3 messages as context
        intent = self.intent_detector.detect_intent(message, history_msgs)
        
        # Store detected intent in state
        state.current_intent = intent
        
        # Route based on intent
        agent_name = self.route_intent(intent)
        
        # Store next agent in state
        state.next_agent = agent_name
        
        return agent_name


class ConversationPlanner:
    """Handles conversation planning and flow management."""
    
    def __init__(self):
        self.router = AgentRouter()
    
    def plan_conversation_step(self, user_input: str, state: AgentState) -> AgentState:
        """Plan the next step in the conversation."""
        # Route the message to determine the appropriate agent
        agent_name = self.router.route_message(user_input, state)
        
        # Set the next agent in state
        state.next_agent = agent_name
        
        # Return updated state
        return state
    
    async def execute_conversation_step(self, user_input: str, state: AgentState) -> AgentState:
        """Execute one step of the conversation."""
        # Plan the step first
        updated_state = self.plan_conversation_step(user_input, state)
        
        # Get the agent to execute
        agent_name = updated_state.next_agent
        if not agent_name:
            agent_name = "research"  # Default to research agent
        
        # Execute the chosen agent
        from .agents import AgentInput
        agent_input = AgentInput(
            state=updated_state,
            user_input=user_input
        )
        
        result_state = await agent_registry.execute_agent(agent_name, agent_input)
        
        return result_state


# Global instance
conversation_planner = ConversationPlanner()