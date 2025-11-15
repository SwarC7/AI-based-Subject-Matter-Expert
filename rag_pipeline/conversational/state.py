"""State management for conversational AI system."""

from typing import List, Dict, Optional, Union
from langchain_core.pydantic_v1 import BaseModel, Field
from langchain_core.messages import BaseMessage


class Message(BaseModel):
    """Represents a message in the conversation."""
    role: str = Field(description="The role of the message sender ('user', 'assistant', 'system', 'tool')")
    content: str = Field(description="The content of the message")
    timestamp: Optional[str] = Field(default=None, description="Timestamp of the message")
    metadata: Optional[Dict] = Field(default_factory=dict, description="Additional metadata for the message")


class Intent(BaseModel):
    """Represents the detected intent of a user message."""
    primary_intent: str = Field(description="Primary intent of the user message")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence score of intent detection")
    secondary_intents: List[str] = Field(default_factory=list, description="Secondary intents")
    extracted_entities: List[str] = Field(default_factory=list, description="Entities extracted from the message")


class AgentState(BaseModel):
    """Complete state for the conversational agent."""
    # Conversation history
    messages: List[Message] = Field(default_factory=list, description="Complete conversation history")

    # Current intent detection
    current_intent: Optional[Intent] = Field(default=None, description="Current detected intent")

    # Agent routing information
    next_agent: Optional[str] = Field(default=None, description="Next agent to route to")
    available_agents: List[str] = Field(
        default=["planning", "research", "teaching", "quiz"],
        description="List of available agents"
    )

    # Planning information
    conversation_plan: Optional[Dict] = Field(default=None, description="Current conversation plan")
    current_step: Optional[str] = Field(default=None, description="Current step in the plan")
    plan_completed: bool = Field(default=False, description="Whether the plan is completed")

    # Research context
    retrieved_context: Optional[Dict] = Field(default=None, description="Context retrieved by research agent")
    sources: List[Dict] = Field(default_factory=list, description="Sources used")

    # Memory and context
    conversation_memory: Optional[Dict] = Field(default=None, description="Long-term conversation memory")
    user_preferences: Dict = Field(default_factory=dict, description="User preferences and settings")
    session_id: Optional[str] = Field(default=None, description="Current session ID")

    # Execution flow control
    should_continue: bool = Field(default=True, description="Whether conversation should continue")
    error_state: Optional[str] = Field(default=None, description="Error state if any")
    tool_results: List[Dict] = Field(default_factory=list, description="Results from tool executions")


class ConversationState(BaseModel):
    """Wrapper for the conversational state."""
    agent_state: AgentState = Field(default_factory=AgentState)

    def add_message(self, role: str, content: str, metadata: Optional[Dict] = None):
        """Add a message to the conversation history."""
        from datetime import datetime
        message = Message(
            role=role,
            content=content,
            timestamp=datetime.now().isoformat(),
            metadata=metadata or {}
        )
        self.agent_state.messages.append(message)

    def get_messages_by_role(self, role: str) -> List[Message]:
        """Get all messages from a specific role."""
        return [msg for msg in self.agent_state.messages if msg.role == role]

    def get_last_user_message(self) -> Optional[Message]:
        """Get the last message from the user."""
        user_messages = self.get_messages_by_role("user")
        return user_messages[-1] if user_messages else None