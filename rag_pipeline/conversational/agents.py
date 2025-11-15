"""Specialized agents for conversational AI system."""

from typing import Dict, Any, Optional, List
from langchain_core.pydantic_v1 import BaseModel, Field
from .state import AgentState, Message
from rag_pipeline.agents.rag_agent import RAGAgent
from pydantic import create_model


class AgentInput(BaseModel):
    """Input for any agent."""
    state: AgentState = Field(..., description="Current agent state")
    user_input: str = Field(..., description="User input to process")
    context: Optional[Dict] = Field(default=None, description="Additional context")


class BaseAgent:
    """Base class for all specialized agents."""

    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description

    async def execute(self, agent_input: AgentInput) -> AgentState:
        """Execute the agent's logic."""
        raise NotImplementedError("Subclasses must implement execute method")


class PlanningAgent(BaseAgent):
    """Agent for conversation planning and learning path generation."""

    def __init__(self):
        super().__init__("planning", "Handles conversation planning and learning path generation")

    async def execute(self, agent_input: AgentInput) -> AgentState:
        """Generate study plans and learning paths."""
        state = agent_input.state.copy()

        # For now, use simple logic - in production, this would use LLM to generate plans
        user_message = agent_input.user_input

        # Create a basic plan based on the user's request
        plan_content = f"Learning plan for: {user_message}"
        state.conversation_plan = {
            "topic": user_message,
            "steps": [
                {"step": "Introduction", "description": "Brief overview of the topic"},
                {"step": "Main Concepts", "description": "Key concepts and principles"},
                {"step": "Examples", "description": "Practical examples and applications"},
                {"step": "Practice", "description": "Quiz or practice questions"},
                {"step": "Review", "description": "Summary and key takeaways"}
            ]
        }
        state.current_step = "Introduction"

        # Add response to messages
        state.messages.append(Message(
            role="assistant",
            content=plan_content,
            metadata={"agent": "planning", "plan_generated": True}
        ))

        return state


class ResearchAgent(BaseAgent):
    """Agent for information retrieval and RAG operations."""

    def __init__(self):
        super().__init__("research", "Handles information retrieval and RAG operations")
        # Use the existing RAG agent for actual retrieval
        from rag_pipeline.retrivers.hybrid_retriver import HybridRetriever
        retriever = HybridRetriever()
        self.rag_agent = RAGAgent(retriever=retriever)

    async def execute(self, agent_input: AgentInput) -> AgentState:
        """Perform research and RAG operations."""
        state = agent_input.state.copy()

        try:
            user_input = agent_input.user_input.lower().strip()

            # Extract conversation history for context-aware processing
            conversation_history = []
            for msg in state.messages[-5:]:  # Last 5 messages for context
                conversation_history.append({
                    "role": msg.role,
                    "content": msg.content
                })

            # Check if this is a follow-up request like "I didn't understand"
            # by looking at the conversation history
            previous_messages = [msg for msg in state.messages if msg.role == "assistant"]
            has_context = len(previous_messages) > 0

            if has_context and any(phrase in user_input for phrase in ["not understand", "don't understand", "i did not understand", "i didn't understand", "explain again", "can you explain", "could you explain", "explain that again", "explain that more simply", "more simply"]):
                # This is likely a request for clarification of previous response
                last_assistant_response = previous_messages[-1].content

                # For follow-up questions, create a simpler query based on the original intent
                enhanced_query = f"Explain this topic more simply: {agent_input.user_input}"

                result = self.rag_agent.answer_query(enhanced_query, session_id=state.session_id, conversation_history=conversation_history)

                # Check if the result is valid and relevant
                answer = result.get("answer", "")

                # If no good answer OR if the answer seems to be about wrong topic OR too short
                if not answer or "I don't know" in answer or len(answer.strip()) < 10 or len(answer) > 500:
                    # Provide a generic fallback that's guaranteed to work
                    # Extract the main topic from the original query or previous response
                    prev_content = last_assistant_response[:200] if last_assistant_response else "The topic you're asking about"
                    simple_response = f"Let me explain this more simply. {prev_content}"
                    result = {"answer": simple_response, "sources": []}
            else:
                # Normal query processing with conversation history
                result = self.rag_agent.answer_query(agent_input.user_input, session_id=state.session_id, conversation_history=conversation_history)

            response = result.get("answer", "I couldn't find relevant information.")
            sources = result.get("sources", [])

            # Update state with retrieved context
            state.retrieved_context = {"answer": response, "sources": sources}
            state.sources = sources

            # Add response to messages
            state.messages.append(Message(
                role="assistant",
                content=response,
                metadata={
                    "agent": "research",
                    "sources": len(sources),
                    "retrieved": True
                }
            ))

        except Exception as e:
            state.messages.append(Message(
                role="assistant",
                content=f"I encountered an error: {str(e)}",
                metadata={"agent": "research", "error": str(e)}
            ))
            state.error_state = str(e)

        return state


class TeachingAgent(BaseAgent):
    """Agent for educational explanations and tutoring."""

    def __init__(self):
        super().__init__("teaching", "Handles educational explanations and tutoring")
        # Use the existing RAG agent for retrieval
        from rag_pipeline.retrivers.hybrid_retriver import HybridRetriever
        retriever = HybridRetriever()
        self.rag_agent = RAGAgent(retriever=retriever)

    async def execute(self, agent_input: AgentInput) -> AgentState:
        """Provide educational explanations."""
        state = agent_input.state.copy()

        try:
            user_input = agent_input.user_input.lower().strip()

            # Extract conversation history for context-aware processing
            conversation_history = []
            for msg in state.messages[-5:]:  # Last 5 messages for context
                conversation_history.append({
                    "role": msg.role,
                    "content": msg.content
                })

            # Check if this is a follow-up request like "I didn't understand"
            previous_messages = [msg for msg in state.messages if msg.role == "assistant"]
            has_context = len(previous_messages) > 0

            if has_context and any(phrase in user_input for phrase in ["not understand", "don't understand", "i did not understand", "i didn't understand", "explain again", "can you explain", "could you explain", "explain that again", "explain that more simply", "more simply"]):
                # This is likely a request for clarification of previous response
                last_assistant_response = previous_messages[-1].content

                # For follow-up questions, create a simpler query based on the original intent
                enhanced_query = f"Explain this topic more simply: {agent_input.user_input}"

                result = self.rag_agent.answer_query(enhanced_query, conversation_history=conversation_history)

                # Check if the result is valid and relevant
                answer = result.get("answer", "")

                # If no good answer OR if the answer seems to be about wrong topic OR too short
                if not answer or "I don't know" in answer or len(answer.strip()) < 10 or len(answer) > 500:
                    # Provide a generic fallback that's guaranteed to work
                    # Extract the main topic from the original query or previous response
                    prev_content = last_assistant_response[:200] if last_assistant_response else "The topic you're asking about"
                    simple_response = f"Let me explain this more simply. {prev_content}"
                    result = {"answer": simple_response, "sources": []}
            else:
                # Normal query processing with conversation history
                result = self.rag_agent.answer_query(agent_input.user_input, conversation_history=conversation_history)

            response = result.get("answer", "I couldn't provide an explanation.")

            # Add response to messages
            state.messages.append(Message(
                role="assistant",
                content=response,
                metadata={
                    "agent": "teaching",
                    "explanation": True
                }
            ))

        except Exception as e:
            state.messages.append(Message(
                role="assistant",
                content=f"I couldn't provide an explanation: {str(e)}",
                metadata={"agent": "teaching", "error": str(e)}
            ))
            state.error_state = str(e)

        return state


class QuizAgent(BaseAgent):
    """Agent for quiz generation and interaction."""

    def __init__(self):
        super().__init__("quiz", "Handles quiz generation and interaction")
        # Use the existing RAG agent for quiz functionality
        from rag_pipeline.retrivers.hybrid_retriver import HybridRetriever
        retriever = HybridRetriever()
        self.rag_agent = RAGAgent(retriever=retriever)

    async def execute(self, agent_input: AgentInput) -> AgentState:
        """Generate and handle quizzes."""
        state = agent_input.state.copy()

        try:
            # Extract conversation history for context-aware processing
            conversation_history = []
            for msg in state.messages[-5:]:  # Last 5 messages for context
                conversation_history.append({
                    "role": msg.role,
                    "content": msg.content
                })

            # Use the existing quiz generation functionality with conversation history
            result = self.rag_agent.generate_quiz(agent_input.user_input, conversation_history=conversation_history)

            if "error" not in result:
                quiz_content = f"I've generated a quiz for: {agent_input.user_input}\n"
                quiz_content += f"Number of questions: {len(result.get('questions', []))}"

                # Add response to messages
                state.messages.append(Message(
                    role="assistant",
                    content=quiz_content,
                    metadata={
                        "agent": "quiz",
                        "questions_count": len(result.get('questions', [])),
                        "quiz_generated": True
                    }
                ))
            else:
                state.messages.append(Message(
                    role="assistant",
                    content="I couldn't generate a quiz at this time.",
                    metadata={"agent": "quiz", "error": result["error"]}
                ))

        except Exception as e:
            state.messages.append(Message(
                role="assistant",
                content=f"I couldn't generate a quiz: {str(e)}",
                metadata={"agent": "quiz", "error": str(e)}
            ))
            state.error_state = str(e)

        return state


class AgentRegistry:
    """Registry for all available agents."""

    def __init__(self):
        self.agents = {
            "planning": PlanningAgent(),
            "research": ResearchAgent(),
            "teaching": TeachingAgent(),
            "quiz": QuizAgent()
        }

    def get_agent(self, agent_name: str) -> Optional[BaseAgent]:
        """Get an agent by name."""
        return self.agents.get(agent_name)

    def get_agent_names(self) -> List[str]:
        """Get list of available agent names."""
        return list(self.agents.keys())

    async def execute_agent(self, agent_name: str, agent_input: AgentInput) -> AgentState:
        """Execute a specific agent."""
        agent = self.get_agent(agent_name)
        if agent:
            return await agent.execute(agent_input)
        else:
            # Return error state if agent not found
            state = agent_input.state.copy()
            state.messages.append(Message(
                role="assistant",
                content=f"Unknown agent: {agent_name}",
                metadata={"error": "unknown_agent", "requested_agent": agent_name}
            ))
            state.error_state = f"Unknown agent: {agent_name}"
            return state


# Global agent registry instance
agent_registry = AgentRegistry()