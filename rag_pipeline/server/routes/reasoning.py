# rag_pipeline/server/routes/reasoning.py
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional
import re

router = APIRouter(prefix="/reasoning", tags=["Multi-Step Reasoning"])

class ReasoningRequest(BaseModel):
    query: str
    session_id: Optional[str] = None

@router.post("/")
def multi_step_reasoning_endpoint(req: ReasoningRequest):
    """
    Perform multi-step reasoning for complex medical/anatomy/physiology queries.
    Provides step-by-step academic analysis of medical concepts.
    """
    try:
        # Input validation and profanity check for query
        from rag_pipeline.utils.profanity_filter import is_safe_input
        if not is_safe_input(req.query):
            from rag_pipeline.utils.profanity_filter import sanitize_input
            is_safe, profanity_found, _ = sanitize_input(req.query)
            raise HTTPException(
                status_code=400,
                detail=f"Query contains profanity ('{', '.join(profanity_found) if profanity_found else 'various terms'}). Please try again without offensive language."
            )

        # Use simple direct FAISS retrieval for reliable multi-step analysis
        from rag_pipeline.retrivers.simple_faiss_retriver import SimpleFAISSRetriever

        # Initialize the simple FAISS retriever
        retriever = SimpleFAISSRetriever()

        # Retrieve relevant documents
        docs = retriever.similarity_search(req.query, k=6)  # More docs for complex reasoning
        print(f"🔍 Retrieved {len(docs)} docs for multi-step reasoning on '{req.query}'")

        # Build context from retrieved documents
        context_parts = []
        sources = []
        for i, d in enumerate(docs):
            sid = f"S{i+1}"
            title = d.metadata.get("title") or d.metadata.get("filename") or "Untitled"
            snippet = (d.page_content or "")[:1200]  # Longer snippets for detailed reasoning
            context_parts.append(f"[{sid}] {title}\n{snippet}")
            sources.append({
                "source_id": sid,
                "title": title,
                "metadata": d.metadata
            })

        context = "\n\n".join(context_parts) if context_parts else f"(no context found for '{req.query}')"

        # Use basic academic-focused multi-step reasoning
        step_instructions = """
        1. Identify the main medical/anatomical concept
        2. State the basic definition or key characteristics
        3. Provide 1-2 main points about its function/significance
        4. Give simple examples or applications if relevant
        """

        reasoning_prompt = f"""Perform basic academic reasoning for the medical/anatomy/physiology query: "{req.query}"

        Think through this step-by-step following this structure:
        {step_instructions}

        For each step:
        - Use evidence from the provided context when available
        - State your reasoning clearly
        - Connect each step to subsequent steps logically
        - If the context doesn't contain specific information, acknowledge this limitation

        Analyze systematically and provide a comprehensive but well-structured academic response.

        Context:
        {context}

        Step-by-step reasoning:"""

        # Use the same LLM as other endpoints for consistency
        from langchain_google_genai import ChatGoogleGenerativeAI
        import os

        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            temperature=0.4,  # Slightly higher for creative reasoning but still consistent
            max_output_tokens=4096,
            google_api_key=os.getenv("GOOGLE_API_KEY")
        )

        # Get the response from the LLM
        raw_response = llm.invoke(reasoning_prompt)

        # Handle response format
        if hasattr(raw_response, 'content'):
            response_text = raw_response.content
        elif isinstance(raw_response, str):
            response_text = raw_response
        else:
            response_text = str(raw_response)

        # Get conversation history for context tracking in the response
        conversation_history = []
        if req.session_id:
            from rag_pipeline.conversational.session_manager import session_manager
            session = session_manager.get_session(req.session_id)
            if session and session.session_id and session_manager.sessions.get(session.session_id):
                existing_session = session_manager.sessions[session.session_id]
                # Get last 5 messages for context
                for msg in existing_session.conversation_state.agent_state.messages[-5:]:
                    conversation_history.append({
                        "role": msg.role,
                        "content": msg.content
                    })

        # Parse the reasoning steps if available in the response
        reasoning_steps = []
        step_pattern = r'(?:Step\s+)?\d+\.\s*(.*?)(?=\n(?:Step\s+)?\d+\.|\n\n|$)'
        step_matches = re.findall(step_pattern, response_text, re.DOTALL | re.IGNORECASE)

        for i, step in enumerate(step_matches):
            # Clean up the step text
            clean_step = re.sub(r'^\d+\.\s*', '', step.strip())  # Remove leading numbers/dots
            if clean_step and len(clean_step.strip()) > 5:  # Only add non-empty steps
                reasoning_steps.append({
                    "step_number": i + 1,
                    "content": clean_step.strip()
                })

        return {
            "query": req.query,
            "reasoning_depth": "basic",  # Always use basic depth
            "response": response_text,
            "reasoning_steps": reasoning_steps,
            "sources": sources,
            "context_used": conversation_history
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))