# rag_pipeline/server/routes/explain.py

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional, List, Dict

router = APIRouter(prefix="/explain", tags=["Explanation"])

class ExplainRequest(BaseModel):
    topic: str
    difficulty: Optional[str] = "intermediate"  # beginner, intermediate, advanced
    session_id: Optional[str] = None

@router.post("/")
def explain_concept_endpoint(req: ExplainRequest):
    """
    Provide adaptive explanations for a given topic.
    """
    try:
        # Input validation and profanity check for topic
        from rag_pipeline.utils.profanity_filter import is_safe_input
        if not is_safe_input(req.topic):
            from rag_pipeline.utils.profanity_filter import sanitize_input
            is_safe, profanity_found, _ = sanitize_input(req.topic)
            raise HTTPException(
                status_code=400,
                detail=f"Topic contains profanity ('{', '.join(profanity_found) if profanity_found else 'various terms'}). Please try again without offensive language."
            )

        # Use simple direct FAISS retrieval for faster explanation generation without complex re-ranking
        from rag_pipeline.retrivers.simple_faiss_retriver import SimpleFAISSRetriever
        import json
        import re

        # Initialize the simple FAISS retriever
        retriever = SimpleFAISSRetriever()

        # Retrieve documents directly using simple FAISS
        docs = retriever.similarity_search(req.topic, k=5)  # Just use basic similarity search
        print(f"🔍 Retrieved {len(docs)} simple FAISS docs for explanation on '{req.topic}'")

        # Build context from retrieved documents
        context_parts = []
        sources = []
        for i, d in enumerate(docs):
            sid = f"S{i+1}"
            title = d.metadata.get("title") or d.metadata.get("filename") or "Untitled"
            snippet = (d.page_content or "")[:1000]  # Limit snippet length
            context_parts.append(f"[{sid}] {title}\n{snippet}")
            sources.append({
                "source_id": sid,
                "title": title,
                "metadata": d.metadata
            })

        context = "\n\n".join(context_parts) if context_parts else f"(no context found for '{req.topic}')"

        # Build explanation prompt
        explanation_prompt = """Provide a comprehensive explanation about '{topic}' at {difficulty} level.

        Structure your response with clear sections:
        1. Definition/Overview: Clear, concise definition
        2. Anatomy/Structure: Relevant structural components
        3. Physiology/Mechanism: How it works/function
        4. Clinical Significance: Medical importance
        5. Related Conditions: Associated disorders/diseases
        6. Therapeutic Implications: Clinical applications

        Use medical terminology appropriately while maintaining accessibility for {difficulty} learners.
        Include relevant examples or clinical scenarios.

        Context:
        {context}

        Explanation:""".format(topic=req.topic, difficulty=req.difficulty, context=context)

        # Use the same LLM as other endpoints
        from langchain_google_genai import ChatGoogleGenerativeAI
        import os

        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            temperature=0.3,  # Lower temperature for more consistent output
            max_output_tokens=4096,
            google_api_key=os.getenv("GOOGLE_API_KEY")
        )

        # Get the response from the LLM
        raw_response = llm.invoke(explanation_prompt)

        # Handle response format
        if hasattr(raw_response, 'content'):
            response_text = raw_response.content
        elif isinstance(raw_response, str):
            response_text = raw_response
        else:
            response_text = str(raw_response)

        # Get conversation history for context tracking for the response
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

        return {
            "topic": req.topic,
            "content": response_text,
            "difficulty": req.difficulty,
            "sources": sources,
            "context_used": conversation_history
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))