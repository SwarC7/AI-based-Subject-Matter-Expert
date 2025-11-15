# rag_pipeline/server/routes/quiz.py
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import Optional

router = APIRouter(prefix="/quiz", tags=["Quiz"])

class QuizRequest(BaseModel):
    topic: str
    num_questions: int = Field(5, ge=1, le=20)
    session_id: Optional[str] = None

@router.post("/")
def generate_quiz_endpoint(req: QuizRequest):
    """
    Generate MCQs from retrieved chunks. Returns JSON:
    { "topic": str, "questions": [...], "sources": [...], "context_used": [...] }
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

        # Use simple direct FAISS retrieval for faster quiz generation without complex re-ranking
        from rag_pipeline.retrivers.simple_faiss_retriver import SimpleFAISSRetriever
        import json
        import re

        # Initialize the simple FAISS retriever
        retriever = SimpleFAISSRetriever()

        # Retrieve documents directly using simple FAISS
        docs = retriever.similarity_search(req.topic, k=5)  # Just use basic similarity search
        print(f"🔍 Retrieved {len(docs)} simple FAISS docs for quiz on '{req.topic}'")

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

        # Build quiz prompt - using format method instead of f-string to avoid brace conflicts
        quiz_prompt = """Generate exactly {} multiple-choice questions about '{}'. Each question should have 4 options (A, B, C, D) and indicate the correct answer with detailed explanation. Use this format:

Context:
{}

Return ONLY the JSON with this exact structure:
{{
  "topic": "{}",
  "questions": [
    {{
      "question": "specific question about {}",
      "options": ["A) first option", "B) second option", "C) third option", "D) fourth option"],
      "correct_option": "A",
      "explanation": "detailed explanation of why the answer is correct"
    }}
  ]
}}""".format(req.num_questions, req.topic, context, req.topic, req.topic)

        # Get LLM to generate quiz - use the same model as other endpoints
        from langchain_google_genai import ChatGoogleGenerativeAI
        import os

        # Initialize with proper parameters
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            temperature=0.3,  # Lower temperature for more consistent output
            max_output_tokens=4096,
            google_api_key=os.getenv("GOOGLE_API_KEY")
        )

        try:
            raw_response = llm.invoke(quiz_prompt)

            # Handle response format
            if hasattr(raw_response, 'content'):
                response_text = raw_response.content
            elif isinstance(raw_response, str):
                response_text = raw_response
            else:
                response_text = str(raw_response)

            # Clean up response - more robust handling
            s = response_text.strip()

            # Handle markdown code blocks
            if s.startswith("```"):
                s = s.removeprefix("```json").removeprefix("```").rstrip().removesuffix("```").strip()

            # Find JSON structure more robustly
            # First try to find the main JSON object
            start_pos = s.find('{')
            end_pos = s.rfind('}') + 1

            if start_pos != -1 and end_pos > start_pos:
                json_str = s[start_pos:end_pos]

                # Try to parse the extracted JSON
                try:
                    data = json.loads(json_str)
                except json.JSONDecodeError as e:
                    print(f"[QUIZ] Initial JSON parsing failed: {e}")
                    # If direct parsing fails, try more robust fixes
                    try:
                        # Remove control characters
                        json_str = re.sub(r'[\x00-\x1f\x7f]', '', json_str)

                        # Fix common JSON issues: trailing commas, missing commas, etc.
                        # Remove trailing commas before closing brackets/braces
                        json_str = re.sub(r',\s*([}\]])', r'\1', json_str)

                        # Try to fix missing commas between properties
                        # Look for pattern ending with quote followed by newline and new property
                        json_str = re.sub(r'("\s*)(\n\s*"[^"]+"\s*:)', r'\1,\2', json_str)

                        # Fix potential formatting issues
                        json_str = json_str.strip()

                        # Try to parse again with cleaned JSON
                        data = json.loads(json_str)
                    except json.JSONDecodeError as e2:
                        print(f"[QUIZ] Cleaned JSON parsing also failed: {e2}")
                        # Final fallback: try to extract content using regex
                        # Look for question patterns in the response
                        import re

                        # Try to extract individual questions using regex pattern matching
                        # Pattern matches: "question": "...", "options": [...], "correct_option": "X", "explanation": "..."
                        question_pattern = r'\{\s*"question"\s*:\s*"[^"]*"[^}]*\}'
                        question_matches = re.findall(question_pattern, json_str)

                        if question_matches:
                            questions_list = []
                            for q_match in question_matches:
                                try:
                                    # Try to parse each individual question
                                    q_data = json.loads(q_match)
                                    if all(key in q_data for key in ["question", "options", "correct_option", "explanation"]):
                                        questions_list.append(q_data)
                                except json.JSONDecodeError:
                                    # If individual question parsing fails, skip it
                                    continue

                            if questions_list:
                                data = {
                                    "questions": questions_list,
                                    "topic": req.topic
                                }
                            else:
                                # If we couldn't parse any valid questions, try a different approach
                                # Look for question/answer patterns directly
                                questions_list = []

                                # Find question-answer groups in the text
                                qa_blocks = re.split(r'(?:\n\s*\n)+', json_str)
                                for block in qa_blocks:
                                    # Look for patterns that resemble questions
                                    if ('Which of' in block or 'What is' in block or 'Where is' in block or
                                        'How does' in block or 'Why' in block or 'A)' in block or
                                        'B)' in block or 'C)' in block or 'D)' in block):

                                        # Extract question text
                                        q_match = re.search(r'"question".*?"([^"]+)"', block)
                                        if q_match:
                                            question = q_match.group(1)

                                            # Extract options
                                            options = []
                                            opt_matches = re.findall(r'[A-D]\)\s*([^,}]+)', block)
                                            for opt in opt_matches[:4]:
                                                options.append(opt.strip())

                                            # Extract correct option
                                            cor_match = re.search(r'"correct_option".*?"([A-D])"', block)
                                            correct_option = cor_match.group(1) if cor_match else "A"

                                            # Extract explanation
                                            exp_match = re.search(r'"explanation".*?"([^"]+)"', block)
                                            explanation = exp_match.group(1) if exp_match else "No explanation provided"

                                            # Create question object if valid
                                            if len(options) == 4 and question:
                                                questions_list.append({
                                                    "question": question,
                                                    "options": options,
                                                    "correct_option": correct_option,
                                                    "explanation": explanation
                                                })

                                data = {
                                    "questions": questions_list,
                                    "topic": req.topic
                                }
                        else:
                            # Ultimate fallback: return empty but with proper structure
                            data = {"questions": [], "topic": req.topic}
            else:
                print("[QUIZ] Could not locate JSON object, returning empty quiz")
                data = {"questions": []}

            questions = data.get("questions", [])

            # Validation
            for q in questions:
                opts = q.get("options", [])
                if not isinstance(opts, list) or len(opts) != 4:
                    raise ValueError(f"Each question must have exactly 4 options. Got {opts}")
                if q.get("correct_option") not in {"A", "B", "C", "D"}:
                    raise ValueError(f"correct_option must be one of A/B/C/D. Got {q.get('correct_option')}")

            # Limit to requested number of questions
            if len(questions) > req.num_questions:
                questions = questions[:req.num_questions]

            # Get conversation history if session exists for context tracking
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

            result = {
                "topic": data.get("topic") or req.topic,
                "questions": questions,
                "sources": sources,
                "context_used": conversation_history
            }
            return result

        except Exception as e:
            # More robust fallback with empty questions
            print(f"[QUIZ] Generation failed: {e}")
            # Get conversation history for consistency even in error case
            conversation_history = []
            if req.session_id:
                from rag_pipeline.conversational.session_manager import session_manager
                session = session_manager.get_session(req.session_id)
                if session and session.session_id and session_manager.sessions.get(session.session_id):
                    existing_session = session_manager.sessions[session.session_id]
                    for msg in existing_session.conversation_state.agent_state.messages[-5:]:
                        conversation_history.append({
                            "role": msg.role,
                            "content": msg.content
                        })

            return {
                "topic": req.topic,
                "questions": [],
                "sources": sources,
                "context_used": conversation_history,
                "error": f"Quiz generation failed: {str(e)}"
            }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))