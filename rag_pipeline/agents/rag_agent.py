# rag_pipeline/agents/rag_agent.py

import os
import json
from typing import List, Dict, Optional

from dotenv import load_dotenv
from textwrap import shorten

from langchain_core.prompts import PromptTemplate
from langchain.chains import RetrievalQA
# Import ChatGoogleGenerativeAI in a try-except block to handle version conflicts gracefully
try:
    from langchain_google_genai import ChatGoogleGenerativeAI
except ImportError:
    ChatGoogleGenerativeAI = None
    print("Warning: Could not import ChatGoogleGenerativeAI. Google GenAI features will be unavailable.")

# Fallback options in case Google API is not available
try:
    from langchain_openai import ChatOpenAI
except ImportError:
    ChatOpenAI = None

try:
    from langchain_ollama import ChatOllama
except ImportError:
    ChatOllama = None

# Pydantic v1 from langchain_core
from langchain_core.pydantic_v1 import BaseModel, Field, ValidationError

# Import our advanced prompt management - but do it locally to avoid circular import
# The integration will be loaded when needed

load_dotenv()


# -----------------------------
# Quiz schema (top-level)
# -----------------------------
class QuizItem(BaseModel):
    question: str
    options: List[str] = Field(..., min_items=4, max_items=4)
    correct_option: str  # "A" | "B" | "C" | "D"
    explanation: str
    source_id: str       # "S1", "S2", ...

class QuizPayload(BaseModel):
    topic: str
    questions: List[QuizItem] = Field(default_factory=list)


class RAGAgent:
    def __init__(self, retriever):
        self.retriever = retriever
        # Don't initialize LLMs at init time - do it lazily when needed
        self._chat_llm = None
        self._quiz_llm = None
        self._qa_chain = None

    def _get_chat_llm(self):
        if self._chat_llm is None:
            google_key = os.getenv("GOOGLE_API_KEY")
            if google_key:
                self._chat_llm = ChatGoogleGenerativeAI(
                    model="gemini-2.5-flash",
                    temperature=0.7,
                    max_output_tokens=2048,
                    google_api_key=google_key,
                    response_mime_type="text/plain",
                )
            elif ChatOllama:
                self._chat_llm = ChatOllama(model="llama2", temperature=0.7)
            elif ChatOpenAI:
                openai_key = os.getenv("OPENAI_API_KEY")
                if openai_key:
                    self._chat_llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7, api_key=openai_key)
                else:
                    raise ValueError("No LLM provider configured. Please set GOOGLE_API_KEY or OPENAI_API_KEY, or install Ollama.")
            else:
                raise ValueError("No LLM provider available. Please install langchain-openai, langchain-ollama, or set up Google Generative AI.")
        return self._chat_llm

    def _get_quiz_llm(self):
        if self._quiz_llm is None:
            google_key = os.getenv("GOOGLE_API_KEY")
            if google_key:
                self._quiz_llm = ChatGoogleGenerativeAI(
                    model="gemini-2.5-flash",
                    temperature=0.3,
                    max_output_tokens=4096,
                    google_api_key=google_key,
                    response_mime_type="application/json",
                )
            elif ChatOllama:
                self._quiz_llm = ChatOllama(model="llama2", temperature=0.3, format="json")
            elif ChatOpenAI:
                openai_key = os.getenv("OPENAI_API_KEY")
                if openai_key:
                    self._quiz_llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.3, api_key=openai_key)
                else:
                    raise ValueError("No LLM provider configured. Please set GOOGLE_API_KEY or OPENAI_API_KEY, or install Ollama.")
            else:
                raise ValueError("No LLM provider available. Please install langchain-openai, langchain-ollama, or set up Google Generative AI.")
        return self._quiz_llm

    def _get_qa_chain(self):
        if self._qa_chain is None:
            prompt_template = (
                "You are a helpful subject-matter tutor.\n"
                "Use ONLY the provided context to answer the question concisely.\n"
                "If the answer is not found in the context, say: "
                "\"I don’t know based on the available data.\"\n\n"
                "Context:\n{context}\n\n"
                "Question:\n{question}\n\n"
                "Answer:"
            )
            prompt = PromptTemplate(
                input_variables=["context", "question"],
                template=prompt_template
            )

            # RetrievalQA with a chat model
            self._qa_chain = RetrievalQA.from_chain_type(
                llm=self._get_chat_llm(),
                chain_type="stuff",
                retriever=self.retriever,
                chain_type_kwargs={"prompt": prompt},
                return_source_documents=True,
            )
        return self._qa_chain

    # -----------------------------
    # Chat QA
    # -----------------------------
    def answer_query(self, query: str, session_id: Optional[str] = None, conversation_history: List[Dict] = None) -> Dict:
        """Answer a query with optional context enhancement using conversation history."""
        try:
            # Input validation and profanity check for query
            from rag_pipeline.utils.profanity_filter import is_safe_input
            if not is_safe_input(query):
                from rag_pipeline.utils.profanity_filter import sanitize_input
                is_safe, profanity_found, _ = sanitize_input(query)
                return {
                    "error": f"Query contains profanity ('{', '.join(profanity_found) if profanity_found else 'various terms'}). Please try again without offensive language.",
                    "sources": [],
                    "context_used": conversation_history or []
                }

            # Use entity resolution to handle references/pronouns in the query
            from rag_pipeline.utils.entity_resolver import enhance_query_with_context

            # Resolve pronouns for retrieval, keep conversation history for response
            resolved_query_for_retrieval, conversation_context_prefix = enhance_query_with_context(
                query, conversation_history or []
            )

            # Retrieve documents using the resolved query that has pronouns resolved
            docs = self.retriever.invoke(resolved_query_for_retrieval) or []
            print(f"[DEBUG] Retrieved {len(docs)} documents for resolved query: '{resolved_query_for_retrieval}'")

            # Build context string from retrieved documents
            context_parts = []
            for i, doc in enumerate(docs):
                snippet = (doc.page_content or "")[:1000]  # Limit snippet length
                context_parts.append(f"[Source {i+1}]: {snippet}")

            retrieved_context = "\n\n".join(context_parts) if context_parts else "(no relevant documents found)"

            # Build conversation context to inform the LLM about what was discussed
            conversation_context = ""
            if conversation_history:
                conv_parts = []
                for msg in conversation_history[-5:]:  # Last 5 exchanges
                    role = msg.get('role', 'user').capitalize()
                    content = msg.get('content', '')
                    if content.strip():
                        conv_parts.append(f"{role}: {content.strip()}")
                if conv_parts:
                    conversation_context = "Recent conversation:\n" + "\n".join(conv_parts) + "\n\n"

            # Combine conversation context with retrieved content
            full_context = f"{conversation_context}{retrieved_context}"

            # Debug: Print what's being sent to the LLM
            print(f"[DEBUG] Original query: '{query}'")
            print(f"[DEBUG] Resolved query for retrieval: '{resolved_query_for_retrieval}'")
            print(f"[DEBUG] Combined context sent to LLM (first 500 chars): '{full_context[:500]}...'")
            print(f"[DEBUG] Conversation history provided: {bool(conversation_history)}")

            # Create a custom QA invocation using LLM directly with the combined context
            from langchain_core.prompts import PromptTemplate

            # Create a prompt that includes conversation history and retrieved context
            prompt_template = (
                "You are a helpful subject-matter tutor.\n"
                "Use ONLY the provided context to answer the question concisely.\n"
                "Pay attention to recent conversation history when relevant.\n"
                "If the answer is not found in the context, say: "
                "\"I don't know based on the available data.\"\n\n"
                "Context:\n{context}\n\n"
                "Question:\n{question}\n\n"
                "Answer:"
            )

            prompt = PromptTemplate(
                input_variables=["context", "question"],
                template=prompt_template
            )

            # Create a simple chain for this specific call
            llm = self._get_chat_llm()
            chain = prompt | llm

            # Invoke with combined context but original query for consistency
            raw_response = chain.invoke({"context": full_context, "question": query})

            # Handle different response formats from LLM
            if hasattr(raw_response, 'content'):
                response_text = raw_response.content
            elif isinstance(raw_response, str):
                response_text = raw_response
            else:
                response_text = str(raw_response)

            print(f"[DEBUG] LLM response (first 300 chars): '{response_text[:300]}...'")

            # Return with context information for the API response
            result = {
                "answer": response_text,
                "sources": [doc.page_content for doc in docs],
            }

            # Add conversation history to the result for API context field
            if conversation_history:
                result["context_used"] = conversation_history
            else:
                result["context_used"] = []

            return result
        except Exception as e:
            print(f"[ERROR] Query failed: {e}")
            # Also add context to error response
            error_result = {"error": str(e)}
            if conversation_history:
                error_result["context_used"] = conversation_history
            else:
                error_result["context_used"] = []
            return error_result

    # -----------------------------
    # Quiz generation
    # -----------------------------
    def _build_quiz_prompt(self, topic: str, num_questions: int, context: str, conversation_history: List[Dict] = None) -> str:
        # Add conversation context if available
        context_section = f"CONTEXT:\n{context}\n"
        if conversation_history:
            # Build conversation history from scratch based on recent messages
            history_str = ""
            for msg in conversation_history[-3:]:  # Only use last 3 messages
                role = msg.get('role', 'user').lower()
                content = msg.get('content', '')
                if content.strip() and "Recent conversation history:" not in content:
                    history_str += f"{role.capitalize()}: {content.strip()}\n"

            if history_str.strip():
                context_section = f"Recent conversation:\n{history_str}\n\nCONTEXT:\n{context}\n"

        return (
            "You are an exam setter. Create multiple-choice questions strictly from the CONTEXT.\n"
            "Only include facts present in the context; if insufficient, return fewer questions.\n"
            "Return ONLY the JSON with schema:\n"
            "{\n"
            '  "topic": string,\n'
            '  "questions": [\n'
            "    {\n"
            '      "question": string,\n'
            '      "options": ["A) ...","B) ...","C) ...","D) ..."],\n'
            '      "correct_option": "A" | "B" | "C" | "D",\n'
            '      "explanation": string,\n'
            '      "source_id": "S1" | "S2" | "S3" | "S4" | "S5"\n'
            "    }\n"
            "  ]\n"
            "}\n\n"
            f"TOPIC: {topic}\n"
            f"NUM_QUESTIONS: {num_questions}\n\n"
            f"{context_section}"
        )

    def generate_quiz(self, topic: str, num_questions: int = 5, conversation_history: List[Dict] = None) -> Dict:
        # Input validation and profanity check for topic
        from rag_pipeline.utils.profanity_filter import is_safe_input
        if not is_safe_input(topic):
            from rag_pipeline.utils.profanity_filter import sanitize_input
            is_safe, profanity_found, _ = sanitize_input(topic)
            return {
                "error": f"Topic contains profanity ('{', '.join(profanity_found) if profanity_found else 'various terms'}). Please try again without offensive language.",
                "topic": topic,
                "questions": [],
                "sources": [],
                "context_used": conversation_history or []
            }

        # Try using the advanced prompt system first
        # Avoid recursion by not passing conversation history that could cause recursive calls
        try:
            from ..prompts.integration import prompt_integration
            # Don't pass conversation_history to prevent potential recursive calls
            return prompt_integration.generate_quiz_with_prompt_optimization(
                topic=topic,
                num_questions=num_questions,
                difficulty="intermediate"
                # Removed conversation_history to prevent potential recursion
            )
        except Exception as e:
            print(f"[QUIZ][WARN][advanced prompt system failed, falling back]: {e}")
            # Fallback to original method
            # 1) Retrieve (new API) and build compact context + sources
            docs = self.retriever.invoke(topic) or []
            top_docs = docs[:5]

            sources: List[Dict] = []
            context_parts: List[str] = []
            for i, d in enumerate(top_docs):
                sid = f"S{i+1}"
                title = d.metadata.get("title") or d.metadata.get("filename") or "Untitled"
                snippet = shorten((d.page_content or "").strip(), width=1000, placeholder="…")
                context_parts.append(f"[{sid}] {title}\n{snippet}")
                sources.append({"source_id": sid, "title": title, "metadata": d.metadata})

            context = "\n\n".join(context_parts) if context_parts else "(no context found)"
            prompt = self._build_quiz_prompt(topic, num_questions, context, conversation_history)

            # Use raw text processing instead of structured output to avoid compatibility issues
            try:
                # Use the quiz LLM to generate raw text response
                llm_json = self._get_quiz_llm()
                raw = llm_json.invoke(prompt)

                # Handle different possible response formats from LLM
                if hasattr(raw, 'content'):
                    # It's a message object with content attribute
                    response_text = raw.content
                elif isinstance(raw, str):
                    # It's already a string
                    response_text = raw
                elif hasattr(raw, '__str__'):
                    # Convert to string if possible
                    response_text = str(raw)
                elif isinstance(raw, dict) and 'content' in raw:
                    # It's a dictionary with a content key
                    response_text = raw.get('content', '')
                else:
                    # Unhandled format, try to convert to string
                    response_text = str(raw) if raw is not None else ""

                if not response_text or not isinstance(response_text, str):
                    raise ValueError("empty_response")

                # Clean up the response text
                s = response_text.strip()

                # Handle potential markdown wrapping
                if s.startswith("```"):
                    s = s.removeprefix("```json").removeprefix("```").strip()
                    if s.endswith("```"):
                        s = s[:-3].strip()

                # More robust JSON extraction
                # Use regex to find JSON objects more reliably
                import re

                # Look for the main JSON structure with questions array
                # This pattern looks for { "questions": [...] } structure which is what we need
                json_match = re.search(r'\{[^{}]*(?:\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}[^{}]*)*\}', s)

                if not json_match:
                    # Try simpler approach - find outermost braces
                    start_idx = s.find('{')
                    end_idx = s.rfind('}') + 1
                    if start_idx != -1 and end_idx > start_idx:
                        tentative_json = s[start_idx:end_idx]
                    else:
                        raise ValueError(f"No JSON object found in response: {s[:200]}...")
                else:
                    tentative_json = json_match.group(0)

                # Clean the JSON string
                tentative_json = re.sub(r',\s*([}\]])', r'\1', tentative_json)  # Remove trailing commas
                tentative_json = re.sub(r'[\x00-\x1f\x7f]', '', tentative_json)  # Remove control chars

                # Try to parse the cleaned JSON
                try:
                    data = json.loads(tentative_json)
                except json.JSONDecodeError:
                    # If direct parsing fails, try to find and extract just the questions part
                    # This is common when LLM returns extra text around the JSON
                    q_match = re.search(r'"questions"\s*:\s*\[[^\]]*\]', s)
                    t_match = re.search(r'"topic"\s*:\s*"[^"]*"', s)

                    if q_match:
                        # Extract the questions array part
                        questions_part = q_match.group(0)
                        questions_content = re.search(r'\[(?:[^{}\[\]]|\{(?:[^{}]|{[^{}]*})*})*\]', questions_part)

                        if questions_content:
                            try:
                                questions = json.loads(questions_content.group(0))
                                # Construct a minimal valid response
                                data = {"questions": questions}
                                if t_match:
                                    topic_match = re.search(r'"([^"]*)"', t_match.group(0))
                                    if topic_match:
                                        data["topic"] = topic_match.group(1)
                                else:
                                    data["topic"] = topic  # fallback to the original topic
                            except json.JSONDecodeError:
                                raise ValueError(f"Could not extract questions array from: {questions_content.group(0) if questions_content else 'none'}")
                        else:
                            raise ValueError(f"Could not extract questions array from response")
                    else:
                        # Try to fix common JSON issues character by character
                        # Find the best potential JSON object in the response
                        brace_count = 0
                        max_nesting = 0
                        best_start = -1
                        best_end = -1
                        current_start = -1

                        for i, char in enumerate(s):
                            if char == '{':
                                if brace_count == 0:
                                    current_start = i
                                brace_count += 1
                                if brace_count > max_nesting:
                                    max_nesting = brace_count
                            elif char == '}':
                                brace_count -= 1
                                if brace_count == 0 and current_start != -1:
                                    current_potential = s[current_start:i+1]
                                    # Check if this might be a better match
                                    if len(current_potential) > (best_end - best_start) if best_start != -1 else 0:
                                        best_start = current_start
                                        best_end = i + 1

                        if best_start != -1 and best_end > best_start:
                            potential_json = s[best_start:best_end]
                            potential_json = re.sub(r',\s*([}\]])', r'\1', potential_json)
                            potential_json = re.sub(r'[\x00-\x1f\x7f]', '', potential_json)

                            try:
                                data = json.loads(potential_json)
                            except json.JSONDecodeError as final_err:
                                raise ValueError(f"Could not extract valid JSON after all attempts: {str(final_err)}")
                        else:
                            raise ValueError(f"Could not locate any JSON object in response after initial parsing failed")

                # Validate and clean up the response
                data["topic"] = data.get("topic") or topic
                questions = data.get("questions") or []
                if len(questions) > num_questions:
                    questions = questions[:num_questions]

                # Validation checks
                for q in questions:
                    opts = q.get("options", [])
                    if not isinstance(opts, list) or len(opts) != 4:
                        raise ValueError(f"Each question must have exactly 4 options. Got {opts}")
                    if q.get("correct_option") not in {"A", "B", "C", "D"}:
                        raise ValueError(f"correct_option must be one of A/B/C/D. Got {q.get('correct_option')}")

                # Include conversation history in the response
                return {"topic": data["topic"], "questions": questions, "sources": sources, "context_used": conversation_history or []}

            except Exception as e:
                print("[QUIZ][ERROR][parsing failed]:", repr(e))
                # Return a default error response
                return {
                    "error": f"quiz_generation_failed: {e}",
                    "topic": topic,
                    "questions": [],
                    "sources": sources,
                    "context_used": conversation_history or [],
                }

    def _build_summary_prompt(self, topic: str, max_length: int, context: str) -> str:
        return (
            f"Based on the information retrieved from our knowledge base, provide a brief summary about '{topic}'.\n\n"
            f"Information retrieved from RAG system:\n{context}\n\n"
            f"Please provide a clear summary in maximum {max_length} words. "
            "Structure with: 1) Brief overview, 2) Main points, 3) Clinical significance, 4) Conclusion.\n\n"
            f"Summary (max {max_length} words):"
        )

    def generate_summary(self, topic: str, max_length: int = 1000, conversation_history: List[Dict] = None) -> dict:
        """
        Generate a summary report on the given topic using retrieved context and conversation history.
        """
        # Input validation and profanity check for topic
        from rag_pipeline.utils.profanity_filter import is_safe_input
        if not is_safe_input(topic):
            from rag_pipeline.utils.profanity_filter import sanitize_input
            is_safe, profanity_found, _ = sanitize_input(topic)
            return {
                "error": f"Topic contains profanity ('{', '.join(profanity_found) if profanity_found else 'various terms'}). Please try again without offensive language.",
                "topic": topic,
                "content": "",
                "max_length": max_length,
                "sources": [],
                "context_used": conversation_history or []
            }

        try:
            # Retrieve relevant documents
            docs = self.retriever.invoke(topic) or []
            top_docs = docs[:3]  # Even fewer docs to reduce context size

            # Build very concise context from retrieved documents
            context_parts = []
            sources = []
            for i, d in enumerate(top_docs):
                sid = f"S{i+1}"
                title = d.metadata.get("title") or d.metadata.get("filename") or "Untitled"
                # Take very small snippets to keep context manageable
                content = d.page_content or ""
                snippet = content[:500]  # Very short snippets
                context_parts.append(f"{title}: {snippet}")
                sources.append({
                    "source_id": sid,
                    "title": title,
                    "url": d.metadata.get("url", ""),
                    "chapter": d.metadata.get("chapter"),
                    "subject": d.metadata.get("subject"),
                    "metadata": d.metadata
                })

            context = " | ".join(context_parts) if context_parts else "(no context found)"

            # Create prompt for summary generation
            summary_prompt = self._build_summary_prompt(topic, max_length, context)

            try:
                # Generate summary using the chat LLM
                llm = self._get_chat_llm()
                raw_response = llm.invoke(summary_prompt)
            except Exception as e:
                print(f"[SUMMARY][ERROR] LLM invocation failed: {e}")
                return {
                    "error": f"summary_generation_failed: LLM invocation failed with error - {str(e)}",
                    "topic": topic,
                    "content": "",
                    "max_length": max_length,
                    "sources": sources,
                    "context_used": conversation_history or []
                }

            # Handle different possible response formats from LLM (more robust)
            if hasattr(raw_response, 'content'):
                summary_text = raw_response.content
            elif isinstance(raw_response, str):
                summary_text = raw_response
            elif hasattr(raw_response, '__dict__'):
                # Sometimes response objects have content in different attributes
                if hasattr(raw_response, 'text'):
                    summary_text = raw_response.text
                elif 'output' in raw_response.__dict__:
                    summary_text = raw_response.__dict__['output']
                elif 'content' in raw_response.__dict__:
                    summary_text = raw_response.__dict__['content']
                else:
                    summary_text = str(raw_response)
            elif isinstance(raw_response, (dict, list)):
                summary_text = str(raw_response)
            else:
                summary_text = str(raw_response) if raw_response is not None else ""

            # Basic validation - check if we have valid content
            summary_text = summary_text.strip() if summary_text else ""

            # Final validation - ensure we have a valid summary (minimum 5 words)
            summary_text = summary_text.strip() if summary_text else ""
            if not summary_text or not isinstance(summary_text, str) or len(summary_text.split()) < 5:  # Changed from character count to word count
                return {
                    "error": "summary_generation_failed: LLM did not return valid summary content",
                    "topic": topic,
                    "content": "",
                    "max_length": max_length,
                    "sources": sources,
                    "context_used": conversation_history or []
                }

            return {
                "topic": topic,
                "content": summary_text,
                "max_length": max_length,
                "sources": sources,
                "context_used": conversation_history or []
            }

        except Exception as e:
            print(f"[SUMMARY][ERROR]: {e}")
            # Return a minimal response with error but include the sources
            docs = self.retriever.invoke(topic) or []
            top_docs = docs[:3]
            sources = []
            for i, d in enumerate(top_docs):
                sid = f"S{i+1}"
                title = d.metadata.get("title") or d.metadata.get("filename") or "Untitled"
                sources.append({
                    "source_id": sid,
                    "title": title,
                    "url": d.metadata.get("url", ""),
                    "chapter": d.metadata.get("chapter"),
                    "subject": d.metadata.get("subject"),
                    "metadata": d.metadata
                })

            return {
                "error": f"summary_generation_failed: {e}",
                "topic": topic,
                "content": "",
                "max_length": max_length,
                "sources": sources,
                "context_used": conversation_history or []
            }

    def _build_explanation_prompt(self, topic: str, difficulty: str, context: str, conversation_history: List[Dict] = None) -> str:
        difficulty_instructions = {
            "beginner": "simple terms, analogies, minimal tech jargon",
            "intermediate": "balanced explanation, some technical terms explained",
            "advanced": "technical terms, deep insights, substantial background assumed"
        }

        instruction = difficulty_instructions.get(difficulty, difficulty_instructions["intermediate"])

        # Add conversation context if available
        context_section = f"Context: {context}\n\n"
        if conversation_history:
            # Build conversation history from scratch based on recent messages
            history_str = ""
            for msg in conversation_history[-3:]:  # Only use last 3 messages
                role = msg.get('role', 'user').lower()
                content = msg.get('content', '')
                if content.strip() and "Recent conversation history:" not in content:
                    history_str += f"{role.capitalize()}: {content.strip()}\n"

            if history_str.strip():
                context_section = f"Recent conversation:\n{history_str}\n\nContext: {context}\n\n"

        return (
            f"Explain '{topic}' at {difficulty} level ({instruction}). Use context below.\n\n"
            "Structure the explanation with clear sections:\n"
            "1. **Overview**: Brief definition and basic function\n"
            "2. **Anatomy/Structure**: Physical components and organization\n"
            "3. **Function/Mechanism**: How it works and primary processes\n"
            "4. **Regulation/Control**: How the system is regulated\n"
            "5. **Applications/Examples**: Real-world examples or practical applications\n\n"
            f"{context_section}"
            f"Step-by-step explanation of {topic}:"
        )

    def explain_concept(self, topic: str, difficulty: str = "intermediate", conversation_history: List[Dict] = None) -> dict:
        """
        Provide adaptive explanations with multi-step reasoning, including conversation history.
        """
        # Input validation and profanity check for topic
        from rag_pipeline.utils.profanity_filter import is_safe_input
        if not is_safe_input(topic):
            from rag_pipeline.utils.profanity_filter import sanitize_input
            is_safe, profanity_found, _ = sanitize_input(topic)
            return {
                "error": f"Topic contains profanity ('{', '.join(profanity_found) if profanity_found else 'various terms'}). Please try again without offensive language.",
                "topic": topic,
                "content": "",
                "difficulty": difficulty,
                "sources": [],
                "context_used": conversation_history or []
            }

        # Try using the advanced prompt system first
        try:
            from ..prompts.integration import prompt_integration
            # Pass conversation history to the integration if needed
            result = prompt_integration.explain_concept_with_prompt_optimization(
                topic=topic,
                difficulty=difficulty
            )
            # Add conversation history to the response
            result["context_used"] = conversation_history or []
            return result
        except Exception as e:
            print(f"[EXPLANATION][WARN][advanced prompt system failed, falling back]: {e}")

        # Fallback to original method
        try:
            # Retrieve relevant documents
            docs = self.retriever.invoke(topic) or []
            top_docs = docs[:2]  # Use even fewer docs to minimize context size

            # Build very concise context from retrieved documents
            context_parts = []
            sources = []
            for i, d in enumerate(top_docs):
                sid = f"S{i+1}"
                title = d.metadata.get("title") or d.metadata.get("filename") or "Untitled"
                # Take very small snippets to keep context manageable
                content = d.page_content or ""
                snippet = content[:400]  # Very short snippets
                context_parts.append(f"{snippet}")
                sources.append({
                    "source_id": sid,
                    "title": title,
                    "url": d.metadata.get("url", ""),
                    "chapter": d.metadata.get("chapter"),
                    "subject": d.metadata.get("subject"),
                    "metadata": d.metadata
                })

            context = " ".join(context_parts) if context_parts else f"No context found for '{topic}'. Provide general explanation."

            # Create prompt for explanation generation with conversation history
            explanation_prompt = self._build_explanation_prompt(topic, difficulty, context, conversation_history)

            # Generate explanation using the same LLM that works for quizzes
            llm = self._get_quiz_llm()  # Use the same LLM that works for quiz generation
            raw_response = llm.invoke(explanation_prompt)

            # Handle different possible response formats from LLM - similar to quiz generation
            if hasattr(raw_response, 'content'):
                explanation_text = raw_response.content
            elif isinstance(raw_response, str):
                explanation_text = raw_response
            elif hasattr(raw_response, '__str__'):
                # Convert to string if possible
                explanation_text = str(raw_response)
            elif isinstance(raw_response, dict) and 'content' in raw_response:
                # It's a dictionary with a content key
                explanation_text = raw_response.get('content', '')
            else:
                # Unhandled format, try to convert to string
                explanation_text = str(raw_response) if raw_response is not None else ""

            # If explanation_text is still empty, return a meaningful message
            if not explanation_text or not isinstance(explanation_text, str):
                return {
                    "error": "explanation_generation_failed: LLM returned empty or invalid response",
                    "topic": topic,
                    "content": "",
                    "difficulty": difficulty,
                    "sources": sources,
                    "context_used": conversation_history or []
                }

            return {
                "topic": topic,
                "content": explanation_text,
                "difficulty": difficulty,
                "sources": sources,
                "context_used": conversation_history or []
            }

        except Exception as e:
            print(f"[EXPLANATION][ERROR]: {e}")
            # Return a minimal response with error but include the sources
            docs = self.retriever.invoke(topic) or []
            top_docs = docs[:3]
            sources = []
            for i, d in enumerate(top_docs):
                sid = f"S{i+1}"
                title = d.metadata.get("title") or d.metadata.get("filename") or "Untitled"
                sources.append({
                    "source_id": sid,
                    "title": title,
                    "url": d.metadata.get("url", ""),
                    "chapter": d.metadata.get("chapter"),
                    "subject": d.metadata.get("subject"),
                    "metadata": d.metadata
                })

            return {
                "error": f"explanation_generation_failed: {e}",
                "topic": topic,
                "content": "",
                "difficulty": difficulty,
                "sources": sources,
                "context_used": conversation_history or []
            }

