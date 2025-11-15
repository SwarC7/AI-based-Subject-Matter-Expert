"""Intent detection for conversational AI system."""

from typing import Dict, List, Optional
from langchain_core.prompts import PromptTemplate
from langchain_core.pydantic_v1 import BaseModel, Field
from .state import Intent
import re


class IntentDetectionInput(BaseModel):
    """Input for intent detection."""
    user_message: str = Field(description="The user's message to analyze")
    conversation_history: List[Dict] = Field(default_factory=list, description="Recent conversation history")


class IntentDetector:
    """Detects intent from user messages."""
    
    def __init__(self):
        self.intent_prompt = PromptTemplate(
            input_variables=["message", "history"],
            template="""
            Analyze the following user message and determine the primary intent.
            Consider the conversation history to understand context.

            Message: {message}
            Conversation History: {history}

            Identify the main intent from these categories:
            - question: Asking for specific information
            - explanation: Requesting detailed explanation of a concept
            - quiz: Requesting quiz questions or asking to be tested
            - summary: Requesting a summary of information
            - planning: Asking for study plans or learning paths
            - navigation: Asking to navigate through content hierarchy
            - chitchat: Casual conversation or greetings
            - unknown: Cannot determine intent

            Also extract any entities (like specific topics, subjects, or concepts mentioned).
            
            Respond in JSON format with:
            {{
                "primary_intent": "...",
                "confidence": 0.0-1.0,
                "secondary_intents": [...],
                "extracted_entities": [...]
            }}
            """
        )
        
        # Simple keyword-based fallback patterns
        self.intent_patterns = {
            "question": [
                r"what is|what's|where is|where's|how does|how to|why|explain|tell me about",
                r"define|describe|detail|elaborate on"
            ],
            "explanation": [
                r"explain|describe|detail|elaborate|break down|walk me through",
                r"how does.*work|what does.*mean|describe.*process"
            ],
            "quiz": [
                r"quiz|test|question|mcq|multiple choice|exam|practice",
                r"ask me|quiz me|test me|questions on"
            ],
            "summary": [
                r"summarize|summary|brief|concise|outline|key points",
                r"what are the main|key concepts|important points"
            ],
            "planning": [
                r"study plan|learning path|curriculum|lesson plan|schedule|plan",
                r"how should i learn|learning path|study guide"
            ],
            "navigation": [
                r"zoom in|zoom out|go back|go forward|previous|next|navigate",
                r"more details|less details|higher level|deeper"
            ],
            "chitchat": [
                r"hello|hi|good morning|good afternoon|thanks|thank you|bye|goodbye"
            ]
        }

    def detect_intent(self, message: str, history: List[Dict] = None) -> Intent:
        """
        Detect intent using LLM or fallback to pattern matching.
        For now, using pattern matching as a starting point.
        """
        if history is None:
            history = []
        
        # Try pattern matching first
        detected_intent = self._match_patterns(message)
        
        if detected_intent:
            return detected_intent
        else:
            # Default to question if no pattern matches
            return Intent(
                primary_intent="question",
                confidence=0.6,
                secondary_intents=[],
                extracted_entities=self._extract_entities(message)
            )
    
    def _match_patterns(self, message: str) -> Optional[Intent]:
        """Match message against known patterns."""
        message_lower = message.lower()
        
        for intent, patterns in self.intent_patterns.items():
            for pattern in patterns:
                if re.search(pattern, message_lower):
                    # Calculate basic confidence based on pattern match
                    confidence = 0.8
                    if intent in ["chitchat"]:
                        confidence = 0.7  # Lower confidence for casual chitchat
                    return Intent(
                        primary_intent=intent,
                        confidence=confidence,
                        secondary_intents=[],
                        extracted_entities=self._extract_entities(message)
                    )
        
        return None
    
    def _extract_entities(self, message: str) -> List[str]:
        """Extract entities from the message."""
        # Simple entity extraction - in production, use NER
        message_lower = message.lower()
        entities = []
        
        # Look for potential topics/concepts (words with capital letters)
        import re
        # Find capitalized words that might be topics/subjects
        potential_entities = re.findall(r'\b[A-Z][a-z]+\b|\b[a-z]+ [a-z]+[s]?\b', message)
        
        # Filter for likely entities (not common words)
        common_words = {
            'The', 'And', 'For', 'Are', 'But', 'Not', 'You', 'All', 'Can', 
            'Had', 'Her', 'Was', 'One', 'Our', 'Out', 'Day', 'Get', 'Has', 
            'Him', 'His', 'How', 'Its', 'May', 'New', 'Now', 'Old', 'See', 
            'Two', 'Who', 'Be', 'By', 'In', 'Of', 'On', 'To', 'We', 'He', 
            'Me', 'My', 'Up', 'An', 'Do', 'Go', 'If', 'No', 'Or', 'So', 
            'Its', 'A', 'I', 'It', 'At', 'As', 'We', 'Us', 'Am', 'Is', 'At'
        }
        
        for entity in potential_entities:
            if entity not in common_words and len(entity) > 2:
                entities.append(entity)
        
        return list(set(entities))  # Remove duplicates