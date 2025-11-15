"""Integration of advanced prompt management with RAG pipeline."""

from typing import Dict, Any, List
from pathlib import Path
import json

from .prompt_manager import AdvancedPromptManager, PromptType
from .additional_methods import *
# Import RAGAgent inside functions to avoid circular import
from ..retrivers.hybrid_retriver import HybridRetriever


class PromptRAGIntegration:
    """Integrate advanced prompt management with RAG functionality."""

    def __init__(self):
        self.prompt_manager = AdvancedPromptManager()
        self.retriever = HybridRetriever()
        
        # Initialize with domain-specific examples
        self._initialize_domain_examples()
        
        # Create domain-specific prompts
        self._initialize_domain_prompts()

    def _initialize_domain_examples(self):
        """Initialize medical domain-specific few-shot examples."""
        
        # Quiz generation examples
        quiz_examples = [
            {
                "input": "Generate quiz about cardiac cycle",
                "output": "Question: What event marks the beginning of the cardiac cycle?\nOptions: A) Atrial systole B) Ventricular systole C) Isovolumetric contraction D) Atrial diastole\nCorrect Answer: A\nExplanation: The cardiac cycle begins with atrial systole, where the atria contract to fill the ventricles."
            },
            {
                "input": "Create questions about blood pressure regulation",
                "output": "Question: Which hormone is primarily responsible for long-term blood pressure regulation?\nOptions: A) Adrenaline B) Angiotensin II C) Aldosterone D) Atrial natriuretic peptide\nCorrect Answer: C\nExplanation: Aldosterone promotes sodium retention and increases blood volume, leading to elevated BP."
            }
        ]
        
        for example in quiz_examples:
            self.prompt_manager.prompt_library.add_example(
                input_text=example["input"],
                output_text=example["output"],
                category="quiz",
                difficulty="intermediate",
                tags=["cardiovascular", "medical"]
            )

        # Explanation examples
        explanation_examples = [
            {
                "input": "Explain the function of the sinoatrial node",
                "output": "Introduction: The sinoatrial (SA) node is the heart's natural pacemaker.\nMain Points: Located in the right atrium, generates electrical impulses, sets heart rhythm.\nExamples: Controls normal heart rate (60-100 bpm), affected by autonomic nervous system.\nSummary: Essential for coordinated cardiac contractions."
            },
            {
                "input": "Describe the process of muscle contraction",
                "output": "Introduction: Muscle contraction occurs through sliding filament theory.\nMain Points: Calcium release, myosin binding, power stroke, cross-bridge cycling.\nExamples: Skeletal muscle, cardiac muscle, smooth muscle differences.\nSummary: ATP-dependent process enabling movement and force generation."
            }
        ]
        
        for example in explanation_examples:
            self.prompt_manager.prompt_library.add_example(
                input_text=example["input"],
                output_text=example["output"],
                category="explanation",
                difficulty="intermediate",
                tags=["muscular", "physiology"]
            )

        # Research examples
        research_examples = [
            {
                "input": "What is the role of surfactant in lung function?",
                "output": "Surfactant is a phospholipid-protein mixture that reduces surface tension in alveoli. Without surfactant, alveoli would collapse due to surface tension forces. Premature infants often lack sufficient surfactant, leading to respiratory distress syndrome. Treatment involves artificial surfactant administration."
            },
            {
                "input": "How does insulin regulate blood glucose?",
                "output": "Insulin is released by pancreatic beta cells in response to elevated blood glucose. It promotes glucose uptake by muscle and fat cells, stimulates glycogen synthesis in the liver, and inhibits gluconeogenesis. Insulin deficiency leads to diabetes mellitus with hyperglycemia."
            }
        ]
        
        for example in research_examples:
            self.prompt_manager.prompt_library.add_example(
                input_text=example["input"],
                output_text=example["output"],
                category="research",
                difficulty="advanced",
                tags=["endocrine", "metabolic"]
            )

    def _initialize_domain_prompts(self):
        """Initialize domain-specific prompt templates."""
        
        # Highly effective quiz template for medical education
        quiz_template = """You are a medical educator creating high-quality quiz questions. 
For the topic '{topic}', generate comprehensive multiple-choice questions following these specifications:

- Number of Questions: {num_questions}
- Difficulty Level: {difficulty_level}
- Style: USMLE-style clinical vignettes when possible
- Format:
  - Question text with clinical scenario
  - Four options (A, B, C, D) 
  - Correct answer (letter)
  - Detailed explanation of why that option is correct
  - Brief explanation of why other options are incorrect
  - Key concept tested

Ensure questions test application of knowledge, not just recall. Include clinical correlations where appropriate.

Previous context: {context}"""
        
        self.prompt_manager.prompt_library.add_prompt_variant(
            template=quiz_template,
            prompt_type=PromptType.QUIZ_GENERATION,
            description="USMLE-style medical quiz generator",
            author="Medical Education Team",
            tags=["medical", "clinical", "usmle"]
        )

        # Detailed explanation template
        explanation_template = """Provide a comprehensive explanation of '{topic}' for {audience_level} medical students.

Structure your response as follows:
1. Definition/Overview: Clear, concise definition
2. Anatomy/Structure: Relevant structural components
3. Physiology/Mechanism: How it works/function
4. Clinical Significance: Medical importance
5. Related Conditions: Associated disorders/diseases
6. Therapeutic Implications: Clinical applications

Use medical terminology appropriately while maintaining accessibility for {audience_level} learners.
Include relevant examples or clinical scenarios.
Previous context: {context}"""
        
        self.prompt_manager.prompt_library.add_prompt_variant(
            template=explanation_template,
            prompt_type=PromptType.EXPLANATION,
            description="Medical concept explanation generator",
            author="Medical Education Team",
            tags=["explanation", "anatomy", "physiology"]
        )

        # Research-focused prompt
        research_template = """Research the medical topic '{topic}' and provide evidence-based information.

Requirements:
- Use only information from the provided context
- Cite specific sources when possible
- Focus on factual accuracy over opinion
- Include relevant statistics, measurements, or quantifiable data
- Address mechanisms, pathways, or processes involved
- Highlight clinical significance or therapeutic implications

For clinical topics: include diagnostic criteria, treatment approaches, or monitoring parameters.
For physiological topics: emphasize mechanisms and regulation.
Previous context: {context}

Provide a structured response with appropriate headings."""
        
        self.prompt_manager.prompt_library.add_prompt_variant(
            template=research_template,
            prompt_type=PromptType.RESEARCH,
            description="Evidence-based medical information retrieval",
            author="Medical Research Team",
            tags=["research", "evidence-based", "clinical"]
        )

    def generate_quiz_with_prompt_optimization(self, topic: str, num_questions: int = 5, difficulty: str = "intermediate", conversation_history: List[Dict] = None) -> Dict[str, Any]:
        """Generate quiz using optimized prompts with few-shot examples."""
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

        # Get context from RAG system
        docs = self.retriever.invoke(topic, top_k=5) or []
        context = " ".join([doc.page_content for doc in docs[:3]])  # Limit to 3 most relevant

        # Get optimized prompt with examples
        prompt = self.prompt_manager.get_prompt_with_examples(
            prompt_type=PromptType.QUIZ_GENERATION,
            input_text=topic,
            example_category="quiz",
            example_difficulty=difficulty,
            num_examples=2
        )

        # Format the prompt with actual parameters
        formatted_prompt = prompt.format(
            topic=topic,
            num_questions=num_questions,
            difficulty_level=difficulty,
            context=context
        )

        # Use RAG agent to generate response but avoid recursive calls to prevent loops
        # Use the basic RAG functionality without conversation history to prevent recursion
        from ..agents.rag_agent import RAGAgent
        agent = RAGAgent(self.retriever)
        # Call without conversation history to avoid recursive loops
        result = agent.generate_quiz(topic, num_questions)

        # Evaluate and improve the prompt based on output
        if "questions" in result:
            output_text = json.dumps(result, indent=2)
            # Get the currently active quiz variant
            quiz_variants = self.prompt_manager.prompt_library.get_prompts_by_type(PromptType.QUIZ_GENERATION)
            if quiz_variants:
                variant_id = quiz_variants[0].id
                self.prompt_manager.evaluate_and_update_prompt(
                    variant_id,
                    topic,
                    output_text
                )

        # Add the conversation history to the result if it's not there already
        if "context_used" not in result:
            result["context_used"] = conversation_history or []

        return result

    def explain_concept_with_prompt_optimization(self, topic: str, difficulty: str = "intermediate", conversation_history: List[Dict] = None) -> Dict[str, Any]:
        """Explain concept using optimized prompts with few-shot examples."""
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

        # Get context from RAG system
        docs = self.retriever.invoke(topic, top_k=4) or []
        context = " ".join([doc.page_content for doc in docs[:2]])

        # Get optimized prompt with examples
        prompt = self.prompt_manager.get_prompt_with_examples(
            prompt_type=PromptType.EXPLANATION,
            input_text=topic,
            example_category="explanation",
            example_difficulty=difficulty,
            num_examples=2
        )

        # Format and use the prompt
        formatted_prompt = prompt.format(
            topic=topic,
            audience_level=difficulty,
            context=context
        )

        # Use RAG agent to generate response
        from ..agents.rag_agent import RAGAgent
        agent = RAGAgent(self.retriever)
        result = agent.explain_concept(topic, difficulty, conversation_history)

        # Evaluate and improve the prompt based on output
        if "content" in result:
            # Get the currently active explanation variant
            expl_variants = self.prompt_manager.prompt_library.get_prompts_by_type(PromptType.EXPLANATION)
            if expl_variants:
                variant_id = expl_variants[0].id
                self.prompt_manager.evaluate_and_update_prompt(
                    variant_id,
                    topic,
                    result["content"]
                )

        # Add the conversation history to the result if it's not there already
        if "context_used" not in result:
            result["context_used"] = conversation_history or []

        return result

    def answer_question_with_prompt_optimization(self, question: str) -> Dict[str, Any]:
        """Answer question using optimized research prompts."""
        # Input validation and profanity check for question
        from rag_pipeline.utils.profanity_filter import is_safe_input
        if not is_safe_input(question):
            from rag_pipeline.utils.profanity_filter import sanitize_input
            is_safe, profanity_found, _ = sanitize_input(question)
            return {
                "error": f"Question contains profanity ('{', '.join(profanity_found) if profanity_found else 'various terms'}). Please try again without offensive language.",
                "answer": "",
                "sources": []
            }

        # Get context from RAG system
        docs = self.retriever.invoke(question, top_k=6) or []
        context = "\n".join([f"Source {i+1}: {doc.page_content[:200]}..." for i, doc in enumerate(docs)])

        # Get optimized prompt with examples
        prompt = self.prompt_manager.get_prompt_with_examples(
            prompt_type=PromptType.RESEARCH,
            input_text=question,
            example_category="research",
            example_difficulty="advanced",
            num_examples=2
        )

        # Format and use the prompt
        formatted_prompt = prompt.format(
            topic=question,
            context=context
        )

        # Use RAG agent to generate response
        from ..agents.rag_agent import RAGAgent
        agent = RAGAgent(self.retriever)
        result = agent.answer_query(question)

        # Evaluate and improve the prompt based on output
        if "answer" in result:
            # Get the currently active research variant
            research_variants = self.prompt_manager.prompt_library.get_prompts_by_type(PromptType.RESEARCH)
            if research_variants:
                variant_id = research_variants[0].id
                self.prompt_manager.evaluate_and_update_prompt(
                    variant_id,
                    question,
                    result["answer"]
                )

        return result

    def run_domain_specific_experiment(self, experiment_name: str, topic: str) -> Dict[str, Any]:
        """Run an experiment comparing different prompt approaches for a medical topic."""
        # Define test cases for the experiment
        test_cases = [
            {"input": f"What is {topic}?"}, 
            {"input": f"Explain {topic} in detail."},
            {"input": f"How does {topic} work clinically?"}
        ]
        
        # Get all variants for the relevant type
        variants = self.prompt_manager.prompt_library.get_prompts_by_type(PromptType.RESEARCH)
        variant_ids = [v.id for v in variants[:3]]  # Use up to 3 variants

        if not variant_ids:
            # If no variants exist, create baseline variants
            baseline_template = "Answer the question '{topic}' based on the context. Be comprehensive but concise. Context: {context}"
            variant_ids = [
                self.prompt_manager.prompt_library.add_prompt_variant(
                    template=baseline_template,
                    prompt_type=PromptType.RESEARCH,
                    description="Baseline research template",
                    author="system",
                    tags=["baseline"]
                )
            ]

        # Run the experiment
        results = self.prompt_manager.run_prompt_experiment(
            name=experiment_name,
            description=f"A/B test for {topic} research prompts",
            test_cases=test_cases,
            variant_ids=variant_ids
        )

        return results

    def get_optimization_suggestions(self) -> Dict[str, Any]:
        """Get suggestions for improving domain-specific prompts."""
        insights = self.prompt_manager.get_optimization_insights()
        
        suggestions = {
            "overall_insights": insights,
            "quiz_improvements": self.prompt_manager.suggest_improvement_for_task(PromptType.QUIZ_GENERATION),
            "explanation_improvements": self.prompt_manager.suggest_improvement_for_task(PromptType.EXPLANATION),
            "research_improvements": self.prompt_manager.suggest_improvement_for_task(PromptType.RESEARCH)
        }
        
        return suggestions


# Global instance for integration
prompt_integration = PromptRAGIntegration()