"""Advanced prompt management system with experimentation and optimization capabilities."""

import json
import uuid
from datetime import datetime
from typing import Dict, List, Optional, Any, Callable, Tuple
from dataclasses import dataclass, asdict
from pathlib import Path
import threading
import random
from enum import Enum

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, SystemMessage


class PromptType(Enum):
    """Types of prompts for different use cases."""
    QUIZ_GENERATION = "quiz_generation"
    EXPLANATION = "explanation"
    RESEARCH = "research"
    TEACHING_PLAN = "teaching_plan"
    CONVERSATION = "conversation"
    SUMMARIZATION = "summarization"


@dataclass
class PromptVariant:
    """A variant of a prompt with version tracking and metadata."""
    id: str
    template: str
    version: str
    created_at: datetime
    description: str
    author: str
    prompt_type: PromptType
    tags: List[str] = None
    metrics: Dict[str, float] = None  # e.g., {"success_rate": 0.85, "avg_response_time": 1.2, "user_satisfaction": 0.9}
    is_active: bool = True

    def __post_init__(self):
        if self.tags is None:
            self.tags = []
        if self.metrics is None:
            self.metrics = {}


@dataclass
class Example:
    """A few-shot example for prompt augmentation."""
    id: str
    input: str
    output: str
    category: str
    difficulty: str  # "beginner", "intermediate", "advanced"
    tags: List[str]
    is_validated: bool = False
    validation_score: float = 0.0  # 0-1 scale
    usage_count: int = 0
    last_used: Optional[datetime] = None


@dataclass
class PromptExperiment:
    """Track prompt experiments with A/B testing capabilities."""
    id: str
    name: str
    description: str
    prompt_variants: List[str]  # List of prompt variant IDs
    experiment_start: datetime
    experiment_end: Optional[datetime] = None
    status: str = "running"  # "draft", "running", "completed", "aborted"
    primary_metric: str = "user_satisfaction"  # Metric to optimize
    significance_threshold: float = 0.05  # Statistical significance
    results: Dict[str, Any] = None  # Will store experiment results

    def __post_init__(self):
        if self.results is None:
            self.results = {}


@dataclass
class PromptEvaluation:
    """Evaluation result for a prompt variant."""
    prompt_variant_id: str
    input_text: str
    output_text: str
    expected_output: Optional[str] = None
    scores: Dict[str, float] = None  # e.g., {"relevance": 0.9, "accuracy": 0.85, "fluency": 0.92}
    metadata: Dict[str, Any] = None
    timestamp: datetime = None

    def __post_init__(self):
        if self.scores is None:
            self.scores = {}
        if self.metadata is None:
            self.metadata = {}
        if self.timestamp is None:
            self.timestamp = datetime.now()


class PromptLibrary:
    """Central library for managing prompt templates and variants."""

    def __init__(self, library_path: str = "rag_pipeline/prompts/library.jsonl"):
        self.library_path = Path(library_path)
        self.library_path.parent.mkdir(parents=True, exist_ok=True)
        
        # In-memory storage
        self.variants: Dict[str, PromptVariant] = {}
        self.examples: Dict[str, Example] = {}
        self.experiments: Dict[str, PromptExperiment] = {}
        self.evaluations: List[PromptEvaluation] = []
        
        # Thread safety
        self._lock = threading.Lock()
        
        # Load existing data
        self._load_library()

    def add_prompt_variant(self, template: str, prompt_type: PromptType, description: str, author: str, tags: List[str] = None) -> str:
        """Add a new prompt variant to the library."""
        variant_id = str(uuid.uuid4())
        variant = PromptVariant(
            id=variant_id,
            template=template,
            version="1.0",
            created_at=datetime.now(),
            description=description,
            author=author,
            prompt_type=prompt_type,
            tags=tags or [],
            is_active=True
        )
        
        with self._lock:
            self.variants[variant_id] = variant
            
        # Persist to file
        self._save_variant(variant)
        return variant_id

    def add_example(self, input_text: str, output_text: str, category: str, difficulty: str, tags: List[str] = None) -> str:
        """Add a few-shot example to the library."""
        example_id = str(uuid.uuid4())
        example = Example(
            id=example_id,
            input=input_text,
            output=output_text,
            category=category,
            difficulty=difficulty,
            tags=tags or [],
            is_validated=True,  # Initially marked as validated
            validation_score=1.0
        )
        
        with self._lock:
            self.examples[example_id] = example
            
        # Persist to file (add to examples file)
        self._save_example(example)
        return example_id

    def get_prompt_variant(self, variant_id: str) -> Optional[PromptVariant]:
        """Get a specific prompt variant."""
        return self.variants.get(variant_id)

    def get_prompts_by_type(self, prompt_type: PromptType) -> List[PromptVariant]:
        """Get all prompt variants of a specific type."""
        return [pv for pv in self.variants.values() if pv.prompt_type == prompt_type]

    def get_examples_by_category_difficulty(self, category: str, difficulty: str) -> List[Example]:
        """Get examples filtered by category and difficulty."""
        return [ex for ex in self.examples.values() 
                if ex.category == category and ex.difficulty == difficulty]

    def _load_library(self):
        """Load prompt variants and examples from persistent storage."""
        if self.library_path.exists():
            with open(self.library_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        try:
                            data = json.loads(line.strip())
                            if 'prompt_type' in data:
                                # This is a prompt variant
                                data['prompt_type'] = PromptType(data['prompt_type'])
                                data['created_at'] = datetime.fromisoformat(data['created_at'])
                                variant = PromptVariant(**data)
                                self.variants[variant.id] = variant
                        except Exception as e:
                            print(f"Error loading prompt library line: {e}")

    def _save_variant(self, variant: PromptVariant):
        """Save a prompt variant to persistent storage."""
        with open(self.library_path, 'a', encoding='utf-8') as f:
            variant_dict = asdict(variant)
            variant_dict['prompt_type'] = variant_dict['prompt_type'].value
            variant_dict['created_at'] = variant_dict['created_at'].isoformat()
            f.write(json.dumps(variant_dict) + '\n')

    def _save_example(self, example: Example):
        """Save an example to persistent storage."""
        examples_path = self.library_path.parent / "examples.jsonl"
        with open(examples_path, 'a', encoding='utf-8') as f:
            example_dict = asdict(example)
            if example.last_used:
                example_dict['last_used'] = example.last_used.isoformat()
            f.write(json.dumps(example_dict) + '\n')

    def add_evaluation(self, evaluation: PromptEvaluation):
        """Add an evaluation result."""
        with self._lock:
            self.evaluations.append(evaluation)

    def start_experiment(self, name: str, description: str, variant_ids: List[str]) -> str:
        """Start a new prompt experiment."""
        experiment_id = str(uuid.uuid4())
        experiment = PromptExperiment(
            id=experiment_id,
            name=name,
            description=description,
            prompt_variants=variant_ids,
            experiment_start=datetime.now()
        )
        
        with self._lock:
            self.experiments[experiment_id] = experiment
        return experiment_id

    def get_best_variant_for_type(self, prompt_type: PromptType) -> Optional[PromptVariant]:
        """Get the best performing variant for a specific prompt type based on metrics."""
        variants = self.get_prompts_by_type(prompt_type)
        if not variants:
            return None
            
        # Filter to active variants with metrics
        scored_variants = []
        for variant in variants:
            if variant.is_active and variant.metrics:
                avg_score = sum(variant.metrics.values()) / len(variant.metrics) if variant.metrics else 0
                scored_variants.append((variant, avg_score))
        
        if not scored_variants:
            return variants[0]  # Return first if no metrics available
        
        # Return variant with highest average metric score
        scored_variants.sort(key=lambda x: x[1], reverse=True)
        return scored_variants[0][0]


class PromptOptimizationManager:
    """Manager for optimizing prompts based on performance feedback."""

    def __init__(self, prompt_library: PromptLibrary):
        self.prompt_library = prompt_library
        self.evaluation_history = []

    def evaluate_prompt_output(self, variant_id: str, input_text: str, output_text: str, 
                              expected_output: Optional[str] = None) -> PromptEvaluation:
        """Evaluate the quality of a prompt's output and return scores."""
        # Calculate various metrics
        scores = {}
        
        # Basic length check
        if len(output_text) < 10:
            scores['completeness'] = 0.1
        elif len(output_text) > 5000:
            scores['conciseness'] = 0.5
        else:
            scores['completeness'] = 0.8

        # Relevance check (simple heuristic)
        input_keywords = set(input_text.lower().split())
        output_keywords = set(output_text.lower().split())
        overlap = len(input_keywords.intersection(output_keywords))
        scores['relevance'] = min(overlap / max(len(input_keywords), 1), 1.0)

        # Accuracy check (if expected output is provided)
        if expected_output:
            exp_words = set(expected_output.lower().split())
            out_words = set(output_text.lower().split())
            accuracy_score = len(exp_words.intersection(out_words)) / max(len(exp_words), 1)
            scores['accuracy'] = accuracy_score
        else:
            scores['accuracy'] = 0.5  # Default neutral score

        # Fluency (length-based heuristic)
        word_count = len(output_text.split())
        if 10 <= word_count <= 300:
            scores['fluency'] = 0.9
        elif word_count > 300:
            scores['conciseness'] = 0.7
        else:
            scores['fluency'] = 0.3

        # Average all scores
        avg_score = sum(scores.values()) / len(scores) if scores else 0.0

        evaluation = PromptEvaluation(
            prompt_variant_id=variant_id,
            input_text=input_text,
            output_text=output_text,
            expected_output=expected_output,
            scores=scores,
            metadata={'average_score': avg_score}
        )

        # Record the evaluation
        self.prompt_library.add_evaluation(evaluation)

        # Update variant metrics
        variant = self.prompt_library.get_prompt_variant(variant_id)
        if variant:
            # Update with new metrics
            for key, value in scores.items():
                old_val = variant.metrics.get(key, 0.0)
                count = min(10, len([ev for ev in self.prompt_library.evaluations 
                                   if ev.prompt_variant_id == variant_id]))
                # Moving average of last 10 evaluations
                if count > 0:
                    new_val = ((old_val * (count - 1)) + value) / count
                else:
                    new_val = value
                variant.metrics[key] = new_val

        return evaluation

    def suggest_prompt_improvements(self, variant_id: str) -> List[str]:
        """Suggest improvements for a specific prompt variant."""
        variant = self.prompt_library.get_prompt_variant(variant_id)
        if not variant or not variant.metrics:
            return ["Consider adding more specific instructions", "Try including examples"]

        suggestions = []
        metrics = variant.metrics

        # Check for low scores and provide targeted suggestions
        if metrics.get('relevance', 1.0) < 0.5:
            suggestions.append("Improve relevance by adding more specific context instructions")
        if metrics.get('accuracy', 1.0) < 0.7:
            suggestions.append("Add more precise instructions about required information")
        if metrics.get('completeness', 1.0) < 0.6:
            suggestions.append("Add requirements for comprehensive coverage")
        if metrics.get('fluency', 1.0) < 0.7:
            suggestions.append("Improve structure with clearer formatting guidelines")

        return suggestions

    def get_optimized_prompt(self, prompt_type: PromptType, context: Dict[str, Any] = None) -> Tuple[str, PromptVariant]:
        """Get an optimized prompt for the given type and context."""
        best_variant = self.prompt_library.get_best_variant_for_type(prompt_type)
        
        if best_variant and best_variant.is_active:
            return best_variant.template, best_variant
        
        # Fallback: return a default template based on prompt type
        default_templates = {
            PromptType.QUIZ_GENERATION: """Generate multiple-choice questions about {topic} in this format:
- Question: [Question with 4 answer options]
- Options: A) [Option A] B) [Option B] C) [Option C] D) [Option D]  
- Correct Answer: [Letter]
- Explanation: [Why the answer is correct]

Context: {context}""",
            PromptType.EXPLANATION: """Explain {topic} in an educational way for {audience_level}.
Structure your response with:
- Introduction: what the concept is
- Main Points: key aspects
- Examples: practical applications
- Summary: key takeaways

Context: {context}""",
            PromptType.RESEARCH: """Based on the provided context, answer the question: {question}
- Provide factual information
- Include relevant sources
- Be comprehensive but focused
- Use clear, concise language

Context: {context}""",
            PromptType.TEACHING_PLAN: """Create a teaching plan for {topic}:
- Learning Objectives: [What learners will know]
- Duration: [Estimated time needed]
- Materials: [Any required resources]
- Steps: [Detailed approach]
- Assessment: [How to check understanding]

Context: {context}""",
            PromptType.CONVERSATION: """Continue the conversation naturally. Previous context: {context}
User says: {user_input}
Assistant response:""",
            PromptType.SUMMARIZATION: """Summarize the following content about {topic}:
- Keep important details
- Maintain key facts
- Use {target_length} length
- Preserve context and meaning

Content: {context}"""
        }
        
        default_template = default_templates.get(prompt_type, 
            f"Generate response for {prompt_type.value} task. Context: {{context}}, Input: {{input}}")
        
        # Create and register a default variant
        variant_id = self.prompt_library.add_prompt_variant(
            template=default_template,
            prompt_type=prompt_type,
            description=f"Default {prompt_type.value} template",
            author="system",
            tags=["default"]
        )
        
        default_variant = self.prompt_library.get_prompt_variant(variant_id)
        return default_template, default_variant


class AdvancedPromptManager:
    """Advanced prompt management with few-shot learning and iterative optimization."""

    def __init__(self):
        self.prompt_library = PromptLibrary()
        self.optimization_manager = PromptOptimizationManager(self.prompt_library)
        self.active_experiments = {}

    def get_prompt_with_examples(self, prompt_type: PromptType, 
                               input_text: str, 
                               example_category: str = "default",
                               example_difficulty: str = "intermediate",
                               num_examples: int = 3) -> str:
        """Get a prompt template augmented with relevant few-shot examples."""
        # Get optimized base prompt
        base_template, variant = self.optimization_manager.get_optimized_prompt(prompt_type)
        
        # Get relevant examples
        examples = self.prompt_library.get_examples_by_category_difficulty(example_category, example_difficulty)
        
        # Select a few random examples (or top-rated ones)
        if len(examples) > num_examples:
            selected_examples = random.sample(examples, num_examples)
        else:
            selected_examples = examples

        # Augment the template with examples
        if selected_examples:
            example_text = "\n\nExamples (follow this format):\n"
            for example in selected_examples[:num_examples]:
                example_text += f"\nInput: {example.input}\nOutput: {example.output}\n"
            
            augmented_template = base_template + example_text
        else:
            augmented_template = base_template
            
        return augmented_template

    def evaluate_and_update_prompt(self, variant_id: str, input_text: str, output_text: str, 
                                  expected_output: Optional[str] = None) -> Dict[str, float]:
        """Evaluate a prompt output and update its metrics."""
        evaluation = self.optimization_manager.evaluate_prompt_output(
            variant_id, input_text, output_text, expected_output
        )
        return evaluation.scores

    def run_prompt_experiment(self, name: str, description: str, test_cases: List[Dict[str, str]], 
                            variant_ids: List[str]) -> Dict[str, Any]:
        """Run an A/B test comparing different prompt variants."""
        # Start the experiment
        experiment_id = self.prompt_library.start_experiment(name, description, variant_ids)
        
        results = {}
        for variant_id in variant_ids:
            variant_results = []
            for test_case in test_cases:
                # Get the template
                variant = self.prompt_library.get_prompt_variant(variant_id)
                if not variant:
                    continue
                    
                # Generate output (this would normally call the LLM)
                # For this example, we'll create mock outputs
                output_text = f"Mock output for variant {variant_id} on input: {test_case['input'][:50]}..."
                
                # Evaluate
                scores = self.evaluate_and_update_prompt(variant_id, test_case['input'], output_text)
                variant_results.append({
                    'input': test_case['input'],
                    'scores': scores
                })
            
            results[variant_id] = {
                'results': variant_results,
                'average_scores': self._calculate_average_scores(variant_results)
            }
        
        # Update experiment with results
        experiment = self.prompt_library.experiments[experiment_id]
        experiment.results = results
        experiment.status = "completed"
        experiment.experiment_end = datetime.now()
        
        return results

    def _calculate_average_scores(self, results: List[Dict]) -> Dict[str, float]:
        """Calculate average scores across all test cases."""
        if not results:
            return {}
        
        all_scores = [r['scores'] for r in results if 'scores' in r]
        if not all_scores:
            return {}
        
        averages = {}
        for key in all_scores[0].keys():
            values = [score_dict.get(key, 0) for score_dict in all_scores if key in score_dict]
            if values:
                averages[key] = sum(values) / len(values)
        
        return averages

    def get_optimization_insights(self) -> Dict[str, Any]:
        """Get insights about prompt performance and optimization opportunities."""
        insights = {
            'total_variants': len(self.prompt_library.variants),
            'total_examples': len(self.prompt_library.examples),
            'total_evaluations': len(self.prompt_library.evaluations),
            'active_experiments': len([exp for exp in self.prompt_library.experiments.values() 
                                      if exp.status == 'running']),
        }
        
        # Performance by type
        performance_by_type = {}
        for prompt_type in PromptType:
            variants = self.prompt_library.get_prompts_by_type(prompt_type)
            if variants:
                avg_metrics = {}
                for variant in variants:
                    for key, value in variant.metrics.items():
                        if key not in avg_metrics:
                            avg_metrics[key] = []
                        avg_metrics[key].append(value)
                
                # Calculate averages
                type_averages = {}
                for key, values in avg_metrics.items():
                    if values:
                        type_averages[key] = sum(values) / len(values)
                
                performance_by_type[prompt_type.value] = type_averages
        
        insights['performance_by_type'] = performance_by_type
        return insights

    def suggest_improvement_for_task(self, prompt_type: PromptType) -> List[str]:
        """Suggest improvements specific to the given prompt type."""
        best_variant = self.prompt_library.get_best_variant_for_type(prompt_type)
        
        if best_variant:
            return self.optimization_manager.suggest_prompt_improvements(best_variant.id)
        else:
            return [f"No variants found for prompt type {prompt_type.value}. Consider creating one."]


# Global instance
advanced_prompt_manager = AdvancedPromptManager()