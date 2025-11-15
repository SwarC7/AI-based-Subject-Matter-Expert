"""Additional methods for prompt integration to enhance the existing functionality."""

from rag_pipeline.prompts.prompt_manager import AdvancedPromptManager, PromptType
from typing import List, Any


def get_prompts_by_type(self: AdvancedPromptManager, prompt_type: PromptType) -> List[Any]:
    """Helper method to get prompts by type."""
    return [pv for pv in self.prompt_library.variants.values() if pv.prompt_type == prompt_type]


def get_best_variant_for_type(self: AdvancedPromptManager, prompt_type: PromptType) -> Any:
    """Get the best performing variant for a specific prompt type."""
    variants = self.get_prompts_by_type(prompt_type)
    if not variants:
        return None
    # Sort by average metric score
    scored_variants = []
    for variant in variants:
        if variant.metrics:
            avg_score = sum(variant.metrics.values()) / len(variant.metrics)
        else:
            avg_score = 0
        scored_variants.append((variant, avg_score))
    
    if scored_variants:
        scored_variants.sort(key=lambda x: x[1], reverse=True)
        return scored_variants[0][0]
    return variants[0] if variants else None


# Attach methods to the class
AdvancedPromptManager.get_prompts_by_type = get_prompts_by_type
AdvancedPromptManager.get_best_variant_for_type = get_best_variant_for_type