"""
Output validation with BestOfN and Refine.

Validate and improve LM outputs by generating multiple candidates
or iteratively refining with feedback.

Setup:
    export GITHUB_TOKEN="your-token-here"
    uv run python cookbook/output-validation.py

Related doc: docs/12-assertions-constraints.md
"""

import os

import dspy

lm = dspy.LM("openai/gpt-4o-mini",
              api_base="https://models.github.ai/inference/v1",
              api_key=os.environ["GITHUB_TOKEN"])
dspy.configure(lm=lm)


# --- BestOfN: pick the best from multiple attempts ---
print("=== BestOfN ===")
summarizer = dspy.Predict("text -> summary")


def summary_quality(kwargs, prediction):
    """Prefer summaries that are 10-30 words."""
    words = len(prediction.summary.split())
    if 10 <= words <= 30:
        return 1.0
    elif words < 10:
        return 0.3
    else:
        return max(0.1, 1.0 - (words - 30) * 0.02)


best_summarizer = dspy.BestOfN(
    module=summarizer,
    N=3,
    reward_fn=summary_quality,
    threshold=0.9,
)

result = best_summarizer(
    text="The James Webb Space Telescope has captured unprecedented infrared images "
         "of distant galaxies, nebulae, and exoplanet atmospheres, fundamentally "
         "changing our understanding of the early universe and stellar formation."
)
print(f"Summary ({len(result.summary.split())} words): {result.summary}")


# --- Refine: iterative improvement with feedback ---
print("\n=== Refine ===")
explainer = dspy.ChainOfThought("topic -> explanation")


def explanation_quality(kwargs, prediction):
    """Score explanations: need at least 20 words and an analogy."""
    text = prediction.explanation
    has_length = len(text.split()) >= 20
    has_analogy = any(w in text.lower() for w in ["like", "similar to", "imagine", "think of"])
    if has_length and has_analogy:
        return 1.0
    elif has_length:
        return 0.5
    else:
        return 0.2


refined_explainer = dspy.Refine(
    module=explainer,
    N=3,
    reward_fn=explanation_quality,
    threshold=0.8,
)

result = refined_explainer(topic="How does a neural network learn?")
print(f"Explanation: {result.explanation[:200]}...")


# --- Plain validation in forward() ---
print("\n=== Manual validation in forward() ===")


class ValidatedClassifier(dspy.Module):
    def __init__(self):
        super().__init__()
        self.classify = dspy.Predict(
            "text -> category: Literal['tech', 'sports', 'politics', 'other']"
        )

    def forward(self, text, max_retries=3):
        valid = {"tech", "sports", "politics", "other"}
        for attempt in range(max_retries):
            result = self.classify(text=text)
            if result.category in valid:
                return result
        return dspy.Prediction(category="other")


classifier = ValidatedClassifier()
result = classifier(text="The new GPU architecture achieves 2x performance per watt.")
print(f"Category: {result.category}")
