"""
Literal type outputs for classification.

Use Literal to constrain the LM's output to one of a fixed set of values.
Perfect for classification, labeling, and categorical tasks.

Setup:
    export GITHUB_TOKEN="your-token-here"
    uv run python cookbook/output-literal-enum.py

Related doc: docs/04-typed-outputs.md
"""

import os
from typing import Literal

import dspy

lm = dspy.LM("openai/gpt-4o-mini",
              api_base="https://models.github.ai/inference/v1",
              api_key=os.environ["GITHUB_TOKEN"])
dspy.configure(lm=lm)

# --- Inline signature with Literal ---
print("=== Sentiment classification ===")
classify = dspy.Predict("text -> sentiment: Literal['positive', 'negative', 'neutral']")
texts = [
    "I absolutely love this product!",
    "This was the worst experience ever.",
    "The package arrived on Tuesday.",
]
for text in texts:
    result = classify(text=text)
    print(f"  '{text[:40]}...' → {result.sentiment}")

# --- Class-based with Literal ---
print("\n=== Priority classification ===")


class ClassifyTicket(dspy.Signature):
    """Classify a support ticket by priority and category."""

    ticket: str = dspy.InputField(desc="Customer support ticket text")
    priority: Literal["critical", "high", "medium", "low"] = dspy.OutputField()
    category: Literal["billing", "technical", "account", "general"] = dspy.OutputField()


classifier = dspy.Predict(ClassifyTicket)
result = classifier(ticket="My payment was charged twice and I can't log into my account! "
                           "This is urgent, I need a refund immediately.")
print(f"Priority: {result.priority}")
print(f"Category: {result.category}")

# The output is guaranteed to be one of the specified Literal values.
print(f"\nType check: priority is str = {isinstance(result.priority, str)}")
