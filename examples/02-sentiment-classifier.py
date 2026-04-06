"""
02 — Sentiment Classifier

Classify text sentiment using typed Literal outputs.
Demonstrates: class-based signatures, Literal types, dspy.Predict.

Setup:
    export GITHUB_TOKEN="your-token-here"
    uv run python examples/02-sentiment-classifier.py

Related docs:
    - docs/02-signatures.md
    - docs/04-typed-outputs.md
"""

import os
from typing import Literal

import dspy

# --- Configure ---
lm = dspy.LM("openai/gpt-4o-mini",
              api_base="https://models.github.ai/inference/v1",
              api_key=os.environ["GITHUB_TOKEN"])
dspy.configure(lm=lm)


# --- Define the task with a class-based signature ---
class ClassifySentiment(dspy.Signature):
    """Classify the sentiment of the given text."""

    text: str = dspy.InputField(desc="Text to classify")
    sentiment: Literal["positive", "negative", "neutral"] = dspy.OutputField()
    confidence: Literal["high", "medium", "low"] = dspy.OutputField(
        desc="How confident the classification is"
    )


# --- Create the module ---
classifier = dspy.Predict(ClassifySentiment)

# --- Run on a batch of examples ---
reviews = [
    "This is the best coffee maker I've ever owned. Makes perfect espresso every time!",
    "Broke after two weeks. Complete waste of money. Returning immediately.",
    "It arrived on time. The box was brown.",
    "The design is beautiful but the software crashes constantly. So frustrating.",
    "Decent product for the price. Nothing special but gets the job done.",
]

print("Sentiment Classification Results")
print("=" * 70)

for review in reviews:
    result = classifier(text=review)
    print(f"\nText:       {review[:65]}...")
    print(f"Sentiment:  {result.sentiment}")
    print(f"Confidence: {result.confidence}")

print("\n" + "=" * 70)
print("Done! Each output is guaranteed to be one of the Literal values.")
