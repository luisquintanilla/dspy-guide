"""
06 — Optimized Classifier

The full DSPy workflow: define a program, create data, write a metric,
evaluate, optimize, and compare before vs. after.

This is the "aha moment" — DSPy improves your prompts automatically.

Demonstrates: dspy.Example, dspy.Evaluate, BootstrapFewShot, save/load.

Setup:
    export GITHUB_TOKEN="your-token-here"
    uv run python examples/06-optimized-classifier.py

Related docs:
    - docs/08-data-and-examples.md
    - docs/09-evaluation.md
    - docs/10-optimization.md
"""

import os
import tempfile
from typing import Literal

import dspy
from dspy.teleprompt import BootstrapFewShot

# --- Configure ---
lm = dspy.LM("openai/gpt-4o-mini",
              api_base="https://models.github.ai/inference/v1",
              api_key=os.environ["GITHUB_TOKEN"])
dspy.configure(lm=lm)


# ============================================================
# Step 1: Define the program
# ============================================================

class ClassifySentiment(dspy.Signature):
    """Classify the sentiment of the product review."""

    review: str = dspy.InputField(desc="A product review from a customer")
    sentiment: Literal["positive", "negative", "neutral"] = dspy.OutputField()


classifier = dspy.Predict(ClassifySentiment)


# ============================================================
# Step 2: Create training and dev data
# ============================================================

trainset = [
    dspy.Example(review="Absolutely love this product! Works perfectly.", sentiment="positive"),
    dspy.Example(review="Total waste of money. Broke after one day.", sentiment="negative"),
    dspy.Example(review="The package arrived on Tuesday.", sentiment="neutral"),
    dspy.Example(review="Best purchase I've made this year!", sentiment="positive"),
    dspy.Example(review="Terrible quality, very disappointed.", sentiment="negative"),
    dspy.Example(review="It's a standard USB cable. Nothing special.", sentiment="neutral"),
    dspy.Example(review="My kids love it! Highly recommend.", sentiment="positive"),
    dspy.Example(review="Doesn't work as advertised. Want a refund.", sentiment="negative"),
    dspy.Example(review="Received the item. It's blue.", sentiment="neutral"),
    dspy.Example(review="Exceeded my expectations in every way!", sentiment="positive"),
    dspy.Example(review="Cheaply made, fell apart immediately.", sentiment="negative"),
    dspy.Example(review="Shipped on time. Standard packaging.", sentiment="neutral"),
    dspy.Example(review="This changed my morning routine for the better!", sentiment="positive"),
    dspy.Example(review="Horrible customer service. Never buying again.", sentiment="negative"),
    dspy.Example(review="The product weighs about 2 pounds.", sentiment="neutral"),
    dspy.Example(review="Five stars! Can't imagine life without it.", sentiment="positive"),
]

# Mark "review" as input; "sentiment" is the label
trainset = [ex.with_inputs("review") for ex in trainset]

devset = [
    dspy.Example(review="I'm so happy with this purchase!", sentiment="positive"),
    dspy.Example(review="Stopped working after a week. Very frustrating.", sentiment="negative"),
    dspy.Example(review="The box contains one adapter and a manual.", sentiment="neutral"),
    dspy.Example(review="Worth every penny. Incredible quality!", sentiment="positive"),
    dspy.Example(review="Would not recommend to anyone.", sentiment="negative"),
    dspy.Example(review="It uses a standard 3-prong plug.", sentiment="neutral"),
    dspy.Example(review="Perfect gift idea! Everyone loved it.", sentiment="positive"),
    dspy.Example(review="Arrived damaged and missing parts.", sentiment="negative"),
]
devset = [ex.with_inputs("review") for ex in devset]


# ============================================================
# Step 3: Write the metric
# ============================================================

def sentiment_match(example, prediction, trace=None):
    """Exact match on the sentiment label."""
    return prediction.sentiment.strip().lower() == example.sentiment.strip().lower()


# ============================================================
# Step 4: Evaluate the baseline (before optimization)
# ============================================================

evaluator = dspy.Evaluate(
    devset=devset,
    metric=sentiment_match,
    num_threads=2,
    display_progress=True,
)

print("=" * 60)
print("STEP 1: Evaluate baseline (no optimization)")
print("=" * 60)
baseline_result = evaluator(classifier)
print(f"\nBaseline score: {baseline_result.score}%")

print("\nPer-example results:")
for example, prediction, score in baseline_result.results:
    status = "✓" if score else "✗"
    print(f"  {status} [{prediction.sentiment:8s}] {example.review[:55]}...")


# ============================================================
# Step 5: Optimize with BootstrapFewShot
# ============================================================

print(f"\n{'=' * 60}")
print("STEP 2: Optimize with BootstrapFewShot")
print("=" * 60)

optimizer = BootstrapFewShot(
    metric=sentiment_match,
    max_bootstrapped_demos=4,
    max_labeled_demos=4,
)

optimized_classifier = optimizer.compile(
    student=classifier,
    trainset=trainset,
)


# ============================================================
# Step 6: Evaluate the optimized program
# ============================================================

print(f"\n{'=' * 60}")
print("STEP 3: Evaluate optimized program")
print("=" * 60)
optimized_result = evaluator(optimized_classifier)
print(f"\nOptimized score: {optimized_result.score}%")

print("\nPer-example results:")
for example, prediction, score in optimized_result.results:
    status = "✓" if score else "✗"
    print(f"  {status} [{prediction.sentiment:8s}] {example.review[:55]}...")


# ============================================================
# Step 7: Compare and save
# ============================================================

print(f"\n{'=' * 60}")
print("RESULTS")
print("=" * 60)
print(f"  Before optimization: {baseline_result.score}%")
print(f"  After optimization:  {optimized_result.score}%")

delta = optimized_result.score - baseline_result.score
if delta > 0:
    print(f"  Improvement:         +{delta:.1f}% 🎉")
elif delta == 0:
    print(f"  No change (already optimal or need more data)")
else:
    print(f"  Regression:          {delta:.1f}% (try more training data)")

# Save the optimized program
save_path = os.path.join(tempfile.gettempdir(), "optimized_classifier.json")
optimized_classifier.save(save_path)
print(f"\nOptimized program saved to: {save_path}")

# Verify it loads correctly
fresh = dspy.Predict(ClassifySentiment)
fresh.load(save_path)
test_result = fresh(review="This is the greatest thing ever made!")
print(f"Loaded program test: '{test_result.sentiment}'")

# Cleanup
os.remove(save_path)

print(f"\n{'=' * 60}")
print("Done! This is the core DSPy workflow:")
print("  Define → Data → Metric → Evaluate → Optimize → Ship")
print("=" * 60)
