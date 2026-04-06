"""
ChainOfThought module.

Makes the LM reason step-by-step before producing the final answer.
Same interface as Predict, but adds a hidden 'reasoning' field.

Setup:
    export GITHUB_TOKEN="your-token-here"
    uv run python cookbook/chain-of-thought.py

Related doc: docs/05-reasoning-strategies.md
"""

import os

import dspy

lm = dspy.LM("openai/gpt-4o-mini",
              api_base="https://models.github.ai/inference/v1",
              api_key=os.environ["GITHUB_TOKEN"])
dspy.configure(lm=lm)

# --- Basic chain-of-thought ---
print("=== Math problem ===")
cot = dspy.ChainOfThought("question -> answer")
result = cot(question="A store has 3 shelves. Each shelf holds 8 boxes. "
                       "Each box contains 12 items. How many items total?")
print(f"Reasoning: {result.reasoning}")
print(f"Answer: {result.answer}")

# --- With typed output ---
print("\n=== Typed output (float) ===")
cot_typed = dspy.ChainOfThought("question -> answer: float")
result = cot_typed(question="If you flip a fair coin 3 times, what is the probability "
                             "of getting exactly 2 heads?")
print(f"Reasoning: {result.reasoning}")
print(f"Answer: {result.answer}")

# --- Classification with reasoning ---
print("\n=== Classification with reasoning ===")
from typing import Literal

classify = dspy.ChainOfThought("review -> sentiment: Literal['positive', 'negative', 'mixed']")
result = classify(review="The camera quality is stunning and the battery lasts all day, "
                         "but the phone overheats during gaming and the price is too high.")
print(f"Reasoning: {result.reasoning}")
print(f"Sentiment: {result.sentiment}")

# --- Compare Predict vs ChainOfThought ---
print("\n=== Predict vs ChainOfThought ===")
question = "If it takes 5 machines 5 minutes to make 5 widgets, " \
           "how long would it take 100 machines to make 100 widgets?"

direct = dspy.Predict("question -> answer")
reasoning = dspy.ChainOfThought("question -> answer")

print(f"Predict answer:        {direct(question=question).answer}")
print(f"ChainOfThought answer: {reasoning(question=question).answer}")
print("(Correct answer: 5 minutes)")
