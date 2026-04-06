"""
03 — Q&A with Reasoning

Answer questions using ChainOfThought so the LM reasons step-by-step.
Demonstrates: ChainOfThought vs Predict, reasoning traces, typed outputs.

Setup:
    export GITHUB_TOKEN="your-token-here"
    uv run python examples/03-qa-with-reasoning.py

Related docs:
    - docs/03-predict-module.md
    - docs/05-reasoning-strategies.md
"""

import os

import dspy

# --- Configure ---
lm = dspy.LM("openai/gpt-4o-mini",
              api_base="https://models.github.ai/inference/v1",
              api_key=os.environ["GITHUB_TOKEN"])
dspy.configure(lm=lm)

# --- Define modules ---
direct = dspy.Predict("question -> answer")
reasoned = dspy.ChainOfThought("question -> answer")

# --- Compare on questions that need reasoning ---
questions = [
    "If it takes 5 machines 5 minutes to make 5 widgets, "
    "how long would it take 100 machines to make 100 widgets?",

    "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. "
    "How much does the ball cost?",

    "If you have a 3-gallon jug and a 5-gallon jug, how do you measure exactly 4 gallons?",
]

correct_answers = [
    "5 minutes",
    "$0.05",
    "Fill 5-gallon, pour into 3-gallon (leaving 2 in 5-gallon), empty 3-gallon, "
    "pour 2 gallons into 3-gallon, fill 5-gallon, pour into 3-gallon (leaving 4 in 5-gallon)",
]

print("Direct Predict vs ChainOfThought")
print("=" * 70)

for i, question in enumerate(questions):
    direct_result = direct(question=question)
    reasoned_result = reasoned(question=question)

    print(f"\n{'─' * 70}")
    print(f"Q: {question[:80]}...")
    print(f"\n  Predict (direct):  {direct_result.answer}")
    print(f"\n  ChainOfThought:    {reasoned_result.answer}")
    print(f"  Reasoning:         {reasoned_result.reasoning[:120]}...")
    print(f"\n  Expected:          {correct_answers[i][:80]}...")

print(f"\n{'─' * 70}")
print("\nNotice how ChainOfThought tends to get tricky questions right more often")
print("because it reasons step-by-step before answering.")
