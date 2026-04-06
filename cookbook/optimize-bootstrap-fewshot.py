"""
BootstrapFewShot optimizer.

Automatically generate few-shot demonstrations by running your program
on training data and keeping the successful traces.

Setup:
    export GITHUB_TOKEN="your-token-here"
    uv run python cookbook/optimize-bootstrap-fewshot.py

Related doc: docs/10-optimization.md
"""

import os

import dspy
from dspy.teleprompt import BootstrapFewShot

lm = dspy.LM("openai/gpt-4o-mini",
              api_base="https://models.github.ai/inference/v1",
              api_key=os.environ["GITHUB_TOKEN"])
dspy.configure(lm=lm)

# --- Training data ---
trainset = [
    dspy.Example(question="What is 15% of 200?", answer="30").with_inputs("question"),
    dspy.Example(question="What is 2^8?", answer="256").with_inputs("question"),
    dspy.Example(question="If x + 5 = 12, what is x?", answer="7").with_inputs("question"),
    dspy.Example(question="What is 3! (3 factorial)?", answer="6").with_inputs("question"),
    dspy.Example(question="What is the square root of 144?", answer="12").with_inputs("question"),
    dspy.Example(question="What is 25% of 80?", answer="20").with_inputs("question"),
    dspy.Example(question="If 3x = 21, what is x?", answer="7").with_inputs("question"),
    dspy.Example(question="What is 5^3?", answer="125").with_inputs("question"),
    dspy.Example(question="What is 7 * 8?", answer="56").with_inputs("question"),
    dspy.Example(question="What is 100 - 37?", answer="63").with_inputs("question"),
    dspy.Example(question="What is 4! (4 factorial)?", answer="24").with_inputs("question"),
    dspy.Example(question="What is 10% of 350?", answer="35").with_inputs("question"),
    dspy.Example(question="If 2x + 3 = 11, what is x?", answer="4").with_inputs("question"),
    dspy.Example(question="What is the cube root of 27?", answer="3").with_inputs("question"),
    dspy.Example(question="What is 12 * 12?", answer="144").with_inputs("question"),
    dspy.Example(question="What is 50% of 60?", answer="30").with_inputs("question"),
]

# --- Dev set (for measuring improvement) ---
devset = [
    dspy.Example(question="What is 20% of 150?", answer="30").with_inputs("question"),
    dspy.Example(question="What is 3^4?", answer="81").with_inputs("question"),
    dspy.Example(question="If x - 8 = 3, what is x?", answer="11").with_inputs("question"),
    dspy.Example(question="What is 6! / 5!?", answer="6").with_inputs("question"),
    dspy.Example(question="What is 9 * 7?", answer="63").with_inputs("question"),
]

# --- Metric ---
def exact_match(example, prediction, trace=None):
    pred = prediction.answer.strip().rstrip(".")
    gold = example.answer.strip()
    return pred == gold

# --- Program ---
program = dspy.ChainOfThought("question -> answer")

# --- Evaluate baseline ---
print("=== Baseline (before optimization) ===")
evaluator = dspy.Evaluate(devset=devset, metric=exact_match, num_threads=2)
baseline = evaluator(program)
print(f"Baseline score: {baseline.score}%\n")

# --- Optimize ---
print("=== Optimizing with BootstrapFewShot ===")
optimizer = BootstrapFewShot(
    metric=exact_match,
    max_bootstrapped_demos=4,
    max_labeled_demos=4,
)
optimized = optimizer.compile(student=program, trainset=trainset)

# --- Evaluate optimized ---
print("\n=== After optimization ===")
optimized_score = evaluator(optimized)
print(f"Optimized score: {optimized_score.score}%")

print(f"\nImprovement: {baseline.score}% → {optimized_score.score}%")
